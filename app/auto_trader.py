"""24/7 Autonomous Paper-Trading Engine with Indian Market Rules, T+1 Settlement, RSI & Online Learning.

Exports `data/live_state.json` and `frontend/public/live_state.json` after every cycle so the
dashboard can be hosted online 24/7 either with FastAPI OR as a zero-cost static site on
GitHub Pages / Vercel / Cloudflare Pages updated by GitHub Actions!
"""
from __future__ import annotations

import argparse
import json
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.indian_rules import (
    DAILY_LOSS_LIMIT_PCT,
    INITIAL_CAPITAL_INR,
    MAX_HOLD_DAYS,
    MAX_OPEN_POSITIONS,
    calculate_trade_charges,
    can_short_asset,
    compute_position_size_inr,
    get_rules_summary,
    is_indian_market_open,
    ist_now,
    next_settlement_date,
)
from app.learner import OnlineTradeLearner, extract_feature_vector
from app.technicals import compute_technicals, technical_entry_score
from data_pipeline.ingest_markets import ingest_markets
from data_pipeline.ingest_news import ingest_news
from data_pipeline.schema import DEFAULT_DB_PATH, get_connection, init_db, load_universe

ROOT_DIR = Path(__file__).resolve().parent.parent
LIVE_STATE_DATA_PATH = ROOT_DIR / "data" / "live_state.json"
LIVE_STATE_PUBLIC_PATH = ROOT_DIR / "frontend" / "public" / "live_state.json"


def _load_asset_ohlcv(con, ticker: str, limit: int = 90) -> pd.DataFrame:
    rows = con.execute(
        """
        SELECT trade_date, open, high, low, close, volume, spread_est_bps, is_liquid
        FROM market_ohlcv
        WHERE ticker = ?
        ORDER BY trade_date DESC
        LIMIT ?
        """,
        [ticker, limit],
    ).fetchall()
    if not rows:
        return pd.DataFrame()
    rows.reverse()
    return pd.DataFrame(
        rows,
        columns=["trade_date", "open", "high", "low", "close", "volume", "spread_est_bps", "is_liquid"],
    )


def _settle_t1_funds(con, today_ist: date) -> float:
    """Credit any T+1 unsettled sale proceeds whose settlement date has arrived."""
    rows = con.execute(
        """
        SELECT settlement_id, amount_inr FROM unsettled_settlements
        WHERE settled = FALSE AND settle_date <= ?
        """,
        [today_ist],
    ).fetchall()
    settled_total = 0.0
    for sid, amt in rows:
        con.execute("UPDATE unsettled_settlements SET settled = TRUE WHERE settlement_id = ?", [sid])
        con.execute("UPDATE paper_portfolio SET cash_inr = cash_inr + ? WHERE id = 1", [float(amt)])
        settled_total += float(amt)

    remaining = float(
        con.execute(
            "SELECT COALESCE(SUM(amount_inr), 0.0) FROM unsettled_settlements WHERE settled = FALSE"
        ).fetchone()[0]
    )
    con.execute("UPDATE auto_bot_state SET unsettled_cash_inr = ? WHERE id = 1", [remaining])
    return settled_total


def _close_position_with_rules(
    con,
    learner: OnlineTradeLearner,
    trade_row: tuple,
    exit_px: float,
    exit_rsi: float,
    exit_reason: str,
    spread_bps: float,
    today_ist: date,
) -> dict[str, Any]:
    (
        trade_id,
        ticker,
        direction,
        entry_px,
        qty,
        notional_inr,
        asset_class,
        entry_fees_inr,
        entry_rsi,
        entry_features_json,
        entry_fee_json,
    ) = trade_row

    exit_notional = float(qty) * float(exit_px)
    product = "CNC" if asset_class == "india_nse" else "MARGIN"
    exit_charges = calculate_trade_charges(
        exit_notional, side="SELL" if direction == "LONG" else "BUY",
        asset_class=asset_class, spread_est_bps=spread_bps, product=product,
    )

    gross_pnl = (
        (float(exit_px) - float(entry_px)) * float(qty)
        if direction == "LONG"
        else (float(entry_px) - float(exit_px)) * float(qty)
    )
    total_fees = float(entry_fees_inr or 0.0) + exit_charges.total_charges
    net_pnl = gross_pnl - total_fees
    net_ret_pct = (net_pnl / float(notional_inr) * 100.0) if notional_inr else 0.0

    # Merge buy & sell fee breakdowns
    try:
        buy_bd = json.loads(entry_fee_json) if entry_fee_json else {}
    except Exception:
        buy_bd = {}
    sell_bd = exit_charges.to_dict()
    merged_fees = {
        "entry": buy_bd,
        "exit": sell_bd,
        "total_fees_inr": round(total_fees, 2),
        "brokerage": round(float(buy_bd.get("brokerage", 0.0)) + sell_bd["brokerage"], 2),
        "stt": round(float(buy_bd.get("stt", 0.0)) + sell_bd["stt"], 2),
        "exchange_txn": round(float(buy_bd.get("exchange_txn", 0.0)) + sell_bd["exchange_txn"], 2),
        "sebi_fee": round(float(buy_bd.get("sebi_fee", 0.0)) + sell_bd["sebi_fee"], 2),
        "stamp_duty": round(float(buy_bd.get("stamp_duty", 0.0)) + sell_bd["stamp_duty"], 2),
        "gst": round(float(buy_bd.get("gst", 0.0)) + sell_bd["gst"], 2),
        "dp_charge": round(float(buy_bd.get("dp_charge", 0.0)) + sell_bd["dp_charge"], 2),
        "slippage": round(float(buy_bd.get("slippage", 0.0)) + sell_bd["slippage"], 2),
    }

    now_utc = datetime.now(timezone.utc)
    con.execute(
        """
        UPDATE paper_trades
        SET status = 'CLOSED', exit_date = ?, exit_price = ?, gross_pnl_inr = ?,
            exit_fees_inr = ?, realized_pnl_inr = ?, exit_rsi = ?, exit_reason = ?,
            fee_breakdown_json = ?
        WHERE trade_id = ?
        """,
        [
            now_utc,
            float(exit_px),
            round(gross_pnl, 2),
            round(exit_charges.total_charges, 2),
            round(net_pnl, 2),
            round(float(exit_rsi), 2),
            exit_reason,
            json.dumps(merged_fees),
            trade_id,
        ],
    )

    # T+1 Settlement for Indian NSE CNC delivery sales; immediate credit for others
    proceeds = max(0.0, float(notional_inr) + gross_pnl - exit_charges.total_charges)
    if asset_class == "india_nse":
        settle_dt = next_settlement_date(today_ist, asset_class)
        sid = f"SET-{uuid.uuid4().hex[:8].upper()}"
        con.execute(
            """
            INSERT INTO unsettled_settlements (settlement_id, trade_id, amount_inr, settle_date, settled)
            VALUES (?, ?, ?, ?, FALSE)
            """,
            [sid, trade_id, proceeds, settle_dt],
        )
    else:
        con.execute("UPDATE paper_portfolio SET cash_inr = cash_inr + ?, updated_at = ? WHERE id = 1", [proceeds, now_utc])

    con.execute(
        "UPDATE auto_bot_state SET total_taxes_paid_inr = total_taxes_paid_inr + ? WHERE id = 1",
        [exit_charges.total_charges],
    )

    # Self-learning feedback: update online learner with realized net-of-tax return
    if entry_features_json:
        try:
            feats = json.loads(entry_features_json)
            learner.record_trade_outcome(
                trade_id=trade_id,
                ticker=ticker,
                entry_rsi=float(entry_rsi or 50.0),
                features=feats,
                net_return_pct=net_ret_pct,
                won=(net_pnl > 0),
            )
        except Exception:
            pass

    return {
        "trade_id": trade_id,
        "ticker": ticker,
        "direction": direction,
        "exit_reason": exit_reason,
        "net_pnl_inr": round(net_pnl, 2),
        "fees_inr": round(total_fees, 2),
    }


def _build_news_shock_map(con, universe_assets: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    news_rows = con.execute(
        """
        SELECT event_date, region, shock_category, headline, source_url, tone, matched_keywords
        FROM news_clusters
        ORDER BY event_date DESC
        LIMIT 50
        """
    ).fetchall()
    out: dict[str, dict[str, Any]] = {}
    for asset in universe_assets:
        ticker = asset["ticker"]
        themes = [t.lower() for t in asset.get("themes", [])]
        matched = []
        score = 0.0
        for ev_date, region, cat, headline, url, tone, kw in news_rows:
            blob = f"{headline} {kw or ''} {region} {cat}".lower()
            hits = sum(1 for t in themes if t in blob)
            if hits > 0:
                matched.append({"headline": headline, "url": url, "date": str(ev_date), "region": region})
                score += hits * (1.0 + abs(float(tone or 0.0)) / 5.0)
        if matched:
            out[ticker] = {
                "news_score": float(np.clip(score * 12.0, 15.0, 98.0)),
                "top_headline": matched[0]["headline"],
                "sources": matched[:3],
            }
    return out


def run_autonomous_cycle(
    db_path: Path | str = DEFAULT_DB_PATH,
    refresh_data: bool = True,
    max_new_trades_per_cycle: int = 2,
    export_json: bool = True,
) -> dict[str, Any]:
    """Run one complete autonomous 24/7 paper-trading & self-learning cycle."""
    init_db(db_path)
    now_ist = ist_now()
    today_ist = now_ist.date()

    if refresh_data:
        try:
            ingest_news(days=10, db_path=db_path, live=True, ensure_coverage=True)
        except Exception:
            pass
        try:
            ingest_markets(days=90, db_path=db_path)
        except Exception:
            pass

    universe = load_universe()
    asset_map = {a["ticker"]: a for a in universe["assets"]}
    learner = OnlineTradeLearner(db_path=db_path)
    closed_events: list[dict[str, Any]] = []
    opened_events: list[dict[str, Any]] = []

    con = get_connection(db_path)
    try:
        # 1. Settle any matured T+1 cash proceeds
        settled_inr = _settle_t1_funds(con, today_ist)

        # 2. Compute technicals (RSI, MACD, EMA, ATR, BB%B) across all liquid assets
        tech_map: dict[str, dict[str, Any]] = {}
        for asset in universe["assets"]:
            t = asset["ticker"]
            df = _load_asset_ohlcv(con, t, limit=90)
            if df.empty:
                continue
            tech = compute_technicals(df)
            tech["spread_est_bps"] = float(df["spread_est_bps"].iloc[-1] or 15.0)
            tech["is_liquid"] = bool(df["is_liquid"].iloc[-1])
            tech_map[t] = tech

        # 3. Monitor & close OPEN positions hitting Stop-Loss, Target, RSI Reversal, or Max Hold Days
        open_rows = con.execute(
            """
            SELECT trade_id, ticker, direction, entry_price, qty, notional_inr,
                   COALESCE(asset_class, 'india_nse'), COALESCE(entry_fees_inr, 0.0),
                   COALESCE(entry_rsi, 50.0), entry_features_json, fee_breakdown_json,
                   entry_date, stop_loss, target_price
            FROM paper_trades
            WHERE status = 'OPEN'
            """
        ).fetchall()

        now_utc = datetime.now(timezone.utc)
        for row in open_rows:
            trade_id, ticker, direction, entry_px, qty, notional_inr, asset_class = row[:7]
            entry_dt, stop_loss, target_price = row[11], row[12], row[13]
            tech = tech_map.get(ticker)
            if not tech:
                continue
            cur_px = float(tech["close"])
            cur_rsi = float(tech["rsi_14"])
            spread_bps = float(tech["spread_est_bps"])

            # Days held
            try:
                dt_obj = entry_dt if isinstance(entry_dt, datetime) else datetime.fromisoformat(str(entry_dt))
                if dt_obj.tzinfo is None:
                    dt_obj = dt_obj.replace(tzinfo=timezone.utc)
                days_held = (now_utc - dt_obj).days
            except Exception:
                days_held = 0

            exit_reason = None
            if direction == "LONG":
                if stop_loss and cur_px <= float(stop_loss):
                    exit_reason = f"STOP_LOSS (₹{cur_px:.2f} ≤ ₹{float(stop_loss):.2f})"
                elif target_price and cur_px >= float(target_price):
                    exit_reason = f"TARGET_HIT (₹{cur_px:.2f} ≥ ₹{float(target_price):.2f})"
                elif days_held >= 2 and cur_rsi >= 74.0:
                    exit_reason = f"RSI_OVERBOUGHT_EXIT (RSI {cur_rsi:.1f})"
                elif days_held >= MAX_HOLD_DAYS:
                    exit_reason = f"MAX_HOLD_{MAX_HOLD_DAYS}D"
            else:
                if stop_loss and cur_px >= float(stop_loss):
                    exit_reason = f"STOP_LOSS ({cur_px:.2f} ≥ {float(stop_loss):.2f})"
                elif target_price and cur_px <= float(target_price):
                    exit_reason = f"TARGET_HIT ({cur_px:.2f} ≤ {float(target_price):.2f})"
                elif days_held >= 2 and cur_rsi <= 26.0:
                    exit_reason = f"RSI_OVERSOLD_EXIT (RSI {cur_rsi:.1f})"
                elif days_held >= MAX_HOLD_DAYS:
                    exit_reason = f"MAX_HOLD_{MAX_HOLD_DAYS}D"

            if exit_reason:
                ev = _close_position_with_rules(
                    con, learner, row[:11], cur_px, cur_rsi, exit_reason, spread_bps, today_ist
                )
                closed_events.append(ev)

        # 4. Snapshot equity & check daily loss limit circuit breaker
        cash, init_cap = con.execute("SELECT cash_inr, initial_capital_inr FROM paper_portfolio WHERE id = 1").fetchone()
        unsettled = float(
            con.execute(
                "SELECT COALESCE(SUM(amount_inr), 0.0) FROM unsettled_settlements WHERE settled = FALSE"
            ).fetchone()[0]
        )
        still_open = con.execute(
            "SELECT ticker, direction, entry_price, qty, notional_inr FROM paper_trades WHERE status = 'OPEN'"
        ).fetchall()
        open_tickers = {r[0] for r in still_open}
        deployed = sum(float(r[4]) for r in still_open)
        unrealized = 0.0
        for tk, dr, ep, q, _ in still_open:
            cp = float(tech_map[tk]["close"]) if tk in tech_map else float(ep)
            unrealized += (cp - float(ep)) * float(q) if dr == "LONG" else (float(ep) - cp) * float(q)

        total_equity = float(cash) + unsettled + deployed + unrealized

        prev_eq_row = con.execute(
            "SELECT equity_inr FROM paper_equity_curve WHERE snap_date < ? ORDER BY snap_date DESC LIMIT 1",
            [today_ist],
        ).fetchone()
        prev_eq = float(prev_eq_row[0]) if prev_eq_row else float(init_cap)
        daily_change_pct = (total_equity - prev_eq) / prev_eq if prev_eq > 0 else 0.0
        circuit_breaker = daily_change_pct <= -DAILY_LOSS_LIMIT_PCT

        # 5. Evaluate autonomous new entries combining News Shock + RSI/Technicals + Online Learner
        news_map = _build_news_shock_map(con, universe["assets"])
        candidates = []
        if not circuit_breaker and len(still_open) < MAX_OPEN_POSITIONS:
            for asset in universe["assets"]:
                tk = asset["ticker"]
                if tk in open_tickers or tk not in tech_map:
                    continue
                tech = tech_map[tk]
                if not tech["is_liquid"]:
                    continue

                asset_class = asset.get("asset_class", "india_nse")
                news_info = news_map.get(tk)
                news_score = float(news_info["news_score"]) if news_info else 35.0
                anomaly_prob = float(np.clip(news_score / 100.0, 0.2, 0.95))

                # Determine direction respecting Indian NSE CNC delivery rules (no overnight shorting)
                direction = "LONG"
                if can_short_asset(asset_class, "CNC") and tech["rsi_14"] >= 70.0 and tech["ema_trend"] < 0:
                    direction = "SHORT"

                t_score, t_reason = technical_entry_score(tech, direction)
                feats = extract_feature_vector(
                    tech=tech,
                    novelty_score=news_score,
                    anomaly_prob=anomaly_prob,
                    tech_score=t_score,
                    direction=direction,
                )
                l_score = learner.score_setup(feats)

                # Combined autonomous conviction score [0..100]
                combined = 0.40 * news_score + 0.35 * t_score + 0.25 * (l_score["win_prob"] * 100.0)
                if combined >= 56.0 and l_score["win_prob"] >= 0.46:
                    candidates.append(
                        {
                            "asset": asset,
                            "tech": tech,
                            "direction": direction,
                            "combined": round(combined, 1),
                            "tech_score": t_score,
                            "tech_reason": t_reason,
                            "news_score": round(news_score, 1),
                            "learner": l_score,
                            "features": feats,
                            "headline": news_info["top_headline"] if news_info else "Technical RSI + Trend Setup",
                        }
                    )

            candidates.sort(key=lambda c: c["combined"], reverse=True)
            slots_left = min(max_new_trades_per_cycle, MAX_OPEN_POSITIONS - len(still_open))
            for cand in candidates[:slots_left]:
                tk = cand["asset"]["ticker"]
                asset_class = cand["asset"].get("asset_class", "india_nse")
                tech = cand["tech"]
                alloc = compute_position_size_inr(
                    equity_inr=total_equity,
                    available_settled_cash=float(cash),
                    atr_pct=float(tech["atr_pct"]),
                    conviction=float(cand["learner"]["conviction_mult"]),
                )
                if alloc < 2_000.0:
                    continue

                entry_px = float(tech["close"])
                atr = float(tech["atr_14"]) or (entry_px * 0.02)
                product = "CNC" if asset_class == "india_nse" else "MARGIN"
                buy_charges = calculate_trade_charges(
                    alloc,
                    side="BUY" if cand["direction"] == "LONG" else "SELL",
                    asset_class=asset_class,
                    spread_est_bps=float(tech["spread_est_bps"]),
                    product=product,
                )
                net_notional = alloc - buy_charges.total_charges
                qty = net_notional / entry_px

                if cand["direction"] == "LONG":
                    stop_loss = round(entry_px - 1.8 * atr, 2)
                    target_price = round(entry_px + 3.2 * atr, 2)
                else:
                    stop_loss = round(entry_px + 1.8 * atr, 2)
                    target_price = round(entry_px - 3.2 * atr, 2)

                trade_id = f"AUTO-{uuid.uuid4().hex[:8].upper()}"
                con.execute(
                    """
                    INSERT INTO paper_trades (
                        trade_id, signal_id, ticker, direction, entry_date, entry_price,
                        qty, notional_inr, stop_loss, target_price, status,
                        asset_class, entry_fees_inr, fee_breakdown_json, entry_rsi,
                        entry_features_json, source
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, ?, ?, ?, 'AUTO_BOT')
                    """,
                    [
                        trade_id,
                        f"AUTOSIG-{today_ist.isoformat()}-{tk}",
                        tk,
                        cand["direction"],
                        now_utc,
                        entry_px,
                        qty,
                        net_notional,
                        stop_loss,
                        target_price,
                        asset_class,
                        round(buy_charges.total_charges, 2),
                        json.dumps(buy_charges.to_dict()),
                        float(tech["rsi_14"]),
                        json.dumps(cand["features"]),
                    ],
                )
                con.execute(
                    "UPDATE paper_portfolio SET cash_inr = cash_inr - ?, updated_at = ? WHERE id = 1",
                    [alloc, now_utc],
                )
                con.execute(
                    "UPDATE auto_bot_state SET total_taxes_paid_inr = total_taxes_paid_inr + ? WHERE id = 1",
                    [buy_charges.total_charges],
                )
                cash -= alloc
                opened_events.append(
                    {
                        "trade_id": trade_id,
                        "ticker": tk,
                        "direction": cand["direction"],
                        "entry_price": round(entry_px, 2),
                        "notional_inr": round(net_notional, 2),
                        "entry_fees_inr": round(buy_charges.total_charges, 2),
                        "entry_rsi": float(tech["rsi_14"]),
                        "combined_score": cand["combined"],
                        "reason": cand["tech_reason"],
                    }
                )

        # 6. Persist updated daily equity curve & bot heartbeat
        cash_after = float(con.execute("SELECT cash_inr FROM paper_portfolio WHERE id = 1").fetchone()[0])
        unsettled_after = float(
            con.execute(
                "SELECT COALESCE(SUM(amount_inr), 0.0) FROM unsettled_settlements WHERE settled = FALSE"
            ).fetchone()[0]
        )
        open_after = con.execute(
            "SELECT ticker, direction, entry_price, qty, notional_inr FROM paper_trades WHERE status = 'OPEN'"
        ).fetchall()
        deployed_after = sum(float(r[4]) for r in open_after)
        unr_after = 0.0
        for tk, dr, ep, q, _ in open_after:
            cp = float(tech_map[tk]["close"]) if tk in tech_map else float(ep)
            unr_after += (cp - float(ep)) * float(q) if dr == "LONG" else (float(ep) - cp) * float(q)
        realized_total = float(
            con.execute("SELECT COALESCE(SUM(realized_pnl_inr), 0.0) FROM paper_trades WHERE status = 'CLOSED'").fetchone()[0]
        )
        equity_after = cash_after + unsettled_after + deployed_after + unr_after
        peak_row = con.execute("SELECT MAX(equity_inr) FROM paper_equity_curve").fetchone()
        peak = max(float(peak_row[0] or init_cap), float(init_cap), equity_after)
        dd_pct = ((peak - equity_after) / peak * 100.0) if peak > 0 else 0.0

        con.execute(
            """
            INSERT OR REPLACE INTO paper_equity_curve (
                snap_date, equity_inr, cash_inr, unrealized_pnl_inr, realized_pnl_inr, drawdown_pct
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            [today_ist, equity_after, cash_after, unr_after, realized_total, dd_pct],
        )

        note = (
            f"Opened {len(opened_events)}, Closed {len(closed_events)}, Settled ₹{settled_inr:,.0f}"
            + (" [CIRCUIT BREAKER ACTIVE]" if circuit_breaker else "")
        )
        con.execute(
            """
            UPDATE auto_bot_state
            SET total_cycles = total_cycles + 1,
                unsettled_cash_inr = ?,
                last_cycle_at = ?,
                last_cycle_note = ?
            WHERE id = 1
            """,
            [unsettled_after, now_utc, note],
        )
    finally:
        con.close()

    state = build_live_state(db_path=db_path)
    if export_json:
        export_live_state(state)
    return {
        "cycle_note": note,
        "opened": opened_events,
        "closed": closed_events,
        "equity_inr": state["portfolio"]["equity_inr"],
        "day_number": state["bot"]["day_number"],
    }


def build_live_state(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Assemble the complete JSON snapshot used by both FastAPI and static 24/7 hosting."""
    init_db(db_path)
    now_ist = ist_now()
    learner = OnlineTradeLearner(db_path=db_path)
    universe = load_universe()

    con = get_connection(db_path, read_only=True)
    try:
        bot_row = con.execute(
            "SELECT genesis_date, total_cycles, total_taxes_paid_inr, unsettled_cash_inr, last_cycle_at, last_cycle_note FROM auto_bot_state WHERE id = 1"
        ).fetchone()
        genesis = bot_row[0] if bot_row else now_ist.date()
        if isinstance(genesis, str):
            genesis_dt = date.fromisoformat(genesis[:10])
        elif isinstance(genesis, datetime):
            genesis_dt = genesis.date()
        else:
            genesis_dt = genesis
        day_number = max(1, (now_ist.date() - genesis_dt).days + 1)

        cash, init_cap = con.execute("SELECT cash_inr, initial_capital_inr FROM paper_portfolio WHERE id = 1").fetchone()
        trades_rows = con.execute(
            """
            SELECT trade_id, signal_id, ticker, direction, entry_date, entry_price, qty, notional_inr,
                   stop_loss, target_price, status, exit_date, exit_price, realized_pnl_inr,
                   COALESCE(asset_class, 'india_nse'), COALESCE(entry_fees_inr, 0.0),
                   COALESCE(exit_fees_inr, 0.0), fee_breakdown_json, COALESCE(entry_rsi, 50.0),
                   exit_rsi, exit_reason, COALESCE(gross_pnl_inr, 0.0), COALESCE(source, 'MANUAL')
            FROM paper_trades
            ORDER BY entry_date DESC
            """
        ).fetchall()

        # Latest price + RSI snapshot per asset
        tech_snapshot = []
        latest_price_map: dict[str, float] = {}
        latest_rsi_map: dict[str, float] = {}
        for asset in universe["assets"]:
            tk = asset["ticker"]
            df = _load_asset_ohlcv(con, tk, limit=70)
            if df.empty:
                continue
            t_info = compute_technicals(df)
            latest_price_map[tk] = float(t_info["close"])
            latest_rsi_map[tk] = float(t_info["rsi_14"])
            tech_snapshot.append(
                {
                    "ticker": tk,
                    "name": asset["name"],
                    "asset_class": asset["asset_class"],
                    "price": t_info["close"],
                    "rsi_14": t_info["rsi_14"],
                    "rsi_regime": t_info["rsi_regime"],
                    "macd_hist_norm": t_info["macd_hist_norm"],
                    "ema_trend": t_info["ema_trend"],
                    "atr_pct": round(t_info["atr_pct"] * 100.0, 2),
                    "bb_pct_b": t_info["bb_pct_b"],
                    "ret_1d_pct": t_info["ret_1d_pct"],
                    "ret_5d_pct": t_info["ret_5d_pct"],
                    "is_liquid": bool(df["is_liquid"].iloc[-1]),
                }
            )

        open_positions, closed_trades, closed_rets = [], [], []
        unrealized_total, realized_total, total_fees_all = 0.0, 0.0, 0.0
        for r in trades_rows:
            tk = r[2]
            cur_px = latest_price_map.get(tk, float(r[5]))
            cur_rsi = latest_rsi_map.get(tk, float(r[18]))
            fee_bd = None
            if r[17]:
                try:
                    fee_bd = json.loads(r[17])
                except Exception:
                    fee_bd = None
            tot_fee = float(r[15] or 0.0) + float(r[16] or 0.0)
            total_fees_all += tot_fee
            item = {
                "trade_id": r[0],
                "signal_id": r[1],
                "ticker": tk,
                "direction": r[3],
                "entry_date": str(r[4])[:19],
                "entry_price": round(float(r[5]), 2),
                "current_price": round(cur_px, 2),
                "qty": round(float(r[6]), 4),
                "notional_inr": round(float(r[7]), 2),
                "stop_loss": round(float(r[8]), 2) if r[8] is not None else None,
                "target_price": round(float(r[9]), 2) if r[9] is not None else None,
                "status": r[10],
                "exit_date": str(r[11])[:19] if r[11] else None,
                "exit_price": round(float(r[12]), 2) if r[12] is not None else None,
                "realized_pnl_inr": round(float(r[13] or 0.0), 2),
                "gross_pnl_inr": round(float(r[21] or 0.0), 2),
                "asset_class": r[14],
                "entry_fees_inr": round(float(r[15] or 0.0), 2),
                "exit_fees_inr": round(float(r[16] or 0.0), 2),
                "total_fees_inr": round(tot_fee, 2),
                "fee_breakdown": fee_bd,
                "entry_rsi": round(float(r[18] or 50.0), 1),
                "current_rsi": round(cur_rsi, 1),
                "exit_rsi": round(float(r[19]), 1) if r[19] is not None else None,
                "exit_reason": r[20],
                "source": r[22],
            }
            if r[10] == "OPEN":
                unr = (cur_px - float(r[5])) * float(r[6]) if r[3] == "LONG" else (float(r[5]) - cur_px) * float(r[6])
                item["unrealized_pnl_inr"] = round(unr, 2)
                item["pnl_pct"] = round(unr / float(r[7]) * 100.0, 2) if r[7] else 0.0
                unrealized_total += unr
                open_positions.append(item)
            else:
                realized_total += float(r[13] or 0.0)
                ret = float(r[13] or 0.0) / float(r[7]) if r[7] else 0.0
                item["pnl_pct"] = round(ret * 100.0, 2)
                closed_rets.append(ret)
                closed_trades.append(item)

        eq_rows = con.execute(
            "SELECT snap_date, equity_inr, cash_inr, unrealized_pnl_inr, realized_pnl_inr, drawdown_pct FROM paper_equity_curve ORDER BY snap_date ASC"
        ).fetchall()
        equity_curve = [
            {
                "date": str(e[0]),
                "equity_inr": round(float(e[1]), 2),
                "cash_inr": round(float(e[2]), 2),
                "unrealized_pnl_inr": round(float(e[3]), 2),
                "realized_pnl_inr": round(float(e[4]), 2),
                "drawdown_pct": round(float(e[5]), 2),
            }
            for e in eq_rows
        ]

        # Radar signals
        sig_rows = con.execute(
            """
            SELECT signal_id, scan_date, ticker, asset_name, direction, novelty_score, anomaly_prob,
                   divergence_score, lag_window_min, lag_window_max, dossier_json, source_urls_json,
                   l1_code, analog_dates_json, formatter_mode
            FROM daily_radar_signals
            ORDER BY scan_date DESC, novelty_score DESC
            LIMIT 12
            """
        ).fetchall()
        signals = [
            {
                "signal_id": s[0],
                "scan_date": str(s[1]),
                "ticker": s[2],
                "asset_name": s[3],
                "direction": s[4],
                "novelty_score": float(s[5]),
                "anomaly_prob": float(s[6]),
                "divergence_score": float(s[7]),
                "lag_window_min": int(s[8]),
                "lag_window_max": int(s[9]),
                "dossier": json.loads(s[10]),
                "sources": json.loads(s[11]),
                "l1_code": int(s[12] or 0),
                "analogs": json.loads(s[13]) if s[13] else [],
                "formatter_mode": s[14],
            }
            for s in sig_rows
        ]
    finally:
        con.close()

    unsettled_inr = float(bot_row[3] or 0.0) if bot_row else 0.0
    deployed = sum(p["notional_inr"] for p in open_positions)
    equity_now = float(cash) + unsettled_inr + deployed + unrealized_total
    win_rate = float(np.mean([1.0 if x > 0 else 0.0 for x in closed_rets]) * 100.0) if closed_rets else 0.0
    sharpe = (
        float(np.mean(closed_rets) / np.std(closed_rets) * np.sqrt(52.0))
        if len(closed_rets) >= 2 and np.std(closed_rets) > 1e-8
        else 0.0
    )
    total_ret_pct = ((equity_now - float(init_cap)) / float(init_cap) * 100.0) if init_cap else 0.0
    drawdown_pct = equity_curve[-1]["drawdown_pct"] if equity_curve else 0.0

    return {
        "generated_at_ist": now_ist.strftime("%Y-%m-%d %H:%M IST"),
        "bot": {
            "genesis_date": genesis_dt.isoformat(),
            "day_number": day_number,
            "total_cycles": int(bot_row[1] or 0) if bot_row else 0,
            "total_taxes_paid_inr": round(total_fees_all, 2),
            "unsettled_cash_inr": round(unsettled_inr, 2),
            "last_cycle_at": str(bot_row[4])[:19] if (bot_row and bot_row[4]) else None,
            "last_cycle_note": bot_row[5] if bot_row else "Ready",
            "indian_market_open": is_indian_market_open(now_ist),
        },
        "rules": get_rules_summary(),
        "portfolio": {
            "initial_capital_inr": round(float(init_cap), 2),
            "equity_inr": round(equity_now, 2),
            "cash_inr": round(float(cash), 2),
            "unsettled_cash_inr": round(unsettled_inr, 2),
            "deployed_inr": round(deployed, 2),
            "unrealized_pnl_inr": round(unrealized_total, 2),
            "realized_pnl_inr": round(realized_total, 2),
            "total_fees_inr": round(total_fees_all, 2),
            "total_return_pct": round(total_ret_pct, 2),
            "drawdown_pct": round(float(drawdown_pct), 2),
            "win_rate_pct": round(win_rate, 1),
            "sharpe_ratio": round(sharpe, 2),
            "open_positions": open_positions,
            "closed_trades": closed_trades,
            "equity_curve": equity_curve,
        },
        "learner": learner.get_summary(),
        "technicals": tech_snapshot,
        "signals": signals,
    }


def export_live_state(state: dict[str, Any]) -> None:
    LIVE_STATE_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    LIVE_STATE_DATA_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    LIVE_STATE_PUBLIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    LIVE_STATE_PUBLIC_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 24/7 autonomous paper-trading cycle.")
    parser.add_argument("--no-refresh", action="store_true", help="Skip live network download")
    parser.add_argument("--max-new", type=int, default=2, help="Max new trades to open this cycle")
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH))
    args = parser.parse_args()
    res = run_autonomous_cycle(
        db_path=args.db,
        refresh_data=not args.no_refresh,
        max_new_trades_per_cycle=args.max_new,
        export_json=True,
    )
    print(f"[auto_trader] Day {res['day_number']} | {res['cycle_note']} | Equity: ₹{res['equity_inr']:,.2f}")


if __name__ == "__main__":
    main()
