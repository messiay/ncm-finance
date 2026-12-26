"""12-Agent Live Autonomous Trading Arena (Indian NSE Rules + Individual Self-Learning).

Runs 12 distinct autonomous trading agents simultaneously on the exact same live market &
news feed — each with its own independent ₹1,00,000 paper capital, T+1 settlement ledger,
Indian statutory charges (STT, Stamp Duty, GST, Exchange, SEBI, DP, Slippage), equity curve,
and online self-learning weights.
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
from sklearn.linear_model import Ridge

from app.indian_rules import (
    INITIAL_CAPITAL_INR,
    MIN_CASH_RESERVE_INR,
    calculate_trade_charges,
    can_short_asset,
    ist_now,
    next_settlement_date,
)
from app.learner import FEATURE_NAMES, extract_feature_vector
from app.technicals import compute_technicals, technical_entry_score
from data_pipeline.schema import DEFAULT_DB_PATH, get_connection, init_db, load_universe

ROOT_DIR = Path(__file__).resolve().parent.parent
ARENA_STATE_PATH = ROOT_DIR / "data" / "arena_state.json"
ARENA_PUBLIC_PATH = ROOT_DIR / "frontend" / "public" / "arena_state.json"

# 12 distinct autonomous competing agents
AGENT_SPECS: list[dict[str, Any]] = [
    {
        "id": "ncm_hybrid",
        "name": "NCM Hybrid (Champion)",
        "tag": "News + RSI + Ridge Learner",
        "desc": "Combines macro shock news, RSI/MACD/EMA alignment, and Ridge online learning.",
        "color": "#4F46E5",
        "max_pos_pct": 0.20,
        "max_open": 5,
        "max_hold": 10,
        "sl_atr": 1.8,
        "tp_atr": 3.2,
        "prior": [-0.20, 0.18, 0.15, 0.22, -0.12, 0.08, -0.05, 0.18, 0.20, 0.28, 0.04],
    },
    {
        "id": "rsi_sniper",
        "name": "RSI Oversold Sniper",
        "tag": "Deep Dip Mean-Reversion",
        "desc": "Only enters deep oversold dips (RSI < 34) and exits fast on RSI bounce >= 58.",
        "color": "#00C7B1",
        "max_pos_pct": 0.22,
        "max_open": 4,
        "max_hold": 8,
        "sl_atr": 1.5,
        "tp_atr": 2.6,
        "prior": [-0.65, 0.30, 0.05, -0.10, -0.35, 0.10, 0.0, 0.05, 0.05, 0.20, 0.10],
    },
    {
        "id": "rsi_swing",
        "name": "RSI Momentum Swing",
        "tag": "Mid-RSI Turning Up",
        "desc": "Buys RSI 40-62 with rising momentum slope and rides until RSI > 72.",
        "color": "#0EA5E9",
        "max_pos_pct": 0.20,
        "max_open": 5,
        "max_hold": 12,
        "sl_atr": 2.0,
        "tp_atr": 3.5,
        "prior": [0.10, 0.45, 0.25, 0.30, 0.0, 0.12, -0.05, 0.08, 0.08, 0.22, 0.05],
    },
    {
        "id": "macd_trend",
        "name": "MACD + EMA Breakout",
        "tag": "Pure Trend Follower",
        "desc": "Rides EMA 9>21>50 uptrends with positive MACD histogram and volume confirmation.",
        "color": "#0284C7",
        "max_pos_pct": 0.20,
        "max_open": 5,
        "max_hold": 14,
        "sl_atr": 2.2,
        "tp_atr": 4.2,
        "prior": [0.15, 0.20, 0.50, 0.55, 0.10, 0.25, -0.05, 0.0, 0.0, 0.15, 0.05],
    },
    {
        "id": "bb_reversion",
        "name": "Bollinger Snapback",
        "tag": "Band Reversion",
        "desc": "Buys near/below lower Bollinger Band (%B < 0.20) and exits near upper band.",
        "color": "#14B8A6",
        "max_pos_pct": 0.18,
        "max_open": 5,
        "max_hold": 9,
        "sl_atr": 1.6,
        "tp_atr": 2.8,
        "prior": [-0.40, 0.15, 0.0, -0.15, -0.60, 0.10, 0.05, 0.05, 0.05, 0.15, 0.05],
    },
    {
        "id": "news_shock",
        "name": "Pure News Shock Rider",
        "tag": "GDELT/RSS Macro",
        "desc": "Trades solely on loud regional/commodity supply-shock headlines with muted prices.",
        "color": "#F59E0B",
        "max_pos_pct": 0.20,
        "max_open": 4,
        "max_hold": 7,
        "sl_atr": 1.8,
        "tp_atr": 3.4,
        "prior": [0.0, 0.05, 0.05, 0.05, 0.0, 0.15, 0.05, 0.60, 0.55, 0.05, 0.0],
    },
    {
        "id": "nse_only",
        "name": "India NSE CNC Only",
        "tag": "Long-Only Equities",
        "desc": "Only trades Indian NSE stocks under strict CNC delivery, STT, DP & T+1 rules.",
        "color": "#10B981",
        "max_pos_pct": 0.22,
        "max_open": 4,
        "max_hold": 12,
        "sl_atr": 2.0,
        "tp_atr": 3.5,
        "prior": [-0.15, 0.20, 0.20, 0.28, -0.10, 0.10, -0.08, 0.15, 0.15, 0.25, 0.15],
    },
    {
        "id": "agri_macro",
        "name": "Global Agri & FX Macro",
        "tag": "Commodities / FX (L/S)",
        "desc": "Only trades global agri-commodities, energy & FX (long & short allowed).",
        "color": "#F97316",
        "max_pos_pct": 0.20,
        "max_open": 5,
        "max_hold": 10,
        "sl_atr": 1.9,
        "tp_atr": 3.6,
        "prior": [-0.18, 0.15, 0.18, 0.22, -0.12, 0.15, 0.0, 0.30, 0.28, 0.20, 0.0],
    },
    {
        "id": "low_vol_turtle",
        "name": "Low-Vol Defensive Turtle",
        "tag": "Tight Risk / 15d Hold",
        "desc": "Targets lowest-ATR liquid assets with conservative sizing and 15-day max hold.",
        "color": "#64748B",
        "max_pos_pct": 0.16,
        "max_open": 5,
        "max_hold": 15,
        "sl_atr": 1.5,
        "tp_atr": 2.5,
        "prior": [-0.10, 0.12, 0.12, 0.25, -0.08, 0.05, -0.50, 0.08, 0.08, 0.20, 0.05],
    },
    {
        "id": "sgd_learner",
        "name": "Adaptive Fast Learner",
        "tag": "High Plasticity Online ML",
        "desc": "Aggressive online Ridge adaptation weighting its own recent trade outcomes heavily.",
        "color": "#EC4899",
        "max_pos_pct": 0.20,
        "max_open": 5,
        "max_hold": 10,
        "sl_atr": 1.7,
        "tp_atr": 3.2,
        "prior": [-0.12, 0.15, 0.12, 0.15, -0.10, 0.12, -0.05, 0.12, 0.12, 0.18, 0.02],
        "fast_adapt": True,
    },
    {
        "id": "contrarian_fade",
        "name": "Contrarian Fear Buyer",
        "tag": "Sharp Drop Reversal",
        "desc": "Buys the sharpest 5-day selloffs (ret_5d < -2.5%) when volume spikes.",
        "color": "#EF4444",
        "max_pos_pct": 0.18,
        "max_open": 4,
        "max_hold": 8,
        "sl_atr": 1.6,
        "tp_atr": 3.0,
        "prior": [-0.50, -0.05, -0.10, -0.25, -0.45, 0.35, 0.10, 0.10, 0.15, 0.05, 0.10],
    },
    {
        "id": "buy_and_hold",
        "name": "Buy & Hold Benchmark",
        "tag": "Passive Equal-Weight",
        "desc": "Deploys once equally across top liquid assets and holds forever as baseline.",
        "color": "#334155",
        "max_pos_pct": 0.12,
        "max_open": 8,
        "max_hold": 9999,
        "sl_atr": 99.0,
        "tp_atr": 99.0,
        "prior": [0.0] * len(FEATURE_NAMES),
        "benchmark": True,
    },
]


def _new_agent_state(spec: dict[str, Any], genesis: str) -> dict[str, Any]:
    return {
        "id": spec["id"],
        "name": spec["name"],
        "tag": spec["tag"],
        "desc": spec["desc"],
        "color": spec["color"],
        "genesis_date": genesis,
        "cash_inr": INITIAL_CAPITAL_INR,
        "initial_capital_inr": INITIAL_CAPITAL_INR,
        "unsettled": [],  # [{amount_inr, settle_date}]
        "total_fees_inr": 0.0,
        "open_positions": [],
        "closed_trades": [],
        "memory": [],     # [{features, net_ret_pct, won, entry_rsi}]
        "weights": [float(x) for x in spec["prior"]],
        "intercept": 0.0,
        "equity_curve": [],
    }


def load_arena_state() -> dict[str, Any]:
    if ARENA_STATE_PATH.exists():
        try:
            data = json.loads(ARENA_STATE_PATH.read_text(encoding="utf-8"))
            if "agents" in data and len(data["agents"]) >= len(AGENT_SPECS):
                return data
        except Exception:
            pass
    today_str = ist_now().date().isoformat()
    return {
        "genesis_date": today_str,
        "total_cycles": 0,
        "last_updated_ist": None,
        "agents": {spec["id"]: _new_agent_state(spec, today_str) for spec in AGENT_SPECS},
    }


def _update_agent_learner(agent: dict[str, Any], spec: dict[str, Any]) -> None:
    mem = agent["memory"]
    n = len(mem)
    if n < 3 or spec.get("benchmark"):
        return
    X = np.asarray([m["features"] for m in mem], dtype=np.float64)
    y = np.asarray([float(m["net_ret_pct"]) for m in mem], dtype=np.float64)
    alpha = 1.5 if spec.get("fast_adapt") else max(3.0, 12.0 / np.sqrt(n))
    reg = Ridge(alpha=alpha)
    reg.fit(X, y)
    prior = np.asarray(spec["prior"], dtype=np.float64)
    learned = np.clip(reg.coef_, -1.5, 1.5)
    blend = min(0.90, n / 15.0) if spec.get("fast_adapt") else min(0.80, n / 30.0)
    agent["weights"] = [round(float(x), 5) for x in ((1.0 - blend) * prior + blend * learned)]
    agent["intercept"] = round(float(reg.intercept_) * blend, 5)


def _agent_allows_asset(spec: dict[str, Any], asset: dict[str, Any]) -> bool:
    aid = spec["id"]
    ac = asset.get("asset_class", "india_nse")
    if aid == "nse_only":
        return ac == "india_nse"
    if aid == "agri_macro":
        return ac in ("agri_commodity", "etf_proxy", "energy", "fx")
    return True


def _agent_signal(
    spec: dict[str, Any],
    agent: dict[str, Any],
    asset: dict[str, Any],
    tech: dict[str, Any],
    news_score: float,
) -> tuple[bool, str, float, list[float]]:
    """Return (should_enter, direction, conviction_score, feature_vec)."""
    aid = spec["id"]
    ac = asset.get("asset_class", "india_nse")
    rsi = float(tech["rsi_14"])
    slope = float(tech["rsi_slope"])
    macd = float(tech["macd_hist_norm"])
    trend = float(tech["ema_trend"])
    bb = float(tech["bb_pct_b"])
    vz = float(tech["vol_zscore"])
    ret5 = float(tech["ret_5d_pct"])
    atr_pct = float(tech["atr_pct"])

    direction = "LONG"
    if aid == "agri_macro" and can_short_asset(ac, "MARGIN") and rsi > 68.0 and trend < 0:
        direction = "SHORT"

    t_score, _ = technical_entry_score(tech, direction)
    feats = extract_feature_vector(tech, news_score, min(0.95, news_score / 100.0), t_score, direction)
    w = np.asarray(agent["weights"], dtype=np.float64)
    pred = float(np.dot(w, np.asarray(feats)) + float(agent.get("intercept", 0.0)))
    win_prob = float(1.0 / (1.0 + np.exp(-np.clip(pred * 1.4, -5.0, 5.0))))
    score = 0.45 * t_score + 0.25 * news_score + 0.30 * (win_prob * 100.0)

    if aid == "buy_and_hold":
        return True, "LONG", 100.0, feats
    if aid == "rsi_sniper":
        return (rsi <= 36.0 or (rsi <= 42.0 and slope > 0.3)), "LONG", score + (40.0 - rsi), feats
    if aid == "rsi_swing":
        return (38.0 <= rsi <= 64.0 and slope > 0.1), "LONG", score, feats
    if aid == "macd_trend":
        return (trend > 0.2 and macd > 0.0), "LONG", score + trend * 10.0, feats
    if aid == "bb_reversion":
        return (bb <= 0.28 or rsi <= 38.0), "LONG", score + (1.0 - bb) * 15.0, feats
    if aid == "news_shock":
        return (news_score >= 48.0), "LONG", news_score * 0.8 + score * 0.2, feats
    if aid == "nse_only":
        return (score >= 54.0 and rsi < 70.0), "LONG", score, feats
    if aid == "agri_macro":
        return (score >= 52.0), direction, score, feats
    if aid == "low_vol_turtle":
        return (atr_pct <= 0.032 and trend >= 0.0 and rsi < 68.0), "LONG", score - atr_pct * 200.0, feats
    if aid == "sgd_learner":
        return (win_prob >= 0.48 and rsi < 72.0), "LONG", score + win_prob * 15.0, feats
    if aid == "contrarian_fade":
        return (ret5 <= -2.0 or (ret5 < 0.0 and vz >= 0.3)), "LONG", score - ret5 * 3.0, feats
    # ncm_hybrid (champion)
    return (score >= 54.0 and win_prob >= 0.46), "LONG", score, feats


def run_arena_cycle(
    db_path: Path | str = DEFAULT_DB_PATH,
    export_json: bool = True,
) -> dict[str, Any]:
    """Run one synchronized market cycle across all 12 competing autonomous agents."""
    init_db(db_path)
    now_ist = ist_now()
    today_ist = now_ist.date()
    today_str = today_ist.isoformat()

    arena = load_arena_state()
    universe = load_universe()
    assets = universe["assets"]

    con = get_connection(db_path, read_only=True)
    tech_map: dict[str, dict[str, Any]] = {}
    news_score_map: dict[str, float] = {}
    try:
        for asset in assets:
            tk = asset["ticker"]
            rows = con.execute(
                """
                SELECT trade_date, open, high, low, close, volume, spread_est_bps, is_liquid
                FROM market_ohlcv WHERE ticker = ? ORDER BY trade_date DESC LIMIT 90
                """,
                [tk],
            ).fetchall()
            if not rows:
                continue
            rows.reverse()
            df = pd.DataFrame(rows, columns=["trade_date", "open", "high", "low", "close", "volume", "spread_est_bps", "is_liquid"])
            # Stale-price guard: ignore tickers whose latest bar is older than 7 calendar days
            latest_bar = pd.to_datetime(df["trade_date"].iloc[-1]).date()
            if (today_ist - latest_bar).days > 7:
                continue
            tinfo = compute_technicals(df)
            tinfo["spread_est_bps"] = float(df["spread_est_bps"].iloc[-1] or 15.0)
            tinfo["is_liquid"] = bool(df["is_liquid"].iloc[-1])
            tech_map[tk] = tinfo

        news_rows = con.execute(
            "SELECT region, shock_category, headline, tone, matched_keywords FROM news_clusters ORDER BY event_date DESC LIMIT 60"
        ).fetchall()
        for asset in assets:
            themes = [t.lower() for t in asset.get("themes", [])]
            sc = 0.0
            for region, cat, headline, tone, kw in news_rows:
                blob = f"{headline} {kw or ''} {region} {cat}".lower()
                hits = sum(1 for t in themes if t in blob)
                if hits > 0:
                    sc += hits * (1.0 + abs(float(tone or 0.0)) / 5.0)
            news_score_map[asset["ticker"]] = float(np.clip(sc * 12.0, 20.0, 96.0)) if sc > 0 else 28.0
    finally:
        con.close()

    # Run all 12 agents on identical market data
    for spec in AGENT_SPECS:
        aid = spec["id"]
        agent = arena["agents"].get(aid) or _new_agent_state(spec, arena["genesis_date"])
        arena["agents"][aid] = agent

        # 1. Settle T+1 cash proceeds
        remaining_unsettled = []
        for u in agent["unsettled"]:
            if u["settle_date"] <= today_str:
                agent["cash_inr"] += float(u["amount_inr"])
            else:
                remaining_unsettled.append(u)
        agent["unsettled"] = remaining_unsettled

        # 2. Check exits on open positions
        still_open = []
        for pos in agent["open_positions"]:
            tk = pos["ticker"]
            tech = tech_map.get(tk)
            if not tech:
                still_open.append(pos)
                continue
            cur_px = float(tech["close"])
            cur_rsi = float(tech["rsi_14"])
            pos["current_price"] = round(cur_px, 2)
            pos["current_rsi"] = round(cur_rsi, 1)
            unr = (cur_px - pos["entry_price"]) * pos["qty"] if pos["direction"] == "LONG" else (pos["entry_price"] - cur_px) * pos["qty"]
            pos["unrealized_pnl_inr"] = round(unr, 2)
            pos["pnl_pct"] = round(unr / pos["notional_inr"] * 100.0, 2) if pos["notional_inr"] else 0.0

            try:
                days_held = (today_ist - date.fromisoformat(pos["entry_date"][:10])).days
            except Exception:
                days_held = 0

            exit_reason = None
            if not spec.get("benchmark"):
                if pos["direction"] == "LONG":
                    if cur_px <= pos["stop_loss"]:
                        exit_reason = "STOP_LOSS"
                    elif cur_px >= pos["target_price"]:
                        exit_reason = "TARGET_HIT"
                    elif aid == "rsi_sniper" and days_held >= 1 and cur_rsi >= 58.0:
                        exit_reason = f"RSI_BOUNCE ({cur_rsi:.0f})"
                    elif aid == "bb_reversion" and days_held >= 1 and tech["bb_pct_b"] >= 0.82:
                        exit_reason = "UPPER_BB_EXIT"
                    elif days_held >= 2 and cur_rsi >= 74.0:
                        exit_reason = f"RSI_OB ({cur_rsi:.0f})"
                    elif days_held >= spec["max_hold"]:
                        exit_reason = f"MAX_HOLD_{spec['max_hold']}D"
                else:
                    if cur_px >= pos["stop_loss"]:
                        exit_reason = "STOP_LOSS"
                    elif cur_px <= pos["target_price"]:
                        exit_reason = "TARGET_HIT"
                    elif days_held >= 2 and cur_rsi <= 26.0:
                        exit_reason = f"RSI_OS ({cur_rsi:.0f})"
                    elif days_held >= spec["max_hold"]:
                        exit_reason = f"MAX_HOLD_{spec['max_hold']}D"

            if exit_reason:
                exit_notional = pos["qty"] * cur_px
                ac = pos["asset_class"]
                product = "CNC" if ac == "india_nse" else "MARGIN"
                charges = calculate_trade_charges(
                    exit_notional, side="SELL" if pos["direction"] == "LONG" else "BUY",
                    asset_class=ac, spread_est_bps=tech["spread_est_bps"], product=product,
                )
                gross = unr
                net_pnl = gross - pos["entry_fees_inr"] - charges.total_charges
                net_ret_pct = (net_pnl / pos["notional_inr"] * 100.0) if pos["notional_inr"] else 0.0
                agent["total_fees_inr"] = round(agent["total_fees_inr"] + charges.total_charges, 2)

                proceeds = max(0.0, pos["notional_inr"] + gross - charges.total_charges)
                if ac == "india_nse":
                    agent["unsettled"].append({"amount_inr": round(proceeds, 2), "settle_date": next_settlement_date(today_ist, ac).isoformat()})
                else:
                    agent["cash_inr"] += proceeds

                closed_item = {
                    **pos,
                    "exit_date": today_str,
                    "exit_price": round(cur_px, 2),
                    "exit_rsi": round(cur_rsi, 1),
                    "exit_reason": exit_reason,
                    "exit_fees_inr": round(charges.total_charges, 2),
                    "total_fees_inr": round(pos["entry_fees_inr"] + charges.total_charges, 2),
                    "realized_pnl_inr": round(net_pnl, 2),
                    "net_ret_pct": round(net_ret_pct, 2),
                }
                agent["closed_trades"].insert(0, closed_item)
                agent["closed_trades"] = agent["closed_trades"][:100]

                if pos.get("features"):
                    agent["memory"].append(
                        {
                            "features": pos["features"],
                            "net_ret_pct": round(net_ret_pct, 3),
                            "won": bool(net_pnl > 0),
                            "entry_rsi": pos["entry_rsi"],
                        }
                    )
                    _update_agent_learner(agent, spec)
            else:
                still_open.append(pos)
        agent["open_positions"] = still_open

        # 3. Current equity & new autonomous entries
        unsettled_amt = sum(float(u["amount_inr"]) for u in agent["unsettled"])
        deployed = sum(float(p["notional_inr"]) for p in agent["open_positions"])
        unrealized = sum(float(p.get("unrealized_pnl_inr", 0.0)) for p in agent["open_positions"])
        equity = agent["cash_inr"] + unsettled_amt + deployed + unrealized

        open_tks = {p["ticker"] for p in agent["open_positions"]}
        slots = spec["max_open"] - len(agent["open_positions"])
        if slots > 0 and (not spec.get("benchmark") or len(agent["open_positions"]) == 0):
            cands = []
            for asset in assets:
                tk = asset["ticker"]
                if tk in open_tks or tk not in tech_map or not tech_map[tk]["is_liquid"]:
                    continue
                if not _agent_allows_asset(spec, asset):
                    continue
                ok, direction, sc, feats = _agent_signal(spec, agent, asset, tech_map[tk], news_score_map.get(tk, 28.0))
                if ok:
                    cands.append((sc, asset, tech_map[tk], direction, feats))
            cands.sort(key=lambda x: x[0], reverse=True)
            max_new = slots if spec.get("benchmark") else min(2, slots)
            for sc, asset, tech, direction, feats in cands[:max_new]:
                reserve = 0.0 if spec.get("benchmark") else MIN_CASH_RESERVE_INR
                avail = max(0.0, agent["cash_inr"] - reserve)
                alloc = min(avail, equity * spec["max_pos_pct"])
                if alloc < 2000.0:
                    continue
                tk = asset["ticker"]
                ac = asset.get("asset_class", "india_nse")
                px = float(tech["close"])
                atr = float(tech["atr_14"]) or (px * 0.02)
                product = "CNC" if ac == "india_nse" else "MARGIN"
                charges = calculate_trade_charges(
                    alloc, side="BUY" if direction == "LONG" else "SELL",
                    asset_class=ac, spread_est_bps=tech["spread_est_bps"], product=product,
                )
                fee = 0.0 if spec.get("benchmark") else charges.total_charges
                net_notional = alloc - fee
                qty = net_notional / px
                sl = round(px - spec["sl_atr"] * atr, 2) if direction == "LONG" else round(px + spec["sl_atr"] * atr, 2)
                tp = round(px + spec["tp_atr"] * atr, 2) if direction == "LONG" else round(px - spec["tp_atr"] * atr, 2)
                agent["cash_inr"] -= alloc
                agent["total_fees_inr"] = round(agent["total_fees_inr"] + fee, 2)
                agent["open_positions"].append(
                    {
                        "trade_id": f"{aid[:4].upper()}-{uuid.uuid4().hex[:6].upper()}",
                        "ticker": tk,
                        "asset_class": ac,
                        "direction": direction,
                        "entry_date": today_str,
                        "entry_price": round(px, 2),
                        "current_price": round(px, 2),
                        "qty": round(qty, 4),
                        "notional_inr": round(net_notional, 2),
                        "entry_fees_inr": round(fee, 2),
                        "stop_loss": sl,
                        "target_price": tp,
                        "entry_rsi": round(float(tech["rsi_14"]), 1),
                        "current_rsi": round(float(tech["rsi_14"]), 1),
                        "unrealized_pnl_inr": 0.0,
                        "pnl_pct": 0.0,
                        "features": feats,
                    }
                )

        # 4. Update equity curve snapshot
        unsettled_amt = sum(float(u["amount_inr"]) for u in agent["unsettled"])
        deployed = sum(float(p["notional_inr"]) for p in agent["open_positions"])
        unrealized = sum(float(p.get("unrealized_pnl_inr", 0.0)) for p in agent["open_positions"])
        eq_now = round(agent["cash_inr"] + unsettled_amt + deployed + unrealized, 2)
        curve = agent["equity_curve"]
        if curve and curve[-1]["date"] == today_str:
            curve[-1]["equity_inr"] = eq_now
        else:
            curve.append({"date": today_str, "equity_inr": eq_now})
        agent["equity_curve"] = curve[-180:]

    arena["total_cycles"] = int(arena.get("total_cycles", 0)) + 1
    arena["last_updated_ist"] = now_ist.strftime("%Y-%m-%d %H:%M IST")

    summary = build_arena_summary(arena)
    if export_json:
        ARENA_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        ARENA_STATE_PATH.write_text(json.dumps(arena, indent=2), encoding="utf-8")
        ARENA_PUBLIC_PATH.parent.mkdir(parents=True, exist_ok=True)
        ARENA_PUBLIC_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_arena_summary(arena: dict[str, Any] | None = None) -> dict[str, Any]:
    data = arena or load_arena_state()
    genesis = date.fromisoformat(data["genesis_date"][:10])
    day_num = max(1, (ist_now().date() - genesis).days + 1)

    rows = []
    bh_ret = 0.0
    for spec in AGENT_SPECS:
        ag = data["agents"].get(spec["id"])
        if not ag:
            continue
        unsettled_amt = sum(float(u["amount_inr"]) for u in ag["unsettled"])
        deployed = sum(float(p["notional_inr"]) for p in ag["open_positions"])
        unr = sum(float(p.get("unrealized_pnl_inr", 0.0)) for p in ag["open_positions"])
        equity = ag["cash_inr"] + unsettled_amt + deployed + unr
        ret_pct = (equity - ag["initial_capital_inr"]) / ag["initial_capital_inr"] * 100.0
        if spec["id"] == "buy_and_hold":
            bh_ret = ret_pct

        closed = ag["closed_trades"]
        rets = [float(c["net_ret_pct"]) / 100.0 for c in closed]
        win_rate = float(np.mean([1.0 if r > 0 else 0.0 for r in rets]) * 100.0) if rets else 0.0
        sharpe = float(np.mean(rets) / np.std(rets) * np.sqrt(52.0)) if len(rets) >= 2 and np.std(rets) > 1e-8 else 0.0

        eqs = [float(pt["equity_inr"]) for pt in ag["equity_curve"]] or [equity]
        peak = eqs[0]
        max_dd = 0.0
        for e in eqs:
            peak = max(peak, e)
            max_dd = max(max_dd, (peak - e) / peak * 100.0 if peak > 0 else 0.0)

        rows.append(
            {
                "id": ag["id"],
                "name": ag["name"],
                "tag": ag["tag"],
                "desc": ag["desc"],
                "color": ag["color"],
                "is_benchmark": bool(spec.get("benchmark")),
                "equity_inr": round(equity, 2),
                "cash_inr": round(float(ag["cash_inr"]), 2),
                "unsettled_inr": round(unsettled_amt, 2),
                "deployed_inr": round(deployed, 2),
                "unrealized_pnl_inr": round(unr, 2),
                "total_return_pct": round(ret_pct, 2),
                "total_fees_inr": round(float(ag["total_fees_inr"]), 2),
                "win_rate_pct": round(win_rate, 1),
                "sharpe_ratio": round(sharpe, 2),
                "max_drawdown_pct": round(max_dd, 2),
                "open_count": len(ag["open_positions"]),
                "closed_count": len(closed),
                "learned_count": len(ag["memory"]),
                "feature_weights": [
                    {"feature": fn, "weight": round(float(w), 4)}
                    for fn, w in zip(FEATURE_NAMES, ag["weights"])
                ],
                "open_positions": [
                    {k: v for k, v in p.items() if k != "features"}
                    for p in ag["open_positions"]
                ],
                "closed_trades": [
                    {k: v for k, v in c.items() if k != "features"}
                    for c in closed[:25]
                ],
                "equity_curve": ag["equity_curve"],
            }
        )

    rows.sort(key=lambda r: (r["equity_inr"], r["sharpe_ratio"]), reverse=True)
    for rank, r in enumerate(rows, start=1):
        r["rank"] = rank
        r["vs_benchmark_pct"] = round(r["total_return_pct"] - bh_ret, 2)

    return {
        "genesis_date": data["genesis_date"],
        "day_number": day_num,
        "total_cycles": int(data.get("total_cycles", 0)),
        "last_updated_ist": data.get("last_updated_ist") or ist_now().strftime("%Y-%m-%d %H:%M IST"),
        "agent_count": len(rows),
        "benchmark_return_pct": round(bh_ret, 2),
        "champion": rows[0]["name"] if rows else None,
        "leaderboard": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 12-agent live autonomous trading arena cycle.")
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH))
    parser.add_argument("--reset", action="store_true", help="Reset all 12 agents cleanly to Day 1 ₹1,00,000")
    args = parser.parse_args()
    if args.reset and ARENA_STATE_PATH.exists():
        ARENA_STATE_PATH.unlink()
        print("[arena] Cleared previous arena state for clean Day-1 fresh-price reset.")
    summary = run_arena_cycle(db_path=args.db, export_json=True)
    print(f"[arena] Day {summary['day_number']} | {summary['agent_count']} agents | Champion: {summary['champion']}")
    for r in summary["leaderboard"][:5]:
        print(f"  #{r['rank']} {r['name']:<26} ₹{r['equity_inr']:>10,.2f} ({r['total_return_pct']:+.2f}%) | Open {r['open_count']} | Closed {r['closed_count']} | Fees ₹{r['total_fees_inr']:.2f}")


if __name__ == "__main__":
    main()
