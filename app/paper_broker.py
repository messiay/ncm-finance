"""Zero-Money Paper-Trading Engine backed by DuckDB (₹1,00,000 initial virtual capital)."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from data_pipeline.schema import DEFAULT_DB_PATH, get_connection, init_db


def _latest_price(con, ticker: str) -> float | None:
    row = con.execute(
        "SELECT close FROM market_ohlcv WHERE ticker = ? ORDER BY trade_date DESC LIMIT 1",
        [ticker],
    ).fetchone()
    return float(row[0]) if row else None


def open_paper_trade(
    ticker: str,
    direction: str = "LONG",
    notional_inr: float = 20000.0,
    signal_id: str | None = None,
    stop_loss: float | None = None,
    target_price: float | None = None,
    entry_price: float | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Open a simulated ₹0 paper position and debit virtual cash in DuckDB."""
    init_db(db_path)
    direction = direction.upper()
    if direction not in ("LONG", "SHORT"):
        raise ValueError("direction must be LONG or SHORT")
    if notional_inr <= 0:
        raise ValueError("notional_inr must be positive")

    con = get_connection(db_path)
    try:
        cash, init_cap = con.execute(
            "SELECT cash_inr, initial_capital_inr FROM paper_portfolio WHERE id = 1"
        ).fetchone()
        if notional_inr > cash:
            raise ValueError(f"Insufficient virtual cash: requested ₹{notional_inr:,.0f}, available ₹{cash:,.0f}")

        px = entry_price if (entry_price and entry_price > 0) else _latest_price(con, ticker)
        if not px or px <= 0:
            raise ValueError(f"No market price available for {ticker}")

        qty = notional_inr / px
        trade_id = f"PT-{uuid.uuid4().hex[:8].upper()}"
        now = datetime.now(timezone.utc)

        con.execute(
            """
            INSERT INTO paper_trades (
                trade_id, signal_id, ticker, direction, entry_date, entry_price,
                qty, notional_inr, stop_loss, target_price, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
            """,
            [trade_id, signal_id, ticker, direction, now, px, qty, notional_inr, stop_loss, target_price],
        )
        con.execute(
            "UPDATE paper_portfolio SET cash_inr = cash_inr - ?, updated_at = ? WHERE id = 1",
            [notional_inr, now],
        )
    finally:
        con.close()

    snapshot_mark_to_market(db_path=db_path)
    return {
        "trade_id": trade_id,
        "ticker": ticker,
        "direction": direction,
        "entry_price": round(px, 2),
        "qty": round(qty, 4),
        "notional_inr": round(notional_inr, 2),
        "status": "OPEN",
    }


def close_paper_trade(
    trade_id: str,
    exit_price: float | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Close an open paper position, credit virtual cash + realized PnL."""
    init_db(db_path)
    con = get_connection(db_path)
    try:
        row = con.execute(
            """
            SELECT ticker, direction, entry_price, qty, notional_inr, status
            FROM paper_trades WHERE trade_id = ?
            """,
            [trade_id],
        ).fetchone()
        if not row:
            raise ValueError(f"Trade {trade_id} not found")
        ticker, direction, entry_px, qty, notional_inr, status = row
        if status != "OPEN":
            raise ValueError(f"Trade {trade_id} is already {status}")

        px = exit_price if (exit_price and exit_price > 0) else (_latest_price(con, ticker) or entry_px)
        pnl = (px - entry_px) * qty if direction == "LONG" else (entry_px - px) * qty
        now = datetime.now(timezone.utc)

        con.execute(
            """
            UPDATE paper_trades
            SET status = 'CLOSED', exit_date = ?, exit_price = ?, realized_pnl_inr = ?
            WHERE trade_id = ?
            """,
            [now, px, pnl, trade_id],
        )
        con.execute(
            "UPDATE paper_portfolio SET cash_inr = cash_inr + ? + ?, updated_at = ? WHERE id = 1",
            [notional_inr, pnl, now],
        )
    finally:
        con.close()

    snapshot_mark_to_market(db_path=db_path)
    return {
        "trade_id": trade_id,
        "ticker": ticker,
        "exit_price": round(px, 2),
        "realized_pnl_inr": round(pnl, 2),
        "status": "CLOSED",
    }


def snapshot_mark_to_market(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Compute live MTM equity, unrealized/realized PnL, and persist daily equity curve point."""
    init_db(db_path)
    con = get_connection(db_path)
    try:
        cash, init_cap = con.execute(
            "SELECT cash_inr, initial_capital_inr FROM paper_portfolio WHERE id = 1"
        ).fetchone()
        open_trades = con.execute(
            """
            SELECT trade_id, ticker, direction, entry_price, qty, notional_inr
            FROM paper_trades WHERE status = 'OPEN'
            """
        ).fetchall()
        realized_total = float(
            con.execute(
                "SELECT COALESCE(SUM(realized_pnl_inr), 0.0) FROM paper_trades WHERE status = 'CLOSED'"
            ).fetchone()[0]
        )

        locked_notional = 0.0
        unrealized = 0.0
        for _, ticker, direction, entry_px, qty, notional in open_trades:
            cur_px = _latest_price(con, ticker) or entry_px
            pnl = (cur_px - entry_px) * qty if direction == "LONG" else (entry_px - cur_px) * qty
            locked_notional += float(notional)
            unrealized += float(pnl)

        equity = float(cash) + locked_notional + unrealized
        peak_row = con.execute("SELECT MAX(equity_inr) FROM paper_equity_curve").fetchone()
        peak = max(float(peak_row[0] or init_cap), float(init_cap), equity)
        drawdown_pct = ((peak - equity) / peak * 100.0) if peak > 0 else 0.0
        today = datetime.now(timezone.utc).date()

        con.execute(
            """
            INSERT OR REPLACE INTO paper_equity_curve (
                snap_date, equity_inr, cash_inr, unrealized_pnl_inr, realized_pnl_inr, drawdown_pct
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            [today, equity, cash, unrealized, realized_total, drawdown_pct],
        )
    finally:
        con.close()

    return {
        "snap_date": today.isoformat(),
        "equity_inr": round(equity, 2),
        "cash_inr": round(float(cash), 2),
        "unrealized_pnl_inr": round(unrealized, 2),
        "realized_pnl_inr": round(realized_total, 2),
        "drawdown_pct": round(drawdown_pct, 2),
    }


def get_portfolio_summary(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Return full paper portfolio summary, open/closed trades, Sharpe ratio, win rate, and equity curve."""
    snap = snapshot_mark_to_market(db_path=db_path)
    con = get_connection(db_path, read_only=True)
    try:
        init_cap = float(con.execute("SELECT initial_capital_inr FROM paper_portfolio WHERE id = 1").fetchone()[0])
        trades_rows = con.execute(
            """
            SELECT trade_id, signal_id, ticker, direction, entry_date, entry_price,
                   qty, notional_inr, stop_loss, target_price, status, exit_date, exit_price, realized_pnl_inr
            FROM paper_trades
            ORDER BY entry_date DESC
            """
        ).fetchall()

        open_positions = []
        closed_trades = []
        closed_returns = []

        for r in trades_rows:
            cur_px = _latest_price(con, r[2]) or float(r[5])
            item = {
                "trade_id": r[0],
                "signal_id": r[1],
                "ticker": r[2],
                "direction": r[3],
                "entry_date": str(r[4]),
                "entry_price": round(float(r[5]), 2),
                "current_price": round(cur_px, 2),
                "qty": round(float(r[6]), 4),
                "notional_inr": round(float(r[7]), 2),
                "stop_loss": round(float(r[8]), 2) if r[8] is not None else None,
                "target_price": round(float(r[9]), 2) if r[9] is not None else None,
                "status": r[10],
                "exit_date": str(r[11]) if r[11] else None,
                "exit_price": round(float(r[12]), 2) if r[12] is not None else None,
                "realized_pnl_inr": round(float(r[13] or 0.0), 2),
            }
            if r[10] == "OPEN":
                unr = (cur_px - float(r[5])) * float(r[6]) if r[3] == "LONG" else (float(r[5]) - cur_px) * float(r[6])
                item["unrealized_pnl_inr"] = round(unr, 2)
                item["pnl_pct"] = round(unr / float(r[7]) * 100.0, 2) if r[7] else 0.0
                open_positions.append(item)
            else:
                ret = float(r[13] or 0.0) / float(r[7]) if r[7] else 0.0
                item["pnl_pct"] = round(ret * 100.0, 2)
                closed_returns.append(ret)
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
    finally:
        con.close()

    win_rate = float(np.mean([1.0 if r > 0 else 0.0 for r in closed_returns]) * 100.0) if closed_returns else 0.0
    if len(closed_returns) >= 2 and np.std(closed_returns) > 1e-8:
        sharpe = float(np.mean(closed_returns) / np.std(closed_returns) * np.sqrt(52.0))
    else:
        sharpe = 0.0

    total_return_pct = (snap["equity_inr"] - init_cap) / init_cap * 100.0 if init_cap > 0 else 0.0
    return {
        "initial_capital_inr": init_cap,
        "equity_inr": snap["equity_inr"],
        "cash_inr": snap["cash_inr"],
        "unrealized_pnl_inr": snap["unrealized_pnl_inr"],
        "realized_pnl_inr": snap["realized_pnl_inr"],
        "total_return_pct": round(total_return_pct, 2),
        "drawdown_pct": snap["drawdown_pct"],
        "win_rate_pct": round(win_rate, 1),
        "sharpe_ratio": round(sharpe, 2),
        "open_positions": open_positions,
        "closed_trades": closed_trades,
        "equity_curve": equity_curve,
    }
