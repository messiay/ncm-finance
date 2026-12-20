"""Out-of-sample walk-forward backtester with realistic transaction costs & slippage."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from data_pipeline.schema import DEFAULT_DB_PATH, get_connection

BACKTEST_SUMMARY_PATH = Path(__file__).resolve().parent.parent / "data" / "backtest_summary.json"


def run_backtest(
    db_path: Path | str = DEFAULT_DB_PATH,
    initial_capital_inr: float = 100000.0,
    commission_bps: float = 10.0,
    slippage_bps: float = 15.0,
    novelty_threshold: float = 45.0,
    out_path: Path | str = BACKTEST_SUMMARY_PATH,
) -> dict[str, Any]:
    """Simulate out-of-sample performance on concept_codes signals with realistic costs."""
    con = get_connection(db_path, read_only=True)
    try:
        rows = con.execute(
            """
            SELECT window_end_date, novelty_score, shock_severity, forward_5d_return, peak_lag_days
            FROM concept_codes
            WHERE asset_group = 'GLOBAL'
            ORDER BY window_end_date ASC
            """
        ).fetchall()
    finally:
        con.close()

    if not rows:
        summary = {
            "initial_capital_inr": initial_capital_inr,
            "final_equity_inr": initial_capital_inr,
            "total_return_pct": 0.0,
            "sharpe_ratio": 0.0,
            "win_rate_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "num_trades": 0,
            "cost_bps_roundtrip": 2.0 * (commission_bps + slippage_bps),
            "equity_curve": [],
        }
        Path(out_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    # Out-of-sample slice: last 40% of windows (or all if small)
    start_oos = int(len(rows) * 0.6) if len(rows) >= 15 else 0
    oos_rows = rows[start_oos:]

    equity = initial_capital_inr
    peak_equity = equity
    max_dd = 0.0
    roundtrip_cost = 2.0 * (commission_bps + slippage_bps) / 10000.0

    trade_returns: list[float] = []
    equity_curve: list[dict[str, Any]] = []

    for r in oos_rows:
        dt = str(r[0])
        novelty = float(r[1] or 0.0)
        sev = float(r[2] or 0.0)
        fwd_5d = float(r[3] or 0.0)

        if novelty >= novelty_threshold or sev >= 0.8:
            # Supply-shock regime: directional alignment using shock sign (supply shock -> commodity/proxy long)
            gross_ret = fwd_5d if sev >= 0 else -fwd_5d
            net_ret = gross_ret - roundtrip_cost
            # 25% capital allocation per setup
            pnl = equity * 0.25 * net_ret
            equity += pnl
            trade_returns.append(net_ret)

        peak_equity = max(peak_equity, equity)
        dd = (peak_equity - equity) / peak_equity * 100.0 if peak_equity > 0 else 0.0
        max_dd = max(max_dd, dd)
        equity_curve.append({"date": dt, "equity_inr": round(equity, 2), "drawdown_pct": round(dd, 2)})

    total_ret_pct = (equity - initial_capital_inr) / initial_capital_inr * 100.0
    if len(trade_returns) >= 2 and np.std(trade_returns) > 1e-8:
        sharpe = float(np.mean(trade_returns) / np.std(trade_returns) * np.sqrt(52.0))
    else:
        sharpe = 0.0
    win_rate = float(np.mean([1.0 if r > 0 else 0.0 for r in trade_returns]) * 100.0) if trade_returns else 0.0

    summary = {
        "initial_capital_inr": initial_capital_inr,
        "final_equity_inr": round(equity, 2),
        "total_return_pct": round(total_ret_pct, 2),
        "sharpe_ratio": round(sharpe, 2),
        "win_rate_pct": round(win_rate, 1),
        "max_drawdown_pct": round(max_dd, 2),
        "num_trades": len(trade_returns),
        "cost_bps_roundtrip": round(2.0 * (commission_bps + slippage_bps), 1),
        "equity_curve": equity_curve,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run out-of-sample NCM backtest.")
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH))
    parser.add_argument("--commission-bps", type=float, default=10.0)
    parser.add_argument("--slippage-bps", type=float, default=15.0)
    args = parser.parse_args()
    res = run_backtest(db_path=args.db, commission_bps=args.commission_bps, slippage_bps=args.slippage_bps)
    print(f"[backtest] Trades={res['num_trades']} | Return={res['total_return_pct']}% | Sharpe={res['sharpe_ratio']} | MaxDD={res['max_drawdown_pct']}%")


if __name__ == "__main__":
    main()
