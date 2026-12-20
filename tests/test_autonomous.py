"""Tests for Indian NSE market rules, RSI/technicals, online learner, and autonomous cycle."""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.auto_trader import build_live_state, run_autonomous_cycle
from app.indian_rules import calculate_trade_charges, can_short_asset, compute_position_size_inr
from app.learner import OnlineTradeLearner, extract_feature_vector
from app.technicals import compute_technicals, rsi_bucket, technical_entry_score
from data_pipeline.schema import get_connection, init_db


def test_indian_nse_cnc_charges_and_rules():
    buy = calculate_trade_charges(20000.0, side="BUY", asset_class="india_nse", product="CNC")
    sell = calculate_trade_charges(20000.0, side="SELL", asset_class="india_nse", product="CNC")

    assert buy.brokerage == 0.0
    assert round(buy.stt, 2) == 20.0          # 0.1% of 20,000
    assert round(buy.stamp_duty, 2) == 3.0    # 0.015% of 20,000 on BUY
    assert buy.dp_charge == 0.0
    assert sell.stamp_duty == 0.0             # No stamp duty on SELL
    assert round(sell.dp_charge, 2) == 15.34  # ₹13 + 18% GST on delivery SELL
    assert buy.total_charges > 20.0
    assert sell.total_charges > 30.0

    assert can_short_asset("india_nse", "CNC") is False
    assert can_short_asset("agri_commodity", "MARGIN") is True

    size = compute_position_size_inr(equity_inr=100000.0, available_settled_cash=80000.0, atr_pct=0.02, conviction=1.0)
    assert 5000.0 <= size <= 20000.0


def test_technicals_rsi_and_entry_score():
    dates = pd.date_range("2026-01-01", periods=60, freq="B")
    prices = np.linspace(100.0, 120.0, 60) + np.sin(np.linspace(0, 8, 60)) * 2.0
    df = pd.DataFrame(
        {
            "open": prices - 0.5,
            "high": prices + 1.2,
            "low": prices - 1.2,
            "close": prices,
            "volume": np.linspace(100000, 150000, 60),
        },
        index=dates,
    )
    tech = compute_technicals(df)
    assert 0.0 <= tech["rsi_14"] <= 100.0
    assert tech["atr_pct"] > 0.0
    assert isinstance(rsi_bucket(tech["rsi_14"]), str)
    score, reason = technical_entry_score(tech, "LONG")
    assert 5.0 <= score <= 99.0
    assert isinstance(reason, str)


def test_online_learner_updates_weights(tmp_path):
    db_file = tmp_path / "learn.duckdb"
    init_db(db_file)
    learner = OnlineTradeLearner(db_path=db_file)
    tech_oversold = {"rsi_14": 25.0, "rsi_slope": 1.5, "macd_hist_norm": 0.2, "ema_trend": 0.5, "bb_pct_b": 0.1, "vol_zscore": 1.2, "atr_pct": 0.02}
    tech_overbought = {"rsi_14": 80.0, "rsi_slope": -1.5, "macd_hist_norm": -0.2, "ema_trend": -0.5, "bb_pct_b": 0.95, "vol_zscore": -0.3, "atr_pct": 0.03}

    f_good = extract_feature_vector(tech_oversold, 75.0, 0.7, 82.0, "LONG")
    f_bad = extract_feature_vector(tech_overbought, 40.0, 0.4, 25.0, "LONG")

    learner.record_trade_outcome("T1", "SB=F", 25.0, f_good, 4.5, True)
    learner.record_trade_outcome("T2", "SB=F", 80.0, f_bad, -3.2, False)
    learner.record_trade_outcome("T3", "COROMANDEL.NS", 27.0, f_good, 3.8, True)
    summary = learner.record_trade_outcome("T4", "COROMANDEL.NS", 78.0, f_bad, -2.5, False)

    assert summary["num_samples_learned"] == 4
    s_good = learner.score_setup(f_good)
    s_bad = learner.score_setup(f_bad)
    assert s_good["win_prob"] > s_bad["win_prob"]


def test_autonomous_cycle_and_live_state(tmp_path):
    db_file = tmp_path / "auto.duckdb"
    init_db(db_file)
    con = get_connection(db_file)
    try:
        dates = pd.date_range("2026-09-01", periods=40, freq="B")
        for i, d in enumerate(dates):
            px = 500.0 + i * 2.0
            con.execute(
                """
                INSERT INTO market_ohlcv (ticker, trade_date, open, high, low, close, volume, ret_1d, vol_20d, vol_zscore, spread_est_bps, is_liquid)
                VALUES ('BALRAMCHIN.NS', ?, ?, ?, ?, ?, 450000, 0.004, 0.018, 0.8, 12.0, TRUE)
                """,
                [d.date(), px - 1.0, px + 3.0, px - 2.0, px],
            )
    finally:
        con.close()

    res = run_autonomous_cycle(db_path=db_file, refresh_data=False, max_new_trades_per_cycle=1, export_json=False)
    assert res["day_number"] >= 1
    state = build_live_state(db_path=db_file)
    assert state["portfolio"]["initial_capital_inr"] == 100000.0
    assert "rsi_buckets" in state["learner"]
