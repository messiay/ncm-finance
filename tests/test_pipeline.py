"""Unit tests for DuckDB schema, CPU crisis regex filter, liquidity filter, and 30-day ingestion."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_pipeline.ingest_markets import compute_liquidity_and_features
from data_pipeline.ingest_news import filter_crisis_text, ingest_news
from data_pipeline.schema import get_connection, init_db


def test_cpu_crisis_regex_filter():
    hits = filter_crisis_text("India imposes sudden sugar export ban amid severe drought and mandi shortage")
    assert "export ban" in hits
    assert "drought" in hits
    assert "shortage" in hits
    assert filter_crisis_text("Quarterly tech earnings beat consensus by 2 cents") == []


def test_liquidity_and_tradability_filter():
    dates = pd.date_range("2025-01-01", periods=30, freq="B")
    # Illiquid asset: very low volume and wide high-low range
    illiquid_df = pd.DataFrame(
        {
            "open": np.full(30, 100.0),
            "high": np.full(30, 125.0),
            "low": np.full(30, 80.0),
            "close": np.full(30, 100.0),
            "volume": np.full(30, 500.0),
        },
        index=dates,
    )
    out_illiquid = compute_liquidity_and_features(
        illiquid_df, min_avg_daily_volume=50000, max_estimated_spread_bps=30.0, asset_class="india_nse"
    )
    assert bool(out_illiquid["is_liquid"].iloc[-1]) is False

    # Liquid asset: high volume and tight spread
    liquid_df = pd.DataFrame(
        {
            "open": np.full(30, 100.0),
            "high": np.full(30, 101.0),
            "low": np.full(30, 99.5),
            "close": np.linspace(100.0, 105.0, 30),
            "volume": np.full(30, 500000.0),
        },
        index=dates,
    )
    out_liquid = compute_liquidity_and_features(
        liquid_df, min_avg_daily_volume=50000, max_estimated_spread_bps=30.0, asset_class="india_nse"
    )
    assert bool(out_liquid["is_liquid"].iloc[-1]) is True


def test_schema_and_offline_news_ingestion(tmp_path):
    db_file = tmp_path / "test_ncm.duckdb"
    init_db(db_file)
    inserted = ingest_news(days=14, db_path=db_file, live=False)
    assert inserted >= 10

    con = get_connection(db_file, read_only=True)
    try:
        cnt = con.execute("SELECT COUNT(*) FROM news_clusters").fetchone()[0]
        emb_len = con.execute("SELECT len(embedding) FROM news_clusters LIMIT 1").fetchone()[0]
        cash = con.execute("SELECT cash_inr FROM paper_portfolio WHERE id = 1").fetchone()[0]
    finally:
        con.close()

    assert cnt == inserted
    assert emb_len == 384
    assert cash == 100000.0
