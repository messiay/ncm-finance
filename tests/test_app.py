"""Integration tests for Dossier Formatter, ₹0 Paper-Trading Engine, and FastAPI endpoints."""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.dossier_formatter import format_trade_dossier
from app.main import app
from app.paper_broker import close_paper_trade, get_portfolio_summary, open_paper_trade
from data_pipeline.schema import get_connection, init_db


def test_dossier_formatter_schema():
    ctx = {
        "ticker": "BALRAMCHIN.NS",
        "asset_name": "Balrampur Chini Mills",
        "direction": "LONG",
        "region": "INDIA",
        "shock_category": "TRADE_BAN_TARIFF",
        "headline": "DGFT reviews sugar export quota amid monsoon deficit",
        "ret_48h_pct": 0.45,
        "lag_window_min": 3,
        "lag_window_max": 5,
        "entry_price": 520.0,
        "stop_loss": 502.0,
        "target_price": 565.0,
        "spread_est_bps": 18.0,
        "analogs": [{"date": "2025-01-10", "similarity": 0.91}],
        "empirical_avg_return": 0.062,
    }
    dossier, mode = format_trade_dossier(ctx)
    assert "how" in dossier and "when" in dossier and "how_to_bet" in dossier
    assert dossier["when"]["min_days"] == 3
    assert dossier["when"]["max_days"] == 5
    assert dossier["how_to_bet"]["ticker"] == "BALRAMCHIN.NS"
    assert mode == "fallback" or mode.startswith("ollama:")


def test_paper_broker_lifecycle(tmp_path):
    db_file = tmp_path / "broker_test.duckdb"
    init_db(db_file)
    # Seed a market quote
    con = get_connection(db_file)
    try:
        con.execute(
            """
            INSERT INTO market_ohlcv (ticker, trade_date, open, high, low, close, volume, is_liquid)
            VALUES ('BALRAMCHIN.NS', '2026-11-27', 500, 510, 495, 500.0, 400000, TRUE)
            """
        )
    finally:
        con.close()

    opened = open_paper_trade("BALRAMCHIN.NS", direction="LONG", notional_inr=25000.0, db_path=db_file)
    assert opened["status"] == "OPEN"
    assert opened["entry_price"] == 500.0

    closed = close_paper_trade(opened["trade_id"], exit_price=550.0, db_path=db_file)
    assert closed["status"] == "CLOSED"
    assert closed["realized_pnl_inr"] == 2500.0  # +10% on ₹25,000

    summary = get_portfolio_summary(db_path=db_file)
    assert summary["equity_inr"] == 102500.0
    assert summary["win_rate_pct"] == 100.0


def test_fastapi_endpoints():
    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_radar = client.get("/api/radar")
    assert r_radar.status_code == 200
    assert "signals" in r_radar.json()

    r_port = client.get("/api/portfolio")
    assert r_port.status_code == 200
    assert r_port.json()["initial_capital_inr"] == 100000.0
