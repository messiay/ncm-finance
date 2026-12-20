"""DuckDB schema & connection helpers for Multimodal Market NCM."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DEFAULT_DB_PATH = DATA_DIR / "market_ncm.duckdb"
UNIVERSE_PATH = Path(__file__).resolve().parent / "universe.json"


def load_universe() -> dict[str, Any]:
    with open(UNIVERSE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_connection(db_path: Path | str = DEFAULT_DB_PATH, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path), read_only=read_only)


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> Path:
    """Create all DuckDB tables and seed initial paper portfolio if empty."""
    path = Path(db_path)
    con = get_connection(path)
    try:
        con.execute("""
            CREATE TABLE IF NOT EXISTS news_clusters (
                cluster_id VARCHAR PRIMARY KEY,
                event_date DATE NOT NULL,
                region VARCHAR NOT NULL,
                shock_category VARCHAR NOT NULL,
                headline VARCHAR NOT NULL,
                source_url VARCHAR,
                tone DOUBLE DEFAULT 0.0,
                goldstein_scale DOUBLE DEFAULT 0.0,
                keyword_hits INTEGER DEFAULT 1,
                matched_keywords VARCHAR,
                embedding FLOAT[384],
                ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS market_ohlcv (
                ticker VARCHAR NOT NULL,
                trade_date DATE NOT NULL,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE NOT NULL,
                volume DOUBLE DEFAULT 0.0,
                ret_1d DOUBLE DEFAULT 0.0,
                vol_20d DOUBLE DEFAULT 0.0,
                vol_zscore DOUBLE DEFAULT 0.0,
                spread_est_bps DOUBLE DEFAULT 15.0,
                is_liquid BOOLEAN DEFAULT TRUE,
                PRIMARY KEY (ticker, trade_date)
            );
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS macro_series (
                series_id VARCHAR NOT NULL,
                obs_date DATE NOT NULL,
                value DOUBLE NOT NULL,
                PRIMARY KEY (series_id, obs_date)
            );
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS concept_codes (
                window_end_date DATE NOT NULL,
                asset_group VARCHAR NOT NULL DEFAULT 'GLOBAL',
                l1_code INTEGER NOT NULL,
                l2_codes INTEGER[],
                l3_codes INTEGER[],
                l4_codes INTEGER[],
                l1_vector FLOAT[128],
                novelty_score DOUBLE DEFAULT 0.0,
                shock_severity DOUBLE DEFAULT 0.0,
                forward_5d_return DOUBLE DEFAULT 0.0,
                peak_lag_days INTEGER DEFAULT 4,
                PRIMARY KEY (window_end_date, asset_group)
            );
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS daily_radar_signals (
                signal_id VARCHAR PRIMARY KEY,
                scan_date DATE NOT NULL,
                ticker VARCHAR NOT NULL,
                asset_name VARCHAR,
                direction VARCHAR NOT NULL,
                novelty_score DOUBLE NOT NULL,
                anomaly_prob DOUBLE NOT NULL,
                divergence_score DOUBLE NOT NULL,
                lag_window_min INTEGER NOT NULL,
                lag_window_max INTEGER NOT NULL,
                dossier_json VARCHAR NOT NULL,
                source_urls_json VARCHAR NOT NULL,
                l1_code INTEGER DEFAULT 0,
                analog_dates_json VARCHAR,
                formatter_mode VARCHAR DEFAULT 'fallback',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS paper_portfolio (
                id INTEGER PRIMARY KEY,
                cash_inr DOUBLE NOT NULL,
                initial_capital_inr DOUBLE NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS paper_trades (
                trade_id VARCHAR PRIMARY KEY,
                signal_id VARCHAR,
                ticker VARCHAR NOT NULL,
                direction VARCHAR NOT NULL,
                entry_date TIMESTAMP NOT NULL,
                entry_price DOUBLE NOT NULL,
                qty DOUBLE NOT NULL,
                notional_inr DOUBLE NOT NULL,
                stop_loss DOUBLE,
                target_price DOUBLE,
                status VARCHAR NOT NULL DEFAULT 'OPEN',
                exit_date TIMESTAMP,
                exit_price DOUBLE,
                realized_pnl_inr DOUBLE DEFAULT 0.0
            );
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS paper_equity_curve (
                snap_date DATE PRIMARY KEY,
                equity_inr DOUBLE NOT NULL,
                cash_inr DOUBLE NOT NULL,
                unrealized_pnl_inr DOUBLE NOT NULL,
                realized_pnl_inr DOUBLE NOT NULL,
                drawdown_pct DOUBLE NOT NULL
            );
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS training_runs (
                run_id VARCHAR NOT NULL,
                stage VARCHAR NOT NULL,
                epoch INTEGER NOT NULL,
                train_loss DOUBLE,
                val_loss DOUBLE,
                codebook_perplexity DOUBLE,
                l1_recall DOUBLE,
                lead_time_mae DOUBLE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (run_id, stage, epoch)
            );
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS trade_learning_memory (
                trade_id VARCHAR PRIMARY KEY,
                ticker VARCHAR NOT NULL,
                entry_rsi DOUBLE NOT NULL,
                rsi_bucket VARCHAR NOT NULL,
                features_json VARCHAR NOT NULL,
                net_return_pct DOUBLE NOT NULL,
                won BOOLEAN NOT NULL,
                learned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS auto_bot_state (
                id INTEGER PRIMARY KEY,
                genesis_date DATE NOT NULL,
                total_cycles INTEGER DEFAULT 0,
                total_taxes_paid_inr DOUBLE DEFAULT 0.0,
                unsettled_cash_inr DOUBLE DEFAULT 0.0,
                last_cycle_at TIMESTAMP,
                last_cycle_note VARCHAR
            );
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS unsettled_settlements (
                settlement_id VARCHAR PRIMARY KEY,
                trade_id VARCHAR,
                amount_inr DOUBLE NOT NULL,
                settle_date DATE NOT NULL,
                settled BOOLEAN DEFAULT FALSE
            );
        """)

        # Safe migrations for existing paper_trades tables
        migrations = [
            "ALTER TABLE paper_trades ADD COLUMN IF NOT EXISTS asset_class VARCHAR DEFAULT 'india_nse'",
            "ALTER TABLE paper_trades ADD COLUMN IF NOT EXISTS entry_fees_inr DOUBLE DEFAULT 0.0",
            "ALTER TABLE paper_trades ADD COLUMN IF NOT EXISTS exit_fees_inr DOUBLE DEFAULT 0.0",
            "ALTER TABLE paper_trades ADD COLUMN IF NOT EXISTS fee_breakdown_json VARCHAR",
            "ALTER TABLE paper_trades ADD COLUMN IF NOT EXISTS entry_rsi DOUBLE DEFAULT 50.0",
            "ALTER TABLE paper_trades ADD COLUMN IF NOT EXISTS exit_rsi DOUBLE",
            "ALTER TABLE paper_trades ADD COLUMN IF NOT EXISTS entry_features_json VARCHAR",
            "ALTER TABLE paper_trades ADD COLUMN IF NOT EXISTS exit_reason VARCHAR",
            "ALTER TABLE paper_trades ADD COLUMN IF NOT EXISTS gross_pnl_inr DOUBLE DEFAULT 0.0",
            "ALTER TABLE paper_trades ADD COLUMN IF NOT EXISTS source VARCHAR DEFAULT 'MANUAL'",
        ]
        for stmt in migrations:
            try:
                con.execute(stmt)
            except Exception:
                pass

        # Seed ₹1,00,000 paper portfolio if empty
        existing = con.execute("SELECT COUNT(*) FROM paper_portfolio").fetchone()[0]
        if existing == 0:
            con.execute(
                "INSERT INTO paper_portfolio (id, cash_inr, initial_capital_inr) VALUES (1, 100000.0, 100000.0)"
            )

        bot_exists = con.execute("SELECT COUNT(*) FROM auto_bot_state").fetchone()[0]
        if bot_exists == 0:
            con.execute(
                "INSERT INTO auto_bot_state (id, genesis_date, total_cycles, total_taxes_paid_inr, unsettled_cash_inr, last_cycle_note) VALUES (1, CURRENT_DATE, 0, 0.0, 0.0, 'Initialized Day 1')"
            )
    finally:
        con.close()
    return path


if __name__ == "__main__":
    db = init_db()
    print(f"Initialized DuckDB schema at {db}")
