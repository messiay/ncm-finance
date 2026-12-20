"""Financial & niche proxy market data ingestion (yfinance + FRED CSV + Stooq fallback).

Enforces the Liquidity & Tradability Filter (min_avg_daily_volume & max_estimated_spread_bps)
so the model never recommends illiquid assets.
"""
from __future__ import annotations

import argparse
import io
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from data_pipeline.schema import DEFAULT_DB_PATH, get_connection, init_db, load_universe


def compute_liquidity_and_features(
    df: pd.DataFrame,
    min_avg_daily_volume: float,
    max_estimated_spread_bps: float,
    asset_class: str,
) -> pd.DataFrame:
    """Compute normalized returns, 20d volatility, volume z-score, spread estimate, and liquidity flag."""
    out = df.copy().sort_index()
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out["open"] = pd.to_numeric(out.get("open", out["close"]), errors="coerce").fillna(out["close"])
    out["high"] = pd.to_numeric(out.get("high", out["close"]), errors="coerce").fillna(out["close"])
    out["low"] = pd.to_numeric(out.get("low", out["close"]), errors="coerce").fillna(out["close"])
    out["volume"] = pd.to_numeric(out.get("volume", 0.0), errors="coerce").fillna(0.0)
    out = out.dropna(subset=["close"])

    out["ret_1d"] = out["close"].pct_change().fillna(0.0).clip(-0.35, 0.35)
    out["vol_20d"] = out["ret_1d"].rolling(20, min_periods=5).std().fillna(out["ret_1d"].std() or 0.01)

    vol_mean = out["volume"].rolling(20, min_periods=5).mean()
    vol_std = out["volume"].rolling(20, min_periods=5).std().replace(0, np.nan)
    out["vol_zscore"] = ((out["volume"] - vol_mean) / vol_std).replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(-5.0, 5.0)

    # Corwin-Schultz inspired high-low range proxy for effective spread in bps
    hl_ratio = ((out["high"] - out["low"]).clip(lower=0.0) / out["close"].replace(0, np.nan)).fillna(0.005)
    est_spread_bps = (hl_ratio * 10000.0 * 0.08).clip(lower=2.0, upper=250.0)
    out["spread_est_bps"] = est_spread_bps.rolling(10, min_periods=1).median()

    avg_vol_20 = vol_mean.fillna(out["volume"])
    if asset_class == "fx":
        # FX quotes on Yahoo often report 0 volume; filter primarily on spread estimate
        out["is_liquid"] = out["spread_est_bps"] <= max_estimated_spread_bps
    else:
        out["is_liquid"] = (avg_vol_20 >= min_avg_daily_volume) & (out["spread_est_bps"] <= max_estimated_spread_bps)
    return out


def fetch_stooq_ohlcv(stooq_symbol: str, start_date: str) -> pd.DataFrame:
    """Fallback OHLCV fetcher via Stooq free CSV endpoint."""
    url = f"https://stooq.com/q/d/l/?s={stooq_symbol}&i=d"
    resp = requests.get(url, timeout=10)
    if resp.status_code != 200 or "Date,Open" not in resp.text:
        return pd.DataFrame()
    df = pd.read_csv(io.StringIO(resp.text))
    df.columns = [c.lower() for c in df.columns]
    if "date" not in df.columns or "close" not in df.columns:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] >= pd.to_datetime(start_date)].set_index("date")
    if "volume" not in df.columns:
        df["volume"] = 0.0
    return df[["open", "high", "low", "close", "volume"]]


def fetch_yfinance_ohlcv(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    try:
        df = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=True)
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0].lower() for c in df.columns]
        else:
            df.columns = [str(c).lower() for c in df.columns]
        df.index = pd.to_datetime(df.index).tz_localize(None)
        for col in ["open", "high", "low", "close"]:
            if col not in df.columns:
                df[col] = df["close"]
        if "volume" not in df.columns:
            df["volume"] = 0.0
        return df[["open", "high", "low", "close", "volume"]]
    except Exception:
        return pd.DataFrame()


def fetch_fred_series(series_id: str, start_date: str, timeout: int = 10) -> pd.DataFrame:
    """Direct zero-key FRED CSV endpoint."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code != 200:
            return pd.DataFrame()
        df = pd.read_csv(io.StringIO(resp.text))
        if len(df.columns) < 2:
            return pd.DataFrame()
        df.columns = ["obs_date", "value"]
        df["obs_date"] = pd.to_datetime(df["obs_date"], errors="coerce")
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna()
        df = df[df["obs_date"] >= pd.to_datetime(start_date)]
        return df
    except Exception:
        return pd.DataFrame()


def ingest_markets(
    days: int = 60,
    db_path: Path | str = DEFAULT_DB_PATH,
    tickers: list[str] | None = None,
) -> dict[str, int]:
    """Ingest market OHLCV + FRED macro yields into DuckDB."""
    init_db(db_path)
    universe = load_universe()
    # Add buffer days for 20-day rolling volatility/volume windows
    fetch_days = days + 35
    end_dt = datetime.now(timezone.utc).date() + timedelta(days=1)
    start_dt = end_dt - timedelta(days=fetch_days)
    start_str, end_str = start_dt.isoformat(), end_dt.isoformat()

    con = get_connection(db_path)
    ohlcv_rows = 0
    macro_rows = 0
    liquid_assets = 0

    try:
        assets = universe["assets"]
        if tickers:
            allowed = set(tickers)
            assets = [a for a in assets if a["ticker"] in allowed]

        for asset in assets:
            ticker = asset["ticker"]
            df = fetch_yfinance_ohlcv(ticker, start_str, end_str)
            if df.empty and asset.get("stooq_symbol"):
                df = fetch_stooq_ohlcv(asset["stooq_symbol"], start_str)
            if df.empty:
                continue

            enriched = compute_liquidity_and_features(
                df,
                min_avg_daily_volume=float(asset.get("min_avg_daily_volume", 0)),
                max_estimated_spread_bps=float(asset.get("max_estimated_spread_bps", 50.0)),
                asset_class=asset.get("asset_class", "equity"),
            )
            if bool(enriched["is_liquid"].iloc[-1]):
                liquid_assets += 1

            records = [
                (
                    ticker,
                    idx.date(),
                    float(row["open"]),
                    float(row["high"]),
                    float(row["low"]),
                    float(row["close"]),
                    float(row["volume"]),
                    float(row["ret_1d"]),
                    float(row["vol_20d"]),
                    float(row["vol_zscore"]),
                    float(row["spread_est_bps"]),
                    bool(row["is_liquid"]),
                )
                for idx, row in enriched.iterrows()
            ]
            con.executemany(
                """
                INSERT OR REPLACE INTO market_ohlcv (
                    ticker, trade_date, open, high, low, close, volume,
                    ret_1d, vol_20d, vol_zscore, spread_est_bps, is_liquid
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                records,
            )
            ohlcv_rows += len(records)

        for series in universe.get("macro_series", []):
            sid = series["id"]
            mdf = fetch_fred_series(sid, start_str)
            if mdf.empty:
                continue
            m_records = [(sid, row["obs_date"].date(), float(row["value"])) for _, row in mdf.iterrows()]
            con.executemany(
                "INSERT OR REPLACE INTO macro_series (series_id, obs_date, value) VALUES (?, ?, ?)",
                m_records,
            )
            macro_rows += len(m_records)
    finally:
        con.close()

    return {"ohlcv_rows": ohlcv_rows, "macro_rows": macro_rows, "liquid_assets": liquid_assets}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest yfinance/Stooq OHLCV + FRED macro yields into DuckDB.")
    parser.add_argument("--days", type=int, default=60, help="Lookback window in days (default: 60)")
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH), help="Path to DuckDB file")
    args = parser.parse_args()
    stats = ingest_markets(days=args.days, db_path=args.db)
    print(f"[ingest_markets] {stats}")


if __name__ == "__main__":
    main()
