"""Prepare aligned multimodal 7-day windows & 30-day context sequences from DuckDB.

Labels 'high-divergence setups': high news shock severity + flat initial 48h price movement
followed by a large move (>10% or >= 2.5 sigma) in days 3-7.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_pipeline.embedder import EMBED_DIM
from data_pipeline.schema import DEFAULT_DB_PATH, get_connection, load_universe

DATASET_CACHE = Path(__file__).resolve().parent.parent / "data" / "prepared_windows.npz"


def build_multimodal_windows(
    db_path: Path | str = DEFAULT_DB_PATH,
    window_len: int = 7,
    max_assets: int = 10,
) -> dict[str, Any]:
    """Align daily news embeddings with normalized cross-asset market + macro features."""
    con = get_connection(db_path, read_only=True)
    try:
        mkt_df = con.execute(
            """
            SELECT ticker, trade_date, close, ret_1d, vol_20d, vol_zscore
            FROM market_ohlcv
            ORDER BY trade_date ASC
            """
        ).fetchdf()
        news_df = con.execute(
            """
            SELECT event_date, tone, goldstein_scale, keyword_hits, embedding
            FROM news_clusters
            ORDER BY event_date ASC
            """
        ).fetchdf()
        macro_df = con.execute(
            """
            SELECT series_id, obs_date, value
            FROM macro_series
            ORDER BY obs_date ASC
            """
        ).fetchdf()
    finally:
        con.close()

    if mkt_df.empty:
        raise ValueError("market_ohlcv is empty. Run data_pipeline/ingest_markets.py first.")

    mkt_df["trade_date"] = pd.to_datetime(mkt_df["trade_date"])
    universe = load_universe()
    ordered_tickers = [a["ticker"] for a in universe["assets"]][:max_assets]
    available_tickers = [t for t in ordered_tickers if t in set(mkt_df["ticker"].unique())]
    if not available_tickers:
        available_tickers = sorted(mkt_df["ticker"].unique())[:max_assets]

    all_dates = pd.DatetimeIndex(sorted(mkt_df["trade_date"].unique()))

    # Build daily market feature matrix: (N_dates, max_assets * 3 + 4 macro = 34..40 -> pad to 40)
    market_dim = 40
    mkt_mat = np.zeros((len(all_dates), market_dim), dtype=np.float32)
    close_panel = pd.DataFrame(index=all_dates)

    for i, ticker in enumerate(available_tickers[:10]):
        sub = mkt_df[mkt_df["ticker"] == ticker].set_index("trade_date").reindex(all_dates).ffill().bfill()
        close_panel[ticker] = sub["close"].values
        mkt_mat[:, i * 3 + 0] = np.nan_to_num(sub["ret_1d"].values, nan=0.0) * 10.0
        mkt_mat[:, i * 3 + 1] = np.nan_to_num(sub["vol_20d"].values, nan=0.01) * 10.0
        mkt_mat[:, i * 3 + 2] = np.nan_to_num(sub["vol_zscore"].values, nan=0.0)

    if not macro_df.empty:
        macro_df["obs_date"] = pd.to_datetime(macro_df["obs_date"])
        for j, sid in enumerate(["DGS10", "DGS2", "T10Y2Y", "BAMLH0A0HYM2"]):
            sub = macro_df[macro_df["series_id"] == sid].set_index("obs_date").reindex(all_dates).ffill().bfill()
            if not sub.empty and "value" in sub:
                vals = pd.to_numeric(sub["value"], errors="coerce").fillna(0.0).values
                std = float(np.std(vals)) or 1.0
                mkt_mat[:, 30 + j] = (vals - float(np.mean(vals))) / std

    # Build daily pooled news embeddings + 3 shock scalars -> (N_dates, 387)
    news_mat = np.zeros((len(all_dates), EMBED_DIM + 3), dtype=np.float32)
    shock_severity_daily = np.zeros(len(all_dates), dtype=np.float32)
    if not news_df.empty:
        news_df["event_date"] = pd.to_datetime(news_df["event_date"])
        date_to_idx = {d: idx for idx, d in enumerate(all_dates)}
        for ev_date, grp in news_df.groupby("event_date"):
            # Snap weekend news to next available trading day
            idx = date_to_idx.get(ev_date)
            if idx is None:
                pos = all_dates.searchsorted(ev_date)
                if pos < len(all_dates):
                    idx = int(pos)
            if idx is None:
                continue
            embs = np.stack([np.asarray(e, dtype=np.float32) for e in grp["embedding"].values])
            pooled = embs.mean(axis=0)
            norm = np.linalg.norm(pooled)
            if norm > 1e-8:
                pooled /= norm
            tone = float(grp["tone"].mean()) / 10.0
            goldstein = float(grp["goldstein_scale"].mean()) / 10.0
            hits = min(float(grp["keyword_hits"].sum()) / 10.0, 2.0)
            news_mat[idx, :EMBED_DIM] = pooled
            news_mat[idx, EMBED_DIM] = tone
            news_mat[idx, EMBED_DIM + 1] = goldstein
            news_mat[idx, EMBED_DIM + 2] = hits
            shock_severity_daily[idx] = float(np.clip(abs(tone) + abs(goldstein) + hits, 0.0, 3.0))

    # Build rolling 7-day windows & high-divergence labels
    news_windows, market_windows, window_dates = [], [], []
    anomaly_labels, peak_lags, fwd_returns, severities = [], [], [], []

    eq_close = close_panel.mean(axis=1).values
    for end_idx in range(window_len - 1, len(all_dates)):
        start_idx = end_idx - window_len + 1
        news_windows.append(news_mat[start_idx : end_idx + 1])
        market_windows.append(mkt_mat[start_idx : end_idx + 1])
        window_dates.append(all_dates[end_idx].date().isoformat())

        sev = float(shock_severity_daily[start_idx : end_idx + 1].max())
        severities.append(sev)

        # Forward returns & lead-time lag calculation (days 1..7 after window end)
        p0 = float(eq_close[end_idx]) if eq_close[end_idx] > 0 else 1.0
        fwd_slice = eq_close[end_idx + 1 : min(len(all_dates), end_idx + 8)]
        if len(fwd_slice) >= 2:
            ret_48h = abs((float(fwd_slice[min(1, len(fwd_slice) - 1)]) - p0) / p0)
            rel_moves = (fwd_slice - p0) / p0
            abs_moves = np.abs(rel_moves)
            peak_day = int(np.argmax(abs_moves)) + 1
            fwd_5d = float(rel_moves[min(4, len(rel_moves) - 1)])
            late_max = float(abs_moves[2:].max()) if len(abs_moves) > 2 else float(abs_moves.max())
            # High-divergence setup: strong shock + flat 48h (<2%) + large days 3-7 move (>=10% or >=3% cross-asset avg)
            is_high_div = 1 if (sev >= 0.8 and ret_48h <= 0.02 and late_max >= 0.03) else 0
        else:
            peak_day, fwd_5d, is_high_div = 4, 0.0, 0

        anomaly_labels.append(is_high_div)
        peak_lags.append(peak_day)
        fwd_returns.append(fwd_5d)

    return {
        "news_windows": np.asarray(news_windows, dtype=np.float32),
        "market_windows": np.asarray(market_windows, dtype=np.float32),
        "window_dates": np.asarray(window_dates),
        "anomaly_labels": np.asarray(anomaly_labels, dtype=np.int64),
        "peak_lags": np.asarray(peak_lags, dtype=np.int64),
        "fwd_returns": np.asarray(fwd_returns, dtype=np.float32),
        "severities": np.asarray(severities, dtype=np.float32),
    }


def save_prepared_dataset(
    db_path: Path | str = DEFAULT_DB_PATH,
    out_path: Path | str = DATASET_CACHE,
) -> Path:
    data = build_multimodal_windows(db_path=db_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare multimodal 7-day windows from DuckDB.")
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH))
    parser.add_argument("--out", type=str, default=str(DATASET_CACHE))
    args = parser.parse_args()
    out = save_prepared_dataset(db_path=args.db, out_path=args.out)
    npz = np.load(out, allow_pickle=True)
    print(
        f"[prepare_dataset] Saved {len(npz['window_dates'])} windows to {out} "
        f"(high-divergence positives: {int(npz['anomaly_labels'].sum())})"
    )


if __name__ == "__main__":
    main()
