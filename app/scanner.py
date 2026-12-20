"""Daily Anomaly Radar Scanner: News-vs-Price Divergence + NCM Inference + Analog Lag Matching."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from app.dossier_formatter import format_trade_dossier
from data_pipeline.ingest_markets import ingest_markets
from data_pipeline.ingest_news import ingest_news
from data_pipeline.schema import DEFAULT_DB_PATH, get_connection, init_db, load_universe
from models.ncm_generator import CoarseToFineNCM, NCMConfig, find_historical_analogs
from models.rvq_tokenizer import MultiscaleRVQTokenizer, RVQConfig
from training.prepare_dataset import build_multimodal_windows

CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"


def _load_models(device: torch.device) -> tuple[MultiscaleRVQTokenizer | None, CoarseToFineNCM | None]:
    rvq_model, ncm_model = None, None
    rvq_path = CHECKPOINT_DIR / "rvq_best.pt"
    ncm_path = CHECKPOINT_DIR / "ncm_best.pt"

    if rvq_path.exists():
        ckpt = torch.load(rvq_path, map_location=device, weights_only=False)
        cfg = RVQConfig(**ckpt["config"])
        rvq_model = MultiscaleRVQTokenizer(cfg).to(device)
        rvq_model.load_state_dict(ckpt["state_dict"])
        rvq_model.eval()

    if ncm_path.exists():
        ckpt = torch.load(ncm_path, map_location=device, weights_only=False)
        cfg = NCMConfig(**ckpt["config"])
        ncm_model = CoarseToFineNCM(cfg).to(device)
        ncm_model.load_state_dict(ckpt["state_dict"])
        ncm_model.eval()

    return rvq_model, ncm_model


def _match_assets_to_news(news_rows: list[dict[str, Any]], universe_assets: list[dict[str, Any]]) -> list[tuple[dict[str, Any], list[dict[str, Any]], float]]:
    """Score each liquid universe proxy against recent shock news themes."""
    matches: list[tuple[dict[str, Any], list[dict[str, Any]], float]] = []
    for asset in universe_assets:
        themes = [t.lower() for t in asset.get("themes", [])]
        matched_news = []
        theme_score = 0.0
        for n in news_rows:
            blob = f"{n['headline']} {n['matched_keywords']} {n['region']} {n['shock_category']}".lower()
            hits = sum(1 for t in themes if t in blob)
            if hits > 0:
                matched_news.append(n)
                theme_score += hits * (1.0 + abs(float(n["tone"])) / 5.0)
        if matched_news:
            matches.append((asset, matched_news, theme_score))
    matches.sort(key=lambda x: x[2], reverse=True)
    return matches


def run_daily_scan(
    db_path: Path | str = DEFAULT_DB_PATH,
    refresh_data: bool = False,
    top_n: int = 6,
) -> list[dict[str, Any]]:
    """Execute end-to-end daily radar scan and persist ranked setups to daily_radar_signals."""
    init_db(db_path)
    if refresh_data:
        ingest_news(days=14, db_path=db_path, live=True)
        ingest_markets(days=45, db_path=db_path)

    universe = load_universe()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rvq_model, ncm_model = _load_models(device)

    # Compute current global Level-1 concept vector & NCM anomaly probability
    l1_code = 0
    l1_vector = np.zeros(128, dtype=np.float32)
    base_novelty = 62.0
    base_anom_prob = 0.65

    try:
        windows = build_multimodal_windows(db_path=db_path)
        if len(windows["news_windows"]) > 0 and rvq_model is not None:
            last_n = torch.from_numpy(windows["news_windows"][-1:]).to(device)
            last_m = torch.from_numpy(windows["market_windows"][-1:]).to(device)
            rvq_out = rvq_model.tokenize(last_n, last_m)
            l1_code = int(rvq_out["codes"][0][0, 0].item())
            l1_vector = rvq_out["l1_vector"][0].cpu().numpy()

            if ncm_model is not None:
                # Build 30-day context from latest windows
                n_w = windows["news_windows"][-30:]
                m_w = windows["market_windows"][-30:]
                seq_out = rvq_model.tokenize(torch.from_numpy(n_w).to(device), torch.from_numpy(m_w).to(device))
                flat_seq = seq_out["flat_codes"]  # (T, 14)
                if flat_seq.shape[0] < 30:
                    pad = flat_seq[:1].repeat(30 - flat_seq.shape[0], 1)
                    flat_seq = torch.cat([pad, flat_seq], dim=0)
                gen = ncm_model.generate_parallel_levels(flat_seq.unsqueeze(0))
                base_anom_prob = float(gen["anomaly_prob"][0].item())
                base_novelty = float(gen["novelty_score"][0].item())
    except Exception:
        pass

    # Free PyTorch GPU VRAM so local Ollama (gemma3:4b) gets full 4 GB VRAM
    del rvq_model, ncm_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    analog_info = find_historical_analogs(l1_vector, db_path=db_path, top_k=5)
    lag_min = analog_info["lag_window_min"]
    lag_max = analog_info["lag_window_max"]

    con = get_connection(db_path)
    signals_out: list[dict[str, Any]] = []
    scan_date = datetime.now(timezone.utc).date()

    try:
        news_tuples = con.execute(
            """
            SELECT cluster_id, event_date, region, shock_category, headline, source_url, tone, keyword_hits, matched_keywords
            FROM news_clusters
            ORDER BY event_date DESC, keyword_hits DESC
            LIMIT 40
            """
        ).fetchall()
        news_rows = [
            {
                "cluster_id": r[0],
                "event_date": str(r[1]),
                "region": r[2],
                "shock_category": r[3],
                "headline": r[4],
                "source_url": r[5],
                "tone": float(r[6] or 0.0),
                "keyword_hits": int(r[7] or 1),
                "matched_keywords": r[8] or "",
            }
            for r in news_tuples
        ]

        # Enforce Liquidity Filter: only consider assets whose latest bar has is_liquid = TRUE
        liquid_rows = con.execute(
            """
            SELECT m.ticker, m.close, m.ret_1d, m.vol_20d, m.spread_est_bps, m.is_liquid
            FROM market_ohlcv m
            INNER JOIN (
                SELECT ticker, MAX(trade_date) AS max_d FROM market_ohlcv GROUP BY ticker
            ) latest ON m.ticker = latest.ticker AND m.trade_date = latest.max_d
            WHERE m.is_liquid = TRUE
            """
        ).fetchall()
        liquid_map = {
            r[0]: {
                "close": float(r[1]),
                "ret_1d": float(r[2] or 0.0),
                "vol_20d": max(float(r[3] or 0.015), 0.008),
                "spread_est_bps": float(r[4] or 15.0),
            }
            for r in liquid_rows
        }

        liquid_assets = [a for a in universe["assets"] if a["ticker"] in liquid_map]
        matched = _match_assets_to_news(news_rows, liquid_assets)

        for asset, m_news, theme_score in matched[:top_n]:
            ticker = asset["ticker"]
            mkt = liquid_map[ticker]

            # Check 48h price movement (last 2 trading bars) for News-vs-Price Divergence
            recent_bars = con.execute(
                "SELECT close FROM market_ohlcv WHERE ticker = ? ORDER BY trade_date DESC LIMIT 3",
                [ticker],
            ).fetchall()
            if len(recent_bars) >= 3 and recent_bars[2][0] > 0:
                ret_48h = (float(recent_bars[0][0]) - float(recent_bars[2][0])) / float(recent_bars[2][0])
            else:
                ret_48h = mkt["ret_1d"]

            # High News-vs-Price Divergence: high shock score + muted 48h move
            muted_factor = float(np.clip(1.0 - abs(ret_48h) / 0.04, 0.2, 1.0))
            divergence_score = float(np.clip((theme_score * 14.0) * muted_factor, 25.0, 99.0))
            novelty_score = float(np.clip(0.55 * base_novelty + 0.45 * divergence_score, 20.0, 99.5))
            anomaly_prob = float(np.clip(0.5 * base_anom_prob + 0.5 * (divergence_score / 100.0), 0.15, 0.98))

            # Supply-shock direction heuristic (supply deficit -> LONG proxy, unless FX where USD strengthens)
            direction = "LONG"
            if asset["asset_class"] == "fx" and ticker.startswith("EUR"):
                direction = "SHORT"

            entry_px = mkt["close"]
            vol = mkt["vol_20d"]
            if direction == "LONG":
                stop_px = round(entry_px * (1.0 - 1.5 * vol), 2)
                target_px = round(entry_px * (1.0 + 3.2 * vol), 2)
            else:
                stop_px = round(entry_px * (1.0 + 1.5 * vol), 2)
                target_px = round(entry_px * (1.0 - 3.2 * vol), 2)

            top_news = m_news[0]
            ctx = {
                "ticker": ticker,
                "asset_name": asset["name"],
                "direction": direction,
                "region": top_news["region"],
                "shock_category": top_news["shock_category"],
                "headline": top_news["headline"],
                "ret_48h_pct": round(ret_48h * 100.0, 2),
                "lag_window_min": lag_min,
                "lag_window_max": lag_max,
                "entry_price": round(entry_px, 2),
                "stop_loss": stop_px,
                "target_price": target_px,
                "spread_est_bps": round(mkt["spread_est_bps"], 1),
                "analogs": analog_info["analogs"],
                "empirical_avg_return": analog_info["empirical_avg_return"],
            }
            dossier, fmt_mode = format_trade_dossier(ctx)
            sources = [
                {"headline": n["headline"], "url": n["source_url"], "date": n["event_date"], "region": n["region"]}
                for n in m_news[:3]
            ]
            sig_id = hashlib.sha1(f"{scan_date.isoformat()}|{ticker}".encode()).hexdigest()[:16]

            con.execute(
                """
                INSERT OR REPLACE INTO daily_radar_signals (
                    signal_id, scan_date, ticker, asset_name, direction, novelty_score, anomaly_prob,
                    divergence_score, lag_window_min, lag_window_max, dossier_json, source_urls_json,
                    l1_code, analog_dates_json, formatter_mode
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    sig_id,
                    scan_date,
                    ticker,
                    asset["name"],
                    direction,
                    round(novelty_score, 1),
                    round(anomaly_prob, 3),
                    round(divergence_score, 1),
                    lag_min,
                    lag_max,
                    json.dumps(dossier),
                    json.dumps(sources),
                    l1_code,
                    json.dumps(analog_info["analogs"]),
                    fmt_mode,
                ],
            )
            signals_out.append(
                {
                    "signal_id": sig_id,
                    "scan_date": scan_date.isoformat(),
                    "ticker": ticker,
                    "asset_name": asset["name"],
                    "direction": direction,
                    "novelty_score": round(novelty_score, 1),
                    "anomaly_prob": round(anomaly_prob, 3),
                    "divergence_score": round(divergence_score, 1),
                    "lag_window_min": lag_min,
                    "lag_window_max": lag_max,
                    "dossier": dossier,
                    "sources": sources,
                    "l1_code": l1_code,
                    "analogs": analog_info["analogs"],
                    "formatter_mode": fmt_mode,
                    "entry_price": round(entry_px, 2),
                    "stop_loss": stop_px,
                    "target_price": target_px,
                }
            )
    finally:
        con.close()

    signals_out.sort(key=lambda x: x["novelty_score"], reverse=True)
    return signals_out


if __name__ == "__main__":
    sigs = run_daily_scan(refresh_data=False)
    print(f"[scanner] Generated {len(sigs)} ranked anomaly setups.")
