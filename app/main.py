"""FastAPI backend for Multimodal Market NCM Anomaly Radar & Paper-Trading System."""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.decomposition import PCA

from app.arena import build_arena_summary, run_arena_cycle
from app.auto_trader import build_live_state, export_live_state, run_autonomous_cycle
from app.dossier_formatter import check_ollama_status
from app.learner import LEARNER_STATE_PATH, OnlineTradeLearner
from app.paper_broker import close_paper_trade, get_portfolio_summary, open_paper_trade, snapshot_mark_to_market
from app.scanner import CHECKPOINT_DIR, run_daily_scan
from data_pipeline.schema import DEFAULT_DB_PATH, get_connection, init_db
from models.ncm_generator import find_historical_analogs
from training.backtest import BACKTEST_SUMMARY_PATH, run_backtest

FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
scheduler = BackgroundScheduler()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    if not scheduler.running:
        # Automated daily radar scan & autonomous paper-trading cycle (IST-friendly schedule)
        scheduler.add_job(lambda: run_daily_scan(refresh_data=True), "cron", hour=8, minute=30, id="daily_radar")
        scheduler.add_job(
            lambda: run_autonomous_cycle(refresh_data=True, max_new_trades_per_cycle=2, export_json=True),
            "interval",
            hours=2,
            id="auto_trader_cycle",
        )
        scheduler.add_job(lambda: snapshot_mark_to_market(), "interval", minutes=30, id="mtm_snapshot")
        scheduler.start()
    yield
    if scheduler.running:
        scheduler.shutdown(wait=False)


app = FastAPI(
    title="Multimodal Market NCM Anomaly Radar & Paper-Trading API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PaperTradeRequest(BaseModel):
    ticker: str
    direction: str = Field(default="LONG", pattern="^(LONG|SHORT)$")
    notional_inr: float = Field(default=20000.0, gt=0)
    signal_id: str | None = None
    stop_loss: float | None = None
    target_price: float | None = None


class ScanRequest(BaseModel):
    refresh_data: bool = False
    top_n: int = Field(default=6, ge=1, le=20)


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    init_db()
    ollama = check_ollama_status()
    con = get_connection(read_only=True)
    try:
        news_cnt = con.execute("SELECT COUNT(*) FROM news_clusters").fetchone()[0]
        mkt_cnt = con.execute("SELECT COUNT(*) FROM market_ohlcv").fetchone()[0]
        code_cnt = con.execute("SELECT COUNT(*) FROM concept_codes").fetchone()[0]
        sig_cnt = con.execute("SELECT COUNT(*) FROM daily_radar_signals").fetchone()[0]
    finally:
        con.close()

    return {
        "status": "ok",
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "ollama": ollama,
        "checkpoints": {
            "rvq": (CHECKPOINT_DIR / "rvq_best.pt").exists(),
            "ncm": (CHECKPOINT_DIR / "ncm_best.pt").exists(),
        },
        "counts": {
            "news_clusters": news_cnt,
            "market_ohlcv": mkt_cnt,
            "concept_codes": code_cnt,
            "radar_signals": sig_cnt,
        },
    }


@app.get("/api/radar")
def api_get_radar() -> dict[str, Any]:
    init_db()
    con = get_connection(read_only=True)
    try:
        rows = con.execute(
            """
            SELECT signal_id, scan_date, ticker, asset_name, direction, novelty_score, anomaly_prob,
                   divergence_score, lag_window_min, lag_window_max, dossier_json, source_urls_json,
                   l1_code, analog_dates_json, formatter_mode
            FROM daily_radar_signals
            ORDER BY scan_date DESC, novelty_score DESC
            LIMIT 12
            """
        ).fetchall()
    finally:
        con.close()

    items = []
    for r in rows:
        dossier = json.loads(r[10])
        items.append(
            {
                "signal_id": r[0],
                "scan_date": str(r[1]),
                "ticker": r[2],
                "asset_name": r[3],
                "direction": r[4],
                "novelty_score": float(r[5]),
                "anomaly_prob": float(r[6]),
                "divergence_score": float(r[7]),
                "lag_window_min": int(r[8]),
                "lag_window_max": int(r[9]),
                "dossier": dossier,
                "sources": json.loads(r[11]),
                "l1_code": int(r[12] or 0),
                "analogs": json.loads(r[13]) if r[13] else [],
                "formatter_mode": r[14],
            }
        )
    return {"signals": items, "count": len(items)}


@app.post("/api/radar/scan")
def api_trigger_scan(req: ScanRequest) -> dict[str, Any]:
    signals = run_daily_scan(refresh_data=req.refresh_data, top_n=req.top_n)
    return {"signals": signals, "count": len(signals)}


@app.get("/api/clusters")
def api_get_clusters() -> dict[str, Any]:
    """Return 2D PCA projection of Level-1 concept vectors + codebook stats for Cluster Explorer."""
    init_db()
    con = get_connection(read_only=True)
    try:
        rows = con.execute(
            """
            SELECT window_end_date, l1_code, l1_vector, novelty_score, shock_severity, forward_5d_return, peak_lag_days
            FROM concept_codes
            WHERE asset_group = 'GLOBAL' AND l1_vector IS NOT NULL
            ORDER BY window_end_date ASC
            """
        ).fetchall()
    finally:
        con.close()

    if not rows:
        return {"points": [], "unique_l1_codes": 0, "total_windows": 0}

    vecs = np.asarray([r[2] for r in rows], dtype=np.float32)
    if len(vecs) >= 3:
        coords = PCA(n_components=2, random_state=42).fit_transform(vecs)
    else:
        coords = np.zeros((len(vecs), 2), dtype=np.float32)

    points = []
    l1_codes = set()
    for r, xy in zip(rows, coords):
        code = int(r[1])
        l1_codes.add(code)
        points.append(
            {
                "date": str(r[0]),
                "l1_code": code,
                "x": round(float(xy[0]), 4),
                "y": round(float(xy[1]), 4),
                "novelty_score": round(float(r[3] or 0.0), 1),
                "shock_severity": round(float(r[4] or 0.0), 2),
                "forward_5d_return_pct": round(float(r[5] or 0.0) * 100.0, 2),
                "peak_lag_days": int(r[6] or 4),
            }
        )
    return {
        "points": points,
        "unique_l1_codes": len(l1_codes),
        "total_windows": len(points),
    }


@app.get("/api/clusters/{l1_code}/analogs")
def api_get_cluster_analogs(l1_code: int) -> dict[str, Any]:
    init_db()
    con = get_connection(read_only=True)
    try:
        row = con.execute(
            "SELECT l1_vector FROM concept_codes WHERE l1_code = ? AND l1_vector IS NOT NULL LIMIT 1",
            [l1_code],
        ).fetchone()
    finally:
        con.close()
    if not row:
        raise HTTPException(status_code=404, detail=f"Level-1 code {l1_code} not found")
    return find_historical_analogs(row[0], top_k=5)


@app.get("/api/portfolio")
def api_get_portfolio() -> dict[str, Any]:
    return get_portfolio_summary()


@app.post("/api/portfolio/trade")
def api_open_trade(req: PaperTradeRequest) -> dict[str, Any]:
    try:
        return open_paper_trade(
            ticker=req.ticker,
            direction=req.direction,
            notional_inr=req.notional_inr,
            signal_id=req.signal_id,
            stop_loss=req.stop_loss,
            target_price=req.target_price,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/portfolio/close/{trade_id}")
def api_close_trade(trade_id: str) -> dict[str, Any]:
    try:
        return close_paper_trade(trade_id=trade_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/portfolio/mark-to-market")
def api_mtm() -> dict[str, Any]:
    return snapshot_mark_to_market()


@app.get("/api/training/metrics")
def api_training_metrics() -> dict[str, Any]:
    init_db()
    con = get_connection(read_only=True)
    try:
        rows = con.execute(
            """
            SELECT run_id, stage, epoch, train_loss, val_loss, codebook_perplexity, l1_recall, lead_time_mae, created_at
            FROM training_runs
            ORDER BY created_at ASC, epoch ASC
            """
        ).fetchall()
    finally:
        con.close()

    rvq_hist, ncm_hist = [], []
    for r in rows:
        item = {
            "run_id": r[0],
            "stage": r[1],
            "epoch": int(r[2]),
            "train_loss": round(float(r[3] or 0.0), 4),
            "val_loss": round(float(r[4] or 0.0), 4),
            "codebook_perplexity": round(float(r[5]), 2) if r[5] is not None else None,
            "l1_recall": round(float(r[6]), 3) if r[6] is not None else None,
            "lead_time_mae": round(float(r[7]), 2) if r[7] is not None else None,
        }
        if r[1] == "RVQ":
            rvq_hist.append(item)
        else:
            ncm_hist.append(item)
    return {"rvq": rvq_hist, "ncm": ncm_hist}


@app.get("/api/backtest")
def api_backtest() -> dict[str, Any]:
    if not BACKTEST_SUMMARY_PATH.exists():
        return run_backtest()
    return json.loads(Path(BACKTEST_SUMMARY_PATH).read_text(encoding="utf-8"))


class CycleRequest(BaseModel):
    refresh_data: bool = True
    max_new_trades: int = Field(default=2, ge=0, le=5)


@app.get("/api/live-state")
def api_live_state() -> dict[str, Any]:
    return build_live_state()


@app.get("/api/bot/status")
def api_bot_status() -> dict[str, Any]:
    state = build_live_state()
    return {
        "generated_at_ist": state["generated_at_ist"],
        "bot": state["bot"],
        "rules": state["rules"],
        "learner": state["learner"],
    }


@app.get("/api/bot/learner")
def api_bot_learner() -> dict[str, Any]:
    return OnlineTradeLearner().get_summary()


@app.get("/api/arena")
def api_get_arena() -> dict[str, Any]:
    return build_arena_summary()


@app.post("/api/arena/run-cycle")
def api_run_arena_cycle() -> dict[str, Any]:
    return run_arena_cycle(export_json=True)


@app.post("/api/bot/run-cycle")
def api_bot_run_cycle(req: CycleRequest) -> dict[str, Any]:
    res = run_autonomous_cycle(
        refresh_data=req.refresh_data,
        max_new_trades_per_cycle=req.max_new_trades,
        export_json=True,
    )
    return res


@app.post("/api/bot/reset")
def api_bot_reset() -> dict[str, Any]:
    """Reset the paper account cleanly back to Day 1 ₹1,00,000 virtual capital."""
    init_db()
    con = get_connection()
    try:
        con.execute("DELETE FROM paper_trades")
        con.execute("DELETE FROM paper_equity_curve")
        con.execute("DELETE FROM unsettled_settlements")
        con.execute("DELETE FROM trade_learning_memory")
        con.execute("UPDATE paper_portfolio SET cash_inr = 100000.0, initial_capital_inr = 100000.0, updated_at = CURRENT_TIMESTAMP WHERE id = 1")
        con.execute("UPDATE auto_bot_state SET genesis_date = CURRENT_DATE, total_cycles = 0, total_taxes_paid_inr = 0.0, unsettled_cash_inr = 0.0, last_cycle_at = NULL, last_cycle_note = 'Reset to Day 1' WHERE id = 1")
    finally:
        con.close()
    if LEARNER_STATE_PATH.exists():
        try:
            LEARNER_STATE_PATH.unlink()
        except Exception:
            pass
    state = build_live_state()
    export_live_state(state)
    return {"status": "reset", "equity_inr": state["portfolio"]["equity_inr"], "day_number": 1}


# Serve compiled React SPA in single-container cloud deployments (Render / Docker / Railway)
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
