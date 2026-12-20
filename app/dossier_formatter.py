"""3-Part Trade Dossier structured JSON formatter.

Uses local Ollama (gemma3:4b or qwen2.5:3b) strictly as a structured JSON text formatter
(NEVER for math). Falls back cleanly to a deterministic structured JSON generator when
Ollama is not installed or not running.
"""
from __future__ import annotations

import json
import os
from typing import Any

import requests

OLLAMA_BASE_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
PREFERRED_MODELS = ("gemma3:4b", "qwen2.5:3b", "llama3.2:3b")


def check_ollama_status(timeout: float = 1.5) -> dict[str, Any]:
    """Check whether local Ollama is reachable and which supported model is pulled."""
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=timeout)
        if resp.status_code != 200:
            return {"available": False, "model": None}
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        for pref in PREFERRED_MODELS:
            for m in models:
                if m.startswith(pref):
                    return {"available": True, "model": m}
        if models:
            return {"available": True, "model": models[0]}
        return {"available": False, "model": None}
    except Exception:
        return {"available": False, "model": None}


def _deterministic_dossier(ctx: dict[str, Any]) -> dict[str, Any]:
    """Deterministic structured 3-part dossier when Ollama is offline."""
    ticker = ctx["ticker"]
    asset_name = ctx["asset_name"]
    direction = ctx["direction"]
    region = ctx["region"]
    category = ctx["shock_category"].replace("_", " ").title()
    headline = ctx["headline"]
    lag_min = ctx["lag_window_min"]
    lag_max = ctx["lag_window_max"]
    entry_px = ctx["entry_price"]
    stop_px = ctx["stop_loss"]
    target_px = ctx["target_price"]
    spread_bps = ctx["spread_est_bps"]
    analogs_n = len(ctx.get("analogs", []))
    ret_48h_pct = ctx["ret_48h_pct"]

    return {
        "how": {
            "summary": f"{region} {category} shock creates a lagged repricing channel into {asset_name} ({ticker}).",
            "step_1": f"Primary Trigger: {headline[:150]}",
            "step_2": (
                f"Transmission Lag: Initial 48h price reaction in {ticker} is muted ({ret_48h_pct:+.2f}%), "
                f"indicating physical supply/inventory repricing has not yet cleared through spot markets."
            ),
            "step_3": (
                f"Repricing Catalyst: As physical buyers hedge replacement costs over days {lag_min}-{lag_max}, "
                f"{ticker} tends to reprice {direction.lower()} toward {target_px:.2f}."
            ),
        },
        "when": {
            "lag_window": f"{lag_min} to {lag_max} trading days until peak repricing",
            "min_days": lag_min,
            "max_days": lag_max,
            "analog_summary": (
                f"Matched {analogs_n} nearest Level-1 historical concept vectors in DuckDB "
                f"(empirical 5d avg move: {ctx.get('empirical_avg_return', 0.0)*100:+.2f}%)."
                if analogs_n > 0
                else "Baseline macro supply-shock lag prior (3-5 days)."
            ),
        },
        "how_to_bet": {
            "ticker": ticker,
            "asset_name": asset_name,
            "direction": direction,
            "entry_rule": f"Enter {direction} near {entry_px:.2f} while 48h divergence remains intact.",
            "invalidation_rule": f"Hard invalidation / stop-loss at {stop_px:.2f}; target zone {target_px:.2f}.",
            "liquidity_note": f"Passed Liquidity Filter (est. spread {spread_bps:.1f} bps). Size <= 20% of virtual capital.",
        },
    }


DOSSIER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "how": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "step_1": {"type": "string"},
                "step_2": {"type": "string"},
                "step_3": {"type": "string"},
            },
            "required": ["summary", "step_1", "step_2", "step_3"],
        },
        "when": {
            "type": "object",
            "properties": {
                "lag_window": {"type": "string"},
                "analog_summary": {"type": "string"},
            },
            "required": ["lag_window", "analog_summary"],
        },
        "how_to_bet": {
            "type": "object",
            "properties": {
                "entry_rule": {"type": "string"},
                "invalidation_rule": {"type": "string"},
                "liquidity_note": {"type": "string"},
            },
            "required": ["entry_rule", "invalidation_rule", "liquidity_note"],
        },
    },
    "required": ["how", "when", "how_to_bet"],
}


def format_trade_dossier(ctx: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Return (dossier_dict, formatter_mode) using Ollama structured JSON schema if available, else fallback."""
    fallback = _deterministic_dossier(ctx)
    status = check_ollama_status()
    if not status["available"] or not status["model"]:
        return fallback, "fallback"

    compact_ctx = {
        "ticker": ctx["ticker"],
        "asset_name": ctx["asset_name"],
        "direction": ctx["direction"],
        "region": ctx["region"],
        "shock_category": ctx["shock_category"],
        "headline": ctx["headline"],
        "ret_48h_pct": ctx["ret_48h_pct"],
        "lag_days": f"{ctx['lag_window_min']}-{ctx['lag_window_max']}",
        "entry": ctx["entry_price"],
        "stop": ctx["stop_loss"],
        "target": ctx["target_price"],
        "spread_bps": ctx["spread_est_bps"],
        "analog_count": len(ctx.get("analogs", [])),
    }
    prompt = (
        "Format this pre-computed supply-shock market anomaly into a concise 3-part Trade Dossier JSON. "
        "Do NOT alter any numbers or tickers. Keep each field to 1 crisp sentence.\n"
        f"INPUT: {json.dumps(compact_ctx)}"
    )
    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": status["model"],
                "prompt": prompt,
                "format": DOSSIER_JSON_SCHEMA,
                "stream": False,
                "keep_alive": "5m",
                "options": {"temperature": 0.1, "num_predict": 320, "num_ctx": 1024},
            },
            timeout=60,
        )
        if resp.status_code == 200:
            raw_text = resp.json().get("response", "{}")
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict) and all(isinstance(parsed.get(k), dict) for k in ("how", "when", "how_to_bet")):
                merged = {
                    "how": {**fallback["how"], **parsed["how"]},
                    "when": {**fallback["when"], **parsed["when"]},
                    "how_to_bet": {**fallback["how_to_bet"], **parsed["how_to_bet"]},
                }
                # Enforce pre-computed numeric integrity
                merged["when"]["min_days"] = ctx["lag_window_min"]
                merged["when"]["max_days"] = ctx["lag_window_max"]
                merged["how_to_bet"]["ticker"] = ctx["ticker"]
                merged["how_to_bet"]["asset_name"] = ctx["asset_name"]
                merged["how_to_bet"]["direction"] = ctx["direction"]
                return merged, f"ollama:{status['model']}"
    except Exception:
        pass
    return fallback, "fallback"
