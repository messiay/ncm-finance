"""Technical indicators engine: RSI(14), MACD, EMA trend, ATR(14), Bollinger %B & Volume Z-score."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's smoothed Relative Strength Index (0-100)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0).clip(0.0, 100.0)


def rsi_bucket(rsi_value: float) -> str:
    if rsi_value < 30.0:
        return "<30 (Oversold)"
    if rsi_value < 45.0:
        return "30-45 (Weak)"
    if rsi_value < 55.0:
        return "45-55 (Neutral)"
    if rsi_value < 70.0:
        return "55-70 (Strong)"
    return ">70 (Overbought)"


def compute_technicals(df: pd.DataFrame) -> dict[str, Any]:
    """Compute latest technical indicator snapshot from an OHLCV DataFrame.

    Expects columns: open, high, low, close, volume (ordered oldest -> newest).
    """
    if df is None or len(df) < 10:
        close_last = float(df["close"].iloc[-1]) if (df is not None and not df.empty) else 0.0
        return {
            "close": close_last,
            "rsi_14": 50.0,
            "rsi_slope": 0.0,
            "rsi_regime": rsi_bucket(50.0),
            "macd_hist_norm": 0.0,
            "ema_trend": 0.0,
            "atr_14": close_last * 0.02,
            "atr_pct": 0.02,
            "bb_pct_b": 0.5,
            "vol_zscore": 0.0,
            "ret_1d_pct": 0.0,
            "ret_5d_pct": 0.0,
        }

    close = pd.to_numeric(df["close"], errors="coerce").ffill().bfill()
    high = pd.to_numeric(df.get("high", close), errors="coerce").fillna(close)
    low = pd.to_numeric(df.get("low", close), errors="coerce").fillna(close)
    volume = pd.to_numeric(df.get("volume", 0.0), errors="coerce").fillna(0.0)

    rsi_s = compute_rsi(close, 14)
    rsi_now = float(rsi_s.iloc[-1])
    rsi_prev3 = float(rsi_s.iloc[-4]) if len(rsi_s) >= 4 else float(rsi_s.iloc[0])
    rsi_slope = (rsi_now - rsi_prev3) / 3.0

    # MACD (12, 26, 9) normalized by price
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - signal
    last_close = max(float(close.iloc[-1]), 1e-6)
    macd_hist_norm = float(macd_hist.iloc[-1]) / last_close * 100.0  # in % of price

    # EMA(9 / 21 / 50) alignment score [-1, 1]
    ema9 = float(close.ewm(span=9, adjust=False).mean().iloc[-1])
    ema21 = float(close.ewm(span=21, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    trend = 0.0
    trend += 0.34 if last_close > ema9 else -0.34
    trend += 0.33 if ema9 > ema21 else -0.33
    trend += 0.33 if ema21 > ema50 else -0.33

    # ATR(14)
    prev_close = close.shift(1).fillna(close)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = float(tr.ewm(alpha=1.0 / 14.0, min_periods=5, adjust=False).mean().iloc[-1])
    atr_pct = float(np.clip(atr_14 / last_close, 0.004, 0.12))

    # Bollinger Band %B (20, 2)
    bb_mid = close.rolling(20, min_periods=5).mean()
    bb_std = close.rolling(20, min_periods=5).std().replace(0.0, np.nan)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    denom = (bb_upper - bb_lower).replace(0.0, np.nan)
    bb_pct_b_s = ((close - bb_lower) / denom).fillna(0.5).clip(-0.5, 1.5)
    bb_pct_b = float(bb_pct_b_s.iloc[-1])

    # Volume Z-score (20)
    vol_mean = volume.rolling(20, min_periods=5).mean()
    vol_std = volume.rolling(20, min_periods=5).std().replace(0.0, np.nan)
    vz = float(((volume.iloc[-1] - vol_mean.iloc[-1]) / vol_std.iloc[-1])) if pd.notna(vol_std.iloc[-1]) else 0.0
    vz = float(np.clip(np.nan_to_num(vz, nan=0.0), -5.0, 5.0))

    ret_1d_pct = float((close.iloc[-1] / close.iloc[-2] - 1.0) * 100.0) if len(close) >= 2 and close.iloc[-2] > 0 else 0.0
    ret_5d_pct = float((close.iloc[-1] / close.iloc[-6] - 1.0) * 100.0) if len(close) >= 6 and close.iloc[-6] > 0 else ret_1d_pct

    return {
        "close": round(last_close, 4),
        "rsi_14": round(rsi_now, 2),
        "rsi_slope": round(rsi_slope, 2),
        "rsi_regime": rsi_bucket(rsi_now),
        "macd_hist_norm": round(macd_hist_norm, 3),
        "ema_trend": round(trend, 2),
        "atr_14": round(atr_14, 4),
        "atr_pct": round(atr_pct, 4),
        "bb_pct_b": round(bb_pct_b, 3),
        "vol_zscore": round(vz, 2),
        "ret_1d_pct": round(ret_1d_pct, 2),
        "ret_5d_pct": round(ret_5d_pct, 2),
    }


def technical_entry_score(tech: dict[str, Any], direction: str = "LONG") -> tuple[float, str]:
    """Heuristic technical alignment score [0, 100] combining RSI, MACD, EMA trend & BB %B."""
    rsi = float(tech.get("rsi_14", 50.0))
    rsi_slope = float(tech.get("rsi_slope", 0.0))
    macd_h = float(tech.get("macd_hist_norm", 0.0))
    trend = float(tech.get("ema_trend", 0.0))
    bb = float(tech.get("bb_pct_b", 0.5))

    score = 50.0
    notes: list[str] = []

    if direction.upper() == "LONG":
        if rsi < 32:
            score += 22.0
            notes.append(f"RSI oversold ({rsi:.1f})")
        elif 32 <= rsi <= 55 and rsi_slope > 0:
            score += 14.0
            notes.append(f"RSI turning up ({rsi:.1f})")
        elif rsi > 72:
            score -= 22.0
            notes.append(f"RSI overbought ({rsi:.1f})")
        score += trend * 12.0
        if macd_h > 0:
            score += 8.0
            notes.append("MACD bullish")
        elif macd_h < -0.2:
            score -= 8.0
        if bb < 0.25:
            score += 8.0
            notes.append("Near lower BB")
    else:
        if rsi > 68:
            score += 22.0
            notes.append(f"RSI overbought ({rsi:.1f})")
        elif 45 <= rsi <= 68 and rsi_slope < 0:
            score += 14.0
            notes.append(f"RSI rolling down ({rsi:.1f})")
        elif rsi < 28:
            score -= 22.0
            notes.append(f"RSI oversold ({rsi:.1f})")
        score -= trend * 12.0
        if macd_h < 0:
            score += 8.0
            notes.append("MACD bearish")
        if bb > 0.75:
            score += 8.0
            notes.append("Near upper BB")

    final = float(np.clip(score, 5.0, 99.0))
    reason = ", ".join(notes) if notes else f"Neutral tech setup (RSI {rsi:.1f})"
    return round(final, 1), reason
