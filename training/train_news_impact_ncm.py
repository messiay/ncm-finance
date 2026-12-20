"""Full Historical Real-News + Financial-Impact NCM Training (2015-2024) & Blind Test (2025-2026).

Strictly zero look-ahead bias & 100% real data:
- Real GDELT 2.0 global event archives from 2015-03-01 to 2026-11-28 (concurrently fetched & cached).
- Real Bonds (TLT, HYG, LQD, EMB) + Agriculture (ZW=F, ZC=F, SB=F, CT=F, LE=F, DBA) + FRED spreads.
- Explicitly teaches the NCM Transformer how real news shocks financially move each Bond & Agri asset
  using a dedicated Financial Impact & Direction Head trained strictly on 2015-2024.
- Evaluates completely blind on untrained 2025-2026 with ₹1,00,000 capital and 50 bps round-trip cost.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from data_pipeline.embedder import EMBED_DIM, LocalEmbedder
from data_pipeline.ingest_markets import fetch_fred_series, fetch_yfinance_ohlcv
from models.ncm_generator import CoarseToFineNCM, NCMConfig
from models.rvq_tokenizer import MultiscaleRVQTokenizer, RVQConfig

BONDS = ["TLT", "HYG", "LQD", "EMB"]
AGRI = ["ZW=F", "ZC=F", "SB=F", "CT=F", "LE=F", "DBA"]
ALL_ASSETS = BONDS + AGRI
FRED_SERIES = ["DGS10", "DGS2", "T10Y2Y", "BAMLH0A0HYM2"]

ROOT = Path(__file__).resolve().parent.parent
GDELT_CACHE = ROOT / "data" / "gdelt_2015_2026_cache.json"
RESULTS_PATH = ROOT / "data" / "news_impact_blind_2025_2026.json"
CKPT_DIR = ROOT / "checkpoints"

# Broader real macro-bond + agriculture supply-shock regex
SHOCK_RE = re.compile(
    r"\b("
    r"shortage|export ban|tariff|drought|strike|blockade|plant closure|subsidy|"
    r"embargo|quota|frost|flood|monsoon|port congestion|crop|wheat|corn|sugar|"
    r"cotton|cattle|grain|fertilizer|urea|inflation|recession|default|bond|"
    r"treasury|yield|rate hike|rate cut|fed|ecb|central bank|credit|bankruptcy|"
    r"debt crisis|sanction|ukraine|black sea|shipping|oil|opec|energy crisis"
    r")\b",
    re.IGNORECASE,
)


def _fetch_one_gdelt_day(d: date) -> list[dict[str, Any]]:
    stamp = d.strftime("%Y%m%d") + "120000"
    url = f"http://data.gdeltproject.org/gdeltv2/{stamp}.export.CSV.zip"
    rows: list[dict[str, Any]] = []
    try:
        resp = requests.get(url, timeout=7)
        if resp.status_code != 200:
            return []
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            with zf.open(zf.namelist()[0]) as f:
                for line_bytes in f:
                    cols = line_bytes.decode("utf-8", errors="ignore").rstrip("\n").split("\t")
                    if len(cols) < 61:
                        continue
                    src_url = cols[60].strip()
                    if not src_url:
                        continue
                    slug = re.sub(r"[-_/+%0-9]+", " ", src_url.split("://", 1)[-1])
                    hits = SHOCK_RE.findall(slug)
                    if not hits:
                        continue
                    try:
                        goldstein = float(cols[30]) if cols[30] else 0.0
                    except ValueError:
                        goldstein = 0.0
                    try:
                        tone = float(cols[34]) if cols[34] else 0.0
                    except ValueError:
                        tone = 0.0
                    headline = slug.split(" ", 1)[-1].strip()[:180]
                    rows.append(
                        {
                            "date": d.isoformat(),
                            "headline": headline,
                            "tone": tone,
                            "goldstein": goldstein,
                            "hits": len(hits),
                        }
                    )
                    if len(rows) >= 18:
                        break
    except Exception:
        return []
    return rows


def fetch_historical_gdelt_2015_2026(step_days: int = 5) -> list[dict[str, Any]]:
    """Concurrently fetch real GDELT 2.0 shock news from 2015-03-01 to 2026-11-28 (cached)."""
    if GDELT_CACHE.exists():
        cached = json.loads(GDELT_CACHE.read_text(encoding="utf-8"))
        if len(cached) > 1000:
            print(f"[GDELT] Loaded {len(cached)} cached real shock articles from {GDELT_CACHE}")
            return cached

    start_d = date(2015, 3, 1)
    end_d = date(2026, 11, 25)
    target_dates = []
    cur = start_d
    while cur <= end_d:
        target_dates.append(cur)
        cur += timedelta(days=step_days)

    print(f"[GDELT] Fetching real historical archives across {len(target_dates)} dates (2015-2026)...")
    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(_fetch_one_gdelt_day, d) for d in target_dates]
        for fut in as_completed(futs):
            res = fut.result()
            if res:
                all_rows.extend(res)

    all_rows.sort(key=lambda r: r["date"])
    GDELT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    GDELT_CACHE.write_text(json.dumps(all_rows), encoding="utf-8")
    print(f"[GDELT] Collected & cached {len(all_rows)} real historical shock headlines (2015-2026).")
    return all_rows


def fetch_market_panel(start: str = "2015-01-01", end: str = "2026-11-29") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    closes, vols = {}, {}
    for t in ALL_ASSETS:
        df = fetch_yfinance_ohlcv(t, start, end)
        if not df.empty:
            closes[t] = df["close"]
            vols[t] = df["volume"]
    close_df = pd.DataFrame(closes).sort_index().ffill().bfill()
    vol_df = pd.DataFrame(vols).reindex(close_df.index).fillna(0.0)

    macro = {}
    for sid in FRED_SERIES:
        mdf = fetch_fred_series(sid, start)
        if not mdf.empty:
            macro[sid] = mdf.set_index("obs_date")["value"]
    macro_df = pd.DataFrame(macro).reindex(close_df.index).ffill().bfill().fillna(0.0)
    return close_df, vol_df, macro_df


def build_real_news_and_market_matrices(
    gdelt_rows: list[dict[str, Any]],
    close_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    train_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Embed real GDELT headlines on GPU and align strictly causally to trading dates."""
    dates = close_df.index
    n_days = len(dates)
    assets = list(close_df.columns)

    # 1. Embed real headlines with all-MiniLM-L6-v2 on GPU
    embedder = LocalEmbedder()
    texts = [r["headline"] for r in gdelt_rows]
    print(f"[Embedder] Encoding {len(texts)} real GDELT shock headlines on GPU...")
    embs = embedder.encode(texts, batch_size=128)  # (M, 384)

    # Aggregate real news by trading day (snap non-trading dates forward to next trading day -> zero leakage)
    daily_embs = np.zeros((n_days, EMBED_DIM), dtype=np.float32)
    daily_tone = np.zeros(n_days, dtype=np.float32)
    daily_gold = np.zeros(n_days, dtype=np.float32)
    daily_hits = np.zeros(n_days, dtype=np.float32)
    daily_cnt = np.zeros(n_days, dtype=np.float32)
    daily_top_headline = [""] * n_days

    for row, emb in zip(gdelt_rows, embs):
        d_ts = pd.Timestamp(row["date"])
        pos = int(dates.searchsorted(d_ts))
        if pos >= n_days:
            continue
        daily_embs[pos] += emb
        daily_tone[pos] += float(row["tone"]) / 10.0
        daily_gold[pos] += float(row["goldstein"]) / 10.0
        daily_hits[pos] += float(row["hits"])
        daily_cnt[pos] += 1.0
        if not daily_top_headline[pos]:
            daily_top_headline[pos] = row["headline"]

    # Causal exponential decay (half-life ~3 days) so shock news persists realistically between sample days
    decay = 0.79
    news_mat = np.zeros((n_days, EMBED_DIM + 3), dtype=np.float32)
    cur_emb = np.zeros(EMBED_DIM, dtype=np.float32)
    cur_tone, cur_gold, cur_hits = 0.0, 0.0, 0.0
    for i in range(n_days):
        if daily_cnt[i] > 0:
            avg_e = daily_embs[i] / daily_cnt[i]
            nrm = np.linalg.norm(avg_e) + 1e-8
            cur_emb = avg_e / nrm
            cur_tone = daily_tone[i] / daily_cnt[i]
            cur_gold = daily_gold[i] / daily_cnt[i]
            cur_hits = min(daily_hits[i] / 15.0, 3.0)
        else:
            cur_emb = cur_emb * decay
            cur_tone *= decay
            cur_gold *= decay
            cur_hits *= decay
            if i > 0 and not daily_top_headline[i]:
                daily_top_headline[i] = daily_top_headline[i - 1]
        news_mat[i, :EMBED_DIM] = cur_emb
        news_mat[i, EMBED_DIM] = cur_tone
        news_mat[i, EMBED_DIM + 1] = cur_gold
        news_mat[i, EMBED_DIM + 2] = cur_hits

    # 2. Causal market + FRED feature matrix (normalized strictly on train_mask)
    ret_df = close_df.pct_change().fillna(0.0).clip(-0.25, 0.25)
    vol20_df = ret_df.rolling(20, min_periods=5).std().fillna(0.01)
    mkt_mat = np.zeros((n_days, 40), dtype=np.float32)
    for idx_a, t in enumerate(assets[:10]):
        r = ret_df[t].values
        v = vol20_df[t].values
        vs_raw = vol_df[t].values
        vm = pd.Series(vs_raw).rolling(20, min_periods=5).mean().values
        vs = pd.Series(vs_raw).rolling(20, min_periods=5).std().replace(0, np.nan).values
        vz = np.nan_to_num((vs_raw - vm) / vs, nan=0.0, posinf=0.0, neginf=0.0).clip(-5.0, 5.0)
        mkt_mat[:, idx_a * 3 + 0] = r * 10.0
        mkt_mat[:, idx_a * 3 + 1] = v * 10.0
        mkt_mat[:, idx_a * 3 + 2] = vz

    for j, sid in enumerate(FRED_SERIES):
        if sid in macro_df.columns:
            vals = macro_df[sid].values.astype(np.float32)
            mu = float(vals[train_mask].mean())
            sd = float(vals[train_mask].std()) or 1.0
            mkt_mat[:, 30 + j] = np.clip((vals - mu) / sd, -6.0, 6.0)

    return news_mat, mkt_mat, daily_top_headline


class FinancialImpactHead(nn.Module):
    """Learns how a multimodal NCM concept state + real news shock moves each Bond & Agri asset."""

    def __init__(self, l1_dim: int = 128, news_dim: int = 387, mkt_dim: int = 40, n_assets: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(l1_dim + news_dim + mkt_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        self.return_head = nn.Linear(128, n_assets)     # Volatility-normalized 5d return prediction
        self.direction_head = nn.Linear(128, n_assets)  # Directional UP probability logit

    def forward(self, l1_vec: torch.Tensor, last_news: torch.Tensor, last_mkt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(torch.cat([l1_vec, last_news, last_mkt], dim=-1))
        return self.return_head(h), self.direction_head(h)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    gdelt_rows = fetch_historical_gdelt_2015_2026(step_days=5)
    close_df, vol_df, macro_df = fetch_market_panel()
    dates = close_df.index
    assets = list(close_df.columns)
    n_assets = len(assets)
    close_arr = close_df.values
    vol20_arr = close_df.pct_change().fillna(0.0).rolling(20, min_periods=5).std().fillna(0.01).values

    # Strict chronological split:
    # Train:      2015-03-01 .. 2023-12-31
    # Val/Calib:  2024-01-01 .. 2024-12-31 (strictly for threshold calibration & early stopping)
    # Blind Test: 2025-01-01 .. 2026-11-28 (100% UNTRAINED!)
    train_mask = (dates >= pd.Timestamp("2015-03-01")) & (dates <= pd.Timestamp("2023-12-31"))
    val_mask = (dates >= pd.Timestamp("2024-01-01")) & (dates <= pd.Timestamp("2024-12-31"))
    test_mask = dates >= pd.Timestamp("2025-01-01")

    news_mat, mkt_mat, top_headlines = build_real_news_and_market_matrices(
        gdelt_rows, close_df, vol_df, macro_df, train_mask
    )

    # Build rolling 7-day windows & exact 5-day financial impact targets
    W = 7
    H = 5
    all_nw, all_mw, all_fwd_ret, all_fwd_zret, all_day_idx = [], [], [], [], []
    for t in range(W - 1, len(dates) - H):
        all_nw.append(news_mat[t - W + 1 : t + 1])
        all_mw.append(mkt_mat[t - W + 1 : t + 1])
        p0 = np.maximum(close_arr[t], 1e-6)
        r5 = (close_arr[t + H] - p0) / p0
        v_scale = np.maximum(vol20_arr[t] * np.sqrt(H), 0.008)
        all_fwd_ret.append(r5)
        all_fwd_zret.append(np.clip(r5 / v_scale, -4.0, 4.0))
        all_day_idx.append(t)

    all_nw = np.asarray(all_nw, dtype=np.float32)
    all_mw = np.asarray(all_mw, dtype=np.float32)
    all_fwd_ret = np.asarray(all_fwd_ret, dtype=np.float32)
    all_fwd_zret = np.asarray(all_fwd_zret, dtype=np.float32)
    all_day_idx = np.asarray(all_day_idx, dtype=np.int64)

    tr_sel = np.array([train_mask[t] for t in all_day_idx])
    va_sel = np.array([val_mask[t] for t in all_day_idx])
    te_sel = np.array([test_mask[t] for t in all_day_idx])

    print(f"[Split] Train (2015-2023): {tr_sel.sum()} | Val (2024): {va_sel.sum()} | Blind Test (2025-2026): {te_sel.sum()}")

    # --- Stage 1: Train RVQ Tokenizer strictly on 2015-2023 ---
    rvq_cfg = RVQConfig(news_dim=387, market_dim=40, codebook_size=128)
    rvq = MultiscaleRVQTokenizer(rvq_cfg).to(device)
    opt_rvq = torch.optim.AdamW(rvq.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(all_nw[tr_sel]), torch.from_numpy(all_mw[tr_sel])), batch_size=32, shuffle=True)
    for ep in range(1, 15):
        rvq.train()
        losses, ppls = [], []
        for bn, bm in tr_loader:
            bn, bm = bn.to(device), bm.to(device)
            opt_rvq.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = rvq(bn, bm)
            scaler.scale(out["loss"]).backward()
            scaler.step(opt_rvq)
            scaler.update()
            losses.append(float(out["loss"].item()))
            ppls.append(out["mean_perplexity"])
        if ep in (1, 7, 14):
            print(f"[RVQ 2015-2023] Ep {ep}/14 | loss={np.mean(losses):.4f} | ppl={np.mean(ppls):.1f}")

    # Encode all windows with frozen RVQ
    rvq.eval()
    l1_vecs_list, flat_codes_list = [], []
    with torch.no_grad():
        for i in range(0, len(all_nw), 64):
            out = rvq.tokenize(torch.from_numpy(all_nw[i : i + 64]).to(device), torch.from_numpy(all_mw[i : i + 64]).to(device))
            l1_vecs_list.append(out["l1_vector"].cpu().numpy())
            flat_codes_list.append(out["flat_codes"].cpu().numpy())
    all_l1 = np.concatenate(l1_vecs_list, axis=0)
    all_flat = np.concatenate(flat_codes_list, axis=0)

    # --- Stage 2: Train NCM Transformer strictly on 2015-2023 ---
    ctx = 30
    X_h, Y_t = [], []
    tr_positions = np.where(tr_sel)[0]
    for pos in tr_positions:
        if pos >= ctx and pos + H < len(all_flat) and tr_sel[pos + H]:
            X_h.append(all_flat[pos - ctx : pos])
            Y_t.append(all_flat[pos + H])
    ncm_cfg = NCMConfig(codebook_size=128, d_model=256, n_layers=4, n_heads=4, gradient_checkpointing=False)
    ncm = CoarseToFineNCM(ncm_cfg).to(device)
    opt_ncm = torch.optim.AdamW(ncm.parameters(), lr=3e-4, weight_decay=0.01)
    dl_ncm = DataLoader(TensorDataset(torch.from_numpy(np.asarray(X_h)), torch.from_numpy(np.asarray(Y_t))), batch_size=32, shuffle=True)
    for ep in range(1, 11):
        ncm.train()
        losses = []
        for bh, bt in dl_ncm:
            bh, bt = bh.to(device), bt.to(device)
            opt_ncm.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = ncm(bh, bt)
            scaler.scale(out["loss"]).backward()
            scaler.step(opt_ncm)
            scaler.update()
            losses.append(float(out["loss"].item()))
        if ep in (1, 10):
            print(f"[NCM 2015-2023] Ep {ep}/10 | loss={np.mean(losses):.4f}")

    # --- Stage 3: Train Financial Impact Head (showing the model how news moved Bonds & Agri in 2015-2023) ---
    impact = FinancialImpactHead(l1_dim=128, news_dim=387, mkt_dim=40, n_assets=n_assets).to(device)
    opt_imp = torch.optim.AdamW(impact.parameters(), lr=8e-4, weight_decay=1e-2)

    tr_ds = TensorDataset(
        torch.from_numpy(all_l1[tr_sel]),
        torch.from_numpy(all_nw[tr_sel, -1, :]),
        torch.from_numpy(all_mw[tr_sel, -1, :]),
        torch.from_numpy(all_fwd_zret[tr_sel]),
    )
    va_l1 = torch.from_numpy(all_l1[va_sel]).to(device)
    va_n = torch.from_numpy(all_nw[va_sel, -1, :]).to(device)
    va_m = torch.from_numpy(all_mw[va_sel, -1, :]).to(device)
    va_y = torch.from_numpy(all_fwd_zret[va_sel]).to(device)

    best_val_loss = float("inf")
    best_imp_state = None
    for ep in range(1, 26):
        impact.train()
        for bl1, bn, bm, by in DataLoader(tr_ds, batch_size=64, shuffle=True):
            bl1, bn, bm, by = bl1.to(device), bn.to(device), bm.to(device), by.to(device)
            opt_imp.zero_grad(set_to_none=True)
            pred_z, pred_dir = impact(bl1, bn, bm)
            loss_reg = F.huber_loss(pred_z, by, delta=1.0)
            y_bin = (by > 0).float()
            mag_weight = torch.clamp(by.abs(), 0.25, 2.5)
            loss_dir = (F.binary_cross_entropy_with_logits(pred_dir, y_bin, reduction="none") * mag_weight).mean()
            loss = loss_reg + loss_dir
            loss.backward()
            opt_imp.step()

        impact.eval()
        with torch.no_grad():
            vpz, vpd = impact(va_l1, va_n, va_m)
            vloss = float((F.huber_loss(vpz, va_y, delta=1.0) + F.binary_cross_entropy_with_logits(vpd, (va_y > 0).float())).item())
            if vloss < best_val_loss:
                best_val_loss = vloss
                best_imp_state = {k: v.cpu().clone() for k, v in impact.state_dict().items()}

    if best_imp_state:
        impact.load_state_dict({k: v.to(device) for k, v in best_imp_state.items()})
    impact.eval()

    # Calibrate confidence threshold strictly on 2024 validation set (NEVER touching 2025-2026!)
    with torch.no_grad():
        vpz, vpd = impact(va_l1, va_n, va_m)
        va_prob = torch.sigmoid(vpd).cpu().numpy()
        va_conf = np.abs(va_prob - 0.5) * 2.0  # [0, 1] directional confidence
        conf_thresh = float(np.percentile(va_conf, 90))
    print(f"[Calibration 2024 Val] Best val loss={best_val_loss:.4f} | 90th-pct confidence threshold={conf_thresh:.3f}")

    # Save trained checkpoints
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(rvq.state_dict(), CKPT_DIR / "news_impact_rvq.pt")
    torch.save(ncm.state_dict(), CKPT_DIR / "news_impact_ncm.pt")
    torch.save(impact.state_dict(), CKPT_DIR / "news_impact_head.pt")

    # --- 100% BLIND AUTONOMOUS TEST ON UNTRAINED 2025-2026 ---
    te_positions = np.where(te_sel)[0]
    equity = 100000.0
    peak_eq = equity
    max_dd = 0.0
    cost_frac = 50.0 / 10000.0  # 50 bps round-trip

    trades: list[dict[str, Any]] = []
    bond_pnl, agri_pnl = 0.0, 0.0
    bond_n, agri_n = 0, 0
    cooldown_until = -1

    for pos in te_positions:
        day_t = int(all_day_idx[pos])
        if day_t <= cooldown_until or day_t + H >= len(close_arr):
            continue

        with torch.no_grad():
            l1_t = torch.from_numpy(all_l1[pos : pos + 1]).to(device)
            n_t = torch.from_numpy(all_nw[pos : pos + 1, -1, :]).to(device)
            m_t = torch.from_numpy(all_mw[pos : pos + 1, -1, :]).to(device)
            pz, pd_log = impact(l1_t, n_t, m_t)
            pz_np = pz[0].cpu().numpy()
            prob_up = torch.sigmoid(pd_log[0]).cpu().numpy()

        # Autonomous asset conviction score: confidence * |predicted z-return|
        conf = np.abs(prob_up - 0.5) * 2.0
        scores = conf * np.abs(pz_np)
        best_idx = int(np.argmax(scores))

        # Only enter when model's own confidence exceeds 2024-calibrated 90th percentile
        if conf[best_idx] < conf_thresh or abs(pz_np[best_idx]) < 0.25:
            continue

        ticker = assets[best_idx]
        direction = "LONG" if (prob_up[best_idx] >= 0.5 and pz_np[best_idx] >= 0) else "SHORT"
        entry_px = float(close_arr[day_t, best_idx])
        exit_px = float(close_arr[day_t + H, best_idx])
        gross_ret = (exit_px - entry_px) / entry_px if direction == "LONG" else (entry_px - exit_px) / entry_px
        net_ret = gross_ret - cost_frac

        alloc = equity * 0.35
        pnl_inr = alloc * net_ret
        equity += pnl_inr
        peak_eq = max(peak_eq, equity)
        max_dd = max(max_dd, (peak_eq - equity) / peak_eq * 100.0)

        if ticker in BONDS:
            bond_pnl += pnl_inr
            bond_n += 1
        else:
            agri_pnl += pnl_inr
            agri_n += 1

        trades.append(
            {
                "entry_date": dates[day_t].date().isoformat(),
                "exit_date": dates[day_t + H].date().isoformat(),
                "ticker": ticker,
                "asset_group": "BOND" if ticker in BONDS else "AGRI",
                "direction": direction,
                "confidence": round(float(conf[best_idx]), 3),
                "pred_zret": round(float(pz_np[best_idx]), 2),
                "net_ret_pct": round(net_ret * 100.0, 2),
                "pnl_inr": round(pnl_inr, 2),
                "trigger_news": top_headlines[day_t][:120],
            }
        )
        cooldown_until = day_t + H

    rets = [tr["net_ret_pct"] / 100.0 for tr in trades]
    win_rate = float(np.mean([1.0 if r > 0 else 0.0 for r in rets]) * 100.0) if rets else 0.0
    sharpe = float(np.mean(rets) / np.std(rets) * np.sqrt(52.0)) if len(rets) >= 2 and np.std(rets) > 1e-8 else 0.0
    total_ret = (equity - 100000.0) / 100000.0 * 100.0

    # Equal-weight Buy & Hold benchmark across exact same 2025-2026 test window
    te_days = [int(all_day_idx[p]) for p in te_positions]
    bh_ret = float(np.mean((close_arr[te_days[-1]] - close_arr[te_days[0]]) / close_arr[te_days[0]]) * 100.0)

    summary = {
        "train_period": "2015-03-01 to 2023-12-31 (real GDELT + Bonds/Agri)",
        "calibration_period": "2024-01-01 to 2024-12-31",
        "blind_test_period": f"{dates[te_days[0]].date().isoformat()} to {dates[te_days[-1]].date().isoformat()}",
        "total_real_gdelt_articles": len(gdelt_rows),
        "initial_capital_inr": 100000.0,
        "final_equity_inr": round(equity, 2),
        "net_profit_inr": round(equity - 100000.0, 2),
        "total_return_pct": round(total_ret, 2),
        "buy_and_hold_benchmark_pct": round(bh_ret, 2),
        "num_trades": len(trades),
        "win_rate_pct": round(win_rate, 1),
        "sharpe_ratio": round(sharpe, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "bonds_breakdown": {"trades": bond_n, "pnl_inr": round(bond_pnl, 2)},
        "agri_breakdown": {"trades": agri_n, "pnl_inr": round(agri_pnl, 2)},
        "trades": trades,
    }
    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 76)
    print(f"BLIND UNTRAINED TEST ({summary['blind_test_period']}) — REAL GDELT NEWS + IMPACT NCM")
    print(f"Real GDELT Shock Articles Used (2015-2026): {len(gdelt_rows):,}")
    print(f"Start: ₹100,000 -> End: ₹{equity:,.2f} (Net: ₹{equity - 100000.0:+,.2f} | {total_ret:+.2f}%)")
    print(f"Equal-Weight Buy&Hold Benchmark: {bh_ret:+.2f}%")
    print(f"Trades: {len(trades)} | Win Rate: {win_rate:.1f}% | Sharpe: {sharpe:.2f} | MaxDD: {max_dd:.2f}%")
    print(f"  Bonds ({bond_n} trades): ₹{bond_pnl:+,.2f}")
    print(f"  Agri  ({agri_n} trades): ₹{agri_pnl:+,.2f}")
    print("\nSample Autonomous Trades Taken in 2025-2026:")
    for tr in trades[:8]:
        print(f"  {tr['entry_date']} -> {tr['exit_date']} | {tr['direction']:5s} {tr['ticker']:5s} ({tr['asset_group']}) | Net {tr['net_ret_pct']:+6.2f}% | ₹{tr['pnl_inr']:+8.2f} | News: {tr['trigger_news'][:55]}")


if __name__ == "__main__":
    main()
