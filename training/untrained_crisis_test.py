"""Strict Out-of-Sample Blind Crisis Test: Bonds & Agriculture ONLY (Zero Stocks).

Protocol (100% Zero Look-Ahead / Zero Human Trade Decisions):
1. Downloads real historical data (2007-2023) for:
   - Bonds / Credit: TLT (20Y Treasury), HYG (High-Yield Junk Bonds), LQD (IG Corp Bonds), EMB (EM Sovereign Bonds)
   - Agriculture:    ZW=F (Wheat), ZC=F (Corn), SB=F (Sugar), CT=F (Cotton), LE=F (Cattle), DBA (Agri Fund)
   - Macro Yields:   FRED DGS10, DGS2, T10Y2Y, BAMLH0A0HYM2 (High-Yield OAS)
2. Trains Stage 1 RVQ Tokenizer + Stage 2 Coarse-to-Fine NCM Transformer ONLY on 2013-01-01 .. 2019-12-31.
3. Freezes all weights and runs the NCM system completely blind on UNTRAINED crisis regimes:
   - Regime A: 2008-01-01 .. 2009-06-30 (Global Financial & Food Crisis)
   - Regime B: 2020-01-01 .. 2022-12-31 (COVID + 2022 Bond/Grain Shock)
4. Every trade decision (entry, direction LONG/SHORT, holding lag days) is made strictly by the frozen
   NCM model + 2013-2019 training-set Level-1 analog vectors, with 50 bps round-trip cost & slippage.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from data_pipeline.ingest_markets import fetch_fred_series, fetch_yfinance_ohlcv
from models.ncm_generator import CoarseToFineNCM, NCMConfig
from models.rvq_tokenizer import MultiscaleRVQTokenizer, RVQConfig

BONDS = ["TLT", "HYG", "LQD", "EMB"]
AGRI = ["ZW=F", "ZC=F", "SB=F", "CT=F", "LE=F", "DBA"]
ALL_ASSETS = BONDS + AGRI
FRED_SERIES = ["DGS10", "DGS2", "T10Y2Y", "BAMLH0A0HYM2"]

RESULTS_PATH = Path(__file__).resolve().parent.parent / "data" / "untrained_crisis_results.json"


def fetch_historical_panel(start: str = "2007-06-01", end: str = "2023-06-01") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fetch real daily OHLCV closes/volumes for Bonds + Agri and FRED macro spreads."""
    closes = {}
    vols = {}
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


def build_feature_matrices(
    close_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    macro_df: pd.DataFrame,
    train_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal daily features normalized ONLY with training-period mean/std."""
    n_days = len(close_df)
    assets = list(close_df.columns)
    ret_df = close_df.pct_change().fillna(0.0).clip(-0.25, 0.25)
    vol20_df = ret_df.rolling(20, min_periods=5).std().fillna(0.01)

    # Market features: (N, 40)
    mkt_mat = np.zeros((n_days, 40), dtype=np.float32)
    for i, t in enumerate(assets[:10]):
        r = ret_df[t].values
        v = vol20_df[t].values
        vol_s = vol_df[t].values
        vm = pd.Series(vol_s).rolling(20, min_periods=5).mean().values
        vs = pd.Series(vol_s).rolling(20, min_periods=5).std().replace(0, np.nan).values
        vz = np.nan_to_num((vol_s - vm) / vs, nan=0.0, posinf=0.0, neginf=0.0).clip(-5.0, 5.0)
        mkt_mat[:, i * 3 + 0] = r * 10.0
        mkt_mat[:, i * 3 + 1] = v * 10.0
        mkt_mat[:, i * 3 + 2] = vz

    # Normalize macro series strictly using train_mask statistics (zero leakage!)
    macro_norm = np.zeros((n_days, len(FRED_SERIES)), dtype=np.float32)
    for j, sid in enumerate(FRED_SERIES):
        if sid in macro_df.columns:
            vals = macro_df[sid].values.astype(np.float32)
            mu = float(vals[train_mask].mean())
            sd = float(vals[train_mask].std()) or 1.0
            macro_norm[:, j] = np.clip((vals - mu) / sd, -6.0, 6.0)
            mkt_mat[:, 30 + j] = macro_norm[:, j]

    # Macro-stress telemetry channel (387-d compatible with RVQConfig):
    # Strictly causal projection of macro spreads + cross-asset volatility dispersion (no fabricated news)
    news_mat = np.zeros((n_days, 387), dtype=np.float32)
    rng = np.random.default_rng(42)
    proj = rng.normal(0, 1.0 / np.sqrt(16), size=(14, 384)).astype(np.float32)
    cross_vol = vol20_df.values.astype(np.float32)
    stress_raw = np.concatenate([macro_norm, cross_vol[:, :10]], axis=1)  # (N, 14)
    emb = stress_raw @ proj
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
    news_mat[:, :384] = emb / norms
    # 3 scalar shock intensity channels: HY OAS z-score, curve inversion, cross-asset vol spike
    news_mat[:, 384] = macro_norm[:, 3] if macro_norm.shape[1] > 3 else 0.0
    news_mat[:, 385] = macro_norm[:, 2] if macro_norm.shape[1] > 2 else 0.0
    news_mat[:, 386] = np.clip(cross_vol.mean(axis=1) * 50.0, 0.0, 5.0)

    return news_mat, mkt_mat, ret_df.values.astype(np.float32)


def make_windows(
    news_mat: np.ndarray,
    mkt_mat: np.ndarray,
    close_arr: np.ndarray,
    start_idx: int,
    end_idx: int,
    window_len: int = 7,
) -> dict[str, np.ndarray]:
    """Slice rolling 7-day windows strictly within [start_idx, end_idx)."""
    nw, mw, idxs, anom, lags = [], [], [], [], []
    fwd_asset_rets = []
    for t in range(max(start_idx, window_len - 1), end_idx):
        nw.append(news_mat[t - window_len + 1 : t + 1])
        mw.append(mkt_mat[t - window_len + 1 : t + 1])
        idxs.append(t)

        # Forward 5-day return per asset (used ONLY during training for labels & analog lookup, NEVER as input)
        if t + 6 < len(close_arr):
            p0 = np.maximum(close_arr[t], 1e-6)
            p2 = close_arr[t + 2]
            p_fwd = close_arr[t + 1 : t + 8]  # days 1..7
            r48 = np.abs((p2 - p0) / p0).mean()
            rel_path = np.abs((p_fwd - p0[None, :]) / p0[None, :]).mean(axis=1)
            peak_day = int(np.argmax(rel_path)) + 1
            late_max = float(rel_path[2:].max())
            is_anom = 1 if (r48 <= 0.02 and late_max >= 0.018) else 0
            fwd5 = (close_arr[t + 5] - p0) / p0
        else:
            peak_day, is_anom = 4, 0
            fwd5 = np.zeros(close_arr.shape[1], dtype=np.float32)

        anom.append(is_anom)
        lags.append(peak_day)
        fwd_asset_rets.append(fwd5)

    return {
        "news": np.asarray(nw, dtype=np.float32),
        "mkt": np.asarray(mw, dtype=np.float32),
        "day_idx": np.asarray(idxs, dtype=np.int64),
        "anom": np.asarray(anom, dtype=np.int64),
        "lags": np.asarray(lags, dtype=np.float32),
        "fwd5": np.asarray(fwd_asset_rets, dtype=np.float32),
    }


def train_models_on_train_period(
    tr_win: dict[str, np.ndarray],
    device: torch.device,
    rvq_epochs: int = 12,
    ncm_epochs: int = 10,
) -> tuple[MultiscaleRVQTokenizer, CoarseToFineNCM, np.ndarray, np.ndarray, float]:
    """Train Stage 1 RVQ and Stage 2 NCM strictly on 2013-2019 training windows."""
    use_amp = device.type == "cuda"

    # Stage 1: RVQ Tokenizer
    rvq_cfg = RVQConfig(news_dim=387, market_dim=40, codebook_size=128)
    rvq = MultiscaleRVQTokenizer(rvq_cfg).to(device)
    opt_rvq = torch.optim.AdamW(rvq.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler_rvq = torch.amp.GradScaler("cuda", enabled=use_amp)

    ds_rvq = TensorDataset(torch.from_numpy(tr_win["news"]), torch.from_numpy(tr_win["mkt"]))
    dl_rvq = DataLoader(ds_rvq, batch_size=32, shuffle=True)

    for ep in range(1, rvq_epochs + 1):
        rvq.train()
        losses, ppls = [], []
        for bn, bm in dl_rvq:
            bn, bm = bn.to(device), bm.to(device)
            opt_rvq.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = rvq(bn, bm)
            scaler_rvq.scale(out["loss"]).backward()
            scaler_rvq.step(opt_rvq)
            scaler_rvq.update()
            losses.append(float(out["loss"].item()))
            ppls.append(out["mean_perplexity"])
        if ep in (1, rvq_epochs):
            print(f"[Train RVQ 2013-2019] Ep {ep}/{rvq_epochs} | loss={np.mean(losses):.4f} | ppl={np.mean(ppls):.1f}")

    # Encode all training windows into concept codes & L1 vectors
    rvq.eval()
    all_flat, all_l1 = [], []
    with torch.no_grad():
        for i in range(0, len(tr_win["news"]), 64):
            bn = torch.from_numpy(tr_win["news"][i : i + 64]).to(device)
            bm = torch.from_numpy(tr_win["mkt"][i : i + 64]).to(device)
            out = rvq.tokenize(bn, bm)
            all_flat.append(out["flat_codes"].cpu().numpy())
            all_l1.append(out["l1_vector"].cpu().numpy())
    tr_flat = np.concatenate(all_flat, axis=0)
    tr_l1 = np.concatenate(all_l1, axis=0)

    # Stage 2: Coarse-to-Fine NCM Transformer
    ctx_days, horizon = 30, 4
    X_h, Y_t, Y_a, Y_l = [], [], [], []
    for k in range(ctx_days, len(tr_flat) - horizon):
        X_h.append(tr_flat[k - ctx_days : k])
        Y_t.append(tr_flat[k + horizon])
        Y_a.append(tr_win["anom"][k])
        Y_l.append(tr_win["lags"][k])

    ncm_cfg = NCMConfig(codebook_size=128, d_model=256, n_layers=4, n_heads=4, gradient_checkpointing=False)
    ncm = CoarseToFineNCM(ncm_cfg).to(device)
    opt_ncm = torch.optim.AdamW(ncm.parameters(), lr=3e-4, weight_decay=0.01)
    scaler_ncm = torch.amp.GradScaler("cuda", enabled=use_amp)

    ds_ncm = TensorDataset(
        torch.from_numpy(np.asarray(X_h, dtype=np.int64)),
        torch.from_numpy(np.asarray(Y_t, dtype=np.int64)),
        torch.from_numpy(np.asarray(Y_a, dtype=np.int64)),
        torch.from_numpy(np.asarray(Y_l, dtype=np.float32)),
    )
    dl_ncm = DataLoader(ds_ncm, batch_size=32, shuffle=True)

    for ep in range(1, ncm_epochs + 1):
        ncm.train()
        losses = []
        for bh, bt, ba, bl in dl_ncm:
            bh, bt, ba, bl = bh.to(device), bt.to(device), ba.to(device), bl.to(device)
            opt_ncm.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = ncm(bh, bt, anomaly_labels=ba, lead_time_targets=bl)
            scaler_ncm.scale(out["loss"]).backward()
            scaler_ncm.step(opt_ncm)
            scaler_ncm.update()
            losses.append(float(out["loss"].item()))
        if ep in (1, ncm_epochs):
            print(f"[Train NCM 2013-2019] Ep {ep}/{ncm_epochs} | loss={np.mean(losses):.4f}")

    # Calibrate strict black-swan trigger thresholds ONLY on 2013-2019 training distribution
    ncm.eval()
    tr_novs, tr_anoms = [], []
    with torch.no_grad():
        for bh, bt, _, _ in DataLoader(ds_ncm, batch_size=64, shuffle=False):
            out = ncm(bh.to(device), bt.to(device))
            tr_novs.extend(out["novelty_score"].cpu().numpy().tolist())
            tr_anoms.extend(out["anomaly_prob"].cpu().numpy().tolist())
    thresholds = {
        "nov_p95": float(np.percentile(tr_novs, 95)),
        "nov_p98": float(np.percentile(tr_novs, 98)),
        "anom_p85": float(np.percentile(tr_anoms, 85)),
    }
    return rvq, ncm, tr_l1, tr_win["fwd5"], thresholds


def evaluate_blind_regime(
    name: str,
    rvq: MultiscaleRVQTokenizer,
    ncm: CoarseToFineNCM,
    tr_l1_bank: np.ndarray,
    tr_fwd5_bank: np.ndarray,
    thresholds: dict[str, float],
    news_mat: np.ndarray,
    mkt_mat: np.ndarray,
    close_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    device: torch.device,
    initial_capital_inr: float = 100000.0,
    roundtrip_cost_bps: float = 50.0,
) -> dict[str, Any]:
    """Run the frozen NCM system autonomously on an UNTRAINED crisis period."""
    dates = close_df.index
    assets = list(close_df.columns)
    close_arr = close_df.values
    vol20_arr = close_df.pct_change().fillna(0.0).rolling(20, min_periods=5).std().fillna(0.01).values
    mask = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    idxs = np.where(mask)[0]
    if len(idxs) < 40:
        raise ValueError(f"Not enough dates for {name}")

    # Pre-normalize training L1 bank for fast cosine similarity
    bank_norm = tr_l1_bank / (np.linalg.norm(tr_l1_bank, axis=1, keepdims=True) + 1e-8)

    # Encode all windows needed for the test period (including 30-day lookback before start)
    first_t = max(6, int(idxs[0]) - 35)
    last_t = int(idxs[-1])
    w_news, w_mkt = [], []
    for t in range(first_t, last_t + 1):
        w_news.append(news_mat[t - 6 : t + 1])
        w_mkt.append(mkt_mat[t - 6 : t + 1])

    rvq.eval()
    ncm.eval()
    with torch.no_grad():
        out = rvq.tokenize(
            torch.from_numpy(np.asarray(w_news, dtype=np.float32)).to(device),
            torch.from_numpy(np.asarray(w_mkt, dtype=np.float32)).to(device),
        )
        seq_flat = out["flat_codes"].cpu().numpy()   # (L, 14)
        seq_l1 = out["l1_vector"].cpu().numpy()      # (L, 128)

    equity = initial_capital_inr
    peak_eq = equity
    max_dd = 0.0
    cost_frac = roundtrip_cost_bps / 10000.0

    trades: list[dict[str, Any]] = []
    bond_pnl_inr = 0.0
    agri_pnl_inr = 0.0
    bond_trades = 0
    agri_trades = 0

    # Walk forward day by day; non-overlapping holding positions per signal
    cooldown_until = -1
    for t in idxs:
        rel = int(t) - first_t
        if rel < 30 or t <= cooldown_until or t + 7 >= len(close_arr):
            continue

        hist = torch.from_numpy(seq_flat[rel - 30 : rel]).unsqueeze(0).to(device)
        with torch.no_grad():
            gen = ncm.generate_parallel_levels(hist, temperature=0.0)
        anom_prob = float(gen["anomaly_prob"][0].item())
        nov_score = float(gen["novelty_score"][0].item())
        hold_days = max(2, min(7, int(round(float(gen["lead_time_pred"][0].item())))))

        # High-selectivity black-swan gate (calibrated strictly on 2013-2019 training quantiles)
        is_black_swan = (nov_score >= thresholds["nov_p98"]) or (
            nov_score >= thresholds["nov_p95"] and anom_prob >= thresholds["anom_p85"]
        )
        if not is_black_swan:
            continue

        # Query ONLY 2013-2019 training-set Level-1 analogs for autonomous asset & direction selection
        q_vec = seq_l1[rel]
        q_norm = q_vec / (np.linalg.norm(q_vec) + 1e-8)
        sims = bank_norm @ q_norm
        top5 = np.argsort(sims)[-5:]
        analog_expected_rets = tr_fwd5_bank[top5].mean(axis=0)  # (N_assets,)

        # Volatility-adjusted ranking so Bonds (TLT, HYG, LQD, EMB) compete fairly with Agri futures
        asset_vols = np.maximum(vol20_arr[t], 0.004)
        vol_adj_scores = np.abs(analog_expected_rets) / asset_vols
        ranked_assets = np.argsort(vol_adj_scores)[::-1][:2]
        alloc_per_trade = equity * 0.25  # 25% of current equity per leg (max 50% deployed)

        took_trade = False
        for a_idx in ranked_assets:
            exp_r = float(analog_expected_rets[a_idx])
            # Only enter if expected analog edge exceeds 1.5x round-trip transaction costs
            if abs(exp_r) < 1.5 * cost_frac:
                continue
            took_trade = True
            ticker = assets[a_idx]
            direction = "LONG" if exp_r > 0 else "SHORT"
            entry_px = float(close_arr[t, a_idx])
            exit_px = float(close_arr[t + hold_days, a_idx])
            gross_ret = (exit_px - entry_px) / entry_px if direction == "LONG" else (entry_px - exit_px) / entry_px
            net_ret = gross_ret - cost_frac
            pnl_inr = alloc_per_trade * net_ret
            equity += pnl_inr

            if ticker in BONDS:
                bond_pnl_inr += pnl_inr
                bond_trades += 1
            else:
                agri_pnl_inr += pnl_inr
                agri_trades += 1

            trades.append(
                {
                    "entry_date": dates[t].date().isoformat(),
                    "exit_date": dates[t + hold_days].date().isoformat(),
                    "ticker": ticker,
                    "asset_group": "BOND" if ticker in BONDS else "AGRI",
                    "direction": direction,
                    "hold_days": hold_days,
                    "anom_prob": round(anom_prob, 3),
                    "novelty": round(nov_score, 1),
                    "net_ret_pct": round(net_ret * 100.0, 2),
                    "pnl_inr": round(pnl_inr, 2),
                }
            )

        if took_trade:
            peak_eq = max(peak_eq, equity)
            dd = (peak_eq - equity) / peak_eq * 100.0 if peak_eq > 0 else 0.0
            max_dd = max(max_dd, dd)
            cooldown_until = int(t) + hold_days

    rets = [tr["net_ret_pct"] / 100.0 for tr in trades]
    win_rate = float(np.mean([1.0 if r > 0 else 0.0 for r in rets]) * 100.0) if rets else 0.0
    sharpe = float(np.mean(rets) / np.std(rets) * np.sqrt(52.0)) if len(rets) >= 2 and np.std(rets) > 1e-8 else 0.0
    total_ret = (equity - initial_capital_inr) / initial_capital_inr * 100.0

    # Buy-and-hold equal-weight benchmark over the exact same period for honest comparison
    bh_start = close_arr[idxs[0]]
    bh_end = close_arr[idxs[-1]]
    bh_ret_pct = float(np.mean((bh_end - bh_start) / bh_start) * 100.0)

    return {
        "regime": name,
        "period": f"{start_date} to {end_date}",
        "initial_capital_inr": initial_capital_inr,
        "final_equity_inr": round(equity, 2),
        "net_profit_inr": round(equity - initial_capital_inr, 2),
        "total_return_pct": round(total_ret, 2),
        "buy_and_hold_benchmark_pct": round(bh_ret_pct, 2),
        "num_trades": len(trades),
        "win_rate_pct": round(win_rate, 1),
        "sharpe_ratio": round(sharpe, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "bonds_breakdown": {"trades": bond_trades, "pnl_inr": round(bond_pnl_inr, 2)},
        "agri_breakdown": {"trades": agri_trades, "pnl_inr": round(agri_pnl_inr, 2)},
        "sample_trades": trades[:10],
    }


def main() -> None:
    print("Fetching real historical Bonds + Agriculture + FRED macro data (2007-2023)...")
    close_df, vol_df, macro_df = fetch_historical_panel()
    print(f"Loaded {len(close_df)} trading days across {list(close_df.columns)}")

    dates = close_df.index
    train_mask = (dates >= pd.Timestamp("2013-01-01")) & (dates <= pd.Timestamp("2019-12-31"))
    train_idxs = np.where(train_mask)[0]

    news_mat, mkt_mat, _ = build_feature_matrices(close_df, vol_df, macro_df, train_mask)
    tr_win = make_windows(news_mat, mkt_mat, close_df.values, int(train_idxs[0]), int(train_idxs[-1]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training RVQ + NCM strictly on 2013-2019 ({len(tr_win['news'])} windows) on {device}...")
    rvq, ncm, tr_l1, tr_fwd5, nov_thresh = train_models_on_train_period(tr_win, device)

    res_2008 = evaluate_blind_regime(
        "2008-2009 Global Financial & Food Crisis (UNTRAINED)",
        rvq, ncm, tr_l1, tr_fwd5, nov_thresh,
        news_mat, mkt_mat, close_df, "2008-01-01", "2009-06-30", device,
    )
    res_2020 = evaluate_blind_regime(
        "2020-2022 COVID & Ukraine Grain/Bond Shock (UNTRAINED)",
        rvq, ncm, tr_l1, tr_fwd5, nov_thresh,
        news_mat, mkt_mat, close_df, "2020-01-01", "2022-12-31", device,
    )

    out = {"train_period": "2013-01-01 to 2019-12-31", "results": [res_2008, res_2020]}
    RESULTS_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    for r in out["results"]:
        print("\n" + "=" * 72)
        print(f"REGIME: {r['regime']}")
        print(f"Start: ₹{r['initial_capital_inr']:,.0f} -> End: ₹{r['final_equity_inr']:,.2f} (Net: ₹{r['net_profit_inr']:+,.2f} | {r['total_return_pct']:+.2f}%)")
        print(f"Equal-Weight Buy&Hold Benchmark: {r['buy_and_hold_benchmark_pct']:+.2f}%")
        print(f"Trades: {r['num_trades']} | Win Rate: {r['win_rate_pct']}% | Sharpe: {r['sharpe_ratio']} | MaxDD: {r['max_drawdown_pct']}%")
        print(f"  Bonds ({r['bonds_breakdown']['trades']} trades): ₹{r['bonds_breakdown']['pnl_inr']:+,.2f}")
        print(f"  Agri  ({r['agri_breakdown']['trades']} trades): ₹{r['agri_breakdown']['pnl_inr']:+,.2f}")
        print("First 5 Autonomous NCM Trades:")
        for tr in r["sample_trades"][:5]:
            print(f"  {tr['entry_date']} -> {tr['exit_date']} | {tr['direction']:5s} {tr['ticker']:5s} ({tr['asset_group']}) | Net {tr['net_ret_pct']:+6.2f}% | ₹{tr['pnl_inr']:+8.2f}")


if __name__ == "__main__":
    main()
