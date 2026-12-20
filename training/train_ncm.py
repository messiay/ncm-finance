"""Stage 2 Trainer: Coarse-to-Fine Next-Concept Modeling (NCM) Transformer.

Uses gradient checkpointing, FP16 AMP, cosine LR schedule, and logs Level-1 shock recall
and lead-time MAE to DuckDB while saving the best checkpoint to checkpoints/ncm_best.pt.
"""
from __future__ import annotations

import argparse
import uuid
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from data_pipeline.schema import DEFAULT_DB_PATH, get_connection, init_db
from models.ncm_generator import CoarseToFineNCM, NCMConfig

CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"


def load_concept_sequences(
    db_path: Path | str = DEFAULT_DB_PATH,
    context_days: int = 30,
    horizon_days: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load 30-day concept histories and next 3-to-5-day target concept hierarchies from DuckDB."""
    con = get_connection(db_path, read_only=True)
    try:
        rows = con.execute(
            """
            SELECT window_end_date, l1_code, l2_codes, l3_codes, l4_codes,
                   shock_severity, forward_5d_return, peak_lag_days
            FROM concept_codes
            WHERE asset_group = 'GLOBAL'
            ORDER BY window_end_date ASC
            """
        ).fetchall()
    finally:
        con.close()

    if len(rows) < 6:
        raise ValueError(f"Need at least 6 concept_codes rows in DuckDB (found {len(rows)}). Run train_rvq.py first.")

    flat_all = []
    anom_all = []
    lag_all = []
    for r in rows:
        flat = [int(r[1])] + [int(x) for x in r[2]] + [int(x) for x in r[3]] + [int(x) for x in r[4]]
        flat_all.append(flat)
        sev = float(r[5] or 0.0)
        fwd = abs(float(r[6] or 0.0))
        anom_all.append(1 if (sev >= 0.8 or fwd >= 0.03) else 0)
        lag_all.append(int(r[7] or 4))

    flat_arr = np.asarray(flat_all, dtype=np.int64)
    # Pad left with earliest state if total history < context_days + horizon_days (e.g. 30-day sample slice)
    min_needed = context_days + horizon_days + 2
    if len(flat_arr) < min_needed:
        pad_n = min_needed - len(flat_arr)
        flat_arr = np.concatenate([np.repeat(flat_arr[:1], pad_n, axis=0), flat_arr], axis=0)
        anom_all = [anom_all[0]] * pad_n + anom_all
        lag_all = [lag_all[0]] * pad_n + lag_all

    X_hist, Y_tgt, Y_anom, Y_lag = [], [], [], []
    for t in range(context_days, len(flat_arr) - horizon_days):
        X_hist.append(flat_arr[t - context_days : t])
        Y_tgt.append(flat_arr[t + horizon_days])
        Y_anom.append(anom_all[t])
        Y_lag.append(lag_all[t])

    return (
        np.asarray(X_hist, dtype=np.int64),
        np.asarray(Y_tgt, dtype=np.int64),
        np.asarray(Y_anom, dtype=np.int64),
        np.asarray(Y_lag, dtype=np.float32),
    )


def train_ncm(
    epochs: int = 6,
    batch_size: int = 4,
    lr: float = 3e-4,
    preset: str = "laptop-4gb",
    db_path: Path | str = DEFAULT_DB_PATH,
    smoke: bool = False,
) -> dict[str, float]:
    init_db(db_path)
    cfg = NCMConfig.from_preset(preset)
    X_hist, Y_tgt, Y_anom, Y_lag = load_concept_sequences(db_path=db_path, context_days=cfg.context_days)

    n_total = len(X_hist)
    split = max(1, int(n_total * 0.8))
    train_ds = TensorDataset(
        torch.from_numpy(X_hist[:split]),
        torch.from_numpy(Y_tgt[:split]),
        torch.from_numpy(Y_anom[:split]),
        torch.from_numpy(Y_lag[:split]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_hist[split:]),
        torch.from_numpy(Y_tgt[split:]),
        torch.from_numpy(Y_anom[split:]),
        torch.from_numpy(Y_lag[split:]),
    )

    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, max(1, len(val_ds))), shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model = CoarseToFineNCM(cfg).to(device)
    print(f"[NCM] Preset={preset} | Params={model.count_parameters()/1e6:.2f}M | Device={device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    run_id = f"ncm_{uuid.uuid4().hex[:8]}"
    con = get_connection(db_path)
    last_metrics = {"train_loss": 0.0, "val_loss": 0.0, "l1_recall": 0.0, "lead_time_mae": 0.0}

    try:
        for epoch in range(1, epochs + 1):
            model.train()
            tr_losses = []
            for bh, bt, ba, bl in train_loader:
                bh, bt, ba, bl = bh.to(device), bt.to(device), ba.to(device), bl.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(bh, bt, anomaly_labels=ba, lead_time_targets=bl)
                    loss = out["loss"]
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                tr_losses.append(float(loss.item()))
                if smoke:
                    break
            scheduler.step()

            model.eval()
            val_losses, l1_hits, lag_maes = [], [], []
            with torch.no_grad():
                for bh, bt, ba, bl in val_loader:
                    bh, bt, ba, bl = bh.to(device), bt.to(device), ba.to(device), bl.to(device)
                    out = model(bh, bt, anomaly_labels=ba, lead_time_targets=bl)
                    val_losses.append(float(out["loss"].item()))
                    # Top-5 Level-1 shock recall
                    top5 = out["logits"][:, 0].topk(k=min(5, cfg.codebook_size), dim=-1).indices
                    hit = (top5 == bt[:, 0:1]).any(dim=-1).float().mean().item()
                    l1_hits.append(hit)
                    lag_maes.append(float(torch.abs(out["lead_time_pred"] - bl).mean().item()))

            tr_loss = float(np.mean(tr_losses))
            val_loss = float(np.mean(val_losses)) if val_losses else tr_loss
            l1_recall = float(np.mean(l1_hits)) if l1_hits else 0.0
            lead_mae = float(np.mean(lag_maes)) if lag_maes else 0.0
            last_metrics = {
                "train_loss": tr_loss,
                "val_loss": val_loss,
                "l1_recall": l1_recall,
                "lead_time_mae": lead_mae,
            }

            con.execute(
                """
                INSERT OR REPLACE INTO training_runs (
                    run_id, stage, epoch, train_loss, val_loss, codebook_perplexity, l1_recall, lead_time_mae
                ) VALUES (?, 'NCM', ?, ?, ?, NULL, ?, ?)
                """,
                [run_id, epoch, tr_loss, val_loss, l1_recall, lead_mae],
            )
            if val_loss <= best_val:
                best_val = val_loss
                torch.save(
                    {"preset": preset, "config": cfg.__dict__, "state_dict": model.state_dict()},
                    CHECKPOINT_DIR / "ncm_best.pt",
                )

            vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if device.type == "cuda" else 0.0
            print(
                f"[NCM] Epoch {epoch}/{epochs} | train={tr_loss:.4f} | val={val_loss:.4f} "
                f"| L1@5={l1_recall:.2f} | lagMAE={lead_mae:.2f}d | peakVRAM={vram_mb:.0f}MB"
            )
    finally:
        con.close()

    return last_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 2 Coarse-to-Fine NCM Transformer.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--preset", type=str, default="laptop-4gb", choices=["tiny", "laptop-4gb", "full-80m"])
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    train_ncm(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        preset=args.preset,
        db_path=args.db,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
