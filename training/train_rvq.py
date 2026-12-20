"""Stage 1 Trainer: Multiscale RVQ Market-Event Tokenizer.

Trains on NVIDIA GPU with FP16 AMP, cosine LR schedule, EMA codebook updates,
dead-code reset, DuckDB metric logging, checkpointing, and concept code export.
"""
from __future__ import annotations

import argparse
import uuid
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from data_pipeline.schema import DEFAULT_DB_PATH, get_connection, init_db
from models.rvq_tokenizer import MultiscaleRVQTokenizer, RVQConfig
from training.prepare_dataset import DATASET_CACHE, save_prepared_dataset

CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"


def export_concept_codes_to_db(
    model: MultiscaleRVQTokenizer,
    news_w: np.ndarray,
    mkt_w: np.ndarray,
    window_dates: np.ndarray,
    fwd_returns: np.ndarray,
    peak_lags: np.ndarray,
    severities: np.ndarray,
    db_path: Path | str = DEFAULT_DB_PATH,
    device: torch.device | str = "cpu",
) -> int:
    """Encode all historical windows and persist Level 1..4 codes + l1_vector into DuckDB."""
    model.eval()
    con = get_connection(db_path)
    written = 0
    try:
        with torch.no_grad():
            n_t = torch.from_numpy(news_w).to(device)
            m_t = torch.from_numpy(mkt_w).to(device)
            out = model.tokenize(n_t, m_t)
            codes = [c.cpu().numpy() for c in out["codes"]]
            l1_vecs = out["l1_vector"].cpu().numpy()

            # Compute novelty relative to centroid of L1 vectors
            centroid = l1_vecs.mean(axis=0, keepdims=True)
            dists = np.linalg.norm(l1_vecs - centroid, axis=1)
            max_d = float(dists.max()) if dists.max() > 1e-6 else 1.0
            novelties = np.clip((dists / max_d) * 100.0, 0.0, 100.0)

            for i in range(len(window_dates)):
                con.execute(
                    """
                    INSERT OR REPLACE INTO concept_codes (
                        window_end_date, asset_group, l1_code, l2_codes, l3_codes, l4_codes,
                        l1_vector, novelty_score, shock_severity, forward_5d_return, peak_lag_days
                    ) VALUES (?, 'GLOBAL', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        str(window_dates[i]),
                        int(codes[0][i, 0]),
                        [int(x) for x in codes[1][i].tolist()],
                        [int(x) for x in codes[2][i].tolist()],
                        [int(x) for x in codes[3][i].tolist()],
                        l1_vecs[i].astype(np.float32).tolist(),
                        float(novelties[i]),
                        float(severities[i]),
                        float(fwd_returns[i]),
                        int(peak_lags[i]),
                    ],
                )
                written += 1
    finally:
        con.close()
    return written


def train_rvq(
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 1e-3,
    db_path: Path | str = DEFAULT_DB_PATH,
    dataset_path: Path | str = DATASET_CACHE,
    smoke: bool = False,
) -> dict[str, float]:
    init_db(db_path)
    ds_path = Path(dataset_path)
    if not ds_path.exists():
        save_prepared_dataset(db_path=db_path, out_path=ds_path)

    data = np.load(ds_path, allow_pickle=True)
    news_w = data["news_windows"]
    mkt_w = data["market_windows"]
    n_total = len(news_w)
    if n_total < 4:
        raise ValueError(f"Not enough windows ({n_total}) to train RVQ. Ingest more days first.")

    split = max(1, int(n_total * 0.8))
    train_ds = TensorDataset(torch.from_numpy(news_w[:split]), torch.from_numpy(mkt_w[:split]))
    val_ds = TensorDataset(torch.from_numpy(news_w[split:]), torch.from_numpy(mkt_w[split:]))

    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, max(1, len(val_ds))), shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    cfg = RVQConfig(news_dim=news_w.shape[-1], market_dim=mkt_w.shape[-1])
    model = MultiscaleRVQTokenizer(cfg).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    run_id = f"rvq_{uuid.uuid4().hex[:8]}"
    con = get_connection(db_path)
    last_metrics = {"train_loss": 0.0, "val_loss": 0.0, "perplexity": 0.0}

    try:
        for epoch in range(1, epochs + 1):
            model.train()
            tr_losses, tr_ppls = [], []
            for b_news, b_mkt in train_loader:
                b_news, b_mkt = b_news.to(device), b_mkt.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(b_news, b_mkt)
                    loss = out["loss"]
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                tr_losses.append(float(loss.item()))
                tr_ppls.append(out["mean_perplexity"])
                if smoke:
                    break
            scheduler.step()

            model.eval()
            val_losses = []
            with torch.no_grad():
                for b_news, b_mkt in val_loader:
                    b_news, b_mkt = b_news.to(device), b_mkt.to(device)
                    out = model(b_news, b_mkt)
                    val_losses.append(float(out["loss"].item()))

            tr_loss = float(np.mean(tr_losses))
            val_loss = float(np.mean(val_losses)) if val_losses else tr_loss
            ppl = float(np.mean(tr_ppls))
            last_metrics = {"train_loss": tr_loss, "val_loss": val_loss, "perplexity": ppl}

            con.execute(
                """
                INSERT OR REPLACE INTO training_runs (
                    run_id, stage, epoch, train_loss, val_loss, codebook_perplexity, l1_recall, lead_time_mae
                ) VALUES (?, 'RVQ', ?, ?, ?, ?, NULL, NULL)
                """,
                [run_id, epoch, tr_loss, val_loss, ppl],
            )
            if val_loss <= best_val:
                best_val = val_loss
                torch.save({"config": cfg.__dict__, "state_dict": model.state_dict()}, CHECKPOINT_DIR / "rvq_best.pt")
            print(f"[RVQ] Epoch {epoch}/{epochs} | train={tr_loss:.4f} | val={val_loss:.4f} | ppl={ppl:.2f} | dev={device}")
    finally:
        con.close()

    exported = export_concept_codes_to_db(
        model,
        news_w,
        mkt_w,
        data["window_dates"],
        data["fwd_returns"],
        data["peak_lags"],
        data["severities"],
        db_path=db_path,
        device=device,
    )
    print(f"[RVQ] Exported {exported} concept_codes windows to DuckDB.")
    return last_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 Multiscale RVQ Tokenizer.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH))
    parser.add_argument("--smoke", action="store_true", help="Fast smoke-test mode (1 step/epoch)")
    args = parser.parse_args()
    train_rvq(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, db_path=args.db, smoke=args.smoke)


if __name__ == "__main__":
    main()
