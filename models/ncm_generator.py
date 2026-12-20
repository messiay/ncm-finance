"""Stage 2: Coarse-to-Fine Next-Concept Modeling (NCM) Transformer Generator.

Predicts the next 3-to-5-day concept hierarchy (Level 1 -> Level 4) in parallel per level
conditioned on the past 30 days of historical concept states.
Includes DuckDB cosine-similarity historical analog search for empirical Lead-Time Lag Windows.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from data_pipeline.schema import DEFAULT_DB_PATH, get_connection


@dataclass
class NCMConfig:
    codebook_size: int = 256
    scales: tuple[int, ...] = (1, 2, 4, 7)     # Total 14 concept positions per window
    context_days: int = 30
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    dropout: float = 0.1
    gradient_checkpointing: bool = True

    @property
    def tokens_per_window(self) -> int:
        return sum(self.scales)

    @classmethod
    def from_preset(cls, preset: str = "laptop-4gb") -> "NCMConfig":
        if preset == "full-80m":
            # ~85M params: fits in 4 GB VRAM with FP16 AMP + gradient checkpointing + micro-batch 2
            return cls(d_model=768, n_layers=12, n_heads=12, gradient_checkpointing=True)
        if preset == "tiny":
            return cls(d_model=128, n_layers=2, n_heads=4, gradient_checkpointing=False)
        # Default "laptop-4gb": ~25M params, fast iteration (~1.5 GB VRAM)
        return cls(d_model=512, n_layers=8, n_heads=8, gradient_checkpointing=True)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, int(d_model * 8 / 3), dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + self.drop(attn_out)
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class CoarseToFineNCM(nn.Module):
    """Stage 2 Coarse-to-Fine Next-Concept Transformer."""

    def __init__(self, config: NCMConfig | None = None):
        super().__init__()
        self.config = config or NCMConfig.from_preset("laptop-4gb")
        c = self.config
        self.mask_token_id = c.codebook_size  # Special [MASK] token for parallel level prediction

        # Per-position concept embeddings for target slots and daily context pooling
        self.code_emb = nn.Embedding(c.codebook_size + 1, c.d_model)
        self.slot_emb = nn.Parameter(torch.randn(1, c.tokens_per_window, c.d_model) * 0.02)
        self.day_pos_emb = nn.Parameter(torch.randn(1, c.context_days + c.tokens_per_window, c.d_model) * 0.02)
        self.day_pool_proj = nn.Linear(c.d_model, c.d_model)

        self.blocks = nn.ModuleList([TransformerBlock(c.d_model, c.n_heads, c.dropout) for _ in range(c.n_layers)])
        self.norm_out = RMSNorm(c.d_model)

        # Output heads
        self.code_head = nn.Linear(c.d_model, c.codebook_size)
        self.anomaly_head = nn.Sequential(
            nn.Linear(c.d_model, c.d_model // 2),
            nn.GELU(),
            nn.Linear(c.d_model // 2, 1),
        )
        self.lead_time_head = nn.Sequential(
            nn.Linear(c.d_model, c.d_model // 2),
            nn.GELU(),
            nn.Linear(c.d_model // 2, 1),
        )

        # Precompute level index slices and coarse-to-fine block-causal attention mask
        self.level_slices: list[tuple[int, int]] = []
        cursor = 0
        for s in c.scales:
            self.level_slices.append((cursor, cursor + s))
            cursor += s
        self.register_buffer("level_causal_mask", self._build_level_causal_mask(), persistent=False)

    def _build_level_causal_mask(self) -> torch.Tensor:
        """Build attention mask: history sees history; target level k sees history + levels < k + own level."""
        c = self.config
        n_hist = c.context_days
        n_tgt = c.tokens_per_window
        total = n_hist + n_tgt
        mask = torch.full((total, total), float("-inf"))
        # Historical days attend causally to past historical days
        mask[:n_hist, :n_hist] = torch.triu(torch.full((n_hist, n_hist), float("-inf")), diagonal=1)
        # Target levels attend to all history and all earlier levels + parallel within same level
        for start, end in self.level_slices:
            q_s, q_e = n_hist + start, n_hist + end
            mask[q_s:q_e, :n_hist] = 0.0
            mask[q_s:q_e, n_hist : q_e] = 0.0
        return mask

    def _encode_history(self, history_codes: torch.Tensor) -> torch.Tensor:
        """history_codes: (B, context_days, 14) -> (B, context_days, d_model)."""
        emb = self.code_emb(history_codes)  # (B, T, 14, D)
        pooled = (emb + self.slot_emb.unsqueeze(1)).mean(dim=2)  # (B, T, D)
        return self.day_pool_proj(pooled)

    def _run_backbone(self, x: torch.Tensor) -> torch.Tensor:
        attn_mask = self.level_causal_mask.to(dtype=x.dtype, device=x.device)
        for blk in self.blocks:
            if self.config.gradient_checkpointing and self.training:
                x = checkpoint(blk, x, attn_mask, use_reentrant=False)
            else:
                x = blk(x, attn_mask)
        return self.norm_out(x)

    def forward(
        self,
        history_codes: torch.Tensor,
        target_codes: torch.Tensor,
        anomaly_labels: torch.Tensor | None = None,
        lead_time_targets: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Training forward pass with coarse-to-fine level shifting (teacher forcing)."""
        bsz = history_codes.shape[0]
        n_hist = self.config.context_days
        device = history_codes.device

        hist_tok = self._encode_history(history_codes)  # (B, 30, D)

        # Build shifted target input: Level 1 sees [MASK]; Level k sees ground-truth Level k-1 context
        tgt_in_ids = torch.full((bsz, self.config.tokens_per_window), self.mask_token_id, dtype=torch.long, device=device)
        # Level 1 slot receives [MASK]; Levels 2..4 receive previous levels' ground truth via level-causal attention,
        # while their own slots carry [MASK] queries so predictions are strictly parallel within each level.
        # To expose previous levels' ground truth to subsequent levels, we inject level-1..3 teacher tokens
        # into a clean residual stream: here we pass previous-level shifted embeddings for slots >= level 2.
        tgt_emb = self.code_emb(tgt_in_ids) + self.slot_emb
        for lvl_idx in range(1, len(self.level_slices)):
            prev_s, prev_e = self.level_slices[lvl_idx - 1]
            cur_s, cur_e = self.level_slices[lvl_idx]
            prev_summary = self.code_emb(target_codes[:, prev_s:prev_e]).mean(dim=1, keepdim=True)
            tgt_emb[:, cur_s:cur_e] = tgt_emb[:, cur_s:cur_e] + prev_summary

        seq = torch.cat([hist_tok, tgt_emb], dim=1) + self.day_pos_emb[:, : n_hist + self.config.tokens_per_window]
        hidden = self._run_backbone(seq)
        tgt_hidden = hidden[:, n_hist:]  # (B, 14, D)

        logits = self.code_head(tgt_hidden)  # (B, 14, V)
        l1_hidden = tgt_hidden[:, 0]         # (B, D)
        anomaly_logits = self.anomaly_head(l1_hidden).squeeze(-1)
        lead_time_pred = 1.0 + 6.0 * torch.sigmoid(self.lead_time_head(l1_hidden).squeeze(-1))  # [1, 7] days

        ce_loss = F.cross_entropy(logits.reshape(-1, self.config.codebook_size), target_codes.reshape(-1))
        total_loss = ce_loss
        anom_loss = torch.tensor(0.0, device=device)
        lag_loss = torch.tensor(0.0, device=device)

        if anomaly_labels is not None:
            anom_loss = F.binary_cross_entropy_with_logits(anomaly_logits, anomaly_labels.float())
            total_loss = total_loss + 0.5 * anom_loss
        if lead_time_targets is not None:
            lag_loss = F.l1_loss(lead_time_pred, lead_time_targets.float())
            total_loss = total_loss + 0.25 * lag_loss

        # Novelty score: Level-1 surprisal (NLL) scaled to [0, 100]
        l1_nll = F.cross_entropy(logits[:, 0], target_codes[:, 0], reduction="none")
        novelty_score = torch.clamp(l1_nll / 5.5 * 100.0, 0.0, 100.0)

        return {
            "loss": total_loss,
            "ce_loss": ce_loss,
            "anomaly_loss": anom_loss,
            "lag_loss": lag_loss,
            "logits": logits,
            "anomaly_prob": torch.sigmoid(anomaly_logits),
            "lead_time_pred": lead_time_pred,
            "novelty_score": novelty_score,
        }

    @torch.no_grad()
    def generate_parallel_levels(
        self,
        history_codes: torch.Tensor,
        temperature: float = 0.8,
    ) -> dict[str, Any]:
        """Coarse-to-fine generation in K=4 parallel passes (Level 1 -> Level 4)."""
        self.eval()
        bsz = history_codes.shape[0]
        n_hist = self.config.context_days
        device = history_codes.device

        hist_tok = self._encode_history(history_codes)
        pred_codes = torch.full((bsz, self.config.tokens_per_window), self.mask_token_id, dtype=torch.long, device=device)
        tgt_emb = self.code_emb(pred_codes) + self.slot_emb

        anomaly_prob = None
        lead_time_pred = None
        l1_entropy = None

        for lvl_idx, (cur_s, cur_e) in enumerate(self.level_slices):
            if lvl_idx > 0:
                prev_s, prev_e = self.level_slices[lvl_idx - 1]
                prev_summary = self.code_emb(pred_codes[:, prev_s:prev_e]).mean(dim=1, keepdim=True)
                tgt_emb[:, cur_s:cur_e] = (
                    self.code_emb(torch.full((bsz, cur_e - cur_s), self.mask_token_id, dtype=torch.long, device=device))
                    + self.slot_emb[:, cur_s:cur_e]
                    + prev_summary
                )

            seq = torch.cat([hist_tok, tgt_emb], dim=1) + self.day_pos_emb[:, : n_hist + self.config.tokens_per_window]
            hidden = self._run_backbone(seq)
            tgt_hidden = hidden[:, n_hist:]

            lvl_logits = self.code_head(tgt_hidden[:, cur_s:cur_e])
            if temperature <= 0:
                sampled = lvl_logits.argmax(dim=-1)
            else:
                probs = F.softmax(lvl_logits / temperature, dim=-1)
                sampled = torch.multinomial(probs.reshape(-1, self.config.codebook_size), 1).reshape(bsz, cur_e - cur_s)
            pred_codes[:, cur_s:cur_e] = sampled

            if lvl_idx == 0:
                l1_hidden = tgt_hidden[:, 0]
                anomaly_prob = torch.sigmoid(self.anomaly_head(l1_hidden).squeeze(-1))
                lead_time_pred = 1.0 + 6.0 * torch.sigmoid(self.lead_time_head(l1_hidden).squeeze(-1))
                p1 = F.softmax(lvl_logits[:, 0], dim=-1)
                l1_entropy = -(p1 * torch.log(p1 + 1e-10)).sum(dim=-1)

        novelty_score = torch.clamp((l1_entropy / 5.5) * 100.0, 0.0, 100.0)
        return {
            "predicted_codes": pred_codes,
            "l1_code": pred_codes[:, 0],
            "anomaly_prob": anomaly_prob,
            "lead_time_pred": lead_time_pred,
            "novelty_score": novelty_score,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def find_historical_analogs(
    l1_vector: list[float] | np.ndarray,
    db_path: Path | str = DEFAULT_DB_PATH,
    top_k: int = 5,
    exclude_after_date: str | None = None,
) -> dict[str, Any]:
    """Query DuckDB for Top-K nearest historical Level-1 concept vectors and compute empirical lag windows."""
    vec = [float(x) for x in np.asarray(l1_vector, dtype=np.float32).tolist()]
    con = get_connection(db_path, read_only=True)
    try:
        where_clause = "WHERE l1_vector IS NOT NULL"
        params: list[Any] = [vec]
        if exclude_after_date:
            where_clause += " AND window_end_date < ?"
            params.append(exclude_after_date)
        params.append(top_k)

        rows = con.execute(
            f"""
            SELECT
                window_end_date,
                l1_code,
                list_cosine_similarity(l1_vector, CAST(? AS FLOAT[128])) AS sim,
                forward_5d_return,
                peak_lag_days,
                shock_severity
            FROM concept_codes
            {where_clause}
            ORDER BY sim DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
    except Exception:
        rows = []
    finally:
        con.close()

    if not rows:
        return {
            "analogs": [],
            "lag_window_min": 3,
            "lag_window_max": 5,
            "empirical_avg_return": 0.0,
        }

    analogs = [
        {
            "date": str(r[0]),
            "l1_code": int(r[1]),
            "similarity": round(float(r[2] or 0.0), 4),
            "forward_5d_return": round(float(r[3] or 0.0), 4),
            "peak_lag_days": int(r[4] or 4),
            "shock_severity": round(float(r[5] or 0.0), 3),
        }
        for r in rows
    ]
    lags = [a["peak_lag_days"] for a in analogs]
    lag_min = max(1, int(np.floor(np.percentile(lags, 25))))
    lag_max = max(lag_min + 1, min(7, int(np.ceil(np.percentile(lags, 75)))))
    avg_ret = float(np.mean([a["forward_5d_return"] for a in analogs]))
    return {
        "analogs": analogs,
        "lag_window_min": lag_min,
        "lag_window_max": lag_max,
        "empirical_avg_return": round(avg_ret, 4),
    }
