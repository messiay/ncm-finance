"""Stage 1: Multiscale Residual Vector-Quantized (RVQ) Market-Event Tokenizer.

Adapted from Hazy Research's Next-Concept Modeling (NCM) two-stage coarse-to-fine paradigm.
Compresses rolling 7-day synchronized multimodal windows (news embeddings + quantitative market features)
into K=4 hierarchical discrete codebooks with EMA updates and dead-code expiration/reset.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RVQConfig:
    news_dim: int = 387          # 384-d MiniLM embedding + 3 scalar shock features (tone, goldstein, intensity)
    market_dim: int = 40         # Normalized cross-asset market & macro features
    window_len: int = 7          # Rolling 7-day synchronized window
    latent_dim: int = 128        # Latent concept vector dimension (stored as FLOAT[128] in DuckDB)
    codebook_size: int = 256     # Discrete vocabulary per RVQ level
    scales: tuple[int, ...] = (1, 2, 4, 7)  # K=4 coarse-to-fine temporal scales
    ema_decay: float = 0.99
    commitment_weight: float = 0.25
    dead_code_threshold: float = 1.0


class EMAVectorQuantizer(nn.Module):
    """Vector Quantizer with EMA codebook updates and dead-code expiration/reset."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        decay: float = 0.99,
        eps: float = 1e-5,
        dead_code_threshold: float = 1.0,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.decay = decay
        self.eps = eps
        self.dead_code_threshold = dead_code_threshold

        embed = torch.randn(num_embeddings, embedding_dim) * 0.1
        self.register_buffer("embed", embed)
        self.register_buffer("cluster_size", torch.ones(num_embeddings))
        self.register_buffer("embed_avg", embed.clone())

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, int]:
        """Quantize z: (B, L, D) -> (z_q_st, indices, commit_loss, perplexity, dead_reset_count)."""
        orig_shape = z.shape
        flat_z = z.reshape(-1, self.embedding_dim).float()

        # Squared Euclidean distance: ||z - e||^2 = ||z||^2 + ||e||^2 - 2 z.e
        z_sq = (flat_z ** 2).sum(dim=1, keepdim=True)
        e_sq = (self.embed ** 2).sum(dim=1).unsqueeze(0)
        dists = z_sq + e_sq - 2.0 * flat_z @ self.embed.t()

        indices = torch.argmin(dists, dim=1)
        encodings = F.one_hot(indices, self.num_embeddings).float()
        quantized = F.embedding(indices, self.embed)

        dead_reset_count = 0
        if self.training:
            with torch.no_grad():
                batch_counts = encodings.sum(dim=0)
                batch_sum = encodings.t() @ flat_z

                self.cluster_size.mul_(self.decay).add_(batch_counts, alpha=1.0 - self.decay)
                self.embed_avg.mul_(self.decay).add_(batch_sum, alpha=1.0 - self.decay)

                # Laplace smoothing to prevent division by zero
                n = self.cluster_size.sum()
                smoothed = (self.cluster_size + self.eps) / (n + self.num_embeddings * self.eps) * n
                self.embed.copy_(self.embed_avg / smoothed.unsqueeze(1))

                # Dead-code expiration & reset: prevents codebook collapse on rare black-swan shocks
                dead_mask = self.cluster_size < self.dead_code_threshold
                dead_reset_count = int(dead_mask.sum().item())
                if dead_reset_count > 0 and flat_z.shape[0] > 0:
                    rand_idx = torch.randint(0, flat_z.shape[0], (dead_reset_count,), device=flat_z.device)
                    replacements = flat_z[rand_idx] + torch.randn_like(flat_z[rand_idx]) * 0.01
                    self.embed[dead_mask] = replacements
                    self.embed_avg[dead_mask] = replacements * self.dead_code_threshold
                    self.cluster_size[dead_mask] = self.dead_code_threshold

        commit_loss = F.mse_loss(flat_z, quantized.detach())
        # Straight-through estimator
        z_q = flat_z + (quantized - flat_z).detach()
        z_q = z_q.reshape(orig_shape).to(z.dtype)
        indices = indices.reshape(orig_shape[:-1])

        # Codebook perplexity
        avg_probs = encodings.mean(dim=0)
        perplexity = float(torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10))).item())

        return z_q, indices, commit_loss, perplexity, dead_reset_count


class MultiscaleRVQTokenizer(nn.Module):
    """Stage 1 Multimodal Market-Event RVQ Tokenizer (K=4 hierarchical codebooks)."""

    def __init__(self, config: RVQConfig | None = None):
        super().__init__()
        self.config = config or RVQConfig()
        c = self.config

        # Modality encoders
        self.news_proj = nn.Sequential(
            nn.Linear(c.news_dim, c.latent_dim),
            nn.LayerNorm(c.latent_dim),
            nn.GELU(),
        )
        self.market_proj = nn.Sequential(
            nn.Linear(c.market_dim, c.latent_dim),
            nn.LayerNorm(c.latent_dim),
            nn.GELU(),
        )

        # Cross-modal fusion + temporal encoder
        self.fusion = nn.Sequential(
            nn.Linear(c.latent_dim * 2, c.latent_dim),
            nn.LayerNorm(c.latent_dim),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=c.latent_dim,
            nhead=4,
            dim_feedforward=c.latent_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # K=4 hierarchical residual vector quantizers
        self.quantizers = nn.ModuleList(
            [
                EMAVectorQuantizer(
                    num_embeddings=c.codebook_size,
                    embedding_dim=c.latent_dim,
                    decay=c.ema_decay,
                    dead_code_threshold=c.dead_code_threshold,
                )
                for _ in c.scales
            ]
        )

        # Multimodal decoders
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=c.latent_dim,
            nhead=4,
            dim_feedforward=c.latent_dim * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_decoder = nn.TransformerEncoder(decoder_layer, num_layers=2)
        self.news_head = nn.Linear(c.latent_dim, c.news_dim)
        self.market_head = nn.Linear(c.latent_dim, c.market_dim)

    def encode_latent(self, news_feats: torch.Tensor, market_feats: torch.Tensor) -> torch.Tensor:
        h_news = self.news_proj(news_feats)
        h_mkt = self.market_proj(market_feats)
        h = self.fusion(torch.cat([h_news, h_mkt], dim=-1))
        return self.temporal_encoder(h)

    @staticmethod
    def _downsample(x: torch.Tensor, target_len: int) -> torch.Tensor:
        # x: (B, T, D) -> (B, target_len, D)
        if x.shape[1] == target_len:
            return x
        return F.adaptive_avg_pool1d(x.transpose(1, 2), target_len).transpose(1, 2)

    @staticmethod
    def _upsample(x: torch.Tensor, target_len: int) -> torch.Tensor:
        if x.shape[1] == target_len:
            return x
        if x.shape[1] == 1:
            return x.expand(-1, target_len, -1)
        return F.interpolate(x.transpose(1, 2), size=target_len, mode="linear", align_corners=False).transpose(1, 2)

    def forward(self, news_feats: torch.Tensor, market_feats: torch.Tensor) -> dict[str, Any]:
        z = self.encode_latent(news_feats, market_feats)  # (B, 7, D)
        seq_len = z.shape[1]

        residual = z
        z_q_total = torch.zeros_like(z)
        all_codes: list[torch.Tensor] = []
        perplexities: list[float] = []
        total_commit_loss = torch.tensor(0.0, device=z.device, dtype=z.dtype)
        total_dead_resets = 0
        l1_vector = None

        for level_idx, (scale_len, vq) in enumerate(zip(self.config.scales, self.quantizers)):
            down = self._downsample(residual, scale_len)
            q_level, codes, commit_loss, ppl, dead_resets = vq(down)
            if level_idx == 0:
                l1_vector = q_level.squeeze(1)  # (B, D) coarse macro shock fingerprint
            up = self._upsample(q_level, seq_len)
            z_q_total = z_q_total + up
            residual = residual - up.detach()

            all_codes.append(codes)
            perplexities.append(ppl)
            total_commit_loss = total_commit_loss + commit_loss
            total_dead_resets += dead_resets

        decoded = self.temporal_decoder(z_q_total)
        pred_news = self.news_head(decoded)
        pred_market = self.market_head(decoded)

        news_mse = F.mse_loss(pred_news, news_feats)
        mkt_mse = F.mse_loss(pred_market, market_feats)
        recon_loss = news_mse + mkt_mse
        loss = recon_loss + self.config.commitment_weight * total_commit_loss

        return {
            "loss": loss,
            "recon_loss": recon_loss,
            "commit_loss": total_commit_loss,
            "codes": all_codes,                  # list of 4 tensors: (B,1), (B,2), (B,4), (B,7)
            "flat_codes": torch.cat(all_codes, dim=1),  # (B, 14)
            "l1_vector": l1_vector,              # (B, 128)
            "perplexities": perplexities,
            "mean_perplexity": float(sum(perplexities) / len(perplexities)),
            "dead_resets": total_dead_resets,
        }

    @torch.no_grad()
    def tokenize(self, news_feats: torch.Tensor, market_feats: torch.Tensor) -> dict[str, Any]:
        self.eval()
        return self.forward(news_feats, market_feats)
