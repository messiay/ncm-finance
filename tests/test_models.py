"""Unit tests for Stage 1 Multiscale RVQ Tokenizer & Stage 2 Coarse-to-Fine NCM Generator."""
from __future__ import annotations

import torch

from models.ncm_generator import CoarseToFineNCM, NCMConfig
from models.rvq_tokenizer import MultiscaleRVQTokenizer, RVQConfig


def test_rvq_tokenizer_shapes_and_dead_code_reset():
    cfg = RVQConfig(news_dim=387, market_dim=40, window_len=7, latent_dim=128, codebook_size=64, dead_code_threshold=0.999)
    model = MultiscaleRVQTokenizer(cfg)
    model.train()

    news = torch.randn(4, 7, 387)
    mkt = torch.randn(4, 7, 40)
    out = model(news, mkt)

    assert out["loss"].ndim == 0
    assert out["l1_vector"].shape == (4, 128)
    assert out["flat_codes"].shape == (4, 14)
    assert [c.shape for c in out["codes"]] == [(4, 1), (4, 2), (4, 4), (4, 7)]
    assert out["mean_perplexity"] >= 1.0
    assert out["dead_resets"] >= 0

    out["loss"].backward()
    assert any(p.grad is not None for p in model.parameters())


def test_ncm_generator_forward_and_parallel_decoding():
    cfg = NCMConfig.from_preset("tiny")
    model = CoarseToFineNCM(cfg)
    model.train()

    hist = torch.randint(0, cfg.codebook_size, (2, cfg.context_days, 14))
    tgt = torch.randint(0, cfg.codebook_size, (2, 14))
    anom = torch.tensor([0, 1])
    lags = torch.tensor([3.0, 5.0])

    out = model(hist, tgt, anomaly_labels=anom, lead_time_targets=lags)
    assert out["logits"].shape == (2, 14, cfg.codebook_size)
    assert out["anomaly_prob"].shape == (2,)
    assert out["novelty_score"].shape == (2,)
    out["loss"].backward()

    gen = model.generate_parallel_levels(hist, temperature=0.5)
    assert gen["predicted_codes"].shape == (2, 14)
    assert gen["l1_code"].shape == (2,)
    assert (gen["anomaly_prob"] >= 0.0).all() and (gen["anomaly_prob"] <= 1.0).all()
