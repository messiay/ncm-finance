"""Lightweight local sentence embedder (all-MiniLM-L6-v2, 384-d) with deterministic fallback."""
from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

EMBED_DIM = 384
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class LocalEmbedder:
    """Wraps sentence-transformers with graceful offline/CPU fallback."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None):
        self.model_name = model_name
        self._model = None
        self._fallback = False
        self._device = device

    def _load(self) -> None:
        if self._model is not None or self._fallback:
            return
        try:
            import torch
            from sentence_transformers import SentenceTransformer

            dev = self._device
            if dev is None:
                if torch.cuda.is_available():
                    free_mb = torch.cuda.mem_get_info()[0] / (1024 * 1024)
                    dev = "cuda" if free_mb > 900 else "cpu"
                else:
                    dev = "cpu"
            self._model = SentenceTransformer(self.model_name, device=dev)
        except Exception as exc:
            print(f"[Embedder] Falling back to deterministic hashing embeddings ({exc})")
            self._fallback = True

    @staticmethod
    def _hash_embed(texts: Sequence[str]) -> np.ndarray:
        """Deterministic 384-d n-gram projection fallback for offline environments."""
        out = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = text.lower().split()
            if not tokens:
                continue
            for tok in tokens:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:2], "little") % EMBED_DIM
                sign = 1.0 if (digest[2] & 1) else -1.0
                out[i, idx] += sign
            norm = np.linalg.norm(out[i])
            if norm > 1e-8:
                out[i] /= norm
        return out

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)
        self._load()
        if self._fallback or self._model is None:
            return self._hash_embed(texts)
        embs = self._model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(embs, dtype=np.float32)


_GLOBAL_EMBEDDER: LocalEmbedder | None = None


def get_embedder() -> LocalEmbedder:
    global _GLOBAL_EMBEDDER
    if _GLOBAL_EMBEDDER is None:
        _GLOBAL_EMBEDDER = LocalEmbedder()
    return _GLOBAL_EMBEDDER
