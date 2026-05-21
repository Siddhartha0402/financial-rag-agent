"""Sentence-transformers embedding wrapper. CPU-only, normalized outputs."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import numpy as np


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=2)
def _load_model(name: str):
    # Lazy import so the module is cheap to import; the first encode() call
    # pays the model-load cost (~1-3s on CPU for MiniLM).
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device="cpu")


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self.model_name = model_name
        self._model = _load_model(model_name)
        self.dim: int = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: Iterable[str], *, batch_size: int = 32) -> np.ndarray:
        """Return float32 [N, dim] with L2-normalized rows (so dot == cosine)."""
        arr = self._model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return arr.astype(np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]
