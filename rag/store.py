"""Retriever interface + NumpyStore (cosine, in-memory + on-disk)."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .embeddings import DEFAULT_MODEL
from .ingest import Chunk


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float  # cosine similarity in [-1, 1]


class Retriever(ABC):
    """Pluggable retriever surface — swap NumpyStore for PineconeStore later."""

    @abstractmethod
    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None: ...

    @abstractmethod
    def search(self, query_embedding: np.ndarray, k: int = 5) -> list[SearchHit]: ...

    @abstractmethod
    def list_documents(self) -> list[dict]: ...

    @abstractmethod
    def count(self) -> int: ...


class NumpyStore(Retriever):
    """Cosine-similarity vector store backed by a single numpy matrix.

    Persistence layout under `root/`:
        embeddings.npy  — float32 [N, dim], L2-normalized rows
        chunks.jsonl    — one Chunk per line
        meta.json       — {"model": ..., "dim": ...}
    """

    EMB_FILE = "embeddings.npy"
    CHUNKS_FILE = "chunks.jsonl"
    META_FILE = "meta.json"

    def __init__(self, root: str | Path, *, model_name: str = DEFAULT_MODEL) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._chunks: list[Chunk] = []
        self._embeddings: np.ndarray | None = None
        self._model_name = model_name
        self._dim: int | None = None
        if self._has_persisted():
            self._load()

    # ---- Retriever interface ------------------------------------------------

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        if embeddings.shape[0] != len(chunks):
            raise ValueError("chunks/embeddings length mismatch")
        if self._dim is None:
            self._dim = int(embeddings.shape[1])
        elif embeddings.shape[1] != self._dim:
            raise ValueError(
                f"embedding dim mismatch: {embeddings.shape[1]} != {self._dim}"
            )

        emb = embeddings.astype(np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        emb = emb / norms

        existing_ids = {c.id for c in self._chunks}
        new_chunks: list[Chunk] = []
        keep_rows: list[int] = []
        for i, c in enumerate(chunks):
            if c.id in existing_ids:
                continue  # idempotent re-ingest: skip duplicates
            new_chunks.append(c)
            keep_rows.append(i)
        if not new_chunks:
            return
        emb = emb[keep_rows]

        if self._embeddings is None:
            self._embeddings = emb
        else:
            self._embeddings = np.vstack([self._embeddings, emb])
        self._chunks.extend(new_chunks)
        self._persist()

    def search(self, query_embedding: np.ndarray, k: int = 5) -> list[SearchHit]:
        if self._embeddings is None or not self._chunks:
            return []
        q = query_embedding.astype(np.float32).reshape(-1)
        n = np.linalg.norm(q)
        if n > 0:
            q = q / n
        scores = self._embeddings @ q
        k = min(k, len(self._chunks))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [SearchHit(chunk=self._chunks[i], score=float(scores[i])) for i in top_idx]

    def list_documents(self) -> list[dict]:
        per_doc: dict[str, dict] = {}
        for c in self._chunks:
            d = per_doc.setdefault(
                c.doc_id,
                {"doc_id": c.doc_id, "path": c.doc_path, "chunks": 0, "pages": set()},
            )
            d["chunks"] += 1
            d["pages"].add(c.page)
        out = []
        for d in per_doc.values():
            d["pages"] = sorted(d["pages"])
            out.append(d)
        return out

    def count(self) -> int:
        return len(self._chunks)

    # ---- Persistence --------------------------------------------------------

    def _has_persisted(self) -> bool:
        return (self.root / self.EMB_FILE).exists() and (self.root / self.CHUNKS_FILE).exists()

    def _persist(self) -> None:
        np.save(self.root / self.EMB_FILE, self._embeddings)
        with (self.root / self.CHUNKS_FILE).open("w", encoding="utf-8") as f:
            for c in self._chunks:
                f.write(json.dumps(asdict(c)) + "\n")
        (self.root / self.META_FILE).write_text(
            json.dumps({"model": self._model_name, "dim": self._dim}, indent=2),
            encoding="utf-8",
        )

    def _load(self) -> None:
        self._embeddings = np.load(self.root / self.EMB_FILE)
        with (self.root / self.CHUNKS_FILE).open("r", encoding="utf-8") as f:
            self._chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
        meta_path = self.root / self.META_FILE
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self._dim = meta.get("dim")
            self._model_name = meta.get("model", self._model_name)
