from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .chunker import Chunk
from .embeddings import Embedder, FloatArray

RRF_K = 60
_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.casefold())


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk: Chunk
    score: float
    dense_rank: int | None
    sparse_rank: int | None


def _ranks(scores: FloatArray, threshold: float) -> dict[int, int]:
    order = np.argsort(-scores, kind="stable")
    return {int(i): rank for rank, i in enumerate(order, 1) if scores[i] > threshold}


class BM25:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.terms = [Counter(tokenize(chunk.text)) for chunk in chunks]
        lengths = [sum(counts.values()) for counts in self.terms]
        n = len(chunks)
        avg = sum(lengths) / n if n else 0.0
        self.norm = [1.5 * (0.25 + 0.75 * length / avg) if avg else 1.5 for length in lengths]
        freq = Counter(term for counts in self.terms for term in counts)
        # Positive IDF keeps exact matches visible even in a one-document corpus.
        self.idf = {term: math.log1p((n - df + 0.5) / (df + 0.5)) for term, df in freq.items()}

    def scores(self, terms: set[str]) -> FloatArray:
        weights = [(term, self.idf[term]) for term in terms if term in self.idf]
        weights.sort()
        return np.asarray(
            [
                sum(weight * 2.5 * counts[term] / (counts[term] + norm) for term, weight in weights)
                for counts, norm in zip(self.terms, self.norm, strict=True)
            ],
            dtype=np.float32,
        )


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embeddings: FloatArray, embedder: Embedder) -> None:
        if embeddings.shape != (len(chunks), embedder.dim):
            raise ValueError("Los vectores no coinciden con el índice. Reindexa.")
        self.chunks = chunks
        self.embeddings = embeddings
        self.embedder = embedder
        self._bm25 = BM25(chunks)

    def dense_scores(self, query: str) -> FloatArray:
        matrix = self.embedder.encode([query])
        if matrix.shape != (1, self.embeddings.shape[1]):
            raise RuntimeError("La dimensión del backend no coincide. Reindexa.")
        return np.asarray(self.embeddings @ matrix[0], dtype=np.float32)

    def sparse_scores(self, query: str) -> FloatArray:
        return self._bm25.scores(set(tokenize(query)))

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        if top_k < 1 or not query.strip():
            raise ValueError("La consulta no puede estar vacía y top_k debe ser positivo.")
        if not self.chunks:
            return []
        dense = _ranks(self.dense_scores(query), 1e-6)
        sparse = _ranks(self.sparse_scores(query), 0.0)
        fused: dict[int, float] = {}
        for ranking in (dense, sparse):
            for i, rank in ranking.items():
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)
        ordered = sorted(fused, key=lambda i: (-fused[i], i))[:top_k]
        return [SearchHit(self.chunks[i], fused[i], dense.get(i), sparse.get(i)) for i in ordered]
