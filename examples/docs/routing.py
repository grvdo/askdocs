"""Fusión de rankings para la búsqueda híbrida de askdocs.

Implementa Reciprocal Rank Fusion (RRF) y utilidades de similitud coseno
usadas por el retriever. Todos los cálculos son locales (numpy).
"""

import numpy as np

RRF_K = 60


def fuse_ranks(rankings, k=RRF_K):
    """Fusiona listas de ranking con RRF: score(d) = Σ 1/(k + rank_i(d)).

    ``rankings`` es un iterable de listas de ids ordenados de mejor a peor.
    Devuelve una lista de ``(id, score)`` ordenada desc por score.
    """
    fused = {}
    for ranking in rankings:
        for pos, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + pos)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


def cosine_scores(matrix, query):
    """Similitud coseno entre ``query`` (vector 1d) y cada fila de ``matrix``."""
    m = np.asarray(matrix, dtype=np.float32)
    q = np.asarray(query, dtype=np.float32)
    m_norm = np.linalg.norm(m, axis=1, keepdims=True)
    m_norm[m_norm == 0] = 1.0
    q_norm = np.linalg.norm(q)
    if q_norm == 0:
        return np.zeros(m.shape[0], dtype=np.float32)
    return (m / m_norm) @ (q / q_norm)


class ScoreNormalizer:
    """Normaliza scores dispersos (BM25) al rango [0, 1] con min-max."""

    def __init__(self):
        self._lo = 0.0
        self._hi = 1.0

    def fit(self, scores):
        arr = np.asarray(scores, dtype=np.float32)
        self._lo = float(arr.min()) if arr.size else 0.0
        self._hi = float(arr.max()) if arr.size else 1.0
        if self._hi <= self._lo:
            self._hi = self._lo + 1.0
        return self

    def transform(self, scores):
        arr = np.asarray(scores, dtype=np.float32)
        return (arr - self._lo) / (self._hi - self._lo)
