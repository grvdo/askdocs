from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Sequence
from importlib import import_module
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

_TOKEN_RE = re.compile(r"[\w#@]+", re.UNICODE)
_BIGRAM_SEP = "\x1f"

FloatArray = NDArray[np.float32]


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: Iterable[str]) -> FloatArray: ...


def l2_normalize(mat: FloatArray) -> FloatArray:
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    result = np.empty_like(mat)
    np.divide(mat, norms, out=result)
    return result


class HashingEmbedder:
    """Embeddings deterministas sin red: hashing de unigramas + bigramas."""

    def __init__(self, dim: int = 384) -> None:
        if dim < 1:
            raise ValueError("La dimensión del hashing debe ser positiva.")
        self.dim = dim
        self.name = f"hashing-{self.dim}"

    def encode(self, texts: Iterable[str]) -> FloatArray:
        texts = list(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = _TOKEN_RE.findall(text.lower())
            feats: dict[str, float] = {}
            for i, tok in enumerate(toks):
                feats[tok] = feats.get(tok, 0.0) + 1.0
                if i + 1 < len(toks):
                    bg = f"{tok}{_BIGRAM_SEP}{toks[i + 1]}"
                    feats[bg] = feats.get(bg, 0.0) + 0.5
            for feat, count in feats.items():
                weight = (1.0 + math.log(count)) if _BIGRAM_SEP not in feat else count
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                idx = h % self.dim
                sign = 1.0 if (h >> 63) & 1 else -1.0
                out[row, idx] += sign * weight
        return l2_normalize(out)


class _FastModel(Protocol):
    def embed(self, texts: Sequence[str], *, batch_size: int = 32) -> Iterable[object]: ...


class _STModel(Protocol):
    def get_sentence_embedding_dimension(self) -> int | None: ...
    def encode(self, texts: Sequence[str], *, show_progress_bar: bool) -> object: ...


class FastEmbedBackend:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        factory = import_module("fastembed").TextEmbedding
        self._model = cast(_FastModel, factory(model_name=model_name))
        self.name = f"fastembed:{model_name}"
        probe = np.asarray(next(iter(self._model.embed(["probe"]))), dtype=np.float32)
        self.dim = int(probe.size)

    def encode(self, texts: Iterable[str]) -> FloatArray:
        items = list(texts)
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(
            np.asarray(list(self._model.embed(items, batch_size=32)), dtype=np.float32)
        )


class STBackend:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        factory = import_module("sentence_transformers").SentenceTransformer
        self._model = cast(_STModel, factory(model_name, device="cpu"))
        self.name = f"st:{model_name}"
        dim = self._model.get_sentence_embedding_dimension()
        if dim is None or dim < 1:
            raise ValueError("El modelo no declara una dimensión válida.")
        self.dim = dim

    def encode(self, texts: Iterable[str]) -> FloatArray:
        items = list(texts)
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(
            np.asarray(self._model.encode(items, show_progress_bar=False), dtype=np.float32)
        )


def get_embedder(choice: str) -> Embedder:
    if choice == "hash":
        return HashingEmbedder()
    if match := re.fullmatch(r"hashing-([1-9][0-9]*)", choice):
        return HashingEmbedder(int(match[1]))
    backend, _, model = choice.partition(":")
    if backend not in {"fastembed", "st"}:
        raise ValueError(f"Backend desconocido: {choice!r}. Usa hash, fastembed o st.")
    factory = FastEmbedBackend if backend == "fastembed" else STBackend
    try:
        return factory(model) if model else factory()
    except Exception as exc:
        raise RuntimeError(
            f"No se pudo iniciar {backend}. Instala con pip install '.[{backend}]' "
            f"y verifica que el modelo esté disponible: {exc}"
        ) from exc
