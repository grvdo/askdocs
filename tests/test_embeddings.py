import sys
from collections.abc import Sequence
from types import SimpleNamespace

import numpy as np
import pytest

from askdocs.embeddings import get_embedder


class FastModel:
    def __init__(self, *, model_name: str) -> None:
        assert model_name == "test-model"

    def embed(self, texts: Sequence[str], *, batch_size: int = 32) -> list[list[float]]:
        assert batch_size == 32
        return [[3.0, 4.0] for _ in texts]


class STModel:
    def __init__(self, model: str, *, device: str) -> None:
        assert model == "test-model" and device == "cpu"

    def get_sentence_embedding_dimension(self) -> int:
        return 2

    def encode(self, texts: Sequence[str], *, show_progress_bar: bool) -> list[list[float]]:
        assert not show_progress_bar
        return [[3.0, 4.0] for _ in texts]


@pytest.mark.parametrize("backend", ["fastembed", "st"])
def test_neural_adapter_with_fake_model(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=FastModel))
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=STModel)
    )
    embedder = get_embedder(f"{backend}:test-model")
    assert embedder.name == f"{backend}:test-model"
    assert embedder.dim == 2
    assert embedder.encode([]).shape == (0, 2)
    np.testing.assert_allclose(embedder.encode(["uno", "dos"]), [[0.6, 0.8], [0.6, 0.8]])
