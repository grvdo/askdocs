import numpy as np

from askdocs.chunker import Chunk
from askdocs.embeddings import HashingEmbedder
from askdocs.index_store import load_index, save_index
from askdocs.retriever import HybridRetriever


def mk(doc: str, title: str, text: str, kind: str = "markdown") -> Chunk:
    return Chunk(doc=doc, kind=kind, title=title, text=text, start_line=1, end_line=2)


def build(chunks: list[Chunk]) -> HybridRetriever:
    emb = HashingEmbedder(256)
    mat = emb.encode([c.text for c in chunks])
    return HybridRetriever(chunks, mat, emb)


def test_hibrido_ordena_primero_el_chunk_esperado():
    chunks = [
        mk("recetas.md", "Cocina", "La paella pipeline se cocina con arroz y azafrán."),
        mk(
            "ir.md",
            "RRF",
            "pipeline Reciprocal Rank Fusion combina listas de ranking con la fórmula 1/(k + rank).",
        ),
        mk("jardin.md", "Riego", "pipeline Las plantas necesitan riego dos veces por semana."),
    ]
    retriever = build(chunks)
    hits = retriever.search("fórmula reciprocal rank fusion ranking", top_k=3)
    assert hits[0].chunk.title == "RRF"
    assert hits[0].dense_rank == 1 and hits[0].sparse_rank == 1
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)

    hits = retriever.search("pipeline", top_k=3)
    assert len(hits) == 3
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_rrf_matematica_exacta_con_rankers_en_desacuerdo():
    chunks = [mk("a.md", "A", "texto a"), mk("b.md", "B", "texto b"), mk("c.md", "C", "texto c")]
    emb = HashingEmbedder(64)
    r = HybridRetriever(
        chunks,
        emb.encode([c.text for c in chunks]),
        emb,
    )

    r.dense_scores = lambda q: np.array([0.9, 0.5, 0.1], dtype=np.float32)
    r.sparse_scores = lambda q: np.array([0.1, 0.9, 0.5], dtype=np.float32)
    hits = r.search("cualquiera", top_k=3)
    by_doc = {h.chunk.doc: h for h in hits}
    assert hits[0].chunk.doc == "b.md"
    assert abs(by_doc["a.md"].score - (1 / 61 + 1 / 63)) < 1e-9
    assert abs(by_doc["b.md"].score - (1 / 62 + 1 / 61)) < 1e-9
    assert by_doc["a.md"].dense_rank == 1 and by_doc["a.md"].sparse_rank == 3


def test_top_k_orden_y_indice_vacio():
    chunks = [mk(f"{d}.md", d, f"contenido de {d}") for d in ("x", "y", "z")]
    r = build(chunks)
    hits = r.search("contenido", top_k=2)
    assert len(hits) == 2
    assert hits[0].score >= hits[1].score

    vacio = HybridRetriever([], np.zeros((0, 8), dtype=np.float32), HashingEmbedder(8))
    assert vacio.search("algo", 3) == []


def test_dim_mismatch_da_error_claro():
    chunks = [mk("x.md", "X", "contenido de x")]
    emb = HashingEmbedder(64)
    r = HybridRetriever(chunks, emb.encode([c.text for c in chunks]), emb)

    class OtroDim:
        name, dim = "otro", 32

        def encode(self, texts):
            return np.zeros((len(texts), 32), dtype=np.float32)

    r.embedder = OtroDim()
    try:
        r.search("contenido")
    except RuntimeError as exc:
        assert "Reindexa" in str(exc)
    else:
        raise AssertionError("debía fallar por dim mismatch")


def test_store_roundtrip(tmp_path):
    chunks = [mk("a.md", "A", "contenido alpha"), mk("b.md", "B", "contenido beta")]
    emb = HashingEmbedder(64)
    mat = emb.encode([c.text for c in chunks])
    idx = tmp_path / "ix"
    save_index(idx, chunks, mat, emb.name)

    loaded = load_index(idx)
    assert loaded.chunks == chunks
    assert loaded.info.dim == 64 and loaded.info.embedder == "hashing-64"
    assert loaded.info.n_chunks == 2 and loaded.info.n_docs == 2
    assert np.allclose(loaded.matrix, mat)

    r = HybridRetriever(loaded.chunks, loaded.matrix, HashingEmbedder(64))
    assert r.search("alpha")[0].chunk.doc == "a.md"


def test_bm25_keeps_single_document_exact_match() -> None:
    chunks = [mk("a.md", "A", "alfabeto")]
    retriever = build(chunks)
    assert retriever.sparse_scores("alfabeto")[0] > 0
    assert retriever.sparse_scores("irrelevante")[0] == 0


def test_atomic_replace_failure_keeps_previous_index(tmp_path, monkeypatch):
    chunks = [mk("a.md", "A", "anterior")]
    replacements = [mk("a.md", "A", "nuevo")]
    embedder = HashingEmbedder(64)
    save_index(tmp_path, chunks, embedder.encode(["anterior"]), embedder.name)

    def fail_to_replace(*args):
        raise OSError("simulated write failure")

    monkeypatch.setattr("askdocs.index_store.os.replace", fail_to_replace)
    import pytest

    with pytest.raises(OSError, match="simulated write failure"):
        save_index(tmp_path, replacements, embedder.encode(["nuevo"]), embedder.name)
    assert load_index(tmp_path).chunks == chunks
    assert not list(tmp_path.glob(".building-*"))
