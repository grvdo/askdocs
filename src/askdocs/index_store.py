from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import cast

import numpy as np

from .chunker import Chunk, Kind
from .embeddings import FloatArray

DEFAULT_INDEX_DIR = Path(".askdocs") / "index"
DB_FILE = "index.sqlite3"
SCHEMA_VERSION = 1
_SCHEMA = """
CREATE TABLE metadata (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    embedder TEXT NOT NULL,
    dimension INTEGER NOT NULL CHECK (dimension > 0),
    n_chunks INTEGER NOT NULL CHECK (n_chunks > 0),
    n_docs INTEGER NOT NULL CHECK (n_docs > 0)
);
CREATE TABLE chunks (
    ordinal INTEGER PRIMARY KEY,
    doc TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('markdown', 'python', 'code', 'pdf')),
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    start_line INTEGER NOT NULL CHECK (start_line > 0),
    end_line INTEGER NOT NULL CHECK (end_line >= start_line),
    page INTEGER CHECK ((kind = 'pdf' AND page IS NOT NULL AND page > 0)
                       OR (kind <> 'pdf' AND page IS NULL)),
    vector BLOB NOT NULL
);
"""


@dataclass(frozen=True, slots=True)
class IndexInfo:
    embedder: str
    dim: int
    n_chunks: int
    n_docs: int


@dataclass(frozen=True, slots=True)
class LoadedIndex:
    chunks: list[Chunk]
    matrix: FloatArray
    info: IndexInfo


def save_index(
    index_dir: Path, chunks: list[Chunk], matrix: FloatArray, embedder_name: str
) -> IndexInfo:
    if not chunks or matrix.ndim != 2 or matrix.shape[0] != len(chunks) or matrix.shape[1] < 1:
        raise ValueError("No hay fragmentos o los vectores no coinciden con el índice.")
    if not np.isfinite(matrix).all():
        raise ValueError("Los vectores contienen valores no finitos.")
    info = IndexInfo(embedder_name, matrix.shape[1], len(chunks), len({c.doc for c in chunks}))
    index_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=index_dir, prefix=".building-", suffix=".sqlite3", delete=False
    ) as tmp:
        stage = Path(tmp.name)
    try:
        with closing(sqlite3.connect(stage)) as db, db:
            db.executescript(_SCHEMA)
            db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            db.execute(
                "INSERT INTO metadata VALUES (1, ?, ?, ?, ?)",
                (info.embedder, info.dim, info.n_chunks, info.n_docs),
            )
            db.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    (
                        i,
                        c.doc,
                        c.kind,
                        c.title,
                        c.text,
                        c.start_line,
                        c.end_line,
                        c.page,
                        v.astype("<f4", copy=False).tobytes(),
                    )
                    for i, (c, v) in enumerate(zip(chunks, matrix, strict=True))
                ),
            )
        # Readers see either the previous complete database or the new one.
        os.replace(stage, index_dir / DB_FILE)
    finally:
        stage.unlink(missing_ok=True)
    return info


def load_index(index_dir: Path) -> LoadedIndex:
    path = index_dir / DB_FILE
    if not path.is_file():
        raise FileNotFoundError(f"No hay índice en {index_dir}. Créalo con: askdocs index <ruta>")
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            if db.execute("PRAGMA user_version").fetchone() != (SCHEMA_VERSION,):
                raise ValueError("versión no compatible")
            meta = db.execute(
                "SELECT embedder, dimension, n_chunks, n_docs FROM metadata WHERE singleton = 1"
            ).fetchone()
            if meta is None:
                raise ValueError("faltan los metadatos")
            info = IndexInfo(*meta)
            if not isinstance(info.embedder, str) or not all(
                type(v) is int and v > 0 for v in (info.dim, info.n_chunks, info.n_docs)
            ):
                raise ValueError("metadatos no válidos")
            chunks, vectors = _read_chunks(db, info)
        matrix = np.asarray(vectors, dtype=np.float32)
        if len(chunks) != info.n_chunks or len({c.doc for c in chunks}) != info.n_docs:
            raise ValueError("faltan fragmentos")
        if not np.isfinite(matrix).all():
            raise ValueError("vectores no finitos")
        return LoadedIndex(chunks, matrix, info)
    except (sqlite3.Error, TypeError, ValueError) as exc:
        raise RuntimeError(f"No se puede leer el índice {path}: {exc}. Reindexa.") from exc


def _read_chunks(db: sqlite3.Connection, info: IndexInfo) -> tuple[list[Chunk], list[FloatArray]]:
    chunks: list[Chunk] = []
    vectors: list[FloatArray] = []
    query = "SELECT doc, kind, title, body, start_line, end_line, page, vector FROM chunks ORDER BY ordinal"
    for doc, kind, title, text, start, end, page, blob in db.execute(query):
        if not all(isinstance(x, str) for x in (doc, title, text)) or kind not in {
            "markdown",
            "python",
            "code",
            "pdf",
        }:
            raise ValueError("fragmento no válido")
        if type(start) is not int or type(end) is not int or not 1 <= start <= end:
            raise ValueError("rango de líneas no válido")
        if (kind == "pdf" and (type(page) is not int or page < 1)) or (
            kind != "pdf" and page is not None
        ):
            raise ValueError("página no válida")
        if not isinstance(blob, bytes) or len(blob) != info.dim * 4:
            raise ValueError("dimensión de vector incorrecta")
        chunks.append(Chunk(doc, cast(Kind, kind), title, text, start, end, page))
        vectors.append(np.frombuffer(blob, dtype="<f4"))
    return chunks, vectors
