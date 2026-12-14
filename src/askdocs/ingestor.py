from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from pypdf.errors import PyPdfError

from .chunker import (
    MAX_CHARS_DEFAULT,
    OVERLAP_CHARS_DEFAULT,
    SUPPORTED_EXTS,
    Chunk,
    chunk_file,
    validate_window,
)

DEFAULT_IGNORES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".tox",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".askdocs",
        "dist",
        "build",
        "target",
        ".idea",
        ".vscode",
        ".ipynb_checkpoints",
    }
)


def _walk_error(error: OSError) -> NoReturn:
    raise error


def discover_files(root: Path | str) -> list[Path]:
    root = Path(root)
    if root.is_symlink():
        raise ValueError(f"No se indexan enlaces simbólicos: {root}")
    if root.is_file():
        if root.suffix.lower() not in SUPPORTED_EXTS:
            raise ValueError(f"Extensión no soportada: {root.suffix or root.name} ({root})")
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"La ruta no existe o no es un archivo o directorio: {root}")
    files: list[Path] = []
    for folder, dirs, names in os.walk(root, onerror=_walk_error):
        base = Path(folder)
        dirs[:] = [d for d in dirs if d not in DEFAULT_IGNORES and not (base / d).is_symlink()]
        for name in names:
            path = base / name
            if path.suffix.lower() in SUPPORTED_EXTS and not path.is_symlink() and path.is_file():
                files.append(path)
    return sorted(files)


def ingest_path(
    root: Path | str,
    files: Sequence[Path | str] | None = None,
    max_chars: int = MAX_CHARS_DEFAULT,
    overlap: int = OVERLAP_CHARS_DEFAULT,
) -> list[Chunk]:
    validate_window(max_chars, overlap)
    root = Path(root)
    folder = root.is_dir()
    chunks: list[Chunk] = []
    for source in discover_files(root) if files is None else files:
        path = Path(source)
        rel = path.relative_to(root) if folder else Path(path.name)
        try:
            chunks.extend(chunk_file(path, rel.as_posix(), max_chars, overlap))
        except (OSError, PyPdfError, ValueError) as exc:
            raise RuntimeError(f"No se pudo indexar {path}: {exc}") from exc
    return chunks
