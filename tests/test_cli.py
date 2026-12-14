import sqlite3
from pathlib import Path

import pytest

from askdocs.cli import main
from askdocs.index_store import DB_FILE


def test_index_and_query_without_network(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = tmp_path / "ir.md"
    doc.write_text("# Búsqueda\n\nLa fusión RRF usa k=60.\n", encoding="utf-8")
    flags = ["--index-dir", str(tmp_path / "idx")]
    assert main(["index", str(doc), *flags]) == 0
    assert "Índice guardado" in capsys.readouterr().out
    assert main(["ask", "RRF", *flags]) == 0
    result = capsys.readouterr()
    assert not result.err
    assert "ir.md:1-3" in result.out and "k=60" in result.out and "Modo extractivo" in result.out


def test_missing_index_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["ask", "hola", "--index-dir", str(tmp_path)]) == 1
    assert "askdocs index" in capsys.readouterr().err
    assert not (tmp_path / DB_FILE).exists()


def test_invalid_rebuild_preserves_existing_index(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "doc.md"
    path.write_text("Contenido anterior", encoding="utf-8")
    index_dir = tmp_path / "índice con espacios #"
    args = ["index", str(path), "--index-dir", str(index_dir)]
    assert main(args) == 0
    path.write_text("", encoding="utf-8")
    assert main(args) == 1
    assert main(["ask", "anterior", "--index-dir", str(index_dir)]) == 0
    assert "Contenido anterior" in capsys.readouterr().out


def test_corrupt_index_suggests_rebuilding(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with sqlite3.connect(tmp_path / DB_FILE) as db:
        db.execute("PRAGMA user_version = 9000")
    db.close()
    assert main(["ask", "hola", "--index-dir", str(tmp_path)]) == 1
    assert "Reindexa" in capsys.readouterr().err
