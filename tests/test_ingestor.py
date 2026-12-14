from pathlib import Path

from askdocs.ingestor import discover_files, ingest_path


def test_discover_recursivo_y_ignora_ruido(tmp_path: Path):
    (tmp_path / "a.md").write_text("# Hola\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "c.js").write_text("var x;", encoding="utf-8")
    (tmp_path / "notas.txt").write_text("ignorar", encoding="utf-8")

    files = discover_files(tmp_path)
    names = {p.relative_to(tmp_path).as_posix() for p in files}
    assert names == {"a.md", "sub/b.py"}


def test_ingest_doc_relativo_posix(tmp_path: Path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.py").write_text("def f():\n    return 1\n", encoding="utf-8")

    chunks = ingest_path(tmp_path)
    assert any(c.doc == "sub/b.py" for c in chunks)
    assert all("\\" not in c.doc and not Path(c.doc).is_absolute() for c in chunks)


def test_ingest_archivo_unico(tmp_path: Path):
    f = tmp_path / "solo.md"
    f.write_text("# T\n\ntexto\n", encoding="utf-8")
    chunks = ingest_path(f)
    assert chunks and chunks[0].doc == "solo.md"


def test_discover_rechaza_extension_no_soportada(tmp_path: Path):
    import pytest

    f = tmp_path / "bin.exe"
    f.write_bytes(b"xdd")
    with pytest.raises(ValueError):
        discover_files(f)


def test_discovery_does_not_follow_symlinks(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("externo", encoding="utf-8")
    try:
        (docs / "link.md").symlink_to(outside)
    except OSError:
        import pytest

        pytest.skip("El sistema no permite crear symlinks")
    assert discover_files(docs) == []
