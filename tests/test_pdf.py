from pathlib import Path

from askdocs.cli import main
from askdocs.index_store import load_index

PDF = Path(__file__).resolve().parents[1] / "examples" / "docs" / "handbook.pdf"


def test_relative_page_lines_survive_save_and_load(tmp_path: Path) -> None:
    assert main(["index", str(PDF), "--index-dir", str(tmp_path)]) == 0
    chunks = load_index(tmp_path).chunks
    assert [c.page for c in chunks] == [1, 2]
    assert [c.location for c in chunks] == ["handbook.pdf:p1:1-3", "handbook.pdf:p2:1-3"]
