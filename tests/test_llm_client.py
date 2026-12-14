from pathlib import Path

import httpx
import pytest

from askdocs.chunker import Chunk
from askdocs.cli import main
from askdocs.llm_client import LLMClient
from askdocs.retriever import SearchHit

HITS = [SearchHit(Chunk("ir.md", "markdown", "RRF", "RRF fusiona rankings", 3, 3), 0.5, 1, 1)]


def test_chat_uses_single_request_with_citations() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url == "http://127.0.0.1:8080/v1/chat/completions"
        assert "ir.md:3-3" in request.content.decode()
        return httpx.Response(200, json={"choices": [{"message": {"content": "RRF [1]."}}]})

    result = LLMClient(transport=httpx.MockTransport(handler)).answer("¿Qué hace RRF?", HITS)
    assert result.text == "RRF [1]."
    assert result.refs == (1,)


@pytest.mark.parametrize("content", ["", None, "No citations", "Incorrecta [2]"])
def test_rejects_unusable_response(content: object) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with pytest.raises(ValueError):
        LLMClient(transport=httpx.MockTransport(handler)).answer("RRF", HITS)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/v1",
        "http://localhost.evil/v1",
        "http://user@localhost/v1",
        "http://localhost:70000/v1",
    ],
)
def test_disallows_nonlocal_or_invalid_endpoint(url: str) -> None:
    with pytest.raises(ValueError, match="localhost"):
        LLMClient(url)


def test_cli_falls_back_when_local_server_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    doc = tmp_path / "ir.md"
    doc.write_text("RRF fusiona rankings\n", encoding="utf-8")
    flags = ["--index-dir", str(tmp_path / "idx")]
    assert main(["index", str(doc), *flags]) == 0
    capsys.readouterr()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    def local_client(url: str, model: str) -> LLMClient:
        return LLMClient(url, model, transport=httpx.MockTransport(handler))

    monkeypatch.setattr("askdocs.cli.LLMClient", local_client)
    assert main(["ask", "RRF", "--llm", *flags]) == 0
    out, err = capsys.readouterr()
    assert "Modo extractivo" in out and "ir.md:1-1" in out
    assert "503" in err
