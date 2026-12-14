from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from importlib.metadata import version
from pathlib import Path

import httpx

from .chunker import MAX_CHARS_DEFAULT, OVERLAP_CHARS_DEFAULT
from .embeddings import get_embedder
from .index_store import DEFAULT_INDEX_DIR, load_index, save_index
from .ingestor import ingest_path
from .llm_client import DEFAULT_LLM_MODEL, DEFAULT_LLM_URL, LLMClient
from .retriever import HybridRetriever, SearchHit


def _index(args: argparse.Namespace) -> int:
    chunks = ingest_path(args.path, max_chars=args.max_chars, overlap=args.overlap)
    if not chunks:
        raise ValueError(
            "No encontré texto para indexar. Los PDF escaneados necesitan OCR antes de indexarse."
        )
    embedder = get_embedder(args.embedder)
    info = save_index(
        args.index_dir, chunks, embedder.encode(c.text for c in chunks), embedder.name
    )
    print(
        f"Índice guardado en {args.index_dir}: {info.n_docs} archivos, {info.n_chunks} fragmentos ({info.embedder})."
    )
    return 0


def _print_extracts(hits: list[SearchHit]) -> None:
    print("Modo extractivo")
    for ref, hit in enumerate(hits, 1):
        snippet = " ".join(hit.chunk.text.split())
        if len(snippet) > 300:
            snippet = snippet[:297] + "..."
        print(f"\n[{ref}] {hit.chunk.citation()}\n    {snippet}")


def _ask(args: argparse.Namespace) -> int:
    if args.top_k < 1 or not args.question.strip():
        raise ValueError("Escribe una pregunta y usa --top-k con un entero positivo.")
    client = LLMClient(args.llm_url, args.llm_model) if args.llm else None
    index = load_index(args.index_dir)
    embedder = get_embedder(index.info.embedder)
    hits = HybridRetriever(index.chunks, index.matrix, embedder).search(args.question, args.top_k)
    if not hits:
        print("No encontré pasajes que coincidan con la pregunta.")
        return 0
    if client is not None:
        try:
            answer = client.answer(args.question, hits)
        except (httpx.HTTPError, ValueError) as exc:
            print(f"No pude usar el LLM local: {exc}", file=sys.stderr)
        else:
            print(f"{answer.text}\n\nFuentes citadas")
            for ref in answer.refs:
                print(f"[{ref}] {hits[ref - 1].chunk.citation()}")
            return 0
    _print_extracts(hits)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="askdocs", description="Consulta documentos locales con citas."
    )
    parser.add_argument("--version", action="version", version=f"askdocs {version('askdocs')}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--index-dir", type=Path, default=os.getenv("ASKDOCS_INDEX_DIR", str(DEFAULT_INDEX_DIR))
    )
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", parents=[common], help="Indexa un archivo o una carpeta")
    index.add_argument("path", type=Path)
    index.add_argument(
        "--embedder", default=os.getenv("ASKDOCS_EMBEDDER", "hash"), help="hash, fastembed o st"
    )
    index.add_argument(
        "--max-chars", type=int, default=MAX_CHARS_DEFAULT, help="Tamaño objetivo del fragmento"
    )
    index.add_argument(
        "--overlap", type=int, default=OVERLAP_CHARS_DEFAULT, help="Solape objetivo en caracteres"
    )

    ask = commands.add_parser("ask", parents=[common], help="Busca pasajes en un índice")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=5, help="Máximo de pasajes")
    ask.add_argument("--llm", action="store_true", help="Pide una respuesta al LLM local")
    ask.add_argument("--llm-url", default=os.getenv("ASKDOCS_LLM_URL", DEFAULT_LLM_URL))
    ask.add_argument("--llm-model", default=os.getenv("ASKDOCS_LLM_MODEL", DEFAULT_LLM_MODEL))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _index(args) if args.command == "index" else _ask(args)
    except KeyboardInterrupt:
        print("Interrumpido.", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
