from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pypdf import PdfReader

MAX_CHARS_DEFAULT = 1200
OVERLAP_CHARS_DEFAULT = 200

MARKDOWN_EXTS = {".md", ".markdown"}
PYTHON_EXTS = {".py"}
CODE_EXTS = {
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".rs",
    ".cpp",
    ".cc",
    ".cxx",
    ".c",
    ".h",
    ".hpp",
    ".go",
    ".java",
    ".kt",
    ".kts",
    ".cs",
    ".rb",
    ".php",
    ".swift",
}
PDF_EXTS = {".pdf"}
SUPPORTED_EXTS = MARKDOWN_EXTS | PYTHON_EXTS | CODE_EXTS | PDF_EXTS
Kind = Literal["markdown", "python", "code", "pdf"]


@dataclass(frozen=True, slots=True)
class Chunk:
    doc: str
    kind: Kind
    title: str
    text: str
    start_line: int
    end_line: int
    page: int | None = None

    @property
    def location(self) -> str:
        page = f":p{self.page}" if self.page is not None else ""
        return f"{self.doc}{page}:{self.start_line}-{self.end_line}"

    def citation(self) -> str:
        return f"{self.location} ({self.title})"


def validate_window(max_chars: int, overlap: int) -> None:
    if max_chars < 1 or not 0 <= overlap < max_chars:
        raise ValueError("Usa max_chars > 0 y 0 <= overlap < max_chars.")


def pack_lines(
    lines: list[str],
    start_line: int,
    max_chars: int,
    overlap: int,
) -> list[tuple[int, int, list[str]]]:
    validate_window(max_chars, overlap)
    windows: list[tuple[int, int, list[str]]] = []
    i = 0
    limit = len(lines)
    while limit and not lines[limit - 1].strip():
        limit -= 1
    while i < limit:
        if not lines[i].strip():
            i += 1
            continue
        j, size = i + 1, len(lines[i])
        while j < limit and size + 1 + len(lines[j]) <= max_chars:
            size += len(lines[j]) + 1
            j += 1
        end = j
        while not lines[end - 1].strip():
            end -= 1
        if not windows or start_line + end - 1 > windows[-1][1]:
            windows.append((start_line + i, start_line + end - 1, lines[i:end]))
        if j == limit:
            break
        # Never repeat the entire window when a single line exceeds the limit.
        back, size = end, 0
        while back > i + 1 and size < overlap:
            back -= 1
            size += len(lines[back]) + 1
        i = back if overlap else j
    return windows


def _chunks_from_lines(
    lines: list[str],
    start0: int,
    end0: int,
    doc: str,
    kind: Kind,
    title: str,
    max_chars: int,
    overlap: int,
    page: int | None = None,
) -> list[Chunk]:
    return [
        Chunk(doc, kind, title, "\n".join(window), start, end, page)
        for start, end, window in pack_lines(lines[start0:end0], start0 + 1, max_chars, overlap)
    ]


def _spans_to_chunks(
    lines: list[str],
    spans: list[tuple[int, int, str]],
    doc: str,
    kind: Kind,
    gap_title: str,
    max_chars: int,
    overlap: int,
) -> list[Chunk]:
    """Convierte spans ordenados ``(start0, end0, título)`` + huecos en chunks."""
    spans = sorted(spans, key=lambda sp: (sp[0], sp[1]))
    out: list[Chunk] = []
    covered = 0
    for start0, end0, title in spans:
        if start0 < covered:
            start0 = covered
            if end0 <= start0:
                continue
        if start0 > covered and any(line.strip() for line in lines[covered:start0]):
            out += _chunks_from_lines(
                lines, covered, start0, doc, kind, gap_title, max_chars, overlap
            )
        out += _chunks_from_lines(lines, start0, end0, doc, kind, title, max_chars, overlap)
        covered = max(covered, end0)
    if covered < len(lines) and any(line.strip() for line in lines[covered:]):
        out += _chunks_from_lines(
            lines, covered, len(lines), doc, kind, gap_title, max_chars, overlap
        )
    return out


_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def _breadcrumb(stack: list[tuple[int, str]]) -> str:
    return " > ".join(title for _, title in stack)


def chunk_markdown(
    text: str, doc: str, max_chars: int = MAX_CHARS_DEFAULT, overlap: int = OVERLAP_CHARS_DEFAULT
) -> list[Chunk]:
    lines = text.splitlines()
    sections: list[tuple[str, int, int]] = []
    stack: list[tuple[int, str]] = []
    sec_start = 0
    fence = ""
    for idx, line in enumerate(lines):
        marker = _FENCE_RE.match(line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
            continue
        if marker and (marker[1][0] == "~" or "`" not in marker[2]):
            fence = marker[1]
            continue
        m = _HEADING_RE.match(line)
        if m:
            if idx > sec_start and any(line.strip() for line in lines[sec_start:idx]):
                sections.append((_breadcrumb(stack), sec_start, idx))
            level, title = len(m[1]), re.sub(r"\s+#+$", "", m[2]).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            sec_start = idx
    if sec_start < len(lines) and any(line.strip() for line in lines[sec_start:]):
        sections.append((_breadcrumb(stack), sec_start, len(lines)))

    chunks: list[Chunk] = []
    for breadcrumb, s0, e0 in sections:
        title = breadcrumb or doc
        chunks += _chunks_from_lines(lines, s0, e0, doc, "markdown", title, max_chars, overlap)
    return chunks


def _def_start(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> int:
    """Línea 0-based de inicio de una def/class, incluyendo decoradores."""
    if node.decorator_list:
        return min(d.lineno for d in node.decorator_list) - 1
    return node.lineno - 1


def chunk_python(
    text: str, doc: str, max_chars: int = MAX_CHARS_DEFAULT, overlap: int = OVERLAP_CHARS_DEFAULT
) -> list[Chunk]:
    lines = text.splitlines()
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return _chunks_from_lines(
            lines, 0, len(lines), doc, "python", "(módulo)", max_chars, overlap
        )

    spans: list[tuple[int, int, str]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            spans.append((_def_start(node), (node.end_lineno or node.lineno), f"def {node.name}"))
        elif isinstance(node, ast.ClassDef):
            cls_name = node.name
            methods: list[tuple[int, int, str]] = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods.append(
                        (
                            _def_start(item),
                            (item.end_lineno or item.lineno),
                            f"class {cls_name} > def {item.name}",
                        )
                    )
            methods.sort(key=lambda sp: (sp[0], sp[1]))
            cur = _def_start(node)
            for ms, me, _mt in methods:
                if ms > cur and any(line.strip() for line in lines[cur:ms]):
                    spans.append((cur, ms, f"class {cls_name}"))
                cur = max(cur, me)
            end = node.end_lineno or node.lineno
            if end > cur and any(line.strip() for line in lines[cur:end]):
                spans.append((cur, end, f"class {cls_name}"))
            spans.extend(methods)
    return _spans_to_chunks(lines, spans, doc, "python", "(módulo)", max_chars, overlap)


_DEF_LOOKS = re.compile(
    r"^\s*(?:export\s+|default\s+|declare\s+|abstract\s+|public\s+|private\s+|protected\s+"
    r"|internal\s+|static\s+|final\s+|override\s+|virtual\s+|async\s+|pub(?:\([^)]*\))?\s+"
    r"|extern\s+|const\s+|unsafe\s+|suspend\s+)*"
    r"(?:fn\s+\w|func\s+\w|function\s|class\s+\w|struct\s+\w|impl\s|interface\s+\w|enum\s+\w"
    r"|trait\s+\w|def\s+\w|type\s+\w+\s*=|\w+\s*=\s*(?:async\s*)?\(|[A-Za-z_][\w:<>,\s\*&]*\s+\w+\s*\()"
)

_TYPE_KW = re.compile(r"\b(class|struct|impl|interface|enum|trait)\s+(\w+)")
_FUNC_KW = re.compile(r"\b(?:fn|func|function|def)\s+(\w+)")
_CALL_KW = re.compile(r"(\w+)\s*\(")
_CONTROL_KW = {"if", "for", "while", "switch", "return", "catch"}


def _unit_title(first_line: str) -> str:
    s = " ".join(first_line.split())
    m = _TYPE_KW.search(s)
    if m:
        return f"{m.group(1)} {m.group(2)}"
    m = _FUNC_KW.search(s)
    if m:
        return f"{m.group(1)}()"
    m = _CALL_KW.search(s)
    if m and m.group(1) not in _CONTROL_KW:
        return f"{m.group(1)}()"
    return s[:48] or "(bloque)"


_CODE_TOKEN = re.compile(
    r"//[^\n]*|/\*[\s\S]*?(?:\*/|\Z)|"
    r'"(?:\\.|[^"\\\n])*"|\x27(?:\\.|[^\x27\\\n])\x27|`(?:\\.|[^`\\])*`|[{}]'
)


def _line_braces(lines: list[str]) -> list[str]:
    text = "\n".join(lines)
    braces = [""] * len(lines)
    offset = row = 0
    for match in _CODE_TOKEN.finditer(text):
        value = match[0]
        if value in {"{", "}"}:
            row += text.count("\n", offset, match.start())
            offset = match.start()
            if row < len(lines):
                braces[row] += value
    return braces


def chunk_code(
    text: str,
    doc: str,
    max_chars: int = MAX_CHARS_DEFAULT,
    overlap: int = OVERLAP_CHARS_DEFAULT,
    lang: str = "code",
) -> list[Chunk]:
    lines = text.splitlines()
    spans: list[tuple[int, int, str]] = []
    start: int | None = None
    depth = 0
    for idx, (line, braces) in enumerate(zip(lines, _line_braces(lines), strict=True)):
        declaration = bool(_DEF_LOOKS.match(line))
        if depth == 0 and start is not None and declaration:
            spans.append((start, idx, _unit_title(lines[start])))
            start = None
        if start is None and ("{" in braces or declaration):
            start = idx
        for brace in braces:
            depth = max(0, depth + (1 if brace == "{" else -1))
        if start is not None and depth == 0 and (braces or line.rstrip().endswith(";")):
            spans.append((start, idx + 1, _unit_title(lines[start])))
            start = None
    if start is not None:
        spans.append((start, len(lines), _unit_title(lines[start])))
    return _spans_to_chunks(lines, spans, doc, "code", f"({lang})", max_chars, overlap)


def chunk_pdf(path: Path, doc: str, max_chars: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open("rb") as stream:
        reader = PdfReader(stream)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("El PDF está protegido con contraseña.")
        for page, pdf_page in enumerate(reader.pages, 1):
            lines = (pdf_page.extract_text() or "").splitlines()
            chunks.extend(
                _chunks_from_lines(
                    lines,
                    0,
                    len(lines),
                    doc,
                    "pdf",
                    f"pág. {page}",
                    max_chars,
                    overlap,
                    page,
                )
            )
    return chunks


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def chunk_file(
    path: Path | str,
    doc: str | None = None,
    max_chars: int = MAX_CHARS_DEFAULT,
    overlap: int = OVERLAP_CHARS_DEFAULT,
) -> list[Chunk]:
    validate_window(max_chars, overlap)
    path = Path(path)
    doc = doc or path.name
    suffix = path.suffix.lower()
    if suffix in MARKDOWN_EXTS:
        return chunk_markdown(_read_text(path), doc, max_chars, overlap)
    if suffix in PYTHON_EXTS:
        return chunk_python(_read_text(path), doc, max_chars, overlap)
    if suffix in CODE_EXTS:
        return chunk_code(_read_text(path), doc, max_chars, overlap, lang=suffix.lstrip("."))
    if suffix in PDF_EXTS:
        return chunk_pdf(path, doc, max_chars, overlap)
    raise ValueError(f"Extensión no soportada: {path.suffix or path.name} ({path})")
