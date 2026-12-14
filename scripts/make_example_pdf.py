"""Genera `sample_docs/handbook.pdf`: un PDF mínimo escrito a mano (sin dependencias).

El PDF usa solo operadores básicos de texto (BT/Tf/Td/Tj/T*/ET) con Helvetica,
de modo que `pypdf` pueda extraer el texto de forma fiable.
"""

from __future__ import annotations

from pathlib import Path

PAGES = [
    [
        "Manual de askdocs",
        "El indice se guarda en SQLite.",
        "Vuelve a indexar cuando cambien tus documentos.",
    ],
    [
        "Consulta local",
        "El modo extractivo muestra pasajes sin usar un modelo de chat.",
        "La fusion de rankings usa Reciprocal Rank Fusion con k=60.",
    ],
]


def _esc(s: str) -> str:
    return s.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def build_pdf(pages: list[list[str]]) -> bytes:
    """Construye un PDF 1.4 válido (una página por elemento de `pages`)."""
    objs: dict[int, bytes] = {}
    npages = len(pages)
    font_num = 3
    first_page = 4
    kids = " ".join(f"{first_page + 2 * i} 0 R" for i in range(npages))
    objs[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objs[2] = f"<< /Type /Pages /Kids [{kids}] /Count {npages} >>".encode()
    objs[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"

    for i, lines in enumerate(pages):
        pnum = first_page + 2 * i
        cnum = pnum + 1
        objs[pnum] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 {font_num} 0 R >> >> /Contents {cnum} 0 R >>"
        ).encode()
        content = ["BT /F1 11 Tf 14 TL 50 792 Td"]
        for ln in lines:
            content.append(f"({_esc(ln)}) Tj T*" if ln else "T*")
        content.append("ET")
        stream = "\n".join(content).encode("latin-1", "replace")
        objs[cnum] = (
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for num in sorted(objs):
        offsets[num] = len(out)
        out += f"{num} 0 obj\n".encode() + objs[num] + b"\nendobj\n"
    xref_pos = len(out)
    maxnum = max(objs)
    out += f"xref\n0 {maxnum + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for num in range(1, maxnum + 1):
        out += f"{offsets[num]:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {maxnum + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    return bytes(out)


def main() -> int:
    out = Path(__file__).resolve().parents[1] / "examples" / "docs" / "handbook.pdf"
    out.write_bytes(build_pdf(PAGES))
    print(f"PDF generado: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
