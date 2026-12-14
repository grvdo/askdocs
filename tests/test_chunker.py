from askdocs.chunker import chunk_code, chunk_markdown, chunk_python, pack_lines

MD = """# Guía
Intro de la guía.

## Instalación
Usa pip install askdocs.

```python
# esto no es un encabezado
print("hola")
```

## Uso
Ejecuta askdocs ask.
"""

PY = '''\
"""Utilidades de ejemplo."""

CONSTANTE = 42

@decorador
def alpha(x):
    """Docstring de alpha."""
    return x + CONSTANTE

class Beta:
    """Clase de ejemplo."""

    limite = 10

    def saluda(self, nombre):
        return f"hola {nombre}"

    def despide(self, nombre):
        return f"adios {nombre}"

def gamma():
    return Beta().saluda("mundo")
'''

TS = """\
// Utilidades de salud del servidor.

export interface HealthStatus {
  ok: boolean;
  latenciaMs: number;
}

export async function checkServerHealth(baseUrl: string): Promise<HealthStatus> {
  const inicio = Date.now();
  try {
    const res = await fetch(`${baseUrl}/health`);
    return { ok: res.ok, latenciaMs: Date.now() - inicio };
  } catch (e) {
    return { ok: false, latenciaMs: Date.now() - inicio };
  }
}

export function reintentar(fn: () => Promise<void>, intentos = 3) {
  for (let i = 0; i < intentos; i++) {
    try {
      return fn();
    } catch (e) {
      continue;
    }
  }
  throw new Error("sin exito");
}
"""


def _slice(lines: list[str], chunk) -> str:
    return "\n".join(lines[chunk.start_line - 1 : chunk.end_line])


def test_markdown_headers_breadcrumbs_y_fences():
    chunks = chunk_markdown(MD, "guia.md", max_chars=100_000)
    titles = [c.title for c in chunks]
    assert "Guía" in titles
    assert "Guía > Instalación" in titles
    assert "Guía > Uso" in titles

    assert all("no es un encabezado" not in c.title for c in chunks)
    inst = next(c for c in chunks if c.title == "Guía > Instalación")
    assert "pip install askdocs" in inst.text
    lines = MD.splitlines()
    assert inst.text == _slice(lines, inst)


def test_markdown_packing_solapo_y_cobertura():
    lines = [f"línea {i} con contenido" for i in range(1, 41)]
    text = "\n".join(lines)
    chunks = chunk_markdown(text, "largo.md", max_chars=120, overlap=40)
    assert len(chunks) >= 3
    prev_end = 0
    for c in chunks:
        assert c.start_line <= prev_end + 1
        assert c.end_line >= c.start_line
        prev_end = c.end_line
    assert chunks[-1].end_line == 40


def test_python_ast_funciones_clases_metodos():
    chunks = chunk_python(PY, "beta.py", max_chars=10_000)
    titles = [c.title for c in chunks]
    assert "def alpha" in titles
    assert "class Beta" in titles
    assert "class Beta > def saluda" in titles
    assert "class Beta > def despide" in titles
    lines = PY.splitlines()
    alpha = next(c for c in chunks if c.title == "def alpha")
    assert "@decorador" in alpha.text and '"""Docstring de alpha."""' in alpha.text
    assert alpha.text == _slice(lines, alpha)
    saluda = next(c for c in chunks if c.title == "class Beta > def saluda")
    assert 'return f"hola {nombre}"' in saluda.text
    mod = next(c for c in chunks if c.title == "(módulo)")
    assert "Utilidades de ejemplo." in mod.text and "CONSTANTE = 42" in mod.text


def test_codigo_genérico_por_llaves():
    chunks = chunk_code(TS, "health.ts", max_chars=10_000, lang="ts")
    titles = [c.title for c in chunks]
    assert "checkServerHealth()" in titles
    assert "reintentar()" in titles
    assert "interface HealthStatus" in titles
    fn = next(c for c in chunks if c.title == "checkServerHealth()")
    assert "latenciaMs: Date.now() - inicio" in fn.text
    r = next(c for c in chunks if c.title == "reintentar()")
    assert "throw new Error" in r.text


def test_chunks_con_ubicaciones_unicas_secciones_con_blanco_final():
    doc = "\n".join(f"# Sección {i}\n\ntexto {i}.\n" for i in range(1, 6))
    chunks = chunk_markdown(doc, "d.md", max_chars=1200, overlap=200)
    locations = [c.location for c in chunks]
    assert len(locations) == len(set(locations)), "chunks duplicados por ventanas redundantes"


def test_pack_lines_ventanas():
    lines = [f"p{i:02d} " + "x" * 10 for i in range(1, 31)]
    wins = pack_lines(lines, start_line=1, max_chars=60, overlap=28)
    assert len(wins) >= 4
    seen: set[int] = set()
    for s, e, w in wins:
        assert e >= s
        assert w == lines[s - 1 : e]
        seen.update(range(s, e + 1))
        assert (e - s + 1) * 14 <= 60 + 14
    assert seen == set(range(1, 31))


def test_zero_overlap_does_not_repeat_lines() -> None:
    assert pack_lines(["aa", "bb", "cc", "dd"], 1, 5, 0) == [
        (1, 2, ["aa", "bb"]),
        (3, 4, ["cc", "dd"]),
    ]


def test_code_fence_requires_matching_closer() -> None:
    text = "# Uso\n````\n~~~\n```\n## no es un título\n````\n## C#\nHola"
    assert [c.title for c in chunk_markdown(text, "doc.md")] == ["Uso", "Uso > C#"]


def test_curly_blocks_ignore_strings_and_comments() -> None:
    text = 'function a() { return "{"; }\n// {\nfunction b() { return 2; }'
    chunks = chunk_code(text, "foo.js")
    assert [(c.title, c.start_line, c.end_line) for c in chunks if c.title.endswith("()")] == [
        ("a()", 1, 1),
        ("b()", 3, 3),
    ]
