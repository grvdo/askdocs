# askdocs

Tengo notas, manuales PDF y código en carpetas distintas. Hice `askdocs` para
hacerles preguntas desde la terminal y volver a la página o a la línea donde
aparece la respuesta, sin subir los archivos a ningún servicio.

## Cómo funciona

`index` divide Markdown por encabezados, Python por definiciones y los PDF por
página. Para el resto del código usa una heurística de llaves. Guarda cada pasaje,
su ubicación y su vector en `.askdocs/index/index.sqlite3`.

`ask` combina BM25 (coincidencias de palabras) con similitud coseno y fusiona el
orden de ambas listas con Reciprocal Rank Fusion. El backend `hash` usa palabras
y pares de palabras: es rápido y no descarga modelos, pero no entiende sinónimos
como un modelo neuronal. Sin `--llm`, la respuesta son pasajes del original, no
texto generado.

## Instalación

Necesitas Git y Python 3.11 o posterior. No hace falta Docker, una GPU ni una
clave de API.

```bash
git clone https://github.com/grvdo/askdocs.git
cd askdocs
python -m venv .venv
source .venv/bin/activate
python -m pip install .
askdocs --version
```

En Windows PowerShell, reemplaza `source .venv/bin/activate` por
`.\.venv\Scripts\Activate.ps1`. Si PowerShell no permite activar el entorno,
puedes usar `.\.venv\Scripts\python.exe -m pip install .` y
`.\.venv\Scripts\askdocs.exe` sin activarlo.

## Prueba con los ejemplos

```bash
askdocs index examples/docs
askdocs ask "SQLite" --top-k 2
```

Verás citas como `architecture.md:3-7` o `handbook.pdf:p1:1-3`. El número de
página empieza en 1; las líneas de un PDF pertenecen al texto extraído de esa
página. No hay OCR: si tu PDF es un escaneo, extrae el texto antes de indexarlo.

Para usar un índice separado, pasa el mismo `--index-dir` en los dos comandos:

```bash
askdocs index examples/docs/handbook.pdf --index-dir .askdocs/manual
askdocs ask "modo extractivo" --index-dir .askdocs/manual
```

Cuando cambien los documentos, vuelve a ejecutar `index`: el comando reemplaza
el índice completo. No recorre las carpetas de dependencias conocidas ni sigue
enlaces simbólicos. El índice contiene el texto de los documentos; trátalo como
tratarías los originales.

### Opcional: modelos locales

Para usar embeddings neuronales, instala un extra y vuelve a indexar. La primera
carga puede descargar pesos; la inferencia es local. La consulta usa el backend
que quedó guardado en el índice.

```bash
python -m pip install '.[fastembed]'
askdocs index examples/docs --embedder fastembed
```

También puedes instalar `'.[st]'` y usar `--embedder st`. Los dos modelos por
defecto están orientados al inglés; puedes elegir otro admitido por el backend
con `--embedder fastembed:NOMBRE_DEL_MODELO` o `--embedder st:NOMBRE_DEL_MODELO`.

Si ya tienes `llama-server` de llama.cpp y un modelo GGUF local, puedes pedirle
que redacte la respuesta a partir de los pasajes. Ejecuta el servidor en otra
terminal y ajusta la ruta de tu GGUF:

```bash
llama-server -m ./modelo.gguf --host 127.0.0.1 --port 8080 --alias local-model
askdocs ask "¿Dónde se guarda el índice?" --llm
```

`--llm` envía los pasajes solo a una dirección de loopback. Si el servidor falla o
no devuelve referencias utilizables, se muestran los pasajes en su lugar. Los
números de cita se comprueban; eso no garantiza que el modelo haya interpretado
bien el texto. Revisa la fuente si importa el detalle.

No necesitas un `.env` para empezar. `.env.example` enumera los valores que
puedes exportar en tu terminal; el programa lee el entorno, no el archivo.

## Estructura

```text
askdocs/
├── src/askdocs/       # CLI, ingesta, índice, búsqueda y cliente local
├── examples/docs/     # Markdown, PDF y código para probar
├── scripts/           # Generador del PDF de ejemplo
├── tests/             # Regresiones sin servidores ni modelos externos
├── .github/workflows/ # Pruebas en Linux y Windows
├── pyproject.toml
└── LICENSE
```

Para trabajar en el código:

```bash
python -m pip install '.[dev]'
python -m pytest
python -m mypy
python -m ruff check .
python -m ruff format --check .
```

Licencia MIT. Consulta [LICENSE](LICENSE).
