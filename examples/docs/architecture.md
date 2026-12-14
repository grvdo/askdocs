# Arquitectura de askdocs

## Almacenamiento

El índice queda en `.askdocs/index/index.sqlite3`. Los pasajes, sus líneas y los
vectores se guardan juntos en SQLite. Si falla una reindexación, el índice anterior
queda disponible.

## Búsqueda

BM25 puntúa las palabras que aparecen en los fragmentos. La segunda señal se
basa en similitud coseno entre vectores. Reciprocal Rank Fusion suma
`1 / (k + rango)` por cada lista, con `k = 60`.
