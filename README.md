# WORD-GRAPH-EMBEDDINGS

Comparación de representaciones vectoriales de palabras semánticas (Word2Vec, GloVe), estructurales (DeepWalk sobre un grafo de co-ocurrencia) e híbridas (concatenación, suma ponderada y PCA), evaluadas en similitud léxica, categorización conceptual y analogías, con análisis de significancia estadística.

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eutanasi0/WORD-GRAPH-EMBEDDINGS/blob/main/notebooks/demo.ipynb)
[![Modelos preentrenados](https://img.shields.io/badge/modelos-release%20v1.0-blue)](https://github.com/Eutanasi0/WORD-GRAPH-EMBEDDINGS/releases/tag/v1.0)

![Resultados de los seis modelos](figures/figura_7.png)

## Contenido

1. [¿Qué es esto?](#qué-es-esto)
2. [Cómo usar los modelos](#cómo-usar-los-modelos), sin entrenar nada
3. [Resultados](#resultados)
4. [Reproducir la tesis desde cero](#reproducir-la-tesis-desde-cero)

## ¿Qué es esto?

Un *word embedding* convierte cada palabra en un vector de números, de forma que las palabras con significado parecido quedan cerca. Con esos vectores se puede buscar sinónimos, medir qué tan relacionadas están dos palabras o resolver analogías como *king − man + woman ≈ queen*.

Este proyecto entrena seis modelos y los compara:

- **Semánticos:** Word2Vec y GloVe, que aprenden del contexto en que aparece cada palabra en el texto.
- **Estructural:** DeepWalk, que aprende de un grafo donde dos palabras están unidas si aparecen juntas.
- **Híbridos (la propuesta de la tesis):** combinan Word2Vec y DeepWalk de tres maneras: concatenación, suma ponderada y PCA.

## Cómo usar los modelos

Los seis modelos ya entrenados están publicados en la [release v1.0](https://github.com/Eutanasi0/WORD-GRAPH-EMBEDDINGS/releases/tag/v1.0). **No hace falta ejecutar el pipeline ni tener una máquina potente para usarlos.**

### Opción 1. Probarlo en el navegador (sin instalar nada)

Haz clic en [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eutanasi0/WORD-GRAPH-EMBEDDINGS/blob/main/notebooks/demo.ipynb) y ejecuta las celdas en orden (`Entorno de ejecución → Ejecutar todas`). El notebook descarga los modelos y muestra palabras similares, analogías y similitudes. Puedes cambiar las palabras y volver a ejecutar.

### Opción 2. Probarlo desde la terminal

Solo necesitas Python 3.9 o superior:

```bash
git clone https://github.com/Eutanasi0/WORD-GRAPH-EMBEDDINGS.git
cd WORD-GRAPH-EMBEDDINGS
pip install gensim
```

Palabras más parecidas, comparando Word2Vec con el híbrido PCA:

```bash
python demo.py king computer river
```

```text
Vecinos de 'king':
  word2vec         prince (0.80), duke (0.73), vii (0.72), queen (0.72), throne (0.72)
  hybrid_pca       prince (0.76), queen (0.69), iii (0.67), throne (0.67), duke (0.67)
```

Analogías (`A − B + C`):

```bash
python demo.py --analogy king man woman        # queen
python demo.py --analogy paris france germany  # berlin
```

Otras opciones:

```bash
python demo.py --model hybrid_concat music     # comparar con otro híbrido
python demo.py --topn 10 computer              # mostrar 10 vecinos
python demo.py --help
```

La primera vez se descargan los modelos (~12 MB cada uno) y quedan guardados en `~/.cache/word-graph-embeddings`, así que las siguientes ejecuciones son instantáneas.

### Opción 3. Usarlo en tu propio código Python

Desde la carpeta del repositorio:

```python
from pretrained import load

kv = load("hybrid_pca")   # devuelve un KeyedVectors de gensim

kv.most_similar("computer", topn=5)                              # palabras parecidas
kv.similarity("car", "truck")                                    # 0.64: muy relacionadas
kv.similarity("car", "philosophy")                               # -0.10: nada relacionadas
kv.most_similar(positive=["king", "woman"], negative=["man"])    # queen
kv.doesnt_match(["dog", "cat", "horse", "computer"])             # computer: la que no encaja
kv["music"]                                                      # el vector (100 números)
```

`kv` es un objeto [`KeyedVectors` de gensim](https://radimrehurek.com/gensim/models/keyedvectors.html), así que admite todas sus funciones.

### Opción 4. Descargar solo los archivos

Si no quieres clonar el repositorio, descarga el archivo `*_vectors.txt` que necesites de la [release v1.0](https://github.com/Eutanasi0/WORD-GRAPH-EMBEDDINGS/releases/tag/v1.0) y cárgalo con gensim:

```python
from gensim.models import KeyedVectors

kv = KeyedVectors.load_word2vec_format("hybrid_pca_vectors.txt")
```

Son archivos de texto en el formato estándar de Word2Vec: la primera línea indica el número de palabras y de dimensiones, y cada línea siguiente es una palabra seguida de su vector. También se pueden leer desde otros lenguajes o librerías.

### Qué modelo elegir

| Nombre en `load()` | Archivo | Dimensiones | Descripción |
|---|---|---|---|
| `hybrid_pca` | `hybrid_pca_vectors.txt` | 100 | **Recomendado.** El mejor híbrido: igual a Word2Vec en las tres pruebas y superior a GloVe. |
| `hybrid_concat` | `hybrid_concat_vectors.txt` | 200 | Híbrido por concatenación. El mejor en categorización (74.84 %). |
| `hybrid_weighted` | `hybrid_weighted_vectors.txt` | 100 | Híbrido por suma ponderada (α = 0.5). |
| `word2vec` | `word2vec_vectors.txt` | 100 | Línea base semántica (Skip-gram). |
| `glove` | `glove_vectors.txt` | 100 | Línea base semántica. |
| `deepwalk` | `deepwalk_vectors.txt` | 100 | Solo estructura del grafo; captura relaciones de co-ocurrencia, no de significado. |

### Problemas frecuentes

- **`KeyError: "Key 'xxx' not present"`:** la palabra no está en el vocabulario. Los modelos solo conocen las 10,000 palabras más frecuentes del corpus, todas **en inglés y en minúsculas**. Comprueba antes con `"palabra" in kv`.
- **Error al descargar:** revisa tu conexión o descarga el archivo a mano (opción 4) y déjalo en `results/`. `pretrained.py` busca primero ahí.

### Limitaciones

Los vectores se entrenaron con [Text8](https://mattmahoney.net/dc/textdata.html) (~17 millones de palabras de Wikipedia en inglés) y cubren solo 10,000 palabras. Sirven para experimentar, enseñar y reproducir la tesis, no como embeddings de producción.

## Resultados

| Modelo | SimLex-999 (Spearman) | SC53 (exactitud) | Analogías (exactitud) |
|---|---|---|---|
| Word2Vec | 0.2611 | 74.53 % | 55.44 % |
| GloVe | 0.1462 | 54.97 % | 22.45 % |
| DeepWalk | 0.1182 | 17.39 % | 0.17 % |
| Híbrido concatenación | 0.2496 | 74.84 % | 52.21 % |
| Híbrido suma ponderada | 0.2395 | 72.67 % | 43.13 % |
| Híbrido PCA | 0.2558 | 73.60 % | 54.71 % |

Cobertura: 649 de 999 pares en SimLex-999, 322 palabras de 50 categorías en SC53 y 5,451 de 19,544 preguntas de analogías.

Resultados del análisis estadístico (p con corrección de Holm < 0.05):

- **Frente a Word2Vec:** ningún híbrido difiere significativamente en SimLex-999 ni en SC53. En analogías, concatenación y suma ponderada son significativamente inferiores; PCA no difiere significativamente.
- **Frente a GloVe:** los tres híbridos son significativamente superiores en SC53 y analogías. En SimLex-999 solo el híbrido PCA es significativamente superior.

El detalle completo está en `results/statistical_tests.csv`.

## Reproducir la tesis desde cero

Esta sección es para quien quiera **entrenar los modelos desde cero** y repetir todos los experimentos. Para solo usar los modelos, basta con la sección anterior.

### Estructura del proyecto

```
word-graph-embeddings/
├── data/
│   ├── raw/text8.gz                 # Corpus Text8 original
│   ├── processed/                   # Corpus filtrado y vocabulario (generados)
│   └── evaluation/                  # Conjuntos de evaluación
│       ├── simlex/SimLex-999.tsv
│       ├── categorization/semcat.txt
│       └── analogies/questions-words.txt
├── preprocessing/prepare_corpus.py  # Fase 1: preprocesamiento
├── graph/
│   ├── construction.py              # Fase 2: grafo de co-ocurrencia
│   └── random_walks.py              # Fase 3: recorridos aleatorios
├── models/
│   ├── deepwalk.py                  # Fase 3: DeepWalk
│   ├── word2vec.py                  # Fase 4: Word2Vec
│   ├── glove.py                     # Fase 4: GloVe
│   ├── hybrid.py                    # Fase 4: modelos híbridos
│   └── export_hybrids.py            # Fase 4: exporta los híbridos a formato Word2Vec
├── evaluation/
│   ├── evaluate_similarity.py       # Fase 5.1: SimLex-999
│   ├── evaluate_categorization.py   # Fase 5.2: SC53
│   ├── evaluate_analogies.py        # Fase 5.3: Google Analogy Test
│   └── statistical_tests.py         # Fase 6: pruebas estadísticas
├── figures/
│   ├── generar_figuras.py           # Fase 7: figuras 2 a 9 de la tesis
│   └── figura_N.{png,pdf}           # Figuras generadas (300 ppp y vectorial)
├── results/                         # Modelos, vectores y resultados (generados)
├── notebooks/demo.ipynb             # Demo para Colab con los modelos preentrenados
├── pretrained.py                    # Carga los vectores (los descarga si no existen)
├── demo.py                          # Demo de terminal: vecinos y analogías
└── requirements.txt
```

### Requisitos

- Python 3.12
- Git
- Unos 2 GB libres en disco (el grafo de co-ocurrencia ocupa ~1 GB)
- Se recomiendan 8 GB de RAM o más para construir el grafo

### Instalación

#### 1. Clonar el repositorio

```bash
git clone https://github.com/Eutanasi0/WORD-GRAPH-EMBEDDINGS.git
cd WORD-GRAPH-EMBEDDINGS
```

#### 2. Crear y activar el entorno virtual

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

#### 3. Instalar las dependencias

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Ejecución del pipeline

**Todos los comandos se ejecutan desde la raíz del proyecto** con el entorno virtual activado, porque los scripts usan rutas relativas a esa carpeta.

Los archivos pesados (grafo, recorridos, modelos y vectores) no se versionan en Git: se regeneran ejecutando las fases en orden.

#### Fase 1. Preprocesamiento del corpus

```bash
python preprocessing/prepare_corpus.py
```

Selecciona las 10,000 palabras más frecuentes de Text8 (frecuencia mínima 5) y filtra el corpus.

Genera: `data/processed/text8_filtered.txt`, `data/processed/vocabulary.txt`.

#### Fase 2. Construcción del grafo de co-ocurrencia

```bash
python graph/construction.py
```

Construye un grafo no dirigido y ponderado (ventana de 5 palabras): 10,000 nodos y 7,410,551 aristas.

Genera: `graph/cooccurrence_edges.csv`, `graph/cooccurrence_graph.graphml`, `graph/cooccurrence_graph.pkl`.

#### Fase 3. DeepWalk

```bash
python graph/random_walks.py
python models/deepwalk.py
```

Genera 5 recorridos aleatorios por nodo (longitud 40) y entrena Skip-gram sobre ellos (vectores de 100 dimensiones).

Genera: `graph/random_walks.txt`, `results/deepwalk.model`, `results/deepwalk_vectors.txt`.

#### Fase 4. Modelos semánticos e híbridos

```bash
python models/word2vec.py
python models/glove.py
python models/hybrid.py
python models/export_hybrids.py
```

`hybrid.py` necesita que Word2Vec y DeepWalk estén entrenados.

Genera: `results/word2vec.model`, `results/word2vec_vectors.txt`, `results/glove.model`, `results/glove_vectors.txt`, `results/hybrid_concat.npy`, `results/hybrid_weighted.npy`, `results/hybrid_pca.npy`, `results/hybrid_vocabulary.txt` y, con `export_hybrids.py`, `results/hybrid_{concat,weighted,pca}_vectors.txt`.

#### Fase 5. Evaluación

```bash
python evaluation/evaluate_similarity.py
python evaluation/evaluate_categorization.py
python evaluation/evaluate_analogies.py
```

Genera: `results/simlex_results.csv`, `results/simlex_predictions.csv`, `results/categorization_results.csv`, `results/categorization_predictions.csv`, `results/analogy_results.csv`, `results/analogy_category_results.csv`, `results/analogy_predictions.csv`.

#### Fase 6. Análisis estadístico

```bash
python evaluation/statistical_tests.py
```

Compara Word2Vec contra los otros cinco modelos y GloVe contra los tres híbridos (24 comparaciones en total):

- SimLex-999: permutación pareada (5,000 permutaciones) e intervalo de confianza bootstrap del 95 % (2,000 iteraciones).
- SC53 y Google Analogy Test: prueba exacta de McNemar.
- Corrección de Holm sobre todas las comparaciones.

Genera: `results/statistical_tests.csv`.

#### Fase 7. Figuras de la tesis

```bash
python figures/generar_figuras.py
```

Genera las figuras 2 a 9 (capítulos V y VI) a partir del grafo, los recorridos y los resultados de las fases anteriores.

Genera: `figures/figura_2.png` … `figures/figura_9.png` (300 ppp) y sus versiones `.pdf`.

#### Ejecutar todo de una vez

Linux / macOS:

```bash
python preprocessing/prepare_corpus.py && \
python graph/construction.py && \
python graph/random_walks.py && \
python models/deepwalk.py && \
python models/word2vec.py && \
python models/glove.py && \
python models/hybrid.py && \
python models/export_hybrids.py && \
python evaluation/evaluate_similarity.py && \
python evaluation/evaluate_categorization.py && \
python evaluation/evaluate_analogies.py && \
python evaluation/statistical_tests.py && \
python figures/generar_figuras.py
```

Si ya tienes los modelos entrenados y solo quieres repetir la evaluación, basta con ejecutar las fases 5 y 6.
