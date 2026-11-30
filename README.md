# WORD-GRAPH-EMBEDDINGS

Comparación de representaciones vectoriales de palabras semánticas (Word2Vec, GloVe), estructurales (DeepWalk sobre un grafo de co-ocurrencia) e híbridas (concatenación, suma ponderada y PCA), evaluadas en similitud léxica, categorización conceptual y analogías, con análisis de significancia estadística.

## Estructura del proyecto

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
│   └── hybrid.py                    # Fase 4: modelos híbridos
├── evaluation/
│   ├── evaluate_similarity.py       # Fase 5.1: SimLex-999
│   ├── evaluate_categorization.py   # Fase 5.2: SC53
│   ├── evaluate_analogies.py        # Fase 5.3: Google Analogy Test
│   └── statistical_tests.py         # Fase 6: pruebas estadísticas
├── results/                         # Modelos, vectores y resultados (generados)
└── requirements.txt
```

## Requisitos

- Python 3.12
- Git
- Unos 2 GB libres en disco (el grafo de co-ocurrencia ocupa ~1 GB)
- Se recomiendan 8 GB de RAM o más para construir el grafo

## Instalación

### 1. Clonar el repositorio

```bash
git clone https://github.com/Eutanasi0/WORD-GRAPH-EMBEDDINGS.git
cd WORD-GRAPH-EMBEDDINGS
```

### 2. Crear y activar el entorno virtual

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

### 3. Instalar las dependencias

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Ejecución del pipeline

**Todos los comandos se ejecutan desde la raíz del proyecto** con el entorno virtual activado, porque los scripts usan rutas relativas a esa carpeta.

Los archivos pesados (grafo, recorridos, modelos y vectores) no se versionan en Git: se regeneran ejecutando las fases en orden.

### Fase 1. Preprocesamiento del corpus

```bash
python preprocessing/prepare_corpus.py
```

Selecciona las 10,000 palabras más frecuentes de Text8 (frecuencia mínima 5) y filtra el corpus.

Genera: `data/processed/text8_filtered.txt`, `data/processed/vocabulary.txt`.

### Fase 2. Construcción del grafo de co-ocurrencia

```bash
python graph/construction.py
```

Construye un grafo no dirigido y ponderado (ventana de 5 palabras): 10,000 nodos y 7,410,551 aristas.

Genera: `graph/cooccurrence_edges.csv`, `graph/cooccurrence_graph.graphml`, `graph/cooccurrence_graph.pkl`.

### Fase 3. DeepWalk

```bash
python graph/random_walks.py
python models/deepwalk.py
```

Genera 5 recorridos aleatorios por nodo (longitud 40) y entrena Skip-gram sobre ellos (vectores de 100 dimensiones).

Genera: `graph/random_walks.txt`, `results/deepwalk.model`, `results/deepwalk_vectors.txt`.

### Fase 4. Modelos semánticos e híbridos

```bash
python models/word2vec.py
python models/glove.py
python models/hybrid.py
```

`hybrid.py` necesita que Word2Vec y DeepWalk estén entrenados.

Genera: `results/word2vec.model`, `results/word2vec_vectors.txt`, `results/glove.model`, `results/glove_vectors.txt`, `results/hybrid_concat.npy`, `results/hybrid_weighted.npy`, `results/hybrid_pca.npy`, `results/hybrid_vocabulary.txt`.

### Fase 5. Evaluación

```bash
python evaluation/evaluate_similarity.py
python evaluation/evaluate_categorization.py
python evaluation/evaluate_analogies.py
```

Genera: `results/simlex_results.csv`, `results/simlex_predictions.csv`, `results/categorization_results.csv`, `results/categorization_predictions.csv`, `results/analogy_results.csv`, `results/analogy_category_results.csv`, `results/analogy_predictions.csv`.

### Fase 6. Análisis estadístico

```bash
python evaluation/statistical_tests.py
```

Compara Word2Vec contra los otros cinco modelos y GloVe contra los tres híbridos (24 comparaciones en total):

- SimLex-999: permutación pareada (5,000 permutaciones) e intervalo de confianza bootstrap del 95 % (2,000 iteraciones).
- SC53 y Google Analogy Test: prueba exacta de McNemar.
- Corrección de Holm sobre todas las comparaciones.

Genera: `results/statistical_tests.csv`.

### Ejecutar todo de una vez

Linux / macOS:

```bash
python preprocessing/prepare_corpus.py && \
python graph/construction.py && \
python graph/random_walks.py && \
python models/deepwalk.py && \
python models/word2vec.py && \
python models/glove.py && \
python models/hybrid.py && \
python evaluation/evaluate_similarity.py && \
python evaluation/evaluate_categorization.py && \
python evaluation/evaluate_analogies.py && \
python evaluation/statistical_tests.py
```

Si ya tienes los modelos entrenados y solo quieres repetir la evaluación, basta con ejecutar las fases 5 y 6.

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
