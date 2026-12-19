"""Carga los vectores preentrenados sin ejecutar el pipeline.

Uso:
    from pretrained import load
    kv = load("hybrid_pca")
    kv.most_similar("king")

Busca primero el archivo en results/ (si entrenaste los modelos) y, si no
existe, lo descarga una sola vez desde la release de GitHub a ~/.cache.
"""

import sys
import urllib.request
from pathlib import Path

from gensim.models import KeyedVectors


RELEASE_URL = (
    "https://github.com/Eutanasi0/WORD-GRAPH-EMBEDDINGS"
    "/releases/download/v1.0"
)

MODELS = {
    "word2vec": "Word2Vec (Skip-gram, 100 dim)",
    "glove": "GloVe (100 dim)",
    "deepwalk": "DeepWalk sobre el grafo de co-ocurrencia (100 dim)",
    "hybrid_concat": "Híbrido por concatenación (200 dim)",
    "hybrid_weighted": "Híbrido por suma ponderada (100 dim)",
    "hybrid_pca": "Híbrido con PCA (100 dim)",
}

LOCAL_DIR = Path(__file__).resolve().parent / "results"
CACHE_DIR = Path.home() / ".cache" / "word-graph-embeddings"


def _path_for(name):
    filename = f"{name}_vectors.txt"

    local_path = LOCAL_DIR / filename
    if local_path.exists():
        return local_path

    cached_path = CACHE_DIR / filename
    if not cached_path.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Descargando {filename}...", file=sys.stderr)
        partial_path = cached_path.with_suffix(".part")
        urllib.request.urlretrieve(f"{RELEASE_URL}/{filename}", partial_path)
        partial_path.rename(cached_path)

    return cached_path


def load(name="hybrid_pca"):
    """Devuelve un KeyedVectors de gensim con los vectores del modelo."""
    if name not in MODELS:
        raise ValueError(f"Modelo desconocido: {name}. Opciones: {list(MODELS)}")

    return KeyedVectors.load_word2vec_format(str(_path_for(name)))
