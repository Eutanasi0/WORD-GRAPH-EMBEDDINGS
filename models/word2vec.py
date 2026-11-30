
from pathlib import Path

from gensim.models import Word2Vec


CORPUS_PATH = Path("data/processed/text8_filtered.txt")
OUTPUT_DIR = Path("results")

MODEL_PATH = OUTPUT_DIR / "word2vec.model"
VECTORS_PATH = OUTPUT_DIR / "word2vec_vectors.txt"

VECTOR_SIZE = 100
WINDOW_SIZE = 5
EPOCHS = 5
MIN_COUNT = 1
SEED = 42


class CorpusIterator:
    """Lee el corpus línea por línea sin cargarlo completo en RAM."""

    def __iter__(self):
        with CORPUS_PATH.open("r", encoding="utf-8") as file:
            for line in file:
                words = line.split()
                if words:
                    yield words


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not CORPUS_PATH.exists():
        raise FileNotFoundError(f"No se encontró: {CORPUS_PATH}")

    print("1. Entrenando Word2Vec...")

    model = Word2Vec(
        sentences=CorpusIterator(),
        vector_size=VECTOR_SIZE,
        window=WINDOW_SIZE,
        min_count=MIN_COUNT,
        sg=1,
        workers=4,
        epochs=EPOCHS,
        seed=SEED
    )

    print("\n2. Guardando modelo...")
    model.save(str(MODEL_PATH))

    model.wv.save_word2vec_format(
        str(VECTORS_PATH),
        binary=False
    )

    print("\nWORD2VEC COMPLETADO")
    print(f"Palabras: {len(model.wv)}")
    print(f"Dimensiones: {model.vector_size}")
    print(f"Modelo: {MODEL_PATH}")
    print(f"Vectores: {VECTORS_PATH}")

    if "computer" in model.wv:
        print("\nPalabras similares a computer:")
        for word, score in model.wv.most_similar("computer", topn=5):
            print(f"{word}: {score:.4f}")


if __name__ == "__main__":
    main()
