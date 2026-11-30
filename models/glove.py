
from pathlib import Path

from glovpy import GloVe
from glovpy.utils import reusable


CORPUS_PATH = Path("data/processed/text8_filtered.txt")
OUTPUT_DIR = Path("results")

MODEL_PATH = OUTPUT_DIR / "glove.model"
VECTORS_PATH = OUTPUT_DIR / "glove_vectors.txt"

VECTOR_SIZE = 100
WINDOW_SIZE = 5
EPOCHS = 10
MIN_COUNT = 1
THREADS = 4


@reusable
def load_corpus():
    """Lee el corpus línea por línea y permite varias pasadas."""
    with CORPUS_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            words = line.split()

            if words:
                yield words


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not CORPUS_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el corpus: {CORPUS_PATH}"
        )

    print("1. Configurando GloVe...")

    model = GloVe(
        vector_size=VECTOR_SIZE,
        window_size=WINDOW_SIZE,
        symmetric=True,
        distance_weighting=True,
        min_count=MIN_COUNT,
        iter=EPOCHS,
        threads=THREADS,
        memory=4.0
    )

    print("\n2. Entrenando GloVe...")
    model.train(load_corpus())

    print("\n3. Guardando modelo...")
    model.wv.save(str(MODEL_PATH))

    print("\n4. Exportando vectores...")

    model.wv.save_word2vec_format(
        str(VECTORS_PATH),
        binary=False
    )

    print("\nGLOVE COMPLETADO")
    print(f"Palabras: {len(model.wv)}")
    print(f"Dimensiones: {model.wv.vector_size}")
    print(f"Modelo: {MODEL_PATH}")
    print(f"Vectores: {VECTORS_PATH}")

    if "computer" in model.wv:
        print("\nPalabras similares a computer:")

        for word, score in model.wv.most_similar(
            "computer",
            topn=5
        ):
            print(f"{word}: {score:.4f}")


if __name__ == "__main__":
    main()
