
from pathlib import Path

from gensim.models import Word2Vec


WALKS_PATH = Path("graph/random_walks.txt")
OUTPUT_DIR = Path("results")
MODEL_PATH = OUTPUT_DIR / "deepwalk.model"
VECTORS_PATH = OUTPUT_DIR / "deepwalk_vectors.txt"

# Parámetros de DeepWalk
VECTOR_SIZE = 100
WINDOW_SIZE = 5
MIN_COUNT = 1
EPOCHS = 5
WORKERS = 4
SEED = 42


def load_walks(path):
    """Carga los recorridos como secuencias de palabras."""
    walks = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            walk = line.strip().split()

            if walk:
                walks.append(walk)

    return walks


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not WALKS_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo: {WALKS_PATH}"
        )

    print("1. Cargando recorridos...")
    walks = load_walks(WALKS_PATH)
    print(f"Recorridos cargados: {len(walks)}")

    print("\n2. Entrenando modelo DeepWalk...")

    model = Word2Vec(
        sentences=walks,
        vector_size=VECTOR_SIZE,
        window=WINDOW_SIZE,
        min_count=MIN_COUNT,
        sg=1,
        workers=WORKERS,
        epochs=EPOCHS,
        seed=SEED
    )

    print("\n3. Guardando modelo...")
    model.save(str(MODEL_PATH))

    model.wv.save_word2vec_format(
        str(VECTORS_PATH),
        binary=False
    )

    print("\nDEEPWALK COMPLETADO")
    print(f"Palabras representadas: {len(model.wv)}")
    print(f"Dimensiones: {model.vector_size}")
    print(f"Modelo: {MODEL_PATH}")
    print(f"Vectores: {VECTORS_PATH}")

    # Ejemplo de consulta
    example_word = "computer"

    if example_word in model.wv:
        print(f"\nPalabras similares a '{example_word}':")
        for word, similarity in model.wv.most_similar(
            example_word,
            topn=5
        ):
            print(f"{word}: {similarity:.4f}")


if __name__ == "__main__":
    main()
