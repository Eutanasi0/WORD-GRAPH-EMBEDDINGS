from pathlib import Path

import numpy as np
from gensim.models import KeyedVectors


RESULTS_DIR = Path("results")
VOCABULARY_PATH = RESULTS_DIR / "hybrid_vocabulary.txt"

HYBRIDS = ["hybrid_concat", "hybrid_weighted", "hybrid_pca"]


def main():
    """Exporta los híbridos (.npy + vocabulario) al formato de texto de Word2Vec.

    Así cualquiera puede cargarlos con
    KeyedVectors.load_word2vec_format(...) sin depender de este pipeline.
    """
    vocabulary = VOCABULARY_PATH.read_text(encoding="utf-8").split("\n")
    vocabulary = [word for word in vocabulary if word]

    for name in HYBRIDS:
        matrix = np.load(RESULTS_DIR / f"{name}.npy")

        if matrix.shape[0] != len(vocabulary):
            raise ValueError(
                f"{name}: {matrix.shape[0]} filas y "
                f"{len(vocabulary)} palabras en el vocabulario."
            )

        vectors = KeyedVectors(vector_size=matrix.shape[1])
        vectors.add_vectors(vocabulary, matrix.astype(np.float32))

        output_path = RESULTS_DIR / f"{name}_vectors.txt"
        vectors.save_word2vec_format(str(output_path), binary=False)

        print(f"{name}: {matrix.shape} -> {output_path}")

    print("\nHÍBRIDOS EXPORTADOS CORRECTAMENTE")


if __name__ == "__main__":
    main()
