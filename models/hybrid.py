
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec
from sklearn.decomposition import PCA


WORD2VEC_PATH = Path("results/word2vec.model")
DEEPWALK_PATH = Path("results/deepwalk.model")
OUTPUT_DIR = Path("results")

VECTOR_SIZE = 100
ALPHA = 0.5
SEED = 42


def normalize_rows(matrix):
    """Normaliza cada vector para que tenga longitud unitaria."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Cargando modelos...")

    word2vec = Word2Vec.load(str(WORD2VEC_PATH))
    deepwalk = Word2Vec.load(str(DEEPWALK_PATH))

    # Utilizamos únicamente palabras presentes en ambos modelos.
    vocabulary = sorted(
        set(word2vec.wv.index_to_key)
        & set(deepwalk.wv.index_to_key)
    )

    if not vocabulary:
        raise ValueError("No existen palabras compartidas entre los modelos.")

    print(f"Palabras compartidas: {len(vocabulary)}")

    print("\n2. Extrayendo vectores...")

    W = np.vstack([word2vec.wv[word] for word in vocabulary])
    D = np.vstack([deepwalk.wv[word] for word in vocabulary])

    if W.shape[1] != VECTOR_SIZE or D.shape[1] != VECTOR_SIZE:
        raise ValueError("Los modelos deben tener 100 dimensiones.")

    W = normalize_rows(W)
    D = normalize_rows(D)

    print(f"Word2Vec: {W.shape}")
    print(f"DeepWalk: {D.shape}")

    print("\n3. Alineando espacios vectoriales...")

    # Alineación ortogonal de Procrustes.
    U, _, Vt = np.linalg.svd(D.T @ W, full_matrices=False)
    rotation = U @ Vt
    D_aligned = D @ rotation

    print("\n4. Generando híbrido por concatenación...")

    hybrid_concat = np.concatenate(
        [W, D_aligned],
        axis=1
    )

    np.save(OUTPUT_DIR / "hybrid_concat.npy", hybrid_concat)

    print("\n5. Generando híbrido por suma ponderada...")

    hybrid_weighted = (
        ALPHA * W
        + (1.0 - ALPHA) * D_aligned
    )

    hybrid_weighted = normalize_rows(hybrid_weighted)

    np.save(OUTPUT_DIR / "hybrid_weighted.npy", hybrid_weighted)

    print("\n6. Generando híbrido con PCA...")

    pca = PCA(
        n_components=VECTOR_SIZE,
        random_state=SEED
    )

    hybrid_pca = pca.fit_transform(hybrid_concat)
    hybrid_pca = normalize_rows(hybrid_pca)

    np.save(OUTPUT_DIR / "hybrid_pca.npy", hybrid_pca)

    # Guardar el orden de las filas para identificar cada palabra.
    with (OUTPUT_DIR / "hybrid_vocabulary.txt").open(
        "w", encoding="utf-8"
    ) as file:
        for word in vocabulary:
            file.write(word + "\n")

    print("\nHÍBRIDOS GENERADOS CORRECTAMENTE")
    print(f"Palabras: {len(vocabulary)}")
    print(f"Concatenación: {hybrid_concat.shape}")
    print(f"Suma ponderada: {hybrid_weighted.shape}")
    print(f"PCA: {hybrid_pca.shape}")
    print(
        "Varianza explicada por PCA: "
        f"{pca.explained_variance_ratio_.sum():.4f}"
    )


if __name__ == "__main__":
    main()
