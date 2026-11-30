
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec, KeyedVectors


DATASET_PATH = Path("data/evaluation/categorization/semcat.txt")
RESULTS_DIR = Path("results")

OUTPUT_PATH = RESULTS_DIR / "categorization_results.csv"
PREDICTIONS_PATH = RESULTS_DIR / "categorization_predictions.csv"

MODELS = {
    "Word2Vec": "word2vec.model",
    "GloVe": "glove.model",
    "DeepWalk": "deepwalk.model",
    "Hibrido concatenacion": "hybrid_concat.npy",
    "Hibrido suma ponderada": "hybrid_weighted.npy",
    "Hibrido PCA": "hybrid_pca.npy",
}


def load_model(filename, vocabulary):
    path = RESULTS_DIR / filename

    if filename in ("word2vec.model", "deepwalk.model"):
        return Word2Vec.load(str(path)).wv

    if filename == "glove.model":
        return KeyedVectors.load(str(path))

    if filename.endswith(".npy"):
        matrix = np.load(path)

        return {
            word: matrix[index]
            for index, word in enumerate(vocabulary)
        }

    raise ValueError(f"Formato no reconocido: {filename}")


def get_vector(vectors, word):
    try:
        if word not in vectors:
            return None

        vector = np.asarray(vectors[word], dtype=np.float32)
        norm = np.linalg.norm(vector)

        if norm == 0:
            return None

        return vector / norm

    except (KeyError, TypeError):
        return None


def evaluate_model(name, vectors, categories):
    available_categories = []

    for category_index, category in enumerate(categories):
        available_words = []

        for word in category:
            vector = get_vector(vectors, word)

            if vector is not None:
                available_words.append((word, vector))

        if len(available_words) >= 2:
            available_categories.append(
                (category_index + 1, available_words)
            )

    # Calcular centroides completos de cada categoría
    centroids = []

    for category_id, category in available_categories:
        matrix = np.array([vector for _, vector in category])
        centroid = np.mean(matrix, axis=0)
        centroid /= np.linalg.norm(centroid)

        centroids.append(centroid)

    predictions = []

    # Evaluación Leave-One-Out
    for category_position, (category_id, category) in enumerate(
        available_categories
    ):

        for word_index, (word, vector) in enumerate(category):
            current_centroids = []

            for other_position, (_, other_category) in enumerate(
                available_categories
            ):

                if other_position == category_position:
                    remaining = [
                        v
                        for i, (_, v) in enumerate(other_category)
                        if i != word_index
                    ]

                    centroid = np.mean(remaining, axis=0)
                    centroid /= np.linalg.norm(centroid)

                else:
                    centroid = centroids[other_position]

                current_centroids.append(centroid)

            current_centroids = np.array(current_centroids)

            similarities = current_centroids @ vector
            predicted_position = int(np.argmax(similarities))

            predicted_category = available_categories[
                predicted_position
            ][0]

            predictions.append({
                "modelo": name,
                "palabra": word,
                "categoria_real": category_id,
                "categoria_predicha": predicted_category,
                "correcto": int(predicted_category == category_id),
            })

    return predictions


def main():
    print("1. Cargando categorías...")

    words = DATASET_PATH.read_text(
        encoding="utf-8"
    ).split()

    if len(words) != 530:
        raise ValueError(
            f"Se esperaban 530 palabras, pero hay {len(words)}."
        )

    categories = [
        words[i:i + 10]
        for i in range(0, len(words), 10)
    ]

    print(f"Palabras: {len(words)}")
    print(f"Categorías: {len(categories)}")

    print("\n2. Cargando vocabulario híbrido...")

    vocabulary = (
        RESULTS_DIR / "hybrid_vocabulary.txt"
    ).read_text(encoding="utf-8").splitlines()

    print("\n3. Cargando modelos...")

    loaded_models = {}

    for name, filename in MODELS.items():
        print(f"  Cargando {name}...")
        loaded_models[name] = load_model(filename, vocabulary)

    # Seleccionar palabras disponibles en todos los modelos
    print("\n4. Determinando palabras comunes...")

    common_categories = []

    for category in categories:
        common_words = [
            word
            for word in category
            if all(
                get_vector(vectors, word) is not None
                for vectors in loaded_models.values()
            )
        ]

        if len(common_words) >= 2:
            common_categories.append(common_words)

    total_evaluated = sum(
        len(category) for category in common_categories
    )

    print(f"Palabras comunes: {total_evaluated}/530")
    print(f"Categorías evaluadas: {len(common_categories)}/53")

    print("\n5. Evaluando modelos...\n")

    all_predictions = []

    for name, vectors in loaded_models.items():
        print(f"Evaluando {name}...")

        predictions = evaluate_model(
            name,
            vectors,
            common_categories
        )

        all_predictions.extend(predictions)

        correct = sum(p["correcto"] for p in predictions)
        accuracy = correct / len(predictions)

        print(f"  Palabras: {len(predictions)}")
        print(f"  Accuracy: {accuracy:.4f}\n")

    # Guardar predicciones individuales
    predictions_df = pd.DataFrame(all_predictions)

    predictions_df.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    # Crear resumen por modelo
    results = []

    for name in MODELS:
        model_predictions = predictions_df[
            predictions_df["modelo"] == name
        ]

        results.append({
            "modelo": name,
            "palabras_evaluadas": len(model_predictions),
            "palabras_totales": 530,
            "cobertura": total_evaluated / 530,
            "accuracy": model_predictions["correcto"].mean(),
            "categorias_evaluadas": len(common_categories),
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="accuracy",
        ascending=False
    )

    results_df.to_csv(OUTPUT_PATH, index=False)

    print("RESULTADOS FINALES")
    print(results_df.to_string(index=False))

    print(f"\nResumen guardado en: {OUTPUT_PATH}")
    print(f"Predicciones guardadas en: {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
