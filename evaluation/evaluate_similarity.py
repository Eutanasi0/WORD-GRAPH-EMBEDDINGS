
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from gensim.models import Word2Vec, KeyedVectors


DATASET_PATH = Path("data/evaluation/simlex/SimLex-999.tsv")
RESULTS_DIR = Path("results")

OUTPUT_PATH = RESULTS_DIR / "simlex_results.csv"
PREDICTIONS_PATH = RESULTS_DIR / "simlex_predictions.csv"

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
        vectors = np.load(path)
        return {
            word: vectors[index]
            for index, word in enumerate(vocabulary)
        }

    raise ValueError(f"Formato no reconocido: {filename}")


def cosine_similarity(vector_a, vector_b):
    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    if norm_a == 0 or norm_b == 0:
        return None

    return float(
        np.dot(vector_a, vector_b) / (norm_a * norm_b)
    )


def main():
    print("1. Cargando SimLex-999...")
    dataset = pd.read_csv(DATASET_PATH, sep="\t")

    print(f"Pares disponibles: {len(dataset)}")

    print("\n2. Cargando vocabulario...")
    vocabulary = (
        RESULTS_DIR / "hybrid_vocabulary.txt"
    ).read_text(encoding="utf-8").splitlines()

    predictions = {}
    results = []

    print("\n3. Evaluando modelos...\n")

    for name, filename in MODELS.items():
        print(f"Evaluando {name}...")

        vectors = load_model(filename, vocabulary)

        human_scores = []
        model_scores = []
        valid_rows = []

        for index, row in dataset.iterrows():
            word1 = str(row["word1"]).lower()
            word2 = str(row["word2"]).lower()

            if word1 not in vectors or word2 not in vectors:
                continue

            similarity = cosine_similarity(
                vectors[word1],
                vectors[word2]
            )

            if similarity is None:
                continue

            human_scores.append(float(row["SimLex999"]))
            model_scores.append(similarity)

            valid_rows.append({
                "indice": index,
                "palabra1": word1,
                "palabra2": word2,
                "similitud_humana": float(row["SimLex999"]),
                "similitud_modelo": similarity,
            })

        if len(valid_rows) < 2:
            correlation = np.nan
        else:
            correlation = spearmanr(
                human_scores,
                model_scores
            ).statistic

        results.append({
            "modelo": name,
            "pares_evaluados": len(valid_rows),
            "pares_totales": len(dataset),
            "cobertura": len(valid_rows) / len(dataset),
            "spearman": correlation,
        })

        predictions[name] = {
            item["indice"]: item["similitud_modelo"]
            for item in valid_rows
        }

        print(f"  Pares: {len(valid_rows)}/{len(dataset)}")
        print(f"  Spearman: {correlation:.4f}")

        del vectors

    print("\n4. Guardando predicciones individuales...")

    prediction_rows = []

    # Solo pares evaluados por todos los modelos
    common_indices = set.intersection(
        *(set(values.keys()) for values in predictions.values())
    )

    for index in sorted(common_indices):
        row = dataset.loc[index]

        record = {
            "indice": index,
            "palabra1": str(row["word1"]).lower(),
            "palabra2": str(row["word2"]).lower(),
            "similitud_humana": float(row["SimLex999"]),
        }

        for name in MODELS:
            record[name] = predictions[name][index]

        prediction_rows.append(record)

    predictions_df = pd.DataFrame(prediction_rows)
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    results_df = pd.DataFrame(results).sort_values(
        by="spearman",
        ascending=False
    )

    results_df.to_csv(OUTPUT_PATH, index=False)

    print(f"Pares comunes guardados: {len(predictions_df)}")
    print(f"Predicciones: {PREDICTIONS_PATH}")

    print("\nRESULTADOS FINALES")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
