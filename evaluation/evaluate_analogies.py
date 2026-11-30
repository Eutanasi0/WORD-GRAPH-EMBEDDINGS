
from pathlib import Path
import csv
import numpy as np

from gensim.models import Word2Vec, KeyedVectors


BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data/evaluation/analogies/questions-words.txt"
RESULTS = BASE / "results"

BATCH_SIZE = 128


def load_questions():
    categories = {}
    current_category = None

    with open(DATA, encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            if line.startswith(":"):
                current_category = line[1:].strip()
                categories[current_category] = []
                continue

            words = line.lower().split()

            if len(words) == 4 and current_category:
                categories[current_category].append(tuple(words))

    return categories


def normalize_vectors(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)

    return matrix / np.maximum(norms, 1e-12)


def evaluate_model(name, vectors, questions, word_to_index):

    vectors = normalize_vectors(vectors)

    total = sum(len(items) for items in questions.values())
    evaluated = 0
    correct = 0

    category_results = []
    individual_predictions = []

    for category, items in questions.items():

        valid_questions = [
            q for q in items
            if all(word in word_to_index for word in q)
        ]

        category_correct = 0
        category_evaluated = 0

        for start in range(0, len(valid_questions), BATCH_SIZE):

            batch = valid_questions[start:start + BATCH_SIZE]

            a = np.array([
                vectors[word_to_index[q[0]]] for q in batch
            ])

            b = np.array([
                vectors[word_to_index[q[1]]] for q in batch
            ])

            c = np.array([
                vectors[word_to_index[q[2]]] for q in batch
            ])

            expected = np.array([
                word_to_index[q[3]] for q in batch
            ])

            # 3CosAdd: b - a + c
            targets = b - a + c

            norms = np.linalg.norm(targets, axis=1, keepdims=True)
            targets = targets / np.maximum(norms, 1e-12)

            similarities = targets @ vectors.T

            # Excluir las tres palabras de entrada
            for i, q in enumerate(batch):
                for word in q[:3]:
                    similarities[i, word_to_index[word]] = -np.inf

            predictions = np.argmax(similarities, axis=1)

            batch_correct = int(np.sum(predictions == expected))

            category_correct += batch_correct
            category_evaluated += len(batch)

            # Guardar predicciones individuales
            for i, q in enumerate(batch):

                predicted_word = common_vocab_global[
                    predictions[i]
                ]

                individual_predictions.append({
                    "modelo": name,
                    "categoria": category,
                    "palabra_a": q[0],
                    "palabra_b": q[1],
                    "palabra_c": q[2],
                    "respuesta_correcta": q[3],
                    "respuesta_predicha": predicted_word,
                    "correcto": int(predictions[i] == expected[i]),
                })

        correct += category_correct
        evaluated += category_evaluated

        category_results.append({
            "modelo": name,
            "categoria": category,
            "preguntas_totales": len(items),
            "preguntas_evaluadas": category_evaluated,
            "accuracy": (
                category_correct / category_evaluated
                if category_evaluated else 0
            ),
        })

        print(
            f"  {category}: "
            f"{category_correct}/{category_evaluated}"
        )

    return {
        "modelo": name,
        "preguntas_totales": total,
        "preguntas_evaluadas": evaluated,
        "cobertura": evaluated / total if total else 0,
        "accuracy": correct / evaluated if evaluated else 0,
    }, category_results, individual_predictions


def main():
    global common_vocab_global

    print("1. Cargando analogías...")
    questions = load_questions()

    total_questions = sum(len(v) for v in questions.values())

    print(f"Categorías: {len(questions)}")
    print(f"Preguntas: {total_questions}")

    print("\n2. Cargando modelos...")

    word2vec = Word2Vec.load(
        str(RESULTS / "word2vec.model")
    ).wv

    deepwalk = Word2Vec.load(
        str(RESULTS / "deepwalk.model")
    ).wv

    glove = KeyedVectors.load(
        str(RESULTS / "glove.model")
    )

    hybrid_vocab = (
        RESULTS / "hybrid_vocabulary.txt"
    ).read_text(encoding="utf-8").splitlines()

    hybrid_matrices = {
        "Hibrido concatenacion": np.load(
            RESULTS / "hybrid_concat.npy"
        ),
        "Hibrido suma ponderada": np.load(
            RESULTS / "hybrid_weighted.npy"
        ),
        "Hibrido PCA": np.load(
            RESULTS / "hybrid_pca.npy"
        ),
    }

    print("\n3. Construyendo vocabulario común...")

    common_vocab = [
        word for word in hybrid_vocab
        if word in word2vec.key_to_index
        and word in deepwalk.key_to_index
        and word in glove.key_to_index
    ]

    common_vocab_global = common_vocab

    word_to_index = {
        word: i for i, word in enumerate(common_vocab)
    }

    hybrid_indices = {
        word: i for i, word in enumerate(hybrid_vocab)
    }

    print(f"Palabras comunes: {len(common_vocab)}")

    models = {
        "Word2Vec": np.array([
            word2vec[word] for word in common_vocab
        ]),

        "GloVe": np.array([
            glove[word] for word in common_vocab
        ]),

        "DeepWalk": np.array([
            deepwalk[word] for word in common_vocab
        ]),
    }

    for name, matrix in hybrid_matrices.items():

        if matrix.shape[0] != len(hybrid_vocab):
            raise ValueError(
                f"{name}: dimensiones incompatibles con el vocabulario"
            )

        indices = [
            hybrid_indices[word] for word in common_vocab
        ]

        models[name] = matrix[indices]

    print("\n4. Evaluando modelos con 3CosAdd...")

    global_results = []
    all_category_results = []
    all_predictions = []

    for name, vectors in models.items():

        print(f"\nEvaluando {name}...")

        result, category_results, predictions = evaluate_model(
            name,
            vectors,
            questions,
            word_to_index
        )

        global_results.append(result)
        all_category_results.extend(category_results)
        all_predictions.extend(predictions)

        print(
            f"  Preguntas: {result['preguntas_evaluadas']}/"
            f"{total_questions}"
        )

        print(f"  Cobertura: {result['cobertura']:.2%}")
        print(f"  Accuracy: {result['accuracy']:.4f}")

    RESULTS.mkdir(exist_ok=True)

    # Guardar resultados globales
    global_path = RESULTS / "analogy_results.csv"

    with open(global_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=global_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(global_results)

    # Guardar resultados por categoría
    category_path = RESULTS / "analogy_category_results.csv"

    with open(category_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=all_category_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(all_category_results)

    # Guardar predicciones individuales
    predictions_path = RESULTS / "analogy_predictions.csv"

    with open(
        predictions_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=all_predictions[0].keys()
        )

        writer.writeheader()
        writer.writerows(all_predictions)

    print("\nRESULTADOS FINALES")

    for result in sorted(
        global_results,
        key=lambda x: x["accuracy"],
        reverse=True
    ):
        print(
            f"{result['modelo']:<28} "
            f"Accuracy: {result['accuracy']:.4f} | "
            f"Cobertura: {result['cobertura']:.2%} | "
            f"Preguntas: {result['preguntas_evaluadas']}"
        )

    print(f"\nResultados globales: {global_path}")
    print(f"Resultados por categoría: {category_path}")
    print(f"Predicciones individuales: {predictions_path}")


if __name__ == "__main__":
    main()
