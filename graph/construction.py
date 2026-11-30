
from collections import Counter
from pathlib import Path
import csv
import pickle

import networkx as nx


# Rutas de entrada y salida
CORPUS_PATH = Path("data/processed/text8_filtered.txt")
VOCAB_PATH = Path("data/processed/vocabulary.txt")

OUTPUT_DIR = Path("graph")
EDGES_PATH = OUTPUT_DIR / "cooccurrence_edges.csv"
GRAPH_PATH = OUTPUT_DIR / "cooccurrence_graph.graphml"
PICKLE_PATH = OUTPUT_DIR / "cooccurrence_graph.pkl"

# Parámetros del grafo
WINDOW_SIZE = 5


def load_vocabulary(path):
    """Carga las palabras seleccionadas durante el preprocesamiento."""
    vocabulary = set()

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            word = line.strip().split("\t")[0]
            if word:
                vocabulary.add(word)

    return vocabulary


def count_cooccurrences(corpus_path, vocabulary):
    """Cuenta las coocurrencias entre palabras dentro de la ventana."""
    cooccurrences = Counter()

    with corpus_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            words = [
                word for word in line.split()
                if word in vocabulary
            ]

            for i, word in enumerate(words):
                end = min(i + WINDOW_SIZE + 1, len(words))

                for j in range(i + 1, end):
                    other_word = words[j]

                    # Evitamos conexiones de una palabra consigo misma
                    if word == other_word:
                        continue

                    # El grafo será no dirigido
                    pair = tuple(sorted((word, other_word)))
                    cooccurrences[pair] += 1

            if line_number % 1000 == 0:
                print(f"Líneas procesadas: {line_number}")

    return cooccurrences


def build_graph(vocabulary, cooccurrences):
    """Construye el grafo ponderado de coocurrencia."""
    graph = nx.Graph()

    # Cada palabra del vocabulario será un nodo
    graph.add_nodes_from(vocabulary)

    # Cada coocurrencia será una arista con su frecuencia como peso
    for (word1, word2), weight in cooccurrences.items():
        graph.add_edge(word1, word2, weight=weight)

    return graph


def save_results(graph, cooccurrences):
    """Guarda las aristas y el grafo generado."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Guardar lista de aristas y sus pesos
    with EDGES_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["word1", "word2", "weight"])

        for (word1, word2), weight in cooccurrences.items():
            writer.writerow([word1, word2, weight])

    # Guardar grafo en formato GraphML
    nx.write_graphml(graph, GRAPH_PATH)

    # Guardar una copia para cargarla directamente en Python
    with PICKLE_PATH.open("wb") as file:
        pickle.dump(graph, file)


def main():
    if not CORPUS_PATH.exists():
        raise FileNotFoundError(f"No existe: {CORPUS_PATH}")

    if not VOCAB_PATH.exists():
        raise FileNotFoundError(f"No existe: {VOCAB_PATH}")

    print("1. Cargando vocabulario...")
    vocabulary = load_vocabulary(VOCAB_PATH)
    print(f"Palabras cargadas: {len(vocabulary)}")

    print("\n2. Contando coocurrencias...")
    cooccurrences = count_cooccurrences(
        CORPUS_PATH,
        vocabulary
    )
    print(f"Coocurrencias diferentes: {len(cooccurrences)}")

    print("\n3. Construyendo grafo...")
    graph = build_graph(vocabulary, cooccurrences)

    print("\n4. Guardando resultados...")
    save_results(graph, cooccurrences)

    print("\nFASE 2 COMPLETADA")
    print(f"Nodos: {graph.number_of_nodes()}")
    print(f"Aristas: {graph.number_of_edges()}")
    print(f"Archivo GraphML: {GRAPH_PATH}")
    print(f"Archivo CSV: {EDGES_PATH}")
    print(f"Archivo Pickle: {PICKLE_PATH}")


if __name__ == "__main__":
    main()
