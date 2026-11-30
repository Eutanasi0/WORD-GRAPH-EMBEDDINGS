
import pickle
import random
from pathlib import Path

import networkx as nx


GRAPH_PATH = Path("graph/cooccurrence_graph.pkl")
OUTPUT_PATH = Path("graph/random_walks.txt")

WALKS_PER_NODE = 5
WALK_LENGTH = 40
SEED = 42


def generate_walk(graph, start_node):
    """Genera un recorrido aleatorio desde un nodo."""

    walk = [start_node]
    current_node = start_node

    for _ in range(WALK_LENGTH - 1):
        neighbors = list(graph.neighbors(current_node))

        if not neighbors:
            break

        current_node = random.choice(neighbors)
        walk.append(current_node)

    return walk


def main():
    random.seed(SEED)

    print("Cargando grafo...")
    with GRAPH_PATH.open("rb") as file:
        graph = pickle.load(file)

    print(f"Nodos: {graph.number_of_nodes()}")
    print("Generando recorridos aleatorios...")

    nodes = list(graph.nodes())

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        for index, node in enumerate(nodes, start=1):

            for _ in range(WALKS_PER_NODE):
                walk = generate_walk(graph, node)
                file.write(" ".join(walk) + "\n")

            if index % 1000 == 0:
                print(f"Nodos procesados: {index}/{len(nodes)}")

    print("\nRECORRIDOS GENERADOS")
    print(f"Archivo: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
