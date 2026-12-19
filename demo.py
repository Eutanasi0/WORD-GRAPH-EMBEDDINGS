"""Compara Word2Vec con un modelo híbrido desde la terminal.

Ejemplos:
    python demo.py king computer river
    python demo.py --analogy king man woman
    python demo.py --model hybrid_concat paris
"""

import argparse

from pretrained import MODELS, load


def neighbors(kv, word, topn):
    if word not in kv:
        return ["(fuera del vocabulario)"]
    return [f"{w} ({s:.2f})" for w, s in kv.most_similar(word, topn=topn)]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("words", nargs="*", default=["king", "computer", "river"])
    parser.add_argument("--model", default="hybrid_pca", choices=list(MODELS))
    parser.add_argument("--analogy", nargs=3, metavar=("A", "B", "C"),
                        help="resuelve A - B + C (por ejemplo: king man woman)")
    parser.add_argument("--topn", type=int, default=5)
    args = parser.parse_args()

    models = {"word2vec": load("word2vec"), args.model: load(args.model)}

    if args.analogy:
        a, b, c = args.analogy
        print(f"\n{a} - {b} + {c} = ?")
        for name, kv in models.items():
            missing = [w for w in (a, b, c) if w not in kv]
            if missing:
                print(f"  {name:16} fuera del vocabulario: {missing}")
                continue
            answer, score = kv.most_similar(positive=[a, c], negative=[b], topn=1)[0]
            print(f"  {name:16} {answer} ({score:.2f})")
        return

    for word in args.words:
        print(f"\nVecinos de '{word}':")
        for name, kv in models.items():
            print(f"  {name:16} {', '.join(neighbors(kv, word, args.topn))}")


if __name__ == "__main__":
    main()
