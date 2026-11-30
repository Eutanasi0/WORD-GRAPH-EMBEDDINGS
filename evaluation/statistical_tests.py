
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, rankdata


BASE = Path(__file__).resolve().parent.parent
RESULTS = BASE / "results"

N_PERMUTATIONS = 5000
N_BOOTSTRAP = 2000
SEED = 42

HYBRID_MODELS = [
    "Hibrido concatenacion",
    "Hibrido suma ponderada",
    "Hibrido PCA",
]

# Cada modelo de referencia se compara contra su lista de candidatos.
# GloVe no incluye Word2Vec para no duplicar Word2Vec vs GloVe.
REFERENCE_COMPARISONS = {
    "Word2Vec": [
        "GloVe",
        "DeepWalk",
        *HYBRID_MODELS,
    ],
    "GloVe": HYBRID_MODELS,
}


def build_comparisons():
    comparisons = []
    seen = set()

    for reference, candidates in REFERENCE_COMPARISONS.items():
        for model in candidates:
            pair = frozenset((reference, model))

            if reference == model or pair in seen:
                continue

            seen.add(pair)
            comparisons.append((reference, model))

    return comparisons


COMPARISONS = build_comparisons()


def correlation(x, y):
    rx = rankdata(x)
    ry = rankdata(y)

    return np.corrcoef(rx, ry)[0, 1]


def simlex_test(df, reference, model, rng):
    human = df["similitud_humana"].to_numpy(dtype=float)
    baseline = df[reference].to_numpy(dtype=float)
    candidate = df[model].to_numpy(dtype=float)

    rho_baseline = correlation(human, baseline)
    rho_candidate = correlation(human, candidate)

    observed_difference = rho_candidate - rho_baseline

    # Permutación pareada: intercambiar las predicciones
    # de ambos modelos dentro de cada par.
    differences = []

    for _ in range(N_PERMUTATIONS):
        swap = rng.random(len(human)) < 0.5

        perm_baseline = np.where(swap, candidate, baseline)
        perm_candidate = np.where(swap, baseline, candidate)

        rho_a = correlation(human, perm_baseline)
        rho_b = correlation(human, perm_candidate)

        differences.append(rho_b - rho_a)

    differences = np.asarray(differences)

    p_value = (
        1 + np.sum(
            np.abs(differences) >= abs(observed_difference)
        )
    ) / (N_PERMUTATIONS + 1)

    # Intervalo de confianza bootstrap para la diferencia
    bootstrap_differences = []

    for _ in range(N_BOOTSTRAP):
        indices = rng.integers(0, len(human), len(human))

        rho_a = correlation(
            human[indices],
            baseline[indices]
        )

        rho_b = correlation(
            human[indices],
            candidate[indices]
        )

        bootstrap_differences.append(rho_b - rho_a)

    ci_low, ci_high = np.percentile(
        bootstrap_differences,
        [2.5, 97.5]
    )

    return {
        "tarea": "SimLex-999",
        "modelo_referencia": reference,
        "modelo_comparado": model,
        "metrica_referencia": rho_baseline,
        "metrica_comparada": rho_candidate,
        "diferencia": observed_difference,
        "ic95_inferior": ci_low,
        "ic95_superior": ci_high,
        "prueba": "Permutacion pareada",
        "p_value": p_value,
    }


def mcnemar_test(
    baseline_df,
    candidate_df,
    keys,
    task,
    reference,
    model
):
    paired = baseline_df[keys + ["correcto"]].merge(
        candidate_df[keys + ["correcto"]],
        on=keys,
        suffixes=("_referencia", "_comparado"),
        validate="one_to_one"
    )

    if len(paired) == 0:
        raise ValueError(f"No hay observaciones comunes para {model}")

    baseline_correct = paired["correcto_referencia"].to_numpy()
    candidate_correct = paired["correcto_comparado"].to_numpy()

    # b: referencia incorrecta, candidato correcto
    b = int(np.sum(
        (baseline_correct == 0) & (candidate_correct == 1)
    ))

    # c: referencia correcta, candidato incorrecto
    c = int(np.sum(
        (baseline_correct == 1) & (candidate_correct == 0)
    ))

    discordant = b + c

    p_value = (
        binomtest(
            min(b, c),
            n=discordant,
            p=0.5,
            alternative="two-sided"
        ).pvalue
        if discordant > 0
        else 1.0
    )

    baseline_accuracy = baseline_correct.mean()
    candidate_accuracy = candidate_correct.mean()

    return {
        "tarea": task,
        "modelo_referencia": reference,
        "modelo_comparado": model,
        "metrica_referencia": baseline_accuracy,
        "metrica_comparada": candidate_accuracy,
        "diferencia": candidate_accuracy - baseline_accuracy,
        "ic95_inferior": np.nan,
        "ic95_superior": np.nan,
        "prueba": "McNemar exacta",
        "discordantes_ref_incorrecto_candidato_correcto": b,
        "discordantes_ref_correcto_candidato_incorrecto": c,
        "p_value": p_value,
    }


def holm_correction(results):
    p_values = np.array([
        result["p_value"] for result in results
    ])

    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))

    running_max = 0.0
    total = len(p_values)

    for rank, index in enumerate(order):
        value = (total - rank) * p_values[index]
        running_max = max(running_max, value)
        adjusted[index] = min(running_max, 1.0)

    for index, result in enumerate(results):
        result["p_value_holm"] = adjusted[index]
        result["significativo_0.05"] = (
            adjusted[index] < 0.05
        )

    return results


def main():
    rng = np.random.default_rng(SEED)

    print("1. Cargando predicciones...")

    simlex = pd.read_csv(
        RESULTS / "simlex_predictions.csv"
    )

    categorization = pd.read_csv(
        RESULTS / "categorization_predictions.csv"
    )

    analogies = pd.read_csv(
        RESULTS / "analogy_predictions.csv"
    )

    results = []

    print("\n2. Evaluando SimLex-999...")

    for reference, model in COMPARISONS:
        print(f"  Comparando {reference} vs {model}...")

        results.append(
            simlex_test(simlex, reference, model, rng)
        )

    print("\n3. Evaluando categorización...")

    for reference, model in COMPARISONS:
        print(f"  Comparando {reference} vs {model}...")

        baseline_df = categorization[
            categorization["modelo"] == reference
        ]

        candidate_df = categorization[
            categorization["modelo"] == model
        ]

        results.append(
            mcnemar_test(
                baseline_df,
                candidate_df,
                ["palabra", "categoria_real"],
                "SC53",
                reference,
                model
            )
        )

    print("\n4. Evaluando analogías...")

    analogy_keys = [
        "categoria",
        "palabra_a",
        "palabra_b",
        "palabra_c",
        "respuesta_correcta",
    ]

    for reference, model in COMPARISONS:
        print(f"  Comparando {reference} vs {model}...")

        baseline_df = analogies[
            analogies["modelo"] == reference
        ]

        candidate_df = analogies[
            analogies["modelo"] == model
        ]

        results.append(
            mcnemar_test(
                baseline_df,
                candidate_df,
                analogy_keys,
                "Google Analogy Test",
                reference,
                model
            )
        )

    print(
        f"\n5. Aplicando corrección de Holm "
        f"({len(results)} comparaciones)..."
    )

    results = holm_correction(results)

    results_df = pd.DataFrame(results)

    output_path = RESULTS / "statistical_tests.csv"

    results_df.to_csv(output_path, index=False)

    columns = [
        "tarea",
        "modelo_referencia",
        "modelo_comparado",
        "metrica_referencia",
        "metrica_comparada",
        "diferencia",
        "p_value",
        "p_value_holm",
        "significativo_0.05",
    ]

    print("\nRESULTADOS ESTADÍSTICOS")

    print(
        results_df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print(f"\nResultados guardados en: {output_path}")

    print("\nInterpretación:")
    print(
        "Una diferencia positiva favorece al modelo comparado."
    )
    print(
        "Una diferencia negativa favorece al modelo de referencia."
    )
    print(
        "Se considera significativa cuando p_value_holm < 0.05."
    )


if __name__ == "__main__":
    main()
