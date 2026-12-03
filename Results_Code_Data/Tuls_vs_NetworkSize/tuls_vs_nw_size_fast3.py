"""
TULS vs Network Size experiment using the final FAST3 mobile-sink algorithms.

Final experiment plan
---------------------
Network sizes : 100, 120, 140, 160, 180
Instances     : 1..10
Grid          : 5 x 5
Area          : 200 x 200
Lmax          : 500

Algorithms
----------
1. PECA-MST
2. HPECA-MST
3. TE-PECA-MST
4. PECA-MST-GA

GA final settings
-----------------
Population     : 40
Generations    : 80
Crossover      : 0.8
Mutation       : 0.25
Tournament     : 3
Elitism        : 1
Patience       : 20
TE tolerance   : 0.01

Important
---------
TE-PECA-MST is run before GA. Its refined TULS is supplied to GA as
the early-stopping reference.

For a paired/nested network-size experiment, ensure the files in data/<instance>
were generated using the intended common seed/nested-node design.
"""

import csv
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from graph_loader import load_graph_and_utilities
from search_cache import PECASearchCache, PCASearchCache

from util import (
    normalized_path_score,
    path_length,
    select_targets,
)

from peca_mst_multilabel_fast3 import peca_mst_multilabel
from peca_mst_h_multilabel_fast3 import peca_mst_h_multilabel
from peca_mst_te_multilabel_fast3 import peca_mst_te_multilabel
from peca_mst_ga_multilabel_fast3 import peca_mst_ga_multilabel


# =====================================================================
# Experiment parameters
# =====================================================================

NETWORK_INSTANCES = list(range(1, 6))
NETWORK_SIZES = [100, 120, 140, 160]

Lmax = 500
sink = 0
AREA = 200
dim = 5

BASE = 100

BETAS = (0, 0.5, 1, 1.5, 2)
MAX_LABELS_PER_NODE = 4
MAX_TARGET_CANDIDATES = 4
HEURISTIC_MODE = "dijkstra"
FALLBACK_UNPENALIZED = True

SCORE_TOL = 1e-10
LENGTH_TOL = 1e-7


# =====================================================================
# Final GA parameters
# =====================================================================

GA_POP_SIZE = 40
GA_GENERATIONS = 80

GA_P_CROSSOVER = 0.8
GA_P_MUT = 0.25

GA_TOURNAMENT_SIZE = 3
GA_ELITISM = 1

GA_PATIENCE = 20
GA_TE_TOLERANCE = 0.01

# Same deterministic seed for all network sizes of the same instance.
# This preserves reproducibility while allowing a different GA stream
# for each independent network instance.
GA_RANDOM_SEED_BASE = 42


# =====================================================================
# Output
# =====================================================================

RAW_CSV = Path("tuls_vs_network_size_fast3_raw.csv")
SUMMARY_CSV = Path("tuls_vs_network_size_fast3_summary.csv")
FIGURE_FILE = Path("tuls_vs_network_size_fast3.png")

# Set True only when continuing an interrupted experiment.
# A case is skipped only when all four algorithm rows are already in RAW_CSV.
RESUME = False

ALGORITHMS = (
    "PECA-MST",
    "HPECA-MST",
    "TE-PECA-MST",
    "PECA-MST-GA",
)


# =====================================================================
# Utility functions
# =====================================================================

def load_coordinates(data_dir, n, grid_dim):
    coords = {}

    filename = (
        Path(data_dir)
        / f"nodes_{n}_{grid_dim}.csv"
    )

    with open(filename, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            coords[int(row["node_id"])] = (
                float(row["x"]),
                float(row["y"]),
            )

    return coords


def refined_tuls(graph, tour):
    """Recompute the final common TULS from the returned complete tour."""

    if tour is None:
        return 0.0

    score, _ = normalized_path_score(
        graph,
        tour,
        base=BASE,
        sink=sink,
    )

    return score


def timed_call(function, **kwargs):
    start = time.perf_counter()
    result = function(**kwargs)
    elapsed = time.perf_counter() - start
    return result, elapsed


def close_enough(a, b, tol=SCORE_TOL):
    scale = max(1.0, abs(a), abs(b))
    return abs(a - b) <= tol * scale


def make_common_kwargs(
    graph,
    utility,
    coords,
    targets,
):
    return dict(
        graph=graph,
        utility=utility,
        coords=coords,
        sink=sink,
        targets=targets,
        Lmax=Lmax,
        betas=BETAS,
        max_labels_per_node=MAX_LABELS_PER_NODE,
        max_target_candidates=MAX_TARGET_CANDIDATES,
        heuristic_mode=HEURISTIC_MODE,
        base=BASE,
        fallback_unpenalized=FALLBACK_UNPENALIZED,
    )


def run_standard_algorithm(
    function,
    common_kwargs,
    graph,
    coords,
):
    """Run PECA/HPECA/TE with fresh per-algorithm caches."""

    peca_cache = PECASearchCache(
        graph,
        coords,
    )

    pca_cache = PCASearchCache(
        graph,
        coords,
    )

    result, runtime = timed_call(
        function,
        **common_kwargs,
        peca_cache=peca_cache,
        pca_cache=pca_cache,
    )

    tour, target, reported_tuls, path_type = result

    recomputed_tuls = refined_tuls(
        graph,
        tour,
    )

    if (
        tour is not None
        and not close_enough(
            reported_tuls,
            recomputed_tuls,
        )
    ):
        raise RuntimeError(
            "Reported TULS does not match independently recomputed TULS."
        )

    length = (
        path_length(
            graph,
            tour,
        )
        if tour is not None
        else None
    )

    if (
        length is not None
        and length > Lmax + LENGTH_TOL
    ):
        raise RuntimeError(
            f"Returned tour violates Lmax: {length:.6f} > {Lmax}"
        )

    return {
        "tour": tour,
        "target": target,
        "type": path_type,
        "tuls": recomputed_tuls,
        "runtime": runtime,
        "length": length,
        "details": None,
    }


def run_ga(
    graph,
    utility,
    coords,
    targets,
    te_tuls,
    instance,
):
    """
    Run final FAST3 GA with the modified final parameters.

    TE TULS is supplied as the early-stopping reference.
    """

    peca_cache = PECASearchCache(
        graph,
        coords,
    )

    pca_cache = PCASearchCache(
        graph,
        coords,
    )

    # Keep the same GA seed for all N belonging to one instance.
    ga_seed = (
        GA_RANDOM_SEED_BASE
        + instance
    )

    ga_kwargs = dict(
        graph=graph,
        utility=utility,
        coords=coords,
        sink=sink,
        targets=targets,
        Lmax=Lmax,

        # Final GA parameters
        pop_size=GA_POP_SIZE,
        generations=GA_GENERATIONS,
        p_crossover=GA_P_CROSSOVER,
        p_mut=GA_P_MUT,
        tournament_size=GA_TOURNAMENT_SIZE,
        elitism=GA_ELITISM,

        # Final multi-label decoder settings
        betas=BETAS,
        max_labels_per_node=MAX_LABELS_PER_NODE,
        max_target_candidates=MAX_TARGET_CANDIDATES,
        heuristic_mode=HEURISTIC_MODE,
        base=BASE,
        fallback_unpenalized=FALLBACK_UNPENALIZED,

        # Early stopping against TE reference
        te_tuls=te_tuls,
        te_tolerance=GA_TE_TOLERANCE,
        patience=GA_PATIENCE,

        # Reproducibility / output
        random_seed=ga_seed,
        log_file=None,
        population_log_file=None,

        # Needed so generations/stop reason can be recorded
        return_details=True,

        # FAST3 caches
        peca_cache=peca_cache,
        pca_cache=pca_cache,
    )

    result, runtime = timed_call(
        peca_mst_ga_multilabel,
        **ga_kwargs,
    )

    (
        reported_tuls,
        tour,
        target,
        details,
    ) = result

    recomputed_tuls = refined_tuls(
        graph,
        tour,
    )

    if (
        tour is not None
        and not close_enough(
            reported_tuls,
            recomputed_tuls,
        )
    ):
        raise RuntimeError(
            "GA reported TULS does not match independently recomputed TULS."
        )

    length = (
        path_length(
            graph,
            tour,
        )
        if tour is not None
        else None
    )

    if (
        length is not None
        and length > Lmax + LENGTH_TOL
    ):
        raise RuntimeError(
            f"GA returned tour violates Lmax: {length:.6f} > {Lmax}"
        )

    return {
        "tour": tour,
        "target": target,
        "type": "GA",
        "tuls": recomputed_tuls,
        "runtime": runtime,
        "length": length,
        "details": details,
        "seed": ga_seed,
    }


# =====================================================================
# CSV checkpointing
# =====================================================================

RAW_FIELDS = [
    "instance",
    "network_size",
    "grid_dim",
    "num_targets",
    "algorithm",
    "target",
    "type",
    "length",
    "tuls",
    "runtime_s",
    "ga_seed",
    "ga_stop_reason",
    "ga_generations_executed",
    "ga_unique_evaluations",
    "ga_cache_hits",
]


def completed_cases():
    """
    Return {(instance, n), ...} for cases having all four algorithm rows.
    """

    if (
        not RESUME
        or not RAW_CSV.exists()
    ):
        return set()

    by_case = {}

    with open(
        RAW_CSV,
        newline="",
    ) as f:
        reader = csv.DictReader(f)

        for row in reader:
            key = (
                int(row["instance"]),
                int(row["network_size"]),
            )

            by_case.setdefault(
                key,
                set(),
            ).add(
                row["algorithm"]
            )

    return {
        key
        for key, names in by_case.items()
        if set(ALGORITHMS).issubset(names)
    }


def initialize_raw_csv():
    if RESUME and RAW_CSV.exists():
        return

    with open(
        RAW_CSV,
        "w",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=RAW_FIELDS,
        )
        writer.writeheader()


def append_case_rows(
    instance,
    n,
    targets,
    outputs,
):
    with open(
        RAW_CSV,
        "a",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=RAW_FIELDS,
        )

        for algorithm in ALGORITHMS:
            output = outputs[algorithm]
            details = output.get("details") or {}

            writer.writerow({
                "instance": instance,
                "network_size": n,
                "grid_dim": dim,
                "num_targets": len(targets),
                "algorithm": algorithm,
                "target": output.get("target"),
                "type": output.get("type"),
                "length": output.get("length"),
                "tuls": output.get("tuls"),
                "runtime_s": output.get("runtime"),
                "ga_seed": (
                    output.get("seed")
                    if algorithm == "PECA-MST-GA"
                    else ""
                ),
                "ga_stop_reason": details.get(
                    "stop_reason",
                    "",
                ),
                "ga_generations_executed": details.get(
                    "generations_executed",
                    "",
                ),
                "ga_unique_evaluations": details.get(
                    "evaluations",
                    "",
                ),
                "ga_cache_hits": details.get(
                    "cache_hits",
                    "",
                ),
            })


# =====================================================================
# Main experiment
# =====================================================================

def run_experiment():
    initialize_raw_csv()

    done = completed_cases()

    total_cases = (
        len(NETWORK_INSTANCES)
        * len(NETWORK_SIZES)
    )

    finished = 0

    print("\n" + "=" * 78)
    print("FAST3: TULS VS NETWORK SIZE")
    print("=" * 78)
    print("Network sizes :", NETWORK_SIZES)
    print("Instances     :", NETWORK_INSTANCES)
    print("Grid          :", f"{dim} x {dim}")
    print("Lmax          :", Lmax)
    print("GA population :", GA_POP_SIZE)
    print("GA generations:", GA_GENERATIONS)
    print("GA patience   :", GA_PATIENCE)
    print("GA TE tol.    :", GA_TE_TOLERANCE)
    print("=" * 78)

    experiment_start = time.perf_counter()

    for instance in NETWORK_INSTANCES:
        data_dir = f"data/{instance}"

        for n in NETWORK_SIZES:
            finished += 1
            case_key = (instance, n)

            if case_key in done:
                print(
                    f"\n[{finished}/{total_cases}] "
                    f"Instance={instance}, N={n}: "
                    "already complete -- skipped"
                )
                continue

            print(
                "\n"
                + "#" * 78
            )
            print(
                f"[{finished}/{total_cases}] "
                f"INSTANCE {instance} | N={n}"
            )
            print(
                "#" * 78
            )

            graph, utility = load_graph_and_utilities(
                data_dir,
                n,
                dim,
            )

            coords = load_coordinates(
                data_dir,
                n,
                dim,
            )

            targets = select_targets(
                coords,
                dim,
                AREA,
                utility,
            )

            targets = [
                t
                for t in targets
                if t != sink
            ]

            if not targets:
                raise RuntimeError(
                    f"No non-sink targets for instance={instance}, N={n}."
                )

            print(
                f"Targets: {len(targets)}"
            )

            common_kwargs = make_common_kwargs(
                graph,
                utility,
                coords,
                targets,
            )

            outputs = {}

            # ---------------------------------------------------------
            # PECA-MST
            # ---------------------------------------------------------

            outputs["PECA-MST"] = run_standard_algorithm(
                peca_mst_multilabel,
                common_kwargs,
                graph,
                coords,
            )

            print(
                "  PECA-MST      "
                f"TULS={outputs['PECA-MST']['tuls']:.10f}  "
                f"time={outputs['PECA-MST']['runtime']:.2f}s"
            )

            # ---------------------------------------------------------
            # HPECA-MST
            # ---------------------------------------------------------

            outputs["HPECA-MST"] = run_standard_algorithm(
                peca_mst_h_multilabel,
                common_kwargs,
                graph,
                coords,
            )

            print(
                "  HPECA-MST     "
                f"TULS={outputs['HPECA-MST']['tuls']:.10f}  "
                f"time={outputs['HPECA-MST']['runtime']:.2f}s"
            )

            # ---------------------------------------------------------
            # TE-PECA-MST
            # ---------------------------------------------------------

            outputs["TE-PECA-MST"] = run_standard_algorithm(
                peca_mst_te_multilabel,
                common_kwargs,
                graph,
                coords,
            )

            te_tuls = outputs[
                "TE-PECA-MST"
            ]["tuls"]

            print(
                "  TE-PECA-MST   "
                f"TULS={te_tuls:.10f}  "
                f"time={outputs['TE-PECA-MST']['runtime']:.2f}s"
            )

            # ---------------------------------------------------------
            # PECA-MST-GA -- FINAL MODIFIED PARAMETERS
            # ---------------------------------------------------------

            outputs["PECA-MST-GA"] = run_ga(
                graph,
                utility,
                coords,
                targets,
                te_tuls,
                instance,
            )

            ga_details = (
                outputs[
                    "PECA-MST-GA"
                ]["details"]
                or {}
            )

            print(
                "  PECA-MST-GA   "
                f"TULS={outputs['PECA-MST-GA']['tuls']:.10f}  "
                f"time={outputs['PECA-MST-GA']['runtime']:.2f}s  "
                f"gens={ga_details.get('generations_executed')}  "
                f"stop={ga_details.get('stop_reason')}"
            )

            # ---------------------------------------------------------
            # Reference consistency check
            # ---------------------------------------------------------

            for algorithm in (
                "PECA-MST",
                "HPECA-MST",
                "PECA-MST-GA",
            ):
                other_tuls = outputs[
                    algorithm
                ]["tuls"]

                if (
                    other_tuls
                    > te_tuls + SCORE_TOL
                ):
                    raise RuntimeError(
                        "\nTE consistency check failed:\n"
                        f"  TE TULS = {te_tuls}\n"
                        f"  {algorithm} TULS = {other_tuls}\n"
                    )

            # Save after EVERY network case so long runs are not lost.
            append_case_rows(
                instance,
                n,
                targets,
                outputs,
            )

            case_elapsed = sum(
                outputs[name]["runtime"]
                for name in ALGORITHMS
            )

            print(
                f"  Case completed in "
                f"{case_elapsed:.2f}s"
            )

    total_elapsed = (
        time.perf_counter()
        - experiment_start
    )

    print(
        "\nExperiment algorithm-loop elapsed: "
        f"{total_elapsed / 60:.2f} min"
    )


# =====================================================================
# Summary and plot
# =====================================================================

def read_raw_rows():
    rows = []

    with open(
        RAW_CSV,
        newline="",
    ) as f:
        reader = csv.DictReader(f)

        for row in reader:
            rows.append({
                "instance": int(row["instance"]),
                "network_size": int(row["network_size"]),
                "algorithm": row["algorithm"],
                "tuls": float(row["tuls"]),
                "runtime_s": float(row["runtime_s"]),
            })

    return rows


def build_summary(rows):
    summary = []

    for n in NETWORK_SIZES:
        for algorithm in ALGORITHMS:
            values = [
                row["tuls"]
                for row in rows
                if (
                    row["network_size"] == n
                    and row["algorithm"] == algorithm
                )
            ]

            runtimes = [
                row["runtime_s"]
                for row in rows
                if (
                    row["network_size"] == n
                    and row["algorithm"] == algorithm
                )
            ]

            if not values:
                continue

            summary.append({
                "network_size": n,
                "algorithm": algorithm,
                "instances": len(values),
                "mean_tuls": float(np.mean(values)),
                "std_tuls": float(np.std(values, ddof=1))
                if len(values) > 1
                else 0.0,
                "min_tuls": float(np.min(values)),
                "max_tuls": float(np.max(values)),
                "mean_runtime_s": float(np.mean(runtimes)),
            })

    return summary


def save_summary(summary):
    fields = [
        "network_size",
        "algorithm",
        "instances",
        "mean_tuls",
        "std_tuls",
        "min_tuls",
        "max_tuls",
        "mean_runtime_s",
    ]

    with open(
        SUMMARY_CSV,
        "w",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(summary)


def print_summary(summary):
    print("\n" + "=" * 90)
    print("AVERAGE TULS SUMMARY")
    print("=" * 90)

    print(
        f"{'N':>6}"
        f"{'Algorithm':<18}"
        f"{'Mean TULS':>14}"
        f"{'Std':>14}"
        f"{'Runs':>8}"
        f"{'Mean time(s)':>16}"
    )

    print("-" * 90)

    for row in summary:
        print(
            f"{row['network_size']:>6}"
            f"{row['algorithm']:<18}"
            f"{row['mean_tuls']:>14.10f}"
            f"{row['std_tuls']:>14.10f}"
            f"{row['instances']:>8}"
            f"{row['mean_runtime_s']:>16.2f}"
        )

    print("=" * 90)


# def plot_tuls(summary):
#     plt.figure(
#         figsize=(8, 5),
#     )

#     markers = {
#         "PECA-MST": "o",
#         "HPECA-MST": "s",
#         "TE-PECA-MST": "^",
#         "PECA-MST-GA": "D",
#     }

#     for algorithm in ALGORITHMS:
#         alg_rows = [
#             row
#             for row in summary
#             if row["algorithm"] == algorithm
#         ]

#         alg_rows.sort(
#             key=lambda row: row["network_size"]
#         )

#         x = [
#             row["network_size"]
#             for row in alg_rows
#         ]

#         y = [
#             row["mean_tuls"]
#             for row in alg_rows
#         ]

#         plt.plot(
#             x,
#             y,
#             marker=markers[algorithm],
#             linewidth=1.8,
#             markersize=6,
#             label=algorithm,
#         )

#     plt.xticks(
#         NETWORK_SIZES,
#         fontsize=9,
#     )

#     plt.yticks(
#         fontsize=9,
#     )

#     plt.xlabel(
#         "Number of Nodes ($N$)",
#         fontsize=10,
#     )

#     plt.ylabel(
#         "Average TULS",
#         fontsize=10,
#     )

#     plt.grid(
#         linestyle="--",
#         alpha=0.4,
#     )

#     plt.legend(
#         fontsize=9,
#         frameon=True,
#     )

#     plt.tight_layout()

#     plt.savefig(
#         FIGURE_FILE,
#         dpi=300,
#         bbox_inches="tight",
#     )

#     plt.show()


def plot_tuls(summary):

    plt.figure(figsize=(9, 5))

    x = np.arange(len(NETWORK_SIZES))
    width = 0.18

    offsets = {
        "PECA-MST": -1.5 * width,
        "HPECA-MST": -0.5 * width,
        "TE-PECA-MST": 0.5 * width,
        "PECA-MST-GA": 1.5 * width,
    }

    for algorithm in ALGORITHMS:

        alg_rows = [
            row
            for row in summary
            if row["algorithm"] == algorithm
        ]

        alg_rows.sort(
            key=lambda row: row["network_size"]
        )

        y = [
            row["mean_tuls"]
            for row in alg_rows
        ]

        plt.bar(
            x + offsets[algorithm],
            y,
            width,
            edgecolor="black",
            label=algorithm,
        )

    plt.xticks(
        x,
        NETWORK_SIZES,
        fontsize=9,
    )

    plt.yticks(
        fontsize=9,
    )

    plt.xlabel(
        "Number of Nodes ($N$)",
        fontsize=10,
    )

    plt.ylabel(
        "Average TULS",
        fontsize=10,
    )

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.4,
    )

    plt.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        ncol=2,
        fontsize=9,
        frameon=True,
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_FILE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.show()


# =====================================================================
# Entry point
# =====================================================================

def main():
    run_experiment()

    rows = read_raw_rows()
    summary = build_summary(rows)

    save_summary(summary)
    print_summary(summary)
    plot_tuls(summary)

    print(
        f"\nRaw results    : {RAW_CSV}"
    )
    print(
        f"Summary results: {SUMMARY_CSV}"
    )
    print(
        f"Figure         : {FIGURE_FILE}"
    )


if __name__ == "__main__":
    main()
