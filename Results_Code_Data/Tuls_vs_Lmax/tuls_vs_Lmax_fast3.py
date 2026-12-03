
import csv
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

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


# ============================================================
# Experiment settings -- kept the same as the original file
# ============================================================

NETWORK_INSTANCES = [1,2,3,4,5]
Lmax_VALS = [600,500,400,300,200,100]
NETWORK_SIZES = [150]

sink = 0
AREA = 200
dim = 5

n = NETWORK_SIZES[0]


# ============================================================
# Final FAST3 multi-label settings
# ============================================================

BASE = 100
BETAS = (0, 0.5, 1, 1.5, 2)

MAX_LABELS_PER_NODE = 4
MAX_TARGET_CANDIDATES = 4

HEURISTIC_MODE = "dijkstra"
FALLBACK_UNPENALIZED = True

SCORE_TOL = 1e-10


# ============================================================
# Final PECA-MST-GA parameters
# ============================================================

GA_POP_SIZE = 40
GA_GENERATIONS = 80

GA_P_CROSSOVER = 0.8
GA_P_MUT = 0.25

GA_TOURNAMENT_SIZE = 3
GA_ELITISM = 1

GA_PATIENCE = 20
GA_TE_TOLERANCE = 0.01

GA_RANDOM_SEED_BASE = 42


# ============================================================
# Output files
# ============================================================

RAW_CSV = "tuls_vs_Lmax_fast3_raw.csv"
SUMMARY_CSV = "tuls_vs_Lmax_fast3_summary.csv"
FIGURE_FILE = "tuls_vs_Lmax_fast3.png"


ALGORITHMS = (
    "PECA-MST",
    "HPECA-MST",
    "TE-PECA-MST",
    "PECA-MST-GA",
)


# ============================================================
# Helpers
# ============================================================

def load_coordinates(data_dir, n, dim):

    coords = {}

    with open(
        f"{data_dir}/nodes_{n}_{dim}.csv",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            coords[int(row["node_id"])] = (
                float(row["x"]),
                float(row["y"])
            )

    return coords


def recompute_tuls(graph, tour):

    if tour is None:
        return 0.0

    score, _ = normalized_path_score(
        graph,
        tour,
        base=BASE,
        sink=sink
    )

    return score


def common_kwargs(
    graph,
    utility,
    coords,
    targets,
    Lmax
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


def run_fast3_algorithm(
    function,
    graph,
    utility,
    coords,
    targets,
    Lmax
):

    peca_cache = PECASearchCache(graph, coords)
    pca_cache = PCASearchCache(graph, coords)

    start = time.perf_counter()

    tour, target, reported_tuls, path_type = function(
        **common_kwargs(
            graph,
            utility,
            coords,
            targets,
            Lmax
        ),
        peca_cache=peca_cache,
        pca_cache=pca_cache
    )

    runtime = time.perf_counter() - start

    tuls = recompute_tuls(
        graph,
        tour
    )

    if (
        tour is not None
        and abs(reported_tuls - tuls) > SCORE_TOL
    ):
        raise RuntimeError(
            "Reported TULS does not match recomputed TULS."
        )

    length = (
        path_length(graph, tour)
        if tour is not None
        else None
    )

    return {
        "tour": tour,
        "target": target,
        "type": path_type,
        "tuls": tuls,
        "length": length,
        "runtime": runtime,
        "feasible": tour is not None,
    }


def run_fast3_ga(
    graph,
    utility,
    coords,
    targets,
    Lmax,
    te_tuls,
    instance
):

    peca_cache = PECASearchCache(graph, coords)
    pca_cache = PCASearchCache(graph, coords)

    # Same GA seed across Lmax values for one network instance.
    ga_seed = GA_RANDOM_SEED_BASE + instance

    start = time.perf_counter()

    tuls, tour, target, details = peca_mst_ga_multilabel(
        graph=graph,
        utility=utility,
        coords=coords,
        sink=sink,
        targets=targets,
        Lmax=Lmax,

        pop_size=GA_POP_SIZE,
        generations=GA_GENERATIONS,
        p_crossover=GA_P_CROSSOVER,
        p_mut=GA_P_MUT,
        tournament_size=GA_TOURNAMENT_SIZE,
        elitism=GA_ELITISM,

        betas=BETAS,
        max_labels_per_node=MAX_LABELS_PER_NODE,
        max_target_candidates=MAX_TARGET_CANDIDATES,
        heuristic_mode=HEURISTIC_MODE,
        base=BASE,
        fallback_unpenalized=FALLBACK_UNPENALIZED,

        te_tuls=te_tuls,
        te_tolerance=GA_TE_TOLERANCE,
        patience=GA_PATIENCE,

        random_seed=ga_seed,

        log_file=None,
        population_log_file=None,

        return_details=True,

        peca_cache=peca_cache,
        pca_cache=pca_cache
    )

    runtime = time.perf_counter() - start

    recomputed = recompute_tuls(
        graph,
        tour
    )

    if (
        tour is not None
        and abs(tuls - recomputed) > SCORE_TOL
    ):
        raise RuntimeError(
            "GA reported TULS does not match recomputed TULS."
        )

    length = (
        path_length(graph, tour)
        if tour is not None
        else None
    )

    return {
        "tour": tour,
        "target": target,
        "type": "GA",
        "tuls": recomputed,
        "length": length,
        "runtime": runtime,
        "feasible": tour is not None,
        "details": details,
        "seed": ga_seed,
    }


# ============================================================
# Storage
# ============================================================

results = {
    algorithm: {
        Lmax: []
        for Lmax in Lmax_VALS
    }
    for algorithm in ALGORITHMS
}

raw_rows = []


# ============================================================
# Main experiment
# ============================================================

for instance in NETWORK_INSTANCES:

    DATA_DIR = f"data/{instance}"

    print("\n" + "=" * 70)
    print(f"INSTANCE {instance} | N={n}")
    print("=" * 70)

    # Graph, coordinates and targets remain the same for all Lmax values.
    graph, utility = load_graph_and_utilities(
        DATA_DIR,
        n,
        dim
    )

    coords = load_coordinates(
        DATA_DIR,
        n,
        dim
    )

    targets = select_targets(
        coords,
        dim,
        AREA,
        utility
    )

    targets = [
        target
        for target in targets
        if target != sink
    ]

    print("Number of targets =", len(targets))

    for Lmax in Lmax_VALS:

        print(
            f"\nInstance={instance}  "
            f"Lmax={Lmax}"
        )

        outputs = {}

        # ------------------------------------------------------------
        # PECA-MST
        # ------------------------------------------------------------

        outputs["PECA-MST"] = run_fast3_algorithm(
            peca_mst_multilabel,
            graph,
            utility,
            coords,
            targets,
            Lmax
        )

        # ------------------------------------------------------------
        # HPECA-MST
        # ------------------------------------------------------------

        outputs["HPECA-MST"] = run_fast3_algorithm(
            peca_mst_h_multilabel,
            graph,
            utility,
            coords,
            targets,
            Lmax
        )

        # ------------------------------------------------------------
        # TE-PECA-MST
        # Run TE before GA so its TULS is available to GA.
        # ------------------------------------------------------------

        outputs["TE-PECA-MST"] = run_fast3_algorithm(
            peca_mst_te_multilabel,
            graph,
            utility,
            coords,
            targets,
            Lmax
        )

        te_tuls = outputs[
            "TE-PECA-MST"
        ]["tuls"]

        # ------------------------------------------------------------
        # PECA-MST-GA
        # ------------------------------------------------------------

        outputs["PECA-MST-GA"] = run_fast3_ga(
            graph,
            utility,
            coords,
            targets,
            Lmax,
            te_tuls,
            instance
        )

        # ------------------------------------------------------------
        # TE consistency
        # ------------------------------------------------------------

        for algorithm in (
            "PECA-MST",
            "HPECA-MST",
            "PECA-MST-GA"
        ):

            if (
                outputs[algorithm]["tuls"]
                > te_tuls + SCORE_TOL
            ):

                raise RuntimeError(
                    f"TE consistency failed: "
                    f"instance={instance}, "
                    f"Lmax={Lmax}, "
                    f"{algorithm}="
                    f"{outputs[algorithm]['tuls']}, "
                    f"TE={te_tuls}"
                )

        # ------------------------------------------------------------
        # Display + collect
        # ------------------------------------------------------------

        for algorithm in ALGORITHMS:

            output = outputs[
                algorithm
            ]

            results[
                algorithm
            ][Lmax].append(
                output["tuls"]
            )

            print(
                f"  {algorithm:<15}"
                f"TULS={output['tuls']:.10f}  "
                f"time={output['runtime']:.2f}s"
            )

            details = (
                output.get("details")
                or {}
            )

            raw_rows.append({
                "instance": instance,
                "network_size": n,
                "Lmax": Lmax,
                "grid_dim": dim,
                "num_targets": len(targets),
                "algorithm": algorithm,
                "feasible": output["feasible"],
                "target": output["target"],
                "type": output["type"],
                "length": output["length"],
                "tuls": output["tuls"],
                "runtime_s": output["runtime"],
                "ga_seed": (
                    output.get("seed", "")
                    if algorithm == "PECA-MST-GA"
                    else ""
                ),
                "ga_stop_reason": details.get(
                    "stop_reason",
                    ""
                ),
                "ga_generations_executed": details.get(
                    "generations_executed",
                    ""
                ),
                "ga_unique_evaluations": details.get(
                    "unique_evaluations",
                    details.get(
                        "evaluations",
                        ""
                    )
                ),
                "ga_cache_hits": details.get(
                    "cache_hits",
                    ""
                ),
            })


# ============================================================
# Save raw results
# ============================================================

raw_fields = [
    "instance",
    "network_size",
    "Lmax",
    "grid_dim",
    "num_targets",
    "algorithm",
    "feasible",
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

with open(
    RAW_CSV,
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=raw_fields
    )

    writer.writeheader()
    writer.writerows(
        raw_rows
    )


# ============================================================
# Average / standard deviation
#
# Same convention as the old file:
# if an algorithm returns no feasible tour, its TULS is stored as 0.
# ============================================================

summary = []

for Lmax in Lmax_VALS:

    for algorithm in ALGORITHMS:

        values = results[
            algorithm
        ][Lmax]

        mean_tuls = (
            float(np.mean(values))
            if values
            else 0.0
        )

        std_tuls = (
            float(
                np.std(
                    values,
                    ddof=1
                )
            )
            if len(values) > 1
            else 0.0
        )

        summary.append({
            "Lmax": Lmax,
            "algorithm": algorithm,
            "instances": len(values),
            "mean_tuls": mean_tuls,
            "std_tuls": std_tuls,
        })


with open(
    SUMMARY_CSV,
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "Lmax",
            "algorithm",
            "instances",
            "mean_tuls",
            "std_tuls",
        ]
    )

    writer.writeheader()
    writer.writerows(
        summary
    )


# ============================================================
# Print summary
# ============================================================

print("\n" + "=" * 75)
print("AVERAGE TULS VS Lmax")
print("=" * 75)

for Lmax in Lmax_VALS:

    print(
        f"\nLmax = {Lmax}"
    )

    for algorithm in ALGORITHMS:

        row = next(
            row
            for row in summary
            if (
                row["Lmax"] == Lmax
                and row["algorithm"]
                == algorithm
            )
        )

        print(
            f"  {algorithm:<15} "
            f"{row['mean_tuls']:.10f} "
            f"(std={row['std_tuls']:.10f})"
        )


# ============================================================
# Line graph -- retained from the original file
# ============================================================

x = np.arange(
    len(Lmax_VALS)
)

plt.figure(
    figsize=(8,5)
)

markers = {
    "PECA-MST": "o",
    "HPECA-MST": "s",
    "TE-PECA-MST": "^",
    "PECA-MST-GA": "D",
}

for algorithm in ALGORITHMS:

    y = [
        next(
            row["mean_tuls"]
            for row in summary
            if (
                row["Lmax"] == Lmax
                and row["algorithm"]
                == algorithm
            )
        )
        for Lmax in Lmax_VALS
    ]

    plt.plot(
        x,
        y,
        marker=markers[algorithm],
        linewidth=2,
        markersize=6,
        label=algorithm
    )


plt.xlabel(
    "$L_{max}$",
    fontsize=10
)

plt.ylabel(
    "Average TULS",
    fontsize=10
)

plt.xticks(
    x,
    Lmax_VALS,
    fontsize=9
)

plt.yticks(
    fontsize=9
)

plt.grid(
    True,
    linestyle="--",
    alpha=0.5
)

plt.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 1.15),
    ncol=2,
    fontsize=9,
    frameon=True
)

plt.tight_layout(
    rect=[0, 0.08, 1, 0.92]
)

plt.figtext(
    0.5,
    0.01,
    "Fig. X. Comparison of the average Tour Utility-Level Score (TULS) "
    "under varying $L_{max}$ values.",
    ha="center",
    fontsize=10,
    wrap=True
)

plt.savefig(
    FIGURE_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


print(
    f"\nRaw results     : {RAW_CSV}"
)

print(
    f"Summary results : {SUMMARY_CSV}"
)

print(
    f"Figure          : {FIGURE_FILE}"
)
