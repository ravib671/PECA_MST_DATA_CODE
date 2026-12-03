"""
FAST3 GA experiment:
Impact of mutation probability on GA convergence speed, CPU cost,
and final TULS.

Run the same program separately for different network sizes.

Examples
--------
    python mutation_cpu_fast3.py --network-size 150
    python mutation_cpu_fast3.py --network-size 200

or:
    python mutation_cpu_fast3.py --network-size 250

Each network-size run creates separate files, for example:
    mutation_convergence_fast3_n150_raw.csv
    mutation_convergence_fast3_n150_summary.csv

    mutation_convergence_fast3_n200_raw.csv
    mutation_convergence_fast3_n200_summary.csv

What is measured?
-----------------
For each mutation probability p_m, the final FAST3 GA is run with its
actual stopping criteria:

1. Stop when the best GA TULS reaches the TE-PECA-MST reference
   within 1%, OR
2. Stop when there is no improvement for 20 consecutive generations,
   OR
3. Stop at the maximum generation limit of 80.

The experiment therefore measures:
    - generations executed before termination,
    - CPU time to termination,
    - final GA TULS,
    - relative gap from the TE reference,
    - percentage of runs reaching the TE tolerance.

TE-PECA-MST is executed once per network instance to obtain the reference
TULS. Its CPU time is recorded separately but is NOT included in the GA
CPU-time measurement.

CPU time is measured using time.process_time().
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from graph_loader import load_graph_and_utilities
from search_cache import PECASearchCache, PCASearchCache

from util import (
    normalized_path_score,
    path_length,
    select_targets,
)

from peca_mst_te_multilabel_fast3 import peca_mst_te_multilabel
from peca_mst_ga_multilabel_fast3 import peca_mst_ga_multilabel


# =====================================================================
# Experiment settings
# =====================================================================

NETWORK_INSTANCES = [1, 2, 3, 4, 5]
AREA = 200
DEFAULT_NETWORK_SIZE =150
GRID_SIZE = 7

Lmax = 400
sink = 0

# Final GA settings
POP_SIZE = 20
MAX_GENERATIONS = 40
P_CROSSOVER = 0.8
TOURNAMENT_SIZE = 3
ELITISM = 1

MUTATION_VALUES = [
    0.1,
    0.3,
    0.5,
    0.7,
    0.9,
]

GA_PATIENCE = 20
GA_TE_TOLERANCE = 0.01

RANDOM_SEED_BASE = 42


# =====================================================================
# FAST3 multi-label settings
# =====================================================================

BASE = 100

BETAS = (0, 0.5, 1, 1.5, 2)
MAX_LABELS_PER_NODE = 4
MAX_TARGET_CANDIDATES = 4

HEURISTIC_MODE = "dijkstra"
#HEURISTIC_MODE = "euclidean"
FALLBACK_UNPENALIZED = True

SCORE_TOL = 1e-10
LENGTH_TOL = 1e-7


# =====================================================================
# Command line
# =====================================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Measure the effect of mutation probability on FAST3 GA "
            "convergence generations, CPU time, and final TULS."
        )
    )

    parser.add_argument(
        "--network-size",
        type=int,
        default=DEFAULT_NETWORK_SIZE,
        help="Network size N. Default: 150",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing raw CSV.",
    )

    return parser.parse_args()


# =====================================================================
# Helpers
# =====================================================================

def load_coordinates(data_dir, network_size):

    coords = {}

    filename = (
        Path(data_dir)
        / f"nodes_{network_size}_{GRID_SIZE}.csv"
    )

    with open(filename, newline="") as f:

        reader = csv.DictReader(f)

        for row in reader:

            coords[int(row["node_id"])] = (
                float(row["x"]),
                float(row["y"]),
            )

    return coords


def recompute_tuls(graph, tour):

    if tour is None:
        return 0.0

    score, _ = normalized_path_score(
        graph,
        tour,
        base=BASE,
        sink=sink,
    )

    return score


def close_enough(a, b, tol=SCORE_TOL):

    scale = max(
        1.0,
        abs(a),
        abs(b),
    )

    return abs(a - b) <= tol * scale


def common_search_kwargs(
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


# =====================================================================
# TE reference
# =====================================================================

def run_te_reference(
    graph,
    utility,
    coords,
    targets,
):

    # Fresh caches for this top-level TE run.
    peca_cache = PECASearchCache(
        graph,
        coords,
    )

    pca_cache = PCASearchCache(
        graph,
        coords,
    )

    kwargs = common_search_kwargs(
        graph,
        utility,
        coords,
        targets,
    )

    start = time.process_time()

    result = peca_mst_te_multilabel(
        **kwargs,
        peca_cache=peca_cache,
        pca_cache=pca_cache,
    )

    te_cpu_time = (
        time.process_time()
        - start
    )

    tour, target, reported_tuls, path_type = result

    te_tuls = recompute_tuls(
        graph,
        tour,
    )

    if tour is None:

        raise RuntimeError(
            "TE-PECA-MST did not find a feasible reference tour."
        )

    if not close_enough(
        reported_tuls,
        te_tuls,
    ):

        raise RuntimeError(
            "TE reported TULS does not match independently recomputed TULS."
        )

    length = path_length(
        graph,
        tour,
    )

    if length > Lmax + LENGTH_TOL:

        raise RuntimeError(
            f"TE tour violates Lmax: "
            f"{length:.6f} > {Lmax}"
        )

    return {
        "tuls": te_tuls,
        "cpu_time_s": te_cpu_time,
        "target": target,
        "length": length,
        "type": path_type,
    }


# =====================================================================
# GA run
# =====================================================================

def run_ga(
    graph,
    utility,
    coords,
    targets,
    p_mut,
    te_tuls,
    random_seed,
):

    # Fresh caches for each independent mutation-probability run.
    # This prevents one p_mut run from benefiting from another.
    peca_cache = PECASearchCache(
        graph,
        coords,
    )

    pca_cache = PCASearchCache(
        graph,
        coords,
    )

    start = time.process_time()

    result = peca_mst_ga_multilabel(
        graph=graph,
        utility=utility,
        coords=coords,
        sink=sink,
        targets=targets,
        Lmax=Lmax,

        pop_size=POP_SIZE,
        generations=MAX_GENERATIONS,

        p_crossover=P_CROSSOVER,
        p_mut=p_mut,

        tournament_size=TOURNAMENT_SIZE,
        elitism=ELITISM,

        betas=BETAS,
        max_labels_per_node=MAX_LABELS_PER_NODE,
        max_target_candidates=MAX_TARGET_CANDIDATES,

        heuristic_mode=HEURISTIC_MODE,
        base=BASE,
        fallback_unpenalized=FALLBACK_UNPENALIZED,

        # Final stopping criteria
        te_tuls=te_tuls,
        te_tolerance=GA_TE_TOLERANCE,
        patience=GA_PATIENCE,

        random_seed=random_seed,

        log_file=None,
        population_log_file=None,

        return_details=True,

        peca_cache=peca_cache,
        pca_cache=pca_cache,
    )

    ga_cpu_time = (
        time.process_time()
        - start
    )

    reported_tuls, tour, target, details = result

    final_tuls = recompute_tuls(
        graph,
        tour,
    )

    if tour is not None:

        if not close_enough(
            reported_tuls,
            final_tuls,
        ):

            raise RuntimeError(
                "GA reported TULS does not match independently recomputed TULS."
            )

        length = path_length(
            graph,
            tour,
        )

        if length > Lmax + LENGTH_TOL:

            raise RuntimeError(
                f"GA tour violates Lmax: "
                f"{length:.6f} > {Lmax}"
            )

    else:

        length = None

    # Relative quality gap from TE.
    # 0 means exactly equal to TE.
    if te_tuls > 0:

        relative_gap = max(
            0.0,
            (te_tuls - final_tuls)
            / te_tuls,
        )

    else:

        relative_gap = 0.0

    reached_te_tolerance = (
        relative_gap
        <= GA_TE_TOLERANCE
        + SCORE_TOL
    )

    details = details or {}

    generations_executed = details.get(
        "generations_executed",
        MAX_GENERATIONS,
    )

    return {
        "cpu_time_s": ga_cpu_time,
        "final_tuls": final_tuls,
        "tour": tour,
        "target": target,
        "length": length,

        "relative_gap": relative_gap,
        "reached_te_tolerance": reached_te_tolerance,

        "generations_executed": generations_executed,
        "stop_reason": details.get(
            "stop_reason",
            "",
        ),

        "unique_evaluations": details.get(
            "unique_evaluations",
            details.get(
                "evaluations",
                "",
            ),
        ),

        "cache_hits": details.get(
            "cache_hits",
            "",
        ),
    }


# =====================================================================
# Raw CSV checkpointing
# =====================================================================

RAW_FIELDS = [
    "network_size",
    "instance",
    "grid_size",
    "actual_targets",
    "Lmax",

    "p_mut",

    "te_tuls",
    "te_cpu_time_s",

    "ga_cpu_time_s",
    "ga_final_tuls",

    "relative_gap",
    "reached_te_tolerance",

    "generations_executed",
    "stop_reason",

    "target",
    "length",

    "random_seed",

    "unique_evaluations",
    "cache_hits",
]


def initialize_raw_csv(
    raw_csv,
    resume,
):

    if (
        resume
        and raw_csv.exists()
    ):

        return

    with open(
        raw_csv,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=RAW_FIELDS,
        )

        writer.writeheader()


def completed_runs(
    raw_csv,
    resume,
):

    if (
        not resume
        or not raw_csv.exists()
    ):

        return set()

    done = set()

    with open(
        raw_csv,
        newline="",
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            done.add((
                int(row["instance"]),
                float(row["p_mut"]),
            ))

    return done


def append_raw_row(
    raw_csv,
    network_size,
    instance,
    targets,
    p_mut,
    te_output,
    ga_output,
    random_seed,
):

    with open(
        raw_csv,
        "a",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=RAW_FIELDS,
        )

        writer.writerow({
            "network_size": network_size,
            "instance": instance,
            "grid_size": GRID_SIZE,
            "actual_targets": len(
                targets
            ),
            "Lmax": Lmax,

            "p_mut": p_mut,

            "te_tuls": te_output[
                "tuls"
            ],

            "te_cpu_time_s": te_output[
                "cpu_time_s"
            ],

            "ga_cpu_time_s": ga_output[
                "cpu_time_s"
            ],

            "ga_final_tuls": ga_output[
                "final_tuls"
            ],

            "relative_gap": ga_output[
                "relative_gap"
            ],

            "reached_te_tolerance": ga_output[
                "reached_te_tolerance"
            ],

            "generations_executed": ga_output[
                "generations_executed"
            ],

            "stop_reason": ga_output[
                "stop_reason"
            ],

            "target": ga_output[
                "target"
            ],

            "length": ga_output[
                "length"
            ],

            "random_seed": random_seed,

            "unique_evaluations": ga_output[
                "unique_evaluations"
            ],

            "cache_hits": ga_output[
                "cache_hits"
            ],
        })


# =====================================================================
# Main experiment
# =====================================================================

def run_experiment(
    network_size,
    raw_csv,
    resume=False,
):

    initialize_raw_csv(
        raw_csv,
        resume,
    )

    done = completed_runs(
        raw_csv,
        resume,
    )

    total_runs = (
        len(NETWORK_INSTANCES)
        * len(MUTATION_VALUES)
    )

    run_number = 0

    print("\n" + "=" * 82)
    print("FAST3 GA: IMPACT OF MUTATION PROBABILITY ON CONVERGENCE")
    print("=" * 82)

    print(
        "Network size       :",
        network_size,
    )

    print(
        "Instances          :",
        NETWORK_INSTANCES,
    )

    print(
        "Grid               :",
        f"{GRID_SIZE} x {GRID_SIZE}",
    )

    print(
        "Lmax               :",
        Lmax,
    )

    print(
        "Population         :",
        POP_SIZE,
    )

    print(
        "Max generations    :",
        MAX_GENERATIONS,
    )

    print(
        "Crossover          :",
        P_CROSSOVER,
    )

    print(
        "Mutation values    :",
        MUTATION_VALUES,
    )

    print(
        "Patience           :",
        GA_PATIENCE,
    )

    print(
        "TE tolerance       :",
        GA_TE_TOLERANCE,
    )

    print(
        "Timing             :",
        "time.process_time()",
    )

    print("=" * 82)

    for instance in NETWORK_INSTANCES:

        data_dir = (
            f"data/{instance}"
        )

        print(
            "\n"
            + "#" * 82
        )

        print(
            f"INSTANCE = {instance}"
        )

        print(
            "#" * 82
        )

        graph, utility = load_graph_and_utilities(
            data_dir,
            network_size,
            GRID_SIZE,
        )

        coords = load_coordinates(
            data_dir,
            network_size,
        )

        targets = select_targets(
            coords,
            GRID_SIZE,
            AREA,
            utility,
        )

        targets = [
            target
            for target in targets
            if target != sink
        ]

        if not targets:

            raise RuntimeError(
                f"No non-sink targets for "
                f"N={network_size}, "
                f"instance={instance}."
            )

        print(
            "Actual non-sink targets =",
            len(targets),
        )

        # -------------------------------------------------------------
        # Compute TE reference once for this instance.
        # -------------------------------------------------------------

        print(
            "Computing TE reference ... ",
            end="",
            flush=True,
        )

        te_output = run_te_reference(
            graph,
            utility,
            coords,
            targets,
        )

        print(
            f"TULS="
            f"{te_output['tuls']:.10f}  "
            f"CPU="
            f"{te_output['cpu_time_s']:.4f}s"
        )

        # Same seed for every p_mut in this instance.
        random_seed = (
            RANDOM_SEED_BASE
            + instance
        )

        for p_mut in MUTATION_VALUES:

            run_number += 1

            run_key = (
                instance,
                p_mut,
            )

            if run_key in done:

                print(
                    f"  p_mut={p_mut:.1f}: "
                    "already complete -- skipped"
                )

                continue

            print(
                f"  "
                f"[{run_number}/{total_runs}] "
                f"p_mut={p_mut:.1f} ... ",
                end="",
                flush=True,
            )

            ga_output = run_ga(
                graph,
                utility,
                coords,
                targets,
                p_mut,
                te_output["tuls"],
                random_seed,
            )

            append_raw_row(
                raw_csv,
                network_size,
                instance,
                targets,
                p_mut,
                te_output,
                ga_output,
                random_seed,
            )

            print(
                f"gens="
                f"{ga_output['generations_executed']}  "
                f"CPU="
                f"{ga_output['cpu_time_s']:.4f}s  "
                f"TULS="
                f"{ga_output['final_tuls']:.10f}  "
                f"gap="
                f"{100.0 * ga_output['relative_gap']:.3f}%  "
                f"stop="
                f"{ga_output['stop_reason']}"
            )


# =====================================================================
# Summary CSV
# =====================================================================

SUMMARY_FIELDS = [
    "network_size",
    "p_mut",

    "instances",

    "avg_generations",
    "std_generations",

    "avg_cpu_time_s",
    "std_cpu_time_s",

    "avg_final_tuls",
    "std_final_tuls",

    "avg_relative_gap",
    "std_relative_gap",

    "te_tolerance_hits",
    "te_tolerance_hit_rate",

    "avg_unique_evaluations",
    "avg_cache_hits",
]


def read_raw(
    raw_csv,
):

    rows = []

    with open(
        raw_csv,
        newline="",
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            rows.append({
                "network_size": int(
                    row["network_size"]
                ),

                "instance": int(
                    row["instance"]
                ),

                "p_mut": float(
                    row["p_mut"]
                ),

                "ga_cpu_time_s": float(
                    row["ga_cpu_time_s"]
                ),

                "ga_final_tuls": float(
                    row["ga_final_tuls"]
                ),

                "relative_gap": float(
                    row["relative_gap"]
                ),

                "reached_te_tolerance": (
                    row[
                        "reached_te_tolerance"
                    ]
                    == "True"
                ),

                "generations_executed": int(
                    float(
                        row[
                            "generations_executed"
                        ]
                    )
                ),

                "unique_evaluations": (
                    float(
                        row["unique_evaluations"]
                    )
                    if row[
                        "unique_evaluations"
                    ]
                    else np.nan
                ),

                "cache_hits": (
                    float(
                        row["cache_hits"]
                    )
                    if row[
                        "cache_hits"
                    ]
                    else np.nan
                ),
            })

    return rows


def nanmean_or_blank(
    values,
):

    arr = np.asarray(
        values,
        dtype=float,
    )

    if np.all(
        np.isnan(arr)
    ):

        return ""

    return float(
        np.nanmean(
            arr
        )
    )


def build_summary(
    raw_rows,
    network_size,
):

    summary = []

    for p_mut in MUTATION_VALUES:

        selected = [
            row
            for row in raw_rows
            if (
                row["network_size"]
                == network_size
                and np.isclose(
                    row["p_mut"],
                    p_mut,
                )
            )
        ]

        if not selected:

            continue

        generations = [
            row[
                "generations_executed"
            ]
            for row in selected
        ]

        cpu_times = [
            row[
                "ga_cpu_time_s"
            ]
            for row in selected
        ]

        final_tuls_values = [
            row[
                "ga_final_tuls"
            ]
            for row in selected
        ]

        gaps = [
            row[
                "relative_gap"
            ]
            for row in selected
        ]

        hit_count = sum(
            row[
                "reached_te_tolerance"
            ]
            for row in selected
        )

        unique_evals = [
            row[
                "unique_evaluations"
            ]
            for row in selected
        ]

        cache_hits = [
            row[
                "cache_hits"
            ]
            for row in selected
        ]

        count = len(
            selected
        )

        summary.append({
            "network_size": network_size,
            "p_mut": p_mut,

            "instances": count,

            "avg_generations": float(
                np.mean(
                    generations
                )
            ),

            "std_generations": (
                float(
                    np.std(
                        generations,
                        ddof=1,
                    )
                )
                if count > 1
                else 0.0
            ),

            "avg_cpu_time_s": float(
                np.mean(
                    cpu_times
                )
            ),

            "std_cpu_time_s": (
                float(
                    np.std(
                        cpu_times,
                        ddof=1,
                    )
                )
                if count > 1
                else 0.0
            ),

            "avg_final_tuls": float(
                np.mean(
                    final_tuls_values
                )
            ),

            "std_final_tuls": (
                float(
                    np.std(
                        final_tuls_values,
                        ddof=1,
                    )
                )
                if count > 1
                else 0.0
            ),

            "avg_relative_gap": float(
                np.mean(
                    gaps
                )
            ),

            "std_relative_gap": (
                float(
                    np.std(
                        gaps,
                        ddof=1,
                    )
                )
                if count > 1
                else 0.0
            ),

            "te_tolerance_hits": hit_count,

            "te_tolerance_hit_rate": (
                hit_count
                / count
            ),

            "avg_unique_evaluations":
                nanmean_or_blank(
                    unique_evals
                ),

            "avg_cache_hits":
                nanmean_or_blank(
                    cache_hits
                ),
        })

    return summary


def save_summary(
    summary_csv,
    summary,
):

    with open(
        summary_csv,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=SUMMARY_FIELDS,
        )

        writer.writeheader()

        writer.writerows(
            summary
        )


def print_summary(
    summary,
):

    print(
        "\n"
        + "=" * 116
    )

    print(
        "MUTATION PROBABILITY: GA CONVERGENCE SUMMARY"
    )

    print(
        "=" * 116
    )

    print(
        f"{'p_mut':>7}"
        f"{'Avg Gen':>11}"
        f"{'Gen SD':>10}"
        f"{'Avg CPU(s)':>14}"
        f"{'CPU SD':>12}"
        f"{'Avg TULS':>14}"
        f"{'Avg Gap %':>12}"
        f"{'TE Hits':>10}"
        f"{'Hit Rate':>11}"
    )

    print(
        "-" * 116
    )

    for row in summary:

        print(
            f"{row['p_mut']:>7.1f}"
            f"{row['avg_generations']:>11.2f}"
            f"{row['std_generations']:>10.2f}"
            f"{row['avg_cpu_time_s']:>14.4f}"
            f"{row['std_cpu_time_s']:>12.4f}"
            f"{row['avg_final_tuls']:>14.8f}"
            f"{100.0 * row['avg_relative_gap']:>12.3f}"
            f"{row['te_tolerance_hits']:>10}"
            f"{100.0 * row['te_tolerance_hit_rate']:>10.1f}%"
        )

    print(
        "=" * 116
    )


# =====================================================================
# Entry point
# =====================================================================

def main():

    args = parse_args()

    network_size = (
        args.network_size
    )

    raw_csv = Path(
        f"mutation_convergence_fast3_"
        f"n{network_size}_raw.csv"
    )

    summary_csv = Path(
        f"mutation_convergence_fast3_"
        f"n{network_size}_summary.csv"
    )

    run_experiment(
        network_size,
        raw_csv,
        resume=args.resume,
    )

    raw_rows = read_raw(
        raw_csv
    )

    summary = build_summary(
        raw_rows,
        network_size,
    )

    save_summary(
        summary_csv,
        summary,
    )

    print_summary(
        summary
    )

    print(
        f"\nRaw CSV     : "
        f"{raw_csv}"
    )

    print(
        f"Summary CSV : "
        f"{summary_csv}"
    )


if __name__ == "__main__":
    main()
