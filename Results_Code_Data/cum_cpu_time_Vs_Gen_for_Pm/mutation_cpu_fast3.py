"""
FAST3 GA experiment:
Impact of mutation probability on cumulative CPU time vs number of generations.

The experiment is designed to be run separately for different network sizes.

Examples
--------
First run:
    python mutation_cpu_fast3.py --network-size 150

Second run:
    python mutation_cpu_fast3.py --network-size 200

or:
    python mutation_cpu_fast3.py --network-size 250

Each run creates its own CSV files, for example:
    mutation_cpu_fast3_n150_raw.csv
    mutation_cpu_fast3_n150_summary.csv

    mutation_cpu_fast3_n200_raw.csv
    mutation_cpu_fast3_n200_summary.csv

IMPORTANT
---------
This is a fixed-generation runtime experiment. Therefore:
    - TE-based stopping is DISABLED.
    - patience-based stopping is DISABLED.

Thus, a point at G=60 measures the CPU time required to run the GA
through 60 generations, making it suitable for a cumulative CPU-time plot.

CPU time is measured with time.process_time().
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

from peca_mst_ga_multilabel_fast3 import peca_mst_ga_multilabel


# =====================================================================
# Experiment settings retained from the old file
# =====================================================================

NETWORK_INSTANCES = [1]

AREA = 200
DEFAULT_NETWORK_SIZE = 50
GRID_SIZE = 3

Lmax = 300
sink = 0

POP_SIZE = 40
P_CROSSOVER = 0.8
TOURNAMENT_SIZE = 3
ELITISM = 1

GENERATION_VALUES = [20, 40]

MUTATION_VALUES = [
    0.1,
    0.3,
    0.5,
    0.7,
    0.9,
]


# =====================================================================
# FAST3 settings
# =====================================================================

BASE = 100

BETAS = (0, 0.5, 1, 1.5, 2)
MAX_LABELS_PER_NODE = 4
MAX_TARGET_CANDIDATES = 4

HEURISTIC_MODE = "dijkstra"
# HEURISTIC_MODE = "euclidean"
FALLBACK_UNPENALIZED = True

LENGTH_TOL = 1e-7

# Fixed-generation experiment:
# DO NOT enable TE tolerance or patience stopping here.
GA_PATIENCE = None
GA_TE_TULS = None

RANDOM_SEED_BASE = 42


# =====================================================================
# Command-line settings
# =====================================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Measure FAST3 GA cumulative CPU time for different "
            "mutation probabilities and generation counts."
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
        help="Resume from an existing raw CSV instead of starting over.",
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


def cpu_timed_ga(
    graph,
    utility,
    coords,
    targets,
    p_mut,
    generations,
    random_seed,
):

    # Fresh top-level caches for every independent GA timing run.
    # This prevents previous mutation/generation runs from making later
    # measurements artificially faster.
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
        generations=generations,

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

        # Fixed-generation runtime experiment:
        te_tuls=GA_TE_TULS,
        patience=GA_PATIENCE,

        random_seed=random_seed,

        log_file=None,
        population_log_file=None,

        return_details=True,

        peca_cache=peca_cache,
        pca_cache=pca_cache,
    )

    cpu_time = (
        time.process_time()
        - start
    )

    reported_tuls, tour, target, details = result

    tuls = recompute_tuls(
        graph,
        tour,
    )

    if tour is not None:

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

    return {
        "cpu_time_s": cpu_time,
        "tuls": tuls,
        "reported_tuls": reported_tuls,
        "tour": tour,
        "target": target,
        "length": length,
        "details": details or {},
    }


# =====================================================================
# Raw CSV
# =====================================================================

RAW_FIELDS = [
    "network_size",
    "instance",
    "grid_size",
    "actual_targets",
    "Lmax",

    "p_mut",
    "generations",

    "cpu_time_s",
    "tuls",

    "target",
    "length",

    "random_seed",

    "ga_generations_executed",
    "ga_unique_evaluations",
    "ga_cache_hits",
    "ga_stop_reason",
]


def initialize_raw_csv(raw_csv, resume):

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


def completed_runs(raw_csv, resume):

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
                int(row["generations"]),
            ))

    return done


def append_raw_row(
    raw_csv,
    network_size,
    instance,
    targets,
    p_mut,
    generations,
    random_seed,
    output,
):

    details = output["details"]

    row = {
        "network_size": network_size,
        "instance": instance,
        "grid_size": GRID_SIZE,
        "actual_targets": len(targets),
        "Lmax": Lmax,

        "p_mut": p_mut,
        "generations": generations,

        "cpu_time_s": output["cpu_time_s"],
        "tuls": output["tuls"],

        "target": output["target"],
        "length": output["length"],

        "random_seed": random_seed,

        "ga_generations_executed": details.get(
            "generations_executed",
            "",
        ),

        "ga_unique_evaluations": details.get(
            "unique_evaluations",
            details.get(
                "evaluations",
                "",
            ),
        ),

        "ga_cache_hits": details.get(
            "cache_hits",
            "",
        ),

        "ga_stop_reason": details.get(
            "stop_reason",
            "",
        ),
    }

    with open(
        raw_csv,
        "a",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=RAW_FIELDS,
        )

        writer.writerow(row)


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
        * len(GENERATION_VALUES)
    )

    run_number = 0

    print("\n" + "=" * 78)
    print("FAST3 GA: MUTATION PROBABILITY VS CUMULATIVE CPU TIME")
    print("=" * 78)

    print(
        "Network size      :",
        network_size,
    )

    print(
        "Instances         :",
        NETWORK_INSTANCES,
    )

    print(
        "Grid              :",
        f"{GRID_SIZE} x {GRID_SIZE}",
    )

    print(
        "Lmax              :",
        Lmax,
    )

    print(
        "Population        :",
        POP_SIZE,
    )

    print(
        "Crossover         :",
        P_CROSSOVER,
    )

    print(
        "Mutation values   :",
        MUTATION_VALUES,
    )

    print(
        "Generation values :",
        GENERATION_VALUES,
    )

    print(
        "Timing            :",
        "time.process_time()",
    )

    print(
        "Early stopping    :",
        "DISABLED",
    )

    print("=" * 78)

    for instance in NETWORK_INSTANCES:

        data_dir = (
            f"data/{instance}"
        )

        print(
            f"\nInstance = {instance}"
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

        # Same seed is used for all mutation probabilities and generation
        # limits within this network instance for a fair comparison.
        random_seed = (
            RANDOM_SEED_BASE
            + instance
        )

        for p_mut in MUTATION_VALUES:

            print(
                f"\n  p_mut = {p_mut:.1f}"
            )

            for generations in GENERATION_VALUES:

                run_number += 1

                run_key = (
                    instance,
                    p_mut,
                    generations,
                )

                if run_key in done:

                    print(
                        f"    G={generations:3d}: "
                        "already complete -- skipped"
                    )

                    continue

                print(
                    f"    "
                    f"[{run_number}/{total_runs}] "
                    f"G={generations:3d} ... ",
                    end="",
                    flush=True,
                )

                output = cpu_timed_ga(
                    graph,
                    utility,
                    coords,
                    targets,
                    p_mut,
                    generations,
                    random_seed,
                )

                append_raw_row(
                    raw_csv,
                    network_size,
                    instance,
                    targets,
                    p_mut,
                    generations,
                    random_seed,
                    output,
                )

                details = output[
                    "details"
                ]

                print(
                    f"CPU="
                    f"{output['cpu_time_s']:.4f}s  "
                    f"TULS="
                    f"{output['tuls']:.6f}  "
                    f"gens="
                    f"{details.get('generations_executed')}"
                )


# =====================================================================
# Summary CSV
# =====================================================================

SUMMARY_FIELDS = [
    "network_size",
    "p_mut",
    "generations",

    "instances",

    "avg_cpu_time_s",
    "std_cpu_time_s",

    "avg_tuls",
    "std_tuls",

    "avg_unique_evaluations",
    "avg_cache_hits",
]


def read_raw(raw_csv):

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

                "generations": int(
                    row["generations"]
                ),

                "cpu_time_s": float(
                    row["cpu_time_s"]
                ),

                "tuls": float(
                    row["tuls"]
                ),

                "unique_evaluations": (
                    float(
                        row["ga_unique_evaluations"]
                    )
                    if row[
                        "ga_unique_evaluations"
                    ]
                    else np.nan
                ),

                "cache_hits": (
                    float(
                        row["ga_cache_hits"]
                    )
                    if row[
                        "ga_cache_hits"
                    ]
                    else np.nan
                ),
            })

    return rows


def nanmean_or_blank(values):

    arr = np.asarray(
        values,
        dtype=float,
    )

    if np.all(
        np.isnan(arr)
    ):

        return ""

    return float(
        np.nanmean(arr)
    )


def build_summary(
    raw_rows,
    network_size,
):

    summary = []

    for p_mut in MUTATION_VALUES:

        for generations in GENERATION_VALUES:

            selected = [
                row
                for row in raw_rows
                if (
                    row["network_size"]
                    == network_size
                    and row["p_mut"]
                    == p_mut
                    and row["generations"]
                    == generations
                )
            ]

            if not selected:

                continue

            cpu_values = [
                row["cpu_time_s"]
                for row in selected
            ]

            tuls_values = [
                row["tuls"]
                for row in selected
            ]

            unique_evals = [
                row["unique_evaluations"]
                for row in selected
            ]

            cache_hits = [
                row["cache_hits"]
                for row in selected
            ]

            summary.append({
                "network_size": network_size,
                "p_mut": p_mut,
                "generations": generations,

                "instances": len(
                    selected
                ),

                "avg_cpu_time_s": float(
                    np.mean(
                        cpu_values
                    )
                ),

                "std_cpu_time_s": (
                    float(
                        np.std(
                            cpu_values,
                            ddof=1,
                        )
                    )
                    if len(
                        cpu_values
                    ) > 1
                    else 0.0
                ),

                "avg_tuls": float(
                    np.mean(
                        tuls_values
                    )
                ),

                "std_tuls": (
                    float(
                        np.std(
                            tuls_values,
                            ddof=1,
                        )
                    )
                    if len(
                        tuls_values
                    ) > 1
                    else 0.0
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


def print_summary(summary):

    print(
        "\n"
        + "=" * 88
    )

    print(
        "AVERAGE CUMULATIVE CPU TIME"
    )

    print(
        "=" * 88
    )

    print(
        f"{'p_mut':>8}"
        f"{'G':>8}"
        f"{'Avg CPU(s)':>16}"
        f"{'CPU SD':>14}"
        f"{'Avg TULS':>16}"
        f"{'TULS SD':>14}"
        f"{'Runs':>8}"
    )

    print(
        "-" * 88
    )

    for row in summary:

        print(
            f"{row['p_mut']:>8.1f}"
            f"{row['generations']:>8}"
            f"{row['avg_cpu_time_s']:>16.4f}"
            f"{row['std_cpu_time_s']:>14.4f}"
            f"{row['avg_tuls']:>16.6f}"
            f"{row['std_tuls']:>14.6f}"
            f"{row['instances']:>8}"
        )

    print(
        "=" * 88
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
        f"mutation_cpu_fast3_"
        f"n{network_size}_raw.csv"
    )

    summary_csv = Path(
        f"mutation_cpu_fast3_"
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
