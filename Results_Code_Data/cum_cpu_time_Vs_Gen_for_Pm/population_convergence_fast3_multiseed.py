
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from graph_loader import load_graph_and_utilities
from search_cache import PECASearchCache, PCASearchCache
from util import normalized_path_score, path_length, select_targets

from peca_mst_te_multilabel_fast3 import peca_mst_te_multilabel
from peca_mst_ga_multilabel_fast3 import peca_mst_ga_multilabel


# ============================================================
# EXPERIMENT SETTINGS
# ============================================================

NETWORK_INSTANCES = [1, 2, 3, 4, 5]

AREA = 200
DEFAULT_NETWORK_SIZE = 150
GRID_SIZE = 6

Lmax = 400
sink = 0

# Population-size experiment
POPULATION_VALUES = [10, 15, 20, 30, 40]

# Keep other GA parameters fixed
DEFAULT_P_MUT = 0.3
P_CROSSOVER = 0.8
TOURNAMENT_SIZE = 3
ELITISM = 1

MAX_GENERATIONS = 80
GA_PATIENCE = 20
GA_TE_TOLERANCE = 0.01

RANDOM_SEED_BASE = 42
DEFAULT_GA_RUNS = 3


# ============================================================
# FAST3 SETTINGS
# ============================================================

BASE = 100
BETAS = (0, 0.5, 1, 1.5, 2)

MAX_LABELS_PER_NODE = 4
MAX_TARGET_CANDIDATES = 4

HEURISTIC_MODE = "dijkstra"
FALLBACK_UNPENALIZED = True

SCORE_TOL = 1e-10
LENGTH_TOL = 1e-7


# ============================================================
# COMMAND LINE
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "FAST3 population-size convergence experiment "
            "with multiple GA seeds per network instance."
        )
    )

    parser.add_argument(
        "--network-size",
        type=int,
        default=DEFAULT_NETWORK_SIZE
    )

    parser.add_argument(
        "--p-mut",
        type=float,
        default=DEFAULT_P_MUT
    )

    parser.add_argument(
        "--ga-runs",
        type=int,
        default=DEFAULT_GA_RUNS,
        help="Number of GA repetitions/seeds per network instance (default: 3)"
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    return parser.parse_args()


# ============================================================
# HELPERS
# ============================================================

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


def close_enough(a, b):

    scale = max(
        1.0,
        abs(a),
        abs(b)
    )

    return (
        abs(a - b)
        <= SCORE_TOL * scale
    )


def common_kwargs(
    graph,
    utility,
    coords,
    targets
):

    return dict(
        graph=graph,
        utility=utility,
        coords=coords,
        sink=sink,
        targets=targets,
        Lmax=Lmax,

        betas=BETAS,

        max_labels_per_node=
            MAX_LABELS_PER_NODE,

        max_target_candidates=
            MAX_TARGET_CANDIDATES,

        heuristic_mode=
            HEURISTIC_MODE,

        base=BASE,

        fallback_unpenalized=
            FALLBACK_UNPENALIZED
    )


# ============================================================
# TE REFERENCE
# ============================================================

def run_te(
    graph,
    utility,
    coords,
    targets
):

    peca_cache = PECASearchCache(
        graph,
        coords
    )

    pca_cache = PCASearchCache(
        graph,
        coords
    )

    kwargs = common_kwargs(
        graph,
        utility,
        coords,
        targets
    )

    start = time.process_time()

    result = peca_mst_te_multilabel(
        **kwargs,
        peca_cache=peca_cache,
        pca_cache=pca_cache
    )

    cpu_time = (
        time.process_time()
        - start
    )

    tour, target, reported_tuls, path_type = result

    if tour is None:
        raise RuntimeError(
            "TE-PECA-MST did not find a feasible tour."
        )

    tuls = recompute_tuls(
        graph,
        tour
    )

    if not close_enough(
        reported_tuls,
        tuls
    ):
        raise RuntimeError(
            "TE TULS consistency check failed."
        )

    length = path_length(
        graph,
        tour
    )

    if length > Lmax + LENGTH_TOL:
        raise RuntimeError(
            "TE tour violates Lmax."
        )

    return {
        "tuls": tuls,
        "cpu_time_s": cpu_time
    }


# ============================================================
# GA FOR ONE POPULATION SIZE
# ============================================================

def run_ga(
    graph,
    utility,
    coords,
    targets,
    population_size,
    p_mut,
    te_tuls,
    random_seed
):

    # Fresh caches for each independent
    # population-size timing run.
    peca_cache = PECASearchCache(
        graph,
        coords
    )

    pca_cache = PCASearchCache(
        graph,
        coords
    )

    start = time.process_time()

    result = peca_mst_ga_multilabel(
        graph=graph,
        utility=utility,
        coords=coords,
        sink=sink,
        targets=targets,
        Lmax=Lmax,

        pop_size=population_size,
        generations=MAX_GENERATIONS,

        p_crossover=P_CROSSOVER,
        p_mut=p_mut,

        tournament_size=
            TOURNAMENT_SIZE,

        elitism=ELITISM,

        betas=BETAS,

        max_labels_per_node=
            MAX_LABELS_PER_NODE,

        max_target_candidates=
            MAX_TARGET_CANDIDATES,

        heuristic_mode=
            HEURISTIC_MODE,

        base=BASE,

        fallback_unpenalized=
            FALLBACK_UNPENALIZED,

        # Final GA stopping criteria
        te_tuls=te_tuls,
        te_tolerance=
            GA_TE_TOLERANCE,

        patience=
            GA_PATIENCE,

        random_seed=
            random_seed,

        log_file=None,
        population_log_file=None,

        return_details=True,

        peca_cache=peca_cache,
        pca_cache=pca_cache
    )

    cpu_time = (
        time.process_time()
        - start
    )

    reported_tuls, tour, target, details = result

    final_tuls = recompute_tuls(
        graph,
        tour
    )

    if tour is not None:

        if not close_enough(
            reported_tuls,
            final_tuls
        ):
            raise RuntimeError(
                "GA TULS consistency check failed."
            )

        length = path_length(
            graph,
            tour
        )

        if length > Lmax + LENGTH_TOL:
            raise RuntimeError(
                "GA tour violates Lmax."
            )

    if te_tuls > 0:

        relative_gap = max(
            0.0,
            (
                te_tuls
                - final_tuls
            )
            / te_tuls
        )

    else:
        relative_gap = 0.0

    te_hit = (
        relative_gap
        <= GA_TE_TOLERANCE
        + SCORE_TOL
    )

    details = details or {}

    return {
        "cpu_time_s": cpu_time,

        "final_tuls":
            final_tuls,

        "relative_gap":
            relative_gap,

        "te_hit":
            te_hit,

        "generations":
            details.get(
                "generations_executed",
                MAX_GENERATIONS
            ),

        "stop_reason":
            details.get(
                "stop_reason",
                ""
            ),

        "unique_evaluations":
            details.get(
                "unique_evaluations",
                details.get(
                    "evaluations",
                    ""
                )
            ),

        "cache_hits":
            details.get(
                "cache_hits",
                ""
            )
    }


# ============================================================
# RAW CSV
# ============================================================

RAW_FIELDS = [
    "network_size",
    "instance",
    "ga_run",
    "random_seed",

    "population_size",
    "p_mut",

    "actual_targets",

    "te_tuls",
    "te_cpu_time_s",

    "generations_executed",

    "ga_cpu_time_s",
    "ga_final_tuls",

    "relative_gap",
    "te_hit",

    "stop_reason",

    "unique_evaluations",
    "cache_hits"
]


def initialize_raw(
    raw_csv,
    resume
):

    if (
        resume
        and raw_csv.exists()
    ):
        return

    with open(
        raw_csv,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=RAW_FIELDS
        )

        writer.writeheader()


def completed_runs(
    raw_csv,
    resume
):

    if (
        not resume
        or not raw_csv.exists()
    ):
        return set()

    done = set()

    with open(
        raw_csv,
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            done.add((
                int(row["instance"]),
                int(row["ga_run"]),
                int(row["population_size"])
            ))

    return done


def append_raw(
    raw_csv,
    network_size,
    instance,
    ga_run,
    random_seed,
    targets,
    population_size,
    p_mut,
    te_result,
    ga_result
):

    with open(
        raw_csv,
        "a",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=RAW_FIELDS
        )

        writer.writerow({
            "network_size":
                network_size,

            "instance":
                instance,

            "ga_run":
                ga_run,

            "random_seed":
                random_seed,

            "population_size":
                population_size,

            "p_mut":
                p_mut,

            "actual_targets":
                len(targets),

            "te_tuls":
                te_result["tuls"],

            "te_cpu_time_s":
                te_result["cpu_time_s"],

            "generations_executed":
                ga_result["generations"],

            "ga_cpu_time_s":
                ga_result["cpu_time_s"],

            "ga_final_tuls":
                ga_result["final_tuls"],

            "relative_gap":
                ga_result["relative_gap"],

            "te_hit":
                ga_result["te_hit"],

            "stop_reason":
                ga_result["stop_reason"],

            "unique_evaluations":
                ga_result["unique_evaluations"],

            "cache_hits":
                ga_result["cache_hits"]
        })


# ============================================================
# RUN EXPERIMENT
# ============================================================

def run_experiment(
    network_size,
    p_mut,
    ga_runs,
    raw_csv,
    resume
):

    initialize_raw(
        raw_csv,
        resume
    )

    done = completed_runs(
        raw_csv,
        resume
    )

    total_runs = (
        len(NETWORK_INSTANCES)
        * ga_runs
        * len(POPULATION_VALUES)
    )

    completed_counter = 0

    print(
        "\n========================================================"
    )

    print(
        "FAST3 GA POPULATION-SIZE MULTI-SEED EXPERIMENT"
    )

    print(
        "========================================================"
    )

    print(
        "Network size       :",
        network_size
    )

    print(
        "Population values  :",
        POPULATION_VALUES
    )

    print(
        "Mutation p         :",
        p_mut
    )

    print(
        "Instances          :",
        NETWORK_INSTANCES
    )

    print(
        "GA seeds/instance  :",
        ga_runs
    )

    print(
        "Observations/pop   :",
        len(NETWORK_INSTANCES) * ga_runs
    )

    print(
        "Grid               :",
        f"{GRID_SIZE} x {GRID_SIZE}"
    )

    print(
        "Lmax               :",
        Lmax
    )

    print(
        "Max generations    :",
        MAX_GENERATIONS
    )

    print(
        "Patience           :",
        GA_PATIENCE
    )

    print(
        "TE tolerance       :",
        GA_TE_TOLERANCE
    )

    print(
        "========================================================"
    )

    for instance in NETWORK_INSTANCES:

        print(
            f"\nInstance = {instance}"
        )

        data_dir = (
            f"data/{instance}"
        )

        graph, utility = (
            load_graph_and_utilities(
                data_dir,
                network_size,
                GRID_SIZE
            )
        )

        coords = load_coordinates(
            data_dir,
            network_size
        )

        targets = select_targets(
            coords,
            GRID_SIZE,
            AREA,
            utility
        )

        targets = [
            t
            for t in targets
            if t != sink
        ]

        print(
            "Actual targets =",
            len(targets)
        )

        # TE is independent of population size and GA seed.
        # Compute it only once per network instance.
        print(
            "Computing TE reference ... ",
            end="",
            flush=True
        )

        te_result = run_te(
            graph,
            utility,
            coords,
            targets
        )

        print(
            f"TULS="
            f"{te_result['tuls']:.8f}"
        )

        # Multiple independent GA repetitions for this same instance.
        for ga_run in range(
            1,
            ga_runs + 1
        ):

            # Example:
            # instance 1 -> seeds 1001, 1002, 1003
            # instance 2 -> seeds 2001, 2002, 2003
            random_seed = (
                1000 * instance
                + ga_run
            )

            print(
                f"\n  GA run {ga_run}/{ga_runs} "
                f"(seed={random_seed})"
            )

            # Use the SAME seed for every population size
            # within this (instance, ga_run) pair.
            for population_size in POPULATION_VALUES:

                completed_counter += 1

                key = (
                    instance,
                    ga_run,
                    population_size
                )

                if key in done:

                    print(
                        f"    Pop={population_size:2d}: "
                        "already complete"
                    )

                    continue

                print(
                    f"    [{completed_counter}/{total_runs}] "
                    f"Pop={population_size:2d} ... ",
                    end="",
                    flush=True
                )

                ga_result = run_ga(
                    graph,
                    utility,
                    coords,
                    targets,
                    population_size,
                    p_mut,
                    te_result["tuls"],
                    random_seed
                )

                append_raw(
                    raw_csv,
                    network_size,
                    instance,
                    ga_run,
                    random_seed,
                    targets,
                    population_size,
                    p_mut,
                    te_result,
                    ga_result
                )

                print(
                    f"Gen="
                    f"{ga_result['generations']}  "
                    f"CPU="
                    f"{ga_result['cpu_time_s']:.4f}s  "
                    f"TULS="
                    f"{ga_result['final_tuls']:.8f}  "
                    f"Hit="
                    f"{ga_result['te_hit']}"
                )


# ============================================================
# SUMMARY CSV
# ============================================================

SUMMARY_FIELDS = [
    "population_size",

    "network_instances",
    "ga_runs_per_instance",
    "total_observations",

    "avg_generations",
    "std_generations",

    "avg_cpu_time_s",
    "std_cpu_time_s",

    "avg_final_tuls",
    "std_final_tuls",

    "avg_gap_percent",
    "std_gap_percent",

    "te_hits",
    "te_hit_rate_percent"
]


def read_raw(
    raw_csv
):

    rows = []

    with open(
        raw_csv,
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            rows.append({
                "instance":
                    int(row["instance"]),

                "ga_run":
                    int(row["ga_run"]),

                "population_size":
                    int(
                        row[
                            "population_size"
                        ]
                    ),

                "generations":
                    int(
                        float(
                            row[
                                "generations_executed"
                            ]
                        )
                    ),

                "cpu":
                    float(
                        row[
                            "ga_cpu_time_s"
                        ]
                    ),

                "tuls":
                    float(
                        row[
                            "ga_final_tuls"
                        ]
                    ),

                "gap":
                    float(
                        row[
                            "relative_gap"
                        ]
                    ),

                "te_hit":
                    (
                        row["te_hit"]
                        == "True"
                    )
            })

    return rows


def build_summary(
    rows,
    ga_runs
):

    summary = []

    for population_size in POPULATION_VALUES:

        selected = [
            row
            for row in rows
            if (
                row["population_size"]
                == population_size
            )
        ]

        if not selected:
            continue

        gens = [
            row["generations"]
            for row in selected
        ]

        cpus = [
            row["cpu"]
            for row in selected
        ]

        tuls = [
            row["tuls"]
            for row in selected
        ]

        gaps_percent = [
            100.0 * row["gap"]
            for row in selected
        ]

        count = len(
            selected
        )

        hits = sum(
            row["te_hit"]
            for row in selected
        )

        instance_count = len({
            row["instance"]
            for row in selected
        })

        summary.append({
            "population_size":
                population_size,

            "network_instances":
                instance_count,

            "ga_runs_per_instance":
                ga_runs,

            "total_observations":
                count,

            "avg_generations":
                float(np.mean(gens)),

            "std_generations":
                (
                    float(
                        np.std(
                            gens,
                            ddof=1
                        )
                    )
                    if count > 1
                    else 0.0
                ),

            "avg_cpu_time_s":
                float(np.mean(cpus)),

            "std_cpu_time_s":
                (
                    float(
                        np.std(
                            cpus,
                            ddof=1
                        )
                    )
                    if count > 1
                    else 0.0
                ),

            "avg_final_tuls":
                float(np.mean(tuls)),

            "std_final_tuls":
                (
                    float(
                        np.std(
                            tuls,
                            ddof=1
                        )
                    )
                    if count > 1
                    else 0.0
                ),

            "avg_gap_percent":
                float(
                    np.mean(
                        gaps_percent
                    )
                ),

            "std_gap_percent":
                (
                    float(
                        np.std(
                            gaps_percent,
                            ddof=1
                        )
                    )
                    if count > 1
                    else 0.0
                ),

            "te_hits":
                hits,

            "te_hit_rate_percent":
                100.0 * hits / count
        })

    return summary


def save_summary(
    summary_csv,
    summary
):

    with open(
        summary_csv,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=SUMMARY_FIELDS
        )

        writer.writeheader()

        writer.writerows(
            summary
        )


def print_summary(
    summary
):

    print(
        "\n"
        + "=" * 120
    )

    print(
        "POPULATION SIZE VS GA CONVERGENCE "
        "(MULTIPLE SEEDS PER INSTANCE)"
    )

    print(
        "=" * 120
    )

    print(
        f"{'Population':>11}"
        f"{'Avg Gen':>11}"
        f"{'Gen SD':>10}"
        f"{'Avg CPU(s)':>14}"
        f"{'CPU SD':>12}"
        f"{'Avg TULS':>15}"
        f"{'Gap %':>10}"
        f"{'TE Hits':>10}"
        f"{'Hit Rate':>12}"
        f"{'Obs':>7}"
    )

    print(
        "-" * 120
    )

    for row in summary:

        print(
            f"{row['population_size']:>11}"
            f"{row['avg_generations']:>11.2f}"
            f"{row['std_generations']:>10.2f}"
            f"{row['avg_cpu_time_s']:>14.4f}"
            f"{row['std_cpu_time_s']:>12.4f}"
            f"{row['avg_final_tuls']:>15.8f}"
            f"{row['avg_gap_percent']:>10.3f}"
            f"{row['te_hits']:>10}"
            f"{row['te_hit_rate_percent']:>11.1f}%"
            f"{row['total_observations']:>7}"
        )

    print(
        "=" * 120
    )


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    if args.ga_runs < 1:

        raise ValueError(
            "--ga-runs must be at least 1"
        )

    network_size = (
        args.network_size
    )

    p_mut = (
        args.p_mut
    )

    ga_runs = (
        args.ga_runs
    )

    pm_tag = str(
        p_mut
    ).replace(
        ".",
        "p"
    )

    raw_csv = Path(
        f"population_convergence_fast3_multiseed_"
        f"n{network_size}_pm{pm_tag}_raw.csv"
    )

    summary_csv = Path(
        f"population_convergence_fast3_multiseed_"
        f"n{network_size}_pm{pm_tag}_summary.csv"
    )

    run_experiment(
        network_size,
        p_mut,
        ga_runs,
        raw_csv,
        args.resume
    )

    rows = read_raw(
        raw_csv
    )

    summary = build_summary(
        rows,
        ga_runs
    )

    save_summary(
        summary_csv,
        summary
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
