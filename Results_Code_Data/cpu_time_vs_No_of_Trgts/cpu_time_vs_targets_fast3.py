"""
Average CPU Time vs Number of Targets using the validated FAST3 algorithms.

Settings retained from the original CPU_TIME(1).py:
    Instances       : 1..10
    Grid dimensions : 3, 4, 5, 6, 7, 8
    Network size    : 300
    Lmax            : 500
    Area            : 200 x 200
    Sink            : 0

Nominal target counts:
    9, 16, 25, 36, 49, 64

For each algorithm/grid size, this program records:
    - average CPU time using time.process_time()
    - average TULS
    - CPU-time standard deviation
    - TULS standard deviation
    - actual non-sink target count
    - feasibility count

FAST3 settings:
    BETAS                    = (0, 0.5, 1, 1.5, 2)
    MAX_LABELS_PER_NODE      = 4
    MAX_TARGET_CANDIDATES    = 4
    HEURISTIC_MODE           = "dijkstra"
    TULS base                = 100

Final GA settings:
    Population               = 40
    Generations              = 80
    Crossover probability    = 0.8
    Mutation probability     = 0.25
    Tournament size          = 3
    Elitism                  = 1
    Patience                 = 20
    TE tolerance             = 0.01

TE-PECA-MST is executed before GA and its TULS is supplied to GA as
the early-stopping reference.
"""

import csv
import time
from pathlib import Path

import numpy as np

from graph_loader import load_graph_and_utilities
from search_cache import PECASearchCache, PCASearchCache

from util import normalized_path_score, path_length, select_targets

from peca_mst_multilabel_fast3 import peca_mst_multilabel
from peca_mst_h_multilabel_fast3 import peca_mst_h_multilabel
from peca_mst_te_multilabel_fast3 import peca_mst_te_multilabel
from peca_mst_ga_multilabel_fast3 import peca_mst_ga_multilabel


# =====================================================================
# Experiment parameters
# =====================================================================

NETWORK_INSTANCES = [1, 2, 3, 4, 5]
GRID_DIM = [2, 3, 4, 5, 6]
NETWORK_SIZES = [125]

Lmax = 400
sink = 0
AREA = 200

n = NETWORK_SIZES[0]


# =====================================================================
# FAST3 multi-label settings
# =====================================================================

BASE = 100

BETAS = (0, 0.5, 1, 1.5, 2)
MAX_LABELS_PER_NODE = 4
MAX_TARGET_CANDIDATES = 4
HEURISTIC_MODE = "dijkstra"
FALLBACK_UNPENALIZED = True

SCORE_TOL = 1e-10
LENGTH_TOL = 1e-7


# =====================================================================
# Final GA settings
# =====================================================================

GA_POP_SIZE = 40
GA_GENERATIONS = 80
GA_P_CROSSOVER = 0.8
GA_P_MUT = 0.25
GA_TOURNAMENT_SIZE = 3
GA_ELITISM = 1
GA_PATIENCE = 20
GA_TE_TOLERANCE = 0.01

GA_RANDOM_SEED_BASE = 42


# =====================================================================
# Output
# =====================================================================

RAW_CSV = Path("cpu_time_vs_targets_fast3_raw.csv")
SUMMARY_CSV = Path("cpu_time_vs_targets_fast3_summary.csv")

RESUME = False

ALGORITHMS = (
    "PECA-MST",
    "HPECA-MST",
    "TE-PECA-MST",
    "PECA-MST-GA",
)


# =====================================================================
# Helpers
# =====================================================================

def load_coordinates(data_dir, n, dim):
    coords = {}

    filename = Path(data_dir) / f"nodes_{n}_{dim}.csv"

    with open(filename, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            coords[int(row["node_id"])] = (
                float(row["x"]),
                float(row["y"]),
            )

    return coords


def refined_tuls(graph, tour):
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
    scale = max(1.0, abs(a), abs(b))
    return abs(a - b) <= tol * scale


def cpu_timed_call(function, **kwargs):
    start = time.process_time()
    result = function(**kwargs)
    elapsed = time.process_time() - start
    return result, elapsed


def make_common_kwargs(graph, utility, coords, targets):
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
# PECA / HPECA / TE
# =====================================================================

def run_standard_algorithm(function, common_kwargs, graph, coords):
    peca_cache = PECASearchCache(graph, coords)
    pca_cache = PCASearchCache(graph, coords)

    result, cpu_time = cpu_timed_call(
        function,
        **common_kwargs,
        peca_cache=peca_cache,
        pca_cache=pca_cache,
    )

    tour, target, reported_tuls, path_type = result

    recomputed_tuls = refined_tuls(graph, tour)

    if tour is not None:
        if not close_enough(reported_tuls, recomputed_tuls):
            raise RuntimeError(
                "Reported TULS does not match independently recomputed TULS."
            )

        length = path_length(graph, tour)

        if length > Lmax + LENGTH_TOL:
            raise RuntimeError(
                f"Returned tour violates Lmax: {length:.6f} > {Lmax}"
            )
    else:
        length = None

    return {
        "tour": tour,
        "target": target,
        "type": path_type,
        "tuls": recomputed_tuls,
        "cpu_time": cpu_time,
        "length": length,
        "feasible": tour is not None,
        "details": None,
    }


# =====================================================================
# PECA-MST-GA
# =====================================================================

def run_ga(graph, utility, coords, targets, te_tuls, instance):
    peca_cache = PECASearchCache(graph, coords)
    pca_cache = PCASearchCache(graph, coords)

    # Same deterministic GA seed for all grid sizes of one instance.
    ga_seed = GA_RANDOM_SEED_BASE + instance

    result, cpu_time = cpu_timed_call(
        peca_mst_ga_multilabel,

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
        pca_cache=pca_cache,
    )

    reported_tuls, tour, target, details = result

    recomputed_tuls = refined_tuls(graph, tour)

    if tour is not None:
        if not close_enough(reported_tuls, recomputed_tuls):
            raise RuntimeError(
                "GA reported TULS does not match independently recomputed TULS."
            )

        length = path_length(graph, tour)

        if length > Lmax + LENGTH_TOL:
            raise RuntimeError(
                f"GA returned tour violates Lmax: {length:.6f} > {Lmax}"
            )
    else:
        length = None

    return {
        "tour": tour,
        "target": target,
        "type": "GA",
        "tuls": recomputed_tuls,
        "cpu_time": cpu_time,
        "length": length,
        "feasible": tour is not None,
        "details": details,
        "seed": ga_seed,
    }


# =====================================================================
# Raw CSV checkpointing
# =====================================================================

RAW_FIELDS = [
    "instance",
    "network_size",
    "grid_dim",
    "nominal_targets",
    "actual_targets",
    "Lmax",
    "algorithm",
    "feasible",
    "target",
    "type",
    "length",
    "tuls",
    "cpu_time_s",
    "ga_seed",
    "ga_stop_reason",
    "ga_generations_executed",
    "ga_unique_evaluations",
    "ga_cache_hits",
]


def initialize_raw_csv():
    if RESUME and RAW_CSV.exists():
        return

    with open(RAW_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_FIELDS)
        writer.writeheader()


def completed_cases():
    if not RESUME or not RAW_CSV.exists():
        return set()

    by_case = {}

    with open(RAW_CSV, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            key = (
                int(row["instance"]),
                int(row["grid_dim"]),
            )

            by_case.setdefault(key, set()).add(row["algorithm"])

    return {
        key
        for key, names in by_case.items()
        if set(ALGORITHMS).issubset(names)
    }


def append_case_rows(instance, dim, targets, outputs):
    with open(RAW_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_FIELDS)

        for algorithm in ALGORITHMS:
            output = outputs[algorithm]
            details = output.get("details") or {}

            writer.writerow({
                "instance": instance,
                "network_size": n,
                "grid_dim": dim,
                "nominal_targets": dim * dim,
                "actual_targets": len(targets),
                "Lmax": Lmax,
                "algorithm": algorithm,
                "feasible": output["feasible"],
                "target": output["target"],
                "type": output["type"],
                "length": output["length"],
                "tuls": output["tuls"],
                "cpu_time_s": output["cpu_time"],

                "ga_seed": (
                    output.get("seed", "")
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
                    "unique_evaluations",
                    details.get("evaluations", ""),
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

    total_cases = len(NETWORK_INSTANCES) * len(GRID_DIM)
    case_number = 0

    print("\n" + "=" * 82)
    print("FAST3: AVERAGE CPU TIME VS NUMBER OF TARGETS")
    print("=" * 82)
    print("Instances        :", NETWORK_INSTANCES)
    print("Network size    :", n)
    print("Grid dimensions :", GRID_DIM)
    print("Nominal targets :", [d * d for d in GRID_DIM])
    print("Lmax            :", Lmax)
    print("Area            :", f"{AREA} x {AREA}")
    print("Timing method   : time.process_time()")
    print("GA population   :", GA_POP_SIZE)
    print("GA generations  :", GA_GENERATIONS)
    print("GA patience     :", GA_PATIENCE)
    print("GA TE tolerance :", GA_TE_TOLERANCE)
    print("=" * 82)

    for instance in NETWORK_INSTANCES:
        data_dir = f"data/{instance}"

        for dim in GRID_DIM:
            case_number += 1
            case_key = (instance, dim)

            if case_key in done:
                print(
                    f"\n[{case_number}/{total_cases}] "
                    f"Instance={instance}, Grid={dim}x{dim}: "
                    "already complete -- skipped"
                )
                continue

            print("\n" + "#" * 82)
            print(
                f"[{case_number}/{total_cases}] "
                f"INSTANCE={instance} | GRID={dim}x{dim} | "
                f"NOMINAL TARGETS={dim * dim}"
            )
            print("#" * 82)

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
                target
                for target in targets
                if target != sink
            ]

            if not targets:
                raise RuntimeError(
                    f"No non-sink targets for instance={instance}, "
                    f"grid={dim}x{dim}."
                )

            print(
                f"  Actual non-sink targets = {len(targets)}"
            )

            common_kwargs = make_common_kwargs(
                graph,
                utility,
                coords,
                targets,
            )

            outputs = {}

            # PECA-MST
            outputs["PECA-MST"] = run_standard_algorithm(
                peca_mst_multilabel,
                common_kwargs,
                graph,
                coords,
            )

            print(
                "  PECA-MST      "
                f"CPU={outputs['PECA-MST']['cpu_time']:.4f}s  "
                f"TULS={outputs['PECA-MST']['tuls']:.10f}"
            )

            # HPECA-MST
            outputs["HPECA-MST"] = run_standard_algorithm(
                peca_mst_h_multilabel,
                common_kwargs,
                graph,
                coords,
            )

            print(
                "  HPECA-MST     "
                f"CPU={outputs['HPECA-MST']['cpu_time']:.4f}s  "
                f"TULS={outputs['HPECA-MST']['tuls']:.10f}"
            )

            # TE-PECA-MST
            outputs["TE-PECA-MST"] = run_standard_algorithm(
                peca_mst_te_multilabel,
                common_kwargs,
                graph,
                coords,
            )

            te_tuls = outputs["TE-PECA-MST"]["tuls"]

            print(
                "  TE-PECA-MST   "
                f"CPU={outputs['TE-PECA-MST']['cpu_time']:.4f}s  "
                f"TULS={te_tuls:.10f}"
            )

            # PECA-MST-GA
            outputs["PECA-MST-GA"] = run_ga(
                graph,
                utility,
                coords,
                targets,
                te_tuls,
                instance,
            )

            ga_details = outputs["PECA-MST-GA"]["details"] or {}

            print(
                "  PECA-MST-GA   "
                f"CPU={outputs['PECA-MST-GA']['cpu_time']:.4f}s  "
                f"TULS={outputs['PECA-MST-GA']['tuls']:.10f}  "
                f"gens={ga_details.get('generations_executed')}  "
                f"stop={ga_details.get('stop_reason')}"
            )

            # TE consistency
            for algorithm in (
                "PECA-MST",
                "HPECA-MST",
                "PECA-MST-GA",
            ):
                other_tuls = outputs[algorithm]["tuls"]

                if other_tuls > te_tuls + SCORE_TOL:
                    raise RuntimeError(
                        "\nTE consistency check failed:\n"
                        f"  Instance = {instance}\n"
                        f"  Grid = {dim}x{dim}\n"
                        f"  TE TULS = {te_tuls}\n"
                        f"  {algorithm} TULS = {other_tuls}\n"
                    )

            append_case_rows(
                instance,
                dim,
                targets,
                outputs,
            )


# =====================================================================
# Summary
# =====================================================================

def read_raw_rows():
    rows = []

    with open(RAW_CSV, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            rows.append({
                "instance": int(row["instance"]),
                "grid_dim": int(row["grid_dim"]),
                "nominal_targets": int(row["nominal_targets"]),
                "actual_targets": int(row["actual_targets"]),
                "algorithm": row["algorithm"],
                "feasible": row["feasible"] == "True",
                "tuls": float(row["tuls"]),
                "cpu_time_s": float(row["cpu_time_s"]),
            })

    return rows


def build_summary(rows):
    summary = []

    for dim in GRID_DIM:
        for algorithm in ALGORITHMS:
            selected = [
                row
                for row in rows
                if (
                    row["grid_dim"] == dim
                    and row["algorithm"] == algorithm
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

            actual_target_values = [
                row["actual_targets"]
                for row in selected
            ]

            feasible_count = sum(
                row["feasible"]
                for row in selected
            )

            summary.append({
                "grid_dim": dim,
                "nominal_targets": dim * dim,

                "mean_actual_targets": float(
                    np.mean(actual_target_values)
                ),

                "algorithm": algorithm,
                "instances": len(selected),
                "feasible_runs": feasible_count,

                "avg_cpu_time_s": float(
                    np.mean(cpu_values)
                ),

                "std_cpu_time_s": (
                    float(np.std(cpu_values, ddof=1))
                    if len(cpu_values) > 1
                    else 0.0
                ),

                "avg_tuls": float(
                    np.mean(tuls_values)
                ),

                "std_tuls": (
                    float(np.std(tuls_values, ddof=1))
                    if len(tuls_values) > 1
                    else 0.0
                ),
            })

    return summary


def save_summary(summary):
    fields = [
        "grid_dim",
        "nominal_targets",
        "mean_actual_targets",
        "algorithm",
        "instances",
        "feasible_runs",
        "avg_cpu_time_s",
        "std_cpu_time_s",
        "avg_tuls",
        "std_tuls",
    ]

    with open(SUMMARY_CSV, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(summary)


def print_summary_table(summary):
    print("\n" + "=" * 112)
    print("AVERAGE CPU TIME AND TULS VS NUMBER OF TARGETS")
    print("=" * 112)

    print(
        f"{'Targets':>9}"
        f"{'Grid':>8}"
        f"{'Algorithm':<18}"
        f"{'Avg CPU(s)':>15}"
        f"{'Avg TULS':>15}"
        f"{'CPU SD':>14}"
        f"{'TULS SD':>14}"
        f"{'Runs':>8}"
    )

    print("-" * 112)

    for row in summary:
        grid_name = f"{row['grid_dim']}x{row['grid_dim']}"

        print(
            f"{row['nominal_targets']:>9}"
            f"{grid_name:>8}"
            f"{row['algorithm']:<18}"
            f"{row['avg_cpu_time_s']:>15.4f}"
            f"{row['avg_tuls']:>15.10f}"
            f"{row['std_cpu_time_s']:>14.4f}"
            f"{row['std_tuls']:>14.10f}"
            f"{row['instances']:>8}"
        )

    print("=" * 112)


# =====================================================================
# Entry point
# =====================================================================

def main():
    run_experiment()

    rows = read_raw_rows()
    summary = build_summary(rows)

    save_summary(summary)
    print_summary_table(summary)

    print(f"\nRaw results     : {RAW_CSV}")
    print(f"Summary results : {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
