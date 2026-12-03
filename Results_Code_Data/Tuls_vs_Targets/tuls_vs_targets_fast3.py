"""
TULS vs Number of Targets experiment using the validated FAST3 algorithms.

Settings retained from the original file:
  Instances       : 1..10
  Network size    : 160
  Lmax            : 500
  Area            : 200 x 200
  Grid dimensions : 2, 3, 4, 5, 6
  Sink            : 0

Nominal target counts on the x-axis are 4, 9, 16, 25, 36.
The actual number of selected non-sink targets is also recorded.
"""

import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from graph_loader import load_graph_and_utilities
from search_cache import PECASearchCache, PCASearchCache

from util import normalized_path_score, path_length, select_targets

from peca_mst_multilabel_fast3 import peca_mst_multilabel
from peca_mst_h_multilabel_fast3 import peca_mst_h_multilabel
from peca_mst_te_multilabel_fast3 import peca_mst_te_multilabel
from peca_mst_ga_multilabel_fast3 import peca_mst_ga_multilabel


# =====================================================================
# Experiment parameters -- same as the old file
# =====================================================================

NETWORK_INSTANCES = [1, 2, 3, 4, 5]
Lmax = 500
NETWORK_SIZES = [150]
GRID_SIZE = [2, 3, 4, 5, 6]
AREA = 200
sink = 0

n = NETWORK_SIZES[0]


# =====================================================================
# Final FAST3 settings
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
# Output files
# =====================================================================

RAW_CSV = Path("tuls_vs_targets_fast3_raw.csv")
SUMMARY_CSV = Path("tuls_vs_targets_fast3_summary.csv")
FIGURE_FILE = Path("tuls_vs_targets_fast3.png")

# Set True only to continue a previously interrupted run.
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


def timed_call(function, **kwargs):
    start = time.perf_counter()
    result = function(**kwargs)
    return result, time.perf_counter() - start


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
# PECA / HPECA / TE runner
# =====================================================================

def run_standard_algorithm(function, common_kwargs, graph, coords):
    peca_cache = PECASearchCache(graph, coords)
    pca_cache = PCASearchCache(graph, coords)

    result, runtime = timed_call(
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
        "runtime": runtime,
        "length": length,
        "feasible": tour is not None,
        "details": None,
    }


# =====================================================================
# FAST3 GA runner with final parameters
# =====================================================================

def run_ga(graph, utility, coords, targets, te_tuls, instance):
    peca_cache = PECASearchCache(graph, coords)
    pca_cache = PCASearchCache(graph, coords)

    # Same seed for all grid sizes of one independent instance.
    ga_seed = GA_RANDOM_SEED_BASE + instance

    result, runtime = timed_call(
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
                f"GA tour violates Lmax: {length:.6f} > {Lmax}"
            )
    else:
        length = None

    return {
        "tour": tour,
        "target": target,
        "type": "GA",
        "tuls": recomputed_tuls,
        "runtime": runtime,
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
    "runtime_s",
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
            key = (int(row["instance"]), int(row["grid_dim"]))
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
                "runtime_s": output["runtime"],
                "ga_seed": (
                    output.get("seed", "")
                    if algorithm == "PECA-MST-GA"
                    else ""
                ),
                "ga_stop_reason": details.get("stop_reason", ""),
                "ga_generations_executed": details.get(
                    "generations_executed", ""
                ),
                "ga_unique_evaluations": details.get(
                    "unique_evaluations",
                    details.get("evaluations", ""),
                ),
                "ga_cache_hits": details.get("cache_hits", ""),
            })


# =====================================================================
# Main experiment
# =====================================================================

def run_experiment():
    initialize_raw_csv()
    done = completed_cases()

    total_cases = len(NETWORK_INSTANCES) * len(GRID_SIZE)
    case_number = 0

    print("\n" + "=" * 78)
    print("FAST3: TULS VS NUMBER OF TARGETS")
    print("=" * 78)
    print("Instances        :", NETWORK_INSTANCES)
    print("Network size    :", n)
    print("Lmax            :", Lmax)
    print("Grid dimensions :", GRID_SIZE)
    print("Nominal targets :", [g * g for g in GRID_SIZE])
    print("Area            :", f"{AREA} x {AREA}")
    print("GA population   :", GA_POP_SIZE)
    print("GA generations  :", GA_GENERATIONS)
    print("GA patience     :", GA_PATIENCE)
    print("GA TE tolerance :", GA_TE_TOLERANCE)
    print("=" * 78)

    experiment_start = time.perf_counter()

    for instance in NETWORK_INSTANCES:
        data_dir = f"data/{instance}"

        for dim in GRID_SIZE:
            case_number += 1
            case_key = (instance, dim)

            if case_key in done:
                print(
                    f"\n[{case_number}/{total_cases}] "
                    f"Instance={instance}, Grid={dim}x{dim}: "
                    "already complete -- skipped"
                )
                continue

            print("\n" + "#" * 78)
            print(
                f"[{case_number}/{total_cases}] "
                f"INSTANCE={instance} | GRID={dim}x{dim} | "
                f"NOMINAL TARGETS={dim * dim}"
            )
            print("#" * 78)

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

            # Sink must never be used as a rendezvous target.
            targets = [target for target in targets if target != sink]

            if not targets:
                raise RuntimeError(
                    f"No non-sink targets for instance={instance}, "
                    f"grid={dim}x{dim}."
                )

            print(f"  Actual non-sink targets = {len(targets)}")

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
                f"TULS={outputs['PECA-MST']['tuls']:.10f}  "
                f"time={outputs['PECA-MST']['runtime']:.2f}s"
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
                f"TULS={outputs['HPECA-MST']['tuls']:.10f}  "
                f"time={outputs['HPECA-MST']['runtime']:.2f}s"
            )

            # TE-PECA-MST -- run before GA for GA reference stopping.
            outputs["TE-PECA-MST"] = run_standard_algorithm(
                peca_mst_te_multilabel,
                common_kwargs,
                graph,
                coords,
            )

            te_tuls = outputs["TE-PECA-MST"]["tuls"]

            print(
                "  TE-PECA-MST   "
                f"TULS={te_tuls:.10f}  "
                f"time={outputs['TE-PECA-MST']['runtime']:.2f}s"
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
                f"TULS={outputs['PECA-MST-GA']['tuls']:.10f}  "
                f"time={outputs['PECA-MST-GA']['runtime']:.2f}s  "
                f"gens={ga_details.get('generations_executed')}  "
                f"stop={ga_details.get('stop_reason')}"
            )

            # TE must remain the exhaustive reference upper bound.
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

            case_elapsed = sum(
                outputs[name]["runtime"] for name in ALGORITHMS
            )

            print(f"  Case completed in {case_elapsed:.2f}s")

    total_elapsed = time.perf_counter() - experiment_start

    print(
        "\nTotal experiment elapsed: "
        f"{total_elapsed / 60:.2f} min"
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
                "runtime_s": float(row["runtime_s"]),
            })

    return rows


def build_summary(rows):
    summary = []

    for dim in GRID_SIZE:
        for algorithm in ALGORITHMS:
            selected = [
                row
                for row in rows
                if row["grid_dim"] == dim
                and row["algorithm"] == algorithm
            ]

            if not selected:
                continue

            values = [row["tuls"] for row in selected]
            runtimes = [row["runtime_s"] for row in selected]
            actual_counts = [row["actual_targets"] for row in selected]

            summary.append({
                "grid_dim": dim,
                "nominal_targets": dim * dim,
                "mean_actual_targets": float(np.mean(actual_counts)),
                "min_actual_targets": int(np.min(actual_counts)),
                "max_actual_targets": int(np.max(actual_counts)),
                "algorithm": algorithm,
                "instances": len(selected),
                "feasible_runs": sum(row["feasible"] for row in selected),
                "mean_tuls": float(np.mean(values)),
                "std_tuls": (
                    float(np.std(values, ddof=1))
                    if len(values) > 1
                    else 0.0
                ),
                "min_tuls": float(np.min(values)),
                "max_tuls": float(np.max(values)),
                "mean_runtime_s": float(np.mean(runtimes)),
            })

    return summary


def save_summary(summary):
    fields = [
        "grid_dim",
        "nominal_targets",
        "mean_actual_targets",
        "min_actual_targets",
        "max_actual_targets",
        "algorithm",
        "instances",
        "feasible_runs",
        "mean_tuls",
        "std_tuls",
        "min_tuls",
        "max_tuls",
        "mean_runtime_s",
    ]

    with open(SUMMARY_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)


def print_summary(summary):
    print("\n" + "=" * 112)
    print("AVERAGE TULS VS NUMBER OF TARGETS SUMMARY")
    print("=" * 112)

    print(
        f"{'Grid':>7}"
        f"{'Nom.T':>8}"
        f"{'Mean Act.T':>12}"
        f"{'Algorithm':<18}"
        f"{'Mean TULS':>14}"
        f"{'Std':>14}"
        f"{'Feasible':>11}"
        f"{'Runs':>7}"
        f"{'Mean time(s)':>16}"
    )

    print("-" * 112)

    for row in summary:
        grid_text = f"{row['grid_dim']}x{row['grid_dim']}"

        print(
            f"{grid_text:>7}"
            f"{row['nominal_targets']:>8}"
            f"{row['mean_actual_targets']:>12.2f}"
            f"{row['algorithm']:<18}"
            f"{row['mean_tuls']:>14.10f}"
            f"{row['std_tuls']:>14.10f}"
            f"{row['feasible_runs']:>11}"
            f"{row['instances']:>7}"
            f"{row['mean_runtime_s']:>16.2f}"
        )

    print("=" * 112)


# =====================================================================
# Plot -- grouped bar chart retained from the old target-count file
# =====================================================================

def plot_tuls(summary):
    nominal_targets = [dim * dim for dim in GRID_SIZE]
    x = np.arange(len(nominal_targets))
    width = 0.18

    offsets = {
        "PECA-MST": -1.5 * width,
        "HPECA-MST": -0.5 * width,
        "TE-PECA-MST": 0.5 * width,
        "PECA-MST-GA": 1.5 * width,
    }

    plt.figure(figsize=(8, 5))

    for algorithm in ALGORITHMS:
        values_by_grid = {
            row["grid_dim"]: row["mean_tuls"]
            for row in summary
            if row["algorithm"] == algorithm
        }

        y = [
            values_by_grid.get(dim, np.nan)
            for dim in GRID_SIZE
        ]

        plt.bar(
            x + offsets[algorithm],
            y,
            width,
            edgecolor="black",
            label=algorithm,
        )

    plt.xticks(x, nominal_targets, fontsize=9)
    plt.yticks(fontsize=9)

    plt.xlabel("Number of Targets ($T_n$)", fontsize=10)
    plt.ylabel("Average TULS", fontsize=10)

    plt.grid(axis="y", linestyle="--", alpha=0.5)

    plt.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.15),
        ncol=2,
        fontsize=9,
        frameon=True,
    )

    plt.tight_layout(rect=[0, 0.10, 1, 1])

    plt.figtext(
        0.5,
        0.015,
        "Fig. X. Comparison of the average TULS under varying numbers of targets.",
        ha="center",
        fontsize=10,
        wrap=True,
    )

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

    print(f"\nRaw results     : {RAW_CSV}")
    print(f"Summary results : {SUMMARY_CSV}")
    print(f"Figure          : {FIGURE_FILE}")


if __name__ == "__main__":
    main()
