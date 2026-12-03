"""
Profile the cached TE-PECA-MST implementation.

This script performs ONE exhaustive TE run while collecting:

1. cProfile function-level statistics
   - top functions by cumulative time
   - top functions by self time
   - PECA-specific filtered statistics

2. Per-target wall-clock breakdown
   - multi-label PECA time
   - corrected PCA time
   - PECA TULS
   - PCA TULS
   - total target-processing time

3. Cache statistics

The profiling loop mirrors peca_mst_te_multilabel_cached() exactly, but adds
timers around the PECA and PCA calls. Therefore the resulting target/tour/TULS
should match the normal cached TE implementation.

Recommended first run:
    NETWORK_INSTANCES = [1]
    NETWORK_SIZES = [100]
    Lmax = 500
    dim = 6
"""

import csv
import cProfile
import io
import math
import pstats
import time
from pathlib import Path

from graph_loader import load_graph_and_utilities

from util import (
    euclidean,
    normalized_path_score,
    path_length,
    select_targets,
)

from peca_mst_multilabel_fast3 import (
    BETAS,
    compute_peca_tour_multilabel,
)

from pca_corrected_cached import (
    compute_pca_tour_corrected,
)

from search_cache import (
    PECASearchCache,
    PCASearchCache,
)


# =====================================================================
# Configuration
# =====================================================================

NETWORK_INSTANCES = [1]
NETWORK_SIZES = [100]

Lmax = 500
sink = 0
AREA = 200
dim = 6

BASE = 100

BETAS_TO_USE = BETAS

MAX_LABELS_PER_NODE = 4
MAX_TARGET_CANDIDATES = 4

HEURISTIC_MODE = "dijkstra"

FALLBACK_UNPENALIZED = True
PENALTY_FACTOR = 5.0

USE_XI_ORDERING = True

# Number of functions printed in the profile reports.
PROFILE_TOP_N = 40

# Number of slowest targets shown in the console summary.
SLOWEST_TARGETS_N = 10


# =====================================================================
# Loading helpers
# =====================================================================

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
                float(row["y"]),
            )

    return coords


# =====================================================================
# TE helpers
# =====================================================================

def ordered_targets(
    utility,
    coords,
    sink,
    targets,
    use_xi_ordering=True,
):

    targets = [
        t for t in targets
        if t != sink
    ]

    if not use_xi_ordering:
        return list(targets)

    C = max(utility.values()) + 1

    def Xi(t):

        return (
            euclidean(
                coords[sink],
                coords[t]
            )
            * C
            + utility[t]
        )

    return sorted(
        targets,
        key=Xi,
        reverse=True,
    )


def score_tour(
    graph,
    tour,
    sink,
    base=100,
):

    if tour is None:
        return float("-inf")

    score, _ = normalized_path_score(
        graph,
        tour,
        base=base,
        sink=sink,
    )

    return score


# =====================================================================
# Instrumented TE implementation
# =====================================================================

def profile_te_run(
    graph,
    utility,
    coords,
    sink,
    targets,
    Lmax,
):
    """
    Execute the same target-exhaustive logic as cached TE while measuring
    PECA and PCA time separately for every target.
    """

    peca_cache = PECASearchCache(
        graph,
        coords
    )

    pca_cache = PCASearchCache(
        graph,
        coords
    )

    targets = ordered_targets(
        utility,
        coords,
        sink,
        targets,
        use_xi_ordering=USE_XI_ORDERING,
    )

    # ---------------------------------------------------------------
    # Global best PECA
    # ---------------------------------------------------------------

    best_peca_tour = None
    best_peca_target = None
    best_peca_score = float("-inf")

    # ---------------------------------------------------------------
    # Global best PCA
    # ---------------------------------------------------------------

    best_pca_tour = None
    best_pca_target = None
    best_pca_score = float("-inf")

    # ---------------------------------------------------------------
    # Timing totals
    # ---------------------------------------------------------------

    total_peca_time = 0.0
    total_pca_time = 0.0

    target_rows = []

    # ===============================================================
    # Exhaustive target loop
    # ===============================================================

    for target_index, target in enumerate(
        targets,
        start=1
    ):

        target_start = time.perf_counter()

        # ===========================================================
        # Multi-label PECA for ONE target
        # ===========================================================

        peca_start = time.perf_counter()

        peca_tour, _ = compute_peca_tour_multilabel(
            graph,
            utility,
            coords,
            sink,
            [target],
            Lmax,

            betas=BETAS_TO_USE,
            max_labels_per_node=MAX_LABELS_PER_NODE,
            max_target_candidates=MAX_TARGET_CANDIDATES,
            heuristic_mode=HEURISTIC_MODE,
            base=BASE,
            fallback_unpenalized=FALLBACK_UNPENALIZED,
            peca_cache=peca_cache,
        )

        peca_time = (
            time.perf_counter()
            - peca_start
        )

        total_peca_time += peca_time

        peca_score = (
            score_tour(
                graph,
                peca_tour,
                sink,
                base=BASE,
            )
            if peca_tour is not None
            else float("-inf")
        )

        if peca_score > best_peca_score:

            best_peca_score = peca_score
            best_peca_tour = peca_tour
            best_peca_target = target

        # ===========================================================
        # Corrected PCA for SAME target
        # ===========================================================

        pca_start = time.perf_counter()

        pca_tour, _ = compute_pca_tour_corrected(
            graph,
            coords,
            sink,
            [target],
            Lmax,

            penalty_factor=PENALTY_FACTOR,
            heuristic_mode=HEURISTIC_MODE,
            fallback_unpenalized=FALLBACK_UNPENALIZED,
            cache=pca_cache,
        )

        pca_time = (
            time.perf_counter()
            - pca_start
        )

        total_pca_time += pca_time

        pca_score = (
            score_tour(
                graph,
                pca_tour,
                sink,
                base=BASE,
            )
            if pca_tour is not None
            else float("-inf")
        )

        if pca_score > best_pca_score:

            best_pca_score = pca_score
            best_pca_tour = pca_tour
            best_pca_target = target

        target_total_time = (
            time.perf_counter()
            - target_start
        )

        target_rows.append({
            "target_index": target_index,
            "target": target,

            "peca_time_s": peca_time,
            "pca_time_s": pca_time,
            "total_time_s": target_total_time,

            "peca_tuls": (
                peca_score
                if not math.isinf(peca_score)
                else None
            ),

            "pca_tuls": (
                pca_score
                if not math.isinf(pca_score)
                else None
            ),

            "peca_length": (
                path_length(graph, peca_tour)
                if peca_tour is not None
                else None
            ),

            "pca_length": (
                path_length(graph, pca_tour)
                if pca_tour is not None
                else None
            ),
        })

    # ===============================================================
    # Final TE result
    # ===============================================================

    if (
        best_peca_tour is None
        and best_pca_tour is None
    ):

        final_result = (
            None,
            None,
            float("-inf"),
            None,
        )

    elif best_peca_score >= best_pca_score:

        final_result = (
            best_peca_tour,
            best_peca_target,
            best_peca_score,
            1,
        )

    else:

        final_result = (
            best_pca_tour,
            best_pca_target,
            best_pca_score,
            2,
        )

    timing_summary = {
        "total_peca_time_s": total_peca_time,
        "total_pca_time_s": total_pca_time,
        "peca_cache": peca_cache.stats(),
        "pca_cache": pca_cache.stats(),
    }

    return (
        final_result,
        target_rows,
        timing_summary,
    )


# =====================================================================
# Profiling report
# =====================================================================

def create_fast3_profile_text(
    profiler,
    total_elapsed,
):

    output = io.StringIO()

    output.write(
        "=" * 80
        + "\nFAST3 TE-PECA-MST cProfile Report\n"
        + "=" * 80
        + "\n\n"
    )

    output.write(
        f"Total wall-clock elapsed: "
        f"{total_elapsed:.6f} s\n\n"
    )

    stats = pstats.Stats(
        profiler,
        stream=output,
    )

    stats.strip_dirs()

    # ---------------------------------------------------------------
    # Cumulative time
    # ---------------------------------------------------------------

    output.write(
        "\n"
        + "=" * 80
        + "\nTOP FUNCTIONS BY CUMULATIVE TIME\n"
        + "=" * 80
        + "\n"
    )

    stats.sort_stats(
        pstats.SortKey.CUMULATIVE
    )

    stats.print_stats(
        PROFILE_TOP_N
    )

    # ---------------------------------------------------------------
    # Self time
    # ---------------------------------------------------------------

    output.write(
        "\n"
        + "=" * 80
        + "\nTOP FUNCTIONS BY SELF TIME (tottime)\n"
        + "=" * 80
        + "\n"
    )

    stats.sort_stats(
        pstats.SortKey.TIME
    )

    stats.print_stats(
        PROFILE_TOP_N
    )

    # ---------------------------------------------------------------
    # Multi-label PECA only
    # ---------------------------------------------------------------

    output.write(
        "\n"
        + "=" * 80
        + "\nPECA MULTI-LABEL FUNCTIONS\n"
        + "=" * 80
        + "\n"
    )

    stats.sort_stats(
        pstats.SortKey.CUMULATIVE
    )

    stats.print_stats(
        "peca_multilabel_fast3"
    )

    # ---------------------------------------------------------------
    # Integrated PECA-MST functions
    # ---------------------------------------------------------------

    output.write(
        "\n"
        + "=" * 80
        + "\nPECA-MST INTEGRATION FUNCTIONS\n"
        + "=" * 80
        + "\n"
    )

    stats.print_stats(
        "peca_mst_multilabel_fast3"
    )

    # ---------------------------------------------------------------
    # PCA functions
    # ---------------------------------------------------------------

    output.write(
        "\n"
        + "=" * 80
        + "\nCORRECTED PCA FUNCTIONS\n"
        + "=" * 80
        + "\n"
    )

    stats.print_stats(
        "pca_corrected_cached"
    )

    # ---------------------------------------------------------------
    # Search-cache functions
    # ---------------------------------------------------------------

    output.write(
        "\n"
        + "=" * 80
        + "\nCACHE FUNCTIONS\n"
        + "=" * 80
        + "\n"
    )

    stats.print_stats(
        "search_cache"
    )

    return output.getvalue()


# =====================================================================
# CSV writer
# =====================================================================

def write_target_csv(
    rows,
    filename,
):

    fieldnames = [
        "target_index",
        "target",
        "peca_time_s",
        "pca_time_s",
        "total_time_s",
        "peca_tuls",
        "pca_tuls",
        "peca_length",
        "pca_length",
    ]

    with open(
        filename,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(rows)


# =====================================================================
# Console summary
# =====================================================================

def print_summary(
    result,
    target_rows,
    timing_summary,
    total_elapsed,
):

    (
        tour,
        target,
        tuls,
        path_type,
    ) = result

    print("\n")
    print("=" * 78)
    print("TE-PECA-MST PROFILING SUMMARY")
    print("=" * 78)

    print(
        f"Selected target          : {target}"
    )

    print(
        f"Selected type            : {path_type}"
    )

    if tour is not None:

        print(
            f"Final physical length    : "
            f"{path_length(current_graph, tour):.2f}"
        )

    print(
        f"Final TULS               : {tuls}"
    )

    print(
        f"\nTotal profiled elapsed   : "
        f"{total_elapsed:.4f} s"
    )

    peca_time = timing_summary[
        "total_peca_time_s"
    ]

    pca_time = timing_summary[
        "total_pca_time_s"
    ]

    measured = peca_time + pca_time

    print(
        f"Total PECA target time   : "
        f"{peca_time:.4f} s"
    )

    print(
        f"Total PCA target time    : "
        f"{pca_time:.4f} s"
    )

    if measured > 0:

        print(
            f"PECA share of PECA+PCA   : "
            f"{100.0 * peca_time / measured:.2f}%"
        )

        print(
            f"PCA share of PECA+PCA    : "
            f"{100.0 * pca_time / measured:.2f}%"
        )

    print("\nCache statistics")

    print(
        "  PECA:",
        timing_summary["peca_cache"]
    )

    print(
        "  PCA :",
        timing_summary["pca_cache"]
    )

    # ---------------------------------------------------------------
    # Slowest targets
    # ---------------------------------------------------------------

    print("\n")
    print(
        f"SLOWEST {min(SLOWEST_TARGETS_N, len(target_rows))} TARGETS"
    )

    print("-" * 78)

    slowest = sorted(
        target_rows,
        key=lambda r: r["total_time_s"],
        reverse=True,
    )[:SLOWEST_TARGETS_N]

    print(
        f"{'Target':>8}"
        f"{'PECA(s)':>12}"
        f"{'PCA(s)':>12}"
        f"{'Total(s)':>12}"
        f"{'PECA TULS':>16}"
    )

    print("-" * 78)

    for row in slowest:

        peca_tuls = (
            f"{row['peca_tuls']:.10g}"
            if row["peca_tuls"] is not None
            else "-"
        )

        print(
            f"{row['target']:>8}"
            f"{row['peca_time_s']:>12.4f}"
            f"{row['pca_time_s']:>12.4f}"
            f"{row['total_time_s']:>12.4f}"
            f"{peca_tuls:>16}"
        )


# =====================================================================
# Main
# =====================================================================

def main():

    global current_graph

    print("\n" + "=" * 78)
    print("PROFILING FAST3 TE-PECA-MST")
    print("=" * 78)

    print(
        f"Instances    : {NETWORK_INSTANCES}"
    )

    print(
        f"Network sizes: {NETWORK_SIZES}"
    )

    print(
        f"Lmax         : {Lmax}"
    )

    print(
        f"Grid         : {dim} x {dim}"
    )

    for instance in NETWORK_INSTANCES:

        data_dir = f"data/{instance}"

        for n in NETWORK_SIZES:

            print("\n" + "#" * 78)

            print(
                f"INSTANCE {instance} | N={n}"
            )

            print("#" * 78)

            graph, utility = load_graph_and_utilities(
                data_dir,
                n,
                dim,
            )

            current_graph = graph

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
                t for t in targets
                if t != sink
            ]

            print(
                f"Targets: {len(targets)}"
            )

            # -------------------------------------------------------
            # Profile ONE exact TE execution.
            # -------------------------------------------------------

            profiler = cProfile.Profile()

            start = time.perf_counter()

            profiler.enable()

            (
                result,
                target_rows,
                timing_summary,
            ) = profile_te_run(
                graph,
                utility,
                coords,
                sink,
                targets,
                Lmax,
            )

            profiler.disable()

            total_elapsed = (
                time.perf_counter()
                - start
            )

            # -------------------------------------------------------
            # Files
            # -------------------------------------------------------

            prefix = (
                f"te_fast3_profile_"
                f"instance{instance}_"
                f"n{n}"
            )

            prof_file = (
                prefix + ".prof"
            )

            report_file = (
                prefix + "_report.txt"
            )

            target_csv = (
                prefix + "_targets.csv"
            )

            profiler.dump_stats(
                prof_file
            )

            profile_text = create_fast3_profile_text(
                profiler,
                total_elapsed,
            )

            Path(
                report_file
            ).write_text(
                profile_text,
                encoding="utf-8",
            )

            write_target_csv(
                target_rows,
                target_csv,
            )

            # -------------------------------------------------------
            # Console
            # -------------------------------------------------------

            print_summary(
                result,
                target_rows,
                timing_summary,
                total_elapsed,
            )

            print("\nGenerated profile files:")

            print(
                f"  {prof_file}"
            )

            print(
                f"  {report_file}"
            )

            print(
                f"  {target_csv}"
            )

            print(
                "\nPlease send me the console summary and "
                "the TOP FUNCTIONS BY CUMULATIVE TIME / SELF TIME "
                "sections from the report."
            )


current_graph = None


if __name__ == "__main__":
    main()
