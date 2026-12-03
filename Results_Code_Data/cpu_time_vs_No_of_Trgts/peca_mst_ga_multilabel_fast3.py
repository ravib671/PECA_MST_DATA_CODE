"""
PECA-MST-GA using the revised multi-label PECA-MST decoder.

This version preserves the original GA interpretation:

    chromosome = a permutation of target nodes
    gene       = one target node

The chromosome order is passed directly to PECA-MST with
use_xi_ordering=False.  Therefore the GA evolves the target priority/order,
while PECA-MST remains the route decoder.

Integrated improvements
-----------------------
1. Revised bounded multi-label PECA-MST decoder.
2. Corrected PCA fallback through the integrated decoder.
3. Refined complete-tour TULS is used as GA fitness.
4. Mutation intentionally changes the FIRST target.
5. Optional TE-PECA-MST reference stopping.
6. Optional stagnation stopping.
7. Fitness cache for repeated chromosomes.
8. Optional logging; file I/O is disabled by default for clean timing.
9. Reproducible random seed support.
"""

import math
import random

from util import normalized_path_score
from peca_mst_multilabel_fast3 import peca_mst_multilabel
from search_cache import PECASearchCache, PCASearchCache


# ================================================================
# Default GA parameters
# ================================================================

POP_SIZE = 40
GENERATIONS = 80

P_CROSSOVER = 0.8
P_MUT = 0.25

TOURNAMENT_SIZE = 3
ELITISM = 1

PATIENCE = 20
TE_TOLERANCE = 0.01

EPS = 1e-12


# ================================================================
# GA operators
# ================================================================

def tournament_selection(population, k):
    """Select the highest-fitness individual among k random contenders."""

    k = min(k, len(population))

    contenders = random.sample(
        population,
        k
    )

    return max(
        contenders,
        key=lambda x: x[1]
    )


def ordered_crossover(parent1, parent2):
    """
    Order crossover (OX) for target permutations.
    """

    n = len(parent1)

    if n < 2:
        return parent1[:]

    i, j = sorted(
        random.sample(range(n), 2)
    )

    # Include j in the copied section.
    j += 1

    child = [None] * n

    child[i:j] = parent1[i:j]

    fill = [
        gene
        for gene in parent2
        if gene not in child
    ]

    fill_index = 0

    for k in range(n):

        if child[k] is None:

            child[k] = fill[fill_index]
            fill_index += 1

    return child


def mutate_first_target(chromosome):
    """
    Swap the first target with another target.

    This is intentional: PECA-MST uses the chromosome as a target-priority
    list and stops at the first target that yields a feasible tour.  Therefore
    mutation of the first position has a strong and meaningful effect on the
    decoded solution.
    """

    if len(chromosome) < 2:
        return chromosome

    # j is guaranteed to be different from 0.
    j = random.randrange(
        1,
        len(chromosome)
    )

    chromosome[0], chromosome[j] = (
        chromosome[j],
        chromosome[0]
    )

    return chromosome


# ================================================================
# TULS helper
# ================================================================

def _refined_tuls(
    graph,
    tour,
    sink,
    base=100
):
    """
    Compute complete-tour TULS.

    This first calls the refined normalized_path_score() signature agreed for
    the revised implementation:

        normalized_path_score(graph, tour, base=..., sink=sink)

    A compatibility fallback is included only so this GA file can still run
    temporarily with the older util.py while code is being migrated.
    """

    if tour is None:
        return 0.0

    try:

        score, _ = normalized_path_score(
            graph,
            tour,
            base=base,
            sink=sink
        )

    except TypeError:

        # Compatibility with the OLD util.py only.
        # Remove this branch after all files use the refined TULS function.
        score, _ = normalized_path_score(
            graph,
            tour[:-1],
            base=base
        )

    return score


# ================================================================
# Decoder
# ================================================================

def decode_chromosome(
    graph,
    utility,
    coords,
    sink,
    chromosome,
    Lmax,
    *,
    betas=(0, 0.5, 1, 1.5, 2),
    max_labels_per_node=4,
    max_target_candidates=4,
    heuristic_mode="dijkstra",
    base=100,
    fallback_unpenalized=True,
    peca_cache=None,
    pca_cache=None,
):
    """
    Decode one GA chromosome using revised PECA-MST.

    IMPORTANT:
        use_xi_ordering=False

    The chromosome itself is already the target order being optimized by GA.
    Re-applying Xi inside the decoder would destroy the chromosome phenotype.

    Returns
    -------
    fitness, tour, target
    """

    tour, target, _, _ = peca_mst_multilabel(
        graph=graph,
        utility=utility,
        coords=coords,
        sink=sink,
        targets=chromosome,
        Lmax=Lmax,

        # Critical for GA:
        use_xi_ordering=False,

        betas=betas,
        max_labels_per_node=max_labels_per_node,
        max_target_candidates=max_target_candidates,
        heuristic_mode=heuristic_mode,
        base=base,
        fallback_unpenalized=fallback_unpenalized,
        peca_cache=peca_cache,
        pca_cache=pca_cache,
    )

    if tour is None:

        return (
            0.0,
            None,
            None
        )

    # Recompute from the actual returned complete tour so that the GA fitness
    # is explicitly the common refined TULS used by PECA/HPECA/TE.
    fitness = _refined_tuls(
        graph,
        tour,
        sink,
        base=base
    )

    return (
        fitness,
        tour,
        target
    )


# ================================================================
# PECA-MST-GA
# ================================================================

def peca_mst_ga_multilabel(
    graph,
    utility,
    coords,
    sink,
    targets,
    Lmax,

    # ---------------- GA parameters ----------------
    pop_size=POP_SIZE,
    generations=GENERATIONS,
    p_crossover=P_CROSSOVER,
    p_mut=P_MUT,
    tournament_size=TOURNAMENT_SIZE,
    elitism=ELITISM,

    # ---------------- Multi-label decoder ----------------
    betas=(0, 0.5, 1, 1.5, 2),
    max_labels_per_node=4,
    max_target_candidates=4,
    heuristic_mode="dijkstra",
    base=100,
    fallback_unpenalized=True,

    # ---------------- Early stopping ----------------
    te_tuls=None,
    te_tolerance=TE_TOLERANCE,
    patience=PATIENCE,
    min_improvement=EPS,

    # ---------------- Reproducibility / I/O ----------------
    random_seed=None,
    log_file=None,
    population_log_file=None,

    # ---------------- Optional detailed return ----------------
    return_details=False,

    # ---------------- Static search caches ----------------
    peca_cache=None,
    pca_cache=None,
):
    """
    Revised PECA-MST-GA.

    Chromosome
    ----------
    A permutation of target nodes.

    Decoder
    -------
    Revised multi-label PECA-MST with Xi ordering disabled.

    Fitness
    -------
    Refined complete-tour TULS.

    Optional stopping criteria
    --------------------------
    1. If ``te_tuls`` is supplied, stop once the best GA TULS reaches the
       TE-PECA-MST reference within ``te_tolerance``.
    2. Stop after ``patience`` consecutive generations without meaningful
       improvement.
    3. Otherwise stop at ``generations``.

    Return
    ------
    Default, for compatibility with the original GA:
        (best_tuls, best_tour, best_target)

    If return_details=True:
        (best_tuls, best_tour, best_target, details)
    """

    # ------------------------------------------------------------
    # Validation / preparation
    # ------------------------------------------------------------

    targets = [
        t
        for t in targets
        if t != sink
    ]

    if not targets:

        result = (
            0.0,
            None,
            None
        )

        if return_details:

            return (
                *result,
                {
                    "stop_reason": "No targets",
                    "generation": None,
                    "evaluations": 0,
                    "cache_hits": 0
                }
            )

        return result

    if pop_size < 1:
        raise ValueError(
            "pop_size must be >= 1"
        )

    if generations < 1:
        raise ValueError(
            "generations must be >= 1"
        )

    elitism = max(
        0,
        min(elitism, pop_size)
    )

    if patience is not None and patience < 1:
        raise ValueError(
            "patience must be None or >= 1"
        )

    if random_seed is not None:
        random.seed(random_seed)

    if peca_cache is None:
        peca_cache = PECASearchCache(graph, coords)
    else:
        peca_cache.assert_graph(graph)

    if pca_cache is None:
        pca_cache = PCASearchCache(graph, coords)
    else:
        pca_cache.assert_graph(graph)

    # ------------------------------------------------------------
    # Xi order is used ONLY as one good seed.
    # The decoder will NOT reapply Xi ordering.
    # ------------------------------------------------------------

    C = max(utility.values()) + 1.0

    def Xi(t):

        return (
            math.hypot(
                coords[sink][0] - coords[t][0],
                coords[sink][1] - coords[t][1]
            )
            * C
            + utility[t]
        )

    base_order = sorted(
        targets,
        key=Xi,
        reverse=True
    )

    # ------------------------------------------------------------
    # Initial population
    # ------------------------------------------------------------

    population = []

    for _ in range(
        max(0, pop_size - 1)
    ):

        chrom = base_order[:]

        random.shuffle(chrom)

        population.append(
            (
                chrom,
                -1.0,
                None,
                None
            )
        )

    # Always include Xi seed.
    population.append(
        (
            base_order[:],
            -1.0,
            None,
            None
        )
    )

    # ------------------------------------------------------------
    # Optional log files
    # ------------------------------------------------------------

    log = (
        open(log_file, "w")
        if log_file is not None
        else None
    )

    pop_log = (
        open(population_log_file, "w")
        if population_log_file is not None
        else None
    )

    if log is not None:

        log.write(
            "Gen | BestTULS | Target | NoImprove | Stop\n"
        )

        log.write(
            "-" * 70 + "\n"
        )

    # ------------------------------------------------------------
    # Fitness cache
    # ------------------------------------------------------------

    fitness_cache = {}

    evaluations = 0
    cache_hits = 0

    # ------------------------------------------------------------
    # Global best
    # ------------------------------------------------------------

    best_global = (
        None,      # chromosome
        -1.0,      # fitness
        None,      # tour
        None       # target
    )

    best_so_far = -1.0
    no_improvement = 0

    stop_reason = "Maximum generations reached"
    stop_generation = generations - 1

    # ============================================================
    # GA loop
    # ============================================================

    try:

        for gen in range(generations):

            evaluated = []

            # ====================================================
            # Fitness evaluation
            # ====================================================

            for chrom, _, _, _ in population:

                key = tuple(chrom)

                if key in fitness_cache:

                    fitness, loop, target = (
                        fitness_cache[key]
                    )

                    cache_hits += 1

                else:

                    fitness, loop, target = (
                        decode_chromosome(
                            graph,
                            utility,
                            coords,
                            sink,
                            chrom,
                            Lmax,
                            betas=betas,
                            max_labels_per_node=max_labels_per_node,
                            max_target_candidates=max_target_candidates,
                            heuristic_mode=heuristic_mode,
                            base=base,
                            fallback_unpenalized=fallback_unpenalized,
                            peca_cache=peca_cache,
                            pca_cache=pca_cache,
                        )
                    )

                    fitness_cache[key] = (
                        fitness,
                        loop,
                        target
                    )

                    evaluations += 1

                evaluated.append(
                    (
                        chrom,
                        fitness,
                        loop,
                        target
                    )
                )

                if pop_log is not None:

                    pop_log.write(
                        f"{gen} | "
                        f"{fitness:.12g} | "
                        f"{target} | "
                        f"{chrom}\n"
                    )

                if fitness > best_global[1]:

                    best_global = (
                        chrom[:],
                        fitness,
                        loop,
                        target
                    )

            # ====================================================
            # Generation best
            # ====================================================

            evaluated.sort(
                key=lambda x: x[1],
                reverse=True
            )

            (
                best_chrom,
                best_fit,
                best_loop,
                best_target
            ) = evaluated[0]

            # ====================================================
            # Improvement / stagnation bookkeeping
            # ====================================================

            if (
                best_global[1]
                > best_so_far + min_improvement
            ):

                best_so_far = (
                    best_global[1]
                )

                no_improvement = 0

            else:

                no_improvement += 1

            # ====================================================
            # TE reference stopping
            # ====================================================

            te_reached = False
            relative_gap = None

            if (
                te_tuls is not None
                and te_tuls > 0
            ):

                relative_gap = max(
                    0.0,
                    (
                        te_tuls
                        - best_global[1]
                    )
                    / abs(te_tuls)
                )

                if relative_gap <= te_tolerance:

                    te_reached = True

            # ====================================================
            # Stagnation stopping
            # ====================================================

            stagnated = (
                patience is not None
                and no_improvement >= patience
            )

            # ====================================================
            # Logging
            # ====================================================

            current_stop = ""

            if te_reached:
                current_stop = "TE reached"

            elif stagnated:
                current_stop = "No improvement"

            if log is not None:

                log.write(
                    f"{gen:3d} | "
                    f"{best_global[1]:.12g} | "
                    f"{str(best_global[3]):>6s} | "
                    f"{no_improvement:9d} | "
                    f"{current_stop}\n"
                )

            # ====================================================
            # Apply stopping
            # ====================================================

            if te_reached:

                stop_reason = (
                    "TE-PECA-MST reference reached"
                )

                stop_generation = gen

                break

            if stagnated:

                stop_reason = (
                    "No improvement"
                )

                stop_generation = gen

                break

            # ====================================================
            # Last requested generation: do not create unused pop
            # ====================================================

            if gen == generations - 1:

                stop_generation = gen
                break

            # ====================================================
            # Elitism
            # ====================================================

            new_population = []

            for elite in evaluated[:elitism]:

                new_population.append(
                    (
                        elite[0][:],
                        -1.0,
                        None,
                        None
                    )
                )

            # ====================================================
            # Offspring generation
            # ====================================================

            while len(new_population) < pop_size:

                parent1 = tournament_selection(
                    evaluated,
                    tournament_size
                )[0]

                parent2 = tournament_selection(
                    evaluated,
                    tournament_size
                )[0]

                if random.random() < p_crossover:

                    child = ordered_crossover(
                        parent1,
                        parent2
                    )

                else:

                    child = parent1[:]

                if random.random() < p_mut:

                    child = mutate_first_target(
                        child
                    )

                new_population.append(
                    (
                        child,
                        -1.0,
                        None,
                        None
                    )
                )

            population = new_population

    finally:

        if log is not None:
            log.close()

        if pop_log is not None:
            pop_log.close()

    # ============================================================
    # Final return
    # ============================================================

    if best_global[2] is None:

        result = (
            0.0,
            None,
            None
        )

    else:

        result = (
            best_global[1],
            best_global[2],
            best_global[3]
        )

    if not return_details:
        return result

    details = {
        "best_chromosome": best_global[0],
        "stop_reason": stop_reason,
        "generation": stop_generation,
        "generations_executed": (
            stop_generation + 1
            if stop_generation is not None
            else 0
        ),
        "evaluations": evaluations,
        "cache_hits": cache_hits,
        "cache_size": len(fitness_cache),
        "no_improvement": no_improvement,
        "te_tuls": te_tuls,
        "te_tolerance": te_tolerance,
        "peca_cache": peca_cache.stats(),
        "pca_cache": pca_cache.stats(),
    }

    return (
        *result,
        details
    )
