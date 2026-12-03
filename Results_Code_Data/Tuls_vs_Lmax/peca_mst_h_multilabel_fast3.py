"""Hierarchical PECA-MST using the bounded multi-label PECA decoder.

This module preserves the intended HPECA-MST semantics:

1. Remove the sink from the rendezvous-target set.
2. Partition targets by normalized Euclidean distance from the sink:
      far  : ratio > 0.75
      mid  : 0.50 <= ratio <= 0.75
      near : ratio < 0.50
3. Within each group, order targets by Xi (for deterministic priority/ties).
4. Evaluate ALL targets in the current group and retain the best complete
   PECA tour and best corrected-PCA tour according to the existing TULS.
5. If the group contains at least one feasible tour, compare the group's best
   PECA and PCA solutions and RETURN the better one.
6. Only if the entire current group is infeasible do we move far -> mid -> near.

Thus HPECA remains distinct from:
  * PECA-MST: first feasible Xi-ordered target;
  * TE-PECA-MST: best target over the entire target set.

The reported TULS is still util.normalized_path_score(); its definition is
intentionally not changed in this integration step.
"""

from util import euclidean, normalized_path_score
from pca_corrected_cached import compute_pca_tour_corrected
from peca_mst_multilabel_fast3 import (
    BETAS,
    compute_peca_tour_multilabel,
)
from search_cache import PECASearchCache, PCASearchCache


def _score_tour(graph, tour, sink, base=100):
    if tour is None:
        return float("-inf")

    score, _ = normalized_path_score(
        graph,
        tour,
        base=base,
        sink=sink,
    )
    return score


def _best_peca_in_group(
    graph,
    utility,
    coords,
    sink,
    group,
    Lmax,
    *,
    betas=BETAS,
    max_labels_per_node=4,
    max_target_candidates=4,
    heuristic_mode="dijkstra",
    base=100,
    fallback_unpenalized=True,
    peca_cache=None,
):
    """Return the highest-TULS multi-label PECA tour over ALL targets in group.

    compute_peca_tour_multilabel() itself has PECA-MST's first-feasible-target
    stopping rule. Passing a singleton [target] deliberately disables target
    competition inside that call, allowing HPECA to compare every target in the
    current hierarchical group fairly.
    """

    best_tour = None
    best_target = None
    best_score = float("-inf")

    for target in group:
        tour, _ = compute_peca_tour_multilabel(
            graph,
            utility,
            coords,
            sink,
            [target],
            Lmax,
            betas=betas,
            max_labels_per_node=max_labels_per_node,
            max_target_candidates=max_target_candidates,
            heuristic_mode=heuristic_mode,
            base=base,
            fallback_unpenalized=fallback_unpenalized,
            peca_cache=peca_cache,
        )

        if tour is None:
            continue

        score = _score_tour(graph, tour, sink, base=base)

        if score > best_score:
            best_tour = tour
            best_target = target
            best_score = score

    return best_tour, best_target, best_score


def _best_pca_in_group(
    graph,
    coords,
    sink,
    group,
    Lmax,
    *,
    heuristic_mode="dijkstra",
    fallback_unpenalized=True,
    penalty_factor=5.0,
    base=100,
    pca_cache=None,
):
    """Return the highest-TULS corrected-PCA tour over ALL targets in group."""

    best_tour = None
    best_target = None
    best_score = float("-inf")

    for target in group:
        # Singleton target is important: corrected PCA normally follows the
        # first-feasible-target order. HPECA must instead compare all targets
        # within the current group.
        tour, _ = compute_pca_tour_corrected(
            graph,
            coords,
            sink,
            [target],
            Lmax,
            penalty_factor=penalty_factor,
            heuristic_mode=heuristic_mode,
            fallback_unpenalized=fallback_unpenalized,
            cache=pca_cache,
        )

        if tour is None:
            continue

        score = _score_tour(graph, tour, sink, base=base)

        if score > best_score:
            best_tour = tour
            best_target = target
            best_score = score

    return best_tour, best_target, best_score


def _build_target_groups(
    utility,
    coords,
    sink,
    targets,
    use_xi_ordering=True,
):
    """Build HPECA's far/mid/near target hierarchy."""

    targets = [t for t in targets if t != sink]

    if not targets:
        return []

    if not use_xi_ordering:
        return [("all", list(targets))]

    C = max(utility.values()) + 1

    def Xi(t):
        return euclidean(coords[sink], coords[t]) * C + utility[t]

    distances = {
        t: euclidean(coords[sink], coords[t])
        for t in targets
    }
    d_max = max(distances.values())

    # Defensive handling for the degenerate case in which all targets are
    # colocated with the sink. They are treated as the near group.
    if d_max <= 0:
        near = sorted(targets, key=Xi, reverse=True)
        return [("near", near)]

    far = []
    mid = []
    near = []

    for t in targets:
        ratio = distances[t] / d_max

        if ratio > 0.75:
            far.append(t)
        elif ratio >= 0.50:
            mid.append(t)
        else:
            near.append(t)

    far.sort(key=Xi, reverse=True)
    mid.sort(key=Xi, reverse=True)
    near.sort(key=Xi, reverse=True)

    return [
        ("far", far),
        ("mid", mid),
        ("near", near),
    ]


def peca_mst_h_multilabel(
    graph,
    utility,
    coords,
    sink,
    targets,
    Lmax,
    use_xi_ordering=True,
    *,
    betas=BETAS,
    max_labels_per_node=4,
    max_target_candidates=4,
    heuristic_mode="dijkstra",
    base=100,
    fallback_unpenalized=True,
    penalty_factor=5.0,
    peca_cache=None,
    pca_cache=None,
):
    """Hierarchical PECA-MST with multi-label PECA and corrected PCA.

    Returns
    -------
    (tour, target, score, type)

    type = 1 : multi-label PECA tour selected
    type = 2 : corrected PCA tour selected

    On total infeasibility returns:
        (None, None, -inf, None)
    """

    if peca_cache is None:
        peca_cache = PECASearchCache(graph, coords)
    else:
        peca_cache.assert_graph(graph)

    if pca_cache is None:
        pca_cache = PCASearchCache(graph, coords)
    else:
        pca_cache.assert_graph(graph)

    target_groups = _build_target_groups(
        utility,
        coords,
        sink,
        targets,
        use_xi_ordering=use_xi_ordering,
    )

    # ---------------------------------------------------------------
    # Preserve HPECA's defining far -> mid -> near behavior.
    # The current group is searched exhaustively; later groups are used
    # only when the current group contains no feasible PECA or PCA tour.
    # ---------------------------------------------------------------
    for _group_name, group in target_groups:
        if not group:
            continue

        peca_tour, peca_target, peca_score = _best_peca_in_group(
            graph,
            utility,
            coords,
            sink,
            group,
            Lmax,
            betas=betas,
            max_labels_per_node=max_labels_per_node,
            max_target_candidates=max_target_candidates,
            heuristic_mode=heuristic_mode,
            base=base,
            fallback_unpenalized=fallback_unpenalized,
            peca_cache=peca_cache,
        )

        pca_tour, pca_target, pca_score = _best_pca_in_group(
            graph,
            coords,
            sink,
            group,
            Lmax,
            heuristic_mode=heuristic_mode,
            fallback_unpenalized=fallback_unpenalized,
            penalty_factor=penalty_factor,
            base=base,
            pca_cache=pca_cache,
        )

        # Entire group infeasible -> move to the next distance group.
        if peca_tour is None and pca_tour is None:
            continue

        if peca_score >= pca_score:
            return peca_tour, peca_target, peca_score, 1

        return pca_tour, pca_target, pca_score, 2

    return None, None, float("-inf"), None
