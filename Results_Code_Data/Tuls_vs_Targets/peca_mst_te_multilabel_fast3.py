"""
Target-Exhaustive PECA-MST (TE-PECA-MST) using:

  * bounded multi-label PECA-MSP,
  * corrected PCA with separate search and physical costs,
  * refined normalized TULS from util.py.

TE-PECA-MST semantics
---------------------
Unlike PECA-MST and HPECA-MST, TE-PECA-MST evaluates EVERY target.

For each target:
    1. Find the best multi-label PECA complete tour for that target.
    2. Find the corrected PCA complete tour for that target.
    3. Score complete tours using the common refined TULS.

After all targets are evaluated:
    * retain the globally best PECA tour,
    * retain the globally best PCA tour,
    * return whichever has the higher TULS.

Therefore target ordering does not change the exhaustive nature of TE-PECA-MST.
Xi ordering is retained only for deterministic processing/tie behavior and
consistency with the other algorithms.
"""

from util import euclidean, normalized_path_score
from pca_corrected_cached import compute_pca_tour_corrected
from peca_mst_multilabel_fast3 import (
    BETAS,
    compute_peca_tour_multilabel,
)
from search_cache import PECASearchCache, PCASearchCache


def _score_tour(graph, tour, sink, base=100):
    """Return refined complete-tour TULS."""
    if tour is None:
        return float("-inf")

    score, _ = normalized_path_score(
        graph,
        tour,
        base=base,
        sink=sink,
    )
    return score


def _ordered_targets(
    utility,
    coords,
    sink,
    targets,
    use_xi_ordering=True,
):
    """Remove sink and optionally apply Xi ordering."""

    targets = [t for t in targets if t != sink]

    if not use_xi_ordering:
        return list(targets)

    C = max(utility.values()) + 1

    def Xi(t):
        return (
            euclidean(coords[sink], coords[t]) * C
            + utility[t]
        )

    return sorted(
        targets,
        key=Xi,
        reverse=True,
    )


def peca_mst_te_multilabel(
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
    """
    Target-Exhaustive PECA-MST with multi-label PECA and corrected PCA.

    Parameters
    ----------
    graph : dict
        Physical network adjacency list.
    utility : dict
        Node utility values.
    coords : dict
        Node coordinates.
    sink : int
        Mobile sink node.
    targets : list[int]
        Candidate rendezvous targets.
    Lmax : float
        Maximum complete-tour physical distance.

    Returns
    -------
    (tour, target, score, type)

    type = 1
        Multi-label PECA tour selected.

    type = 2
        Corrected PCA tour selected.

    On total infeasibility:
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

    targets = _ordered_targets(
        utility,
        coords,
        sink,
        targets,
        use_xi_ordering=use_xi_ordering,
    )

    # ============================================================
    # Global best PECA solution over ALL targets
    # ============================================================

    best_peca_tour = None
    best_peca_target = None
    best_peca_score = float("-inf")

    # ============================================================
    # Global best PCA solution over ALL targets
    # ============================================================

    best_pca_tour = None
    best_pca_target = None
    best_pca_score = float("-inf")

    # ============================================================
    # Exhaustively evaluate every target
    # ============================================================

    for target in targets:

        # --------------------------------------------------------
        # Multi-label PECA for this single target.
        #
        # Passing [target] is important:
        # compute_peca_tour_multilabel() normally follows
        # PECA-MST's first-feasible-target rule.  A singleton list
        # makes it return the best beta/label combination for THIS
        # target only.
        # --------------------------------------------------------

        peca_tour, _ = compute_peca_tour_multilabel(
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

        if peca_tour is not None:

            peca_score = _score_tour(
                graph,
                peca_tour,
                sink,
                base=base,
            )

            if peca_score > best_peca_score:
                best_peca_tour = peca_tour
                best_peca_target = target
                best_peca_score = peca_score

        # --------------------------------------------------------
        # Corrected PCA for the same single target.
        # --------------------------------------------------------

        pca_tour, _ = compute_pca_tour_corrected(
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

        if pca_tour is not None:

            pca_score = _score_tour(
                graph,
                pca_tour,
                sink,
                base=base,
            )

            if pca_score > best_pca_score:
                best_pca_tour = pca_tour
                best_pca_target = target
                best_pca_score = pca_score

    # ============================================================
    # Nothing feasible
    # ============================================================

    if best_peca_tour is None and best_pca_tour is None:
        return None, None, float("-inf"), None

    # ============================================================
    # Final global PECA vs PCA comparison
    # ============================================================

    if best_peca_score >= best_pca_score:
        return (
            best_peca_tour,
            best_peca_target,
            best_peca_score,
            1,
        )

    return (
        best_pca_tour,
        best_pca_target,
        best_pca_score,
        2,
    )
