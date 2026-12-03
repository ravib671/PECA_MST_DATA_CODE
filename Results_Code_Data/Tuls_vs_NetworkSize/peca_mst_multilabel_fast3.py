"""Integrated PECA-MST using the bounded multi-label PECA-MSP decoder.

This module intentionally leaves the original peca_mst.py unchanged so the
single-label and multi-label versions can be compared directly.

Main design preserved from the original PECA-MST:
  1. Targets are Xi-ordered (unless use_xi_ordering=False).
  2. Targets are examined in that order.
  3. For the FIRST target that can form at least one feasible closed tour,
     the best complete PECA tour for that target is returned.
  4. PCA-MSP remains the fallback/reference path generator and the final
     PECA/PCA tours are compared using the existing normalized_path_score().

Improvement inside PECA search:
  * multiple non-dominated/bounded forward labels are retained;
  * multiple reverse labels are retained;
  * all beta1/beta2 combinations are evaluated for the current target;
  * physical distance and penalized search cost are kept separate;
  * Dijkstra graph distance is used by default as the feasibility heuristic;
  * the best COMPLETE-tour TULS, not the best forward-path quality, decides
    the PECA tour returned for the current target.
"""

from util import (
    euclidean,
    normalized_path_score,
    path_length,
    penalize_path,
)
from pca_corrected_cached import compute_pca_tour_corrected
from peca_multilabel_fast3 import peca_msp_multilabel_candidates
from search_cache import PECASearchCache, PCASearchCache


BETAS = (0, 0.5, 1, 1.5, 2)


def _evaluate_reverse_search(
    *,
    graph,
    utility,
    coords,
    sink,
    target,
    Pf,
    Lrem,
    beta2,
    search_graph,
    max_labels_per_node,
    max_target_candidates,
    heuristic_mode,
    base,
    peca_cache,
):
    """Return reverse candidates for one forward path and beta2.

    search_graph may be penalized, but graph is always the physical graph.
    """

    return peca_msp_multilabel_candidates(
        search_graph=search_graph,
        physical_graph=graph,
        utility=utility,
        coords=coords,
        s=target,
        t=sink,
        Lmax=Lrem,
        beta=beta2,
        base=base,
        max_labels_per_node=max_labels_per_node,
        max_target_candidates=max_target_candidates,
        heuristic_mode=heuristic_mode,
        reserve_to=None,
        cache=peca_cache,
    )


def compute_peca_tour_multilabel(
    graph,
    utility,
    coords,
    sink,
    targets,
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
    """Compute the PECA tour using bounded multi-label PECA-MSP.

    Parameters
    ----------
    graph : dict
        Physical network adjacency list {u: [(v, w), ...]}.
    utility : dict
        Node utility values.
    coords : dict
        Node coordinates.
    sink : int
        Mobile-sink source node.
    targets : list[int]
        Target list ALREADY in the order to be examined.
    Lmax : float
        Maximum physical length of the complete sink tour.

    Other parameters control the bounded multi-label search.

    Returns
    -------
    (tour, target)
        The highest-TULS feasible complete PECA tour for the FIRST target in
        ``targets`` for which at least one feasible complete tour exists.
        Returns (None, None) if no target is feasible.
    """

    # Sink is not a rendezvous target.
    ordered_targets = [t for t in targets if t != sink]

    if peca_cache is None:
        peca_cache = PECASearchCache(graph, coords)
    else:
        peca_cache.assert_graph(graph)

    # ------------------------------------------------------------------
    # Preserve PECA-MST's FIRST-FEASIBLE-TARGET philosophy.
    # We fully optimize beta/candidate combinations only WITHIN the current
    # target.  Once this target has any feasible complete tour, later targets
    # are not examined.
    # ------------------------------------------------------------------
    for target in ordered_targets:

        best_tour_for_target = None
        best_score_for_target = float("-inf")

        for beta1 in betas:

            # ----------------------------------------------------------
            # Forward multi-label search.
            # The shortest mandatory target->sink PHYSICAL distance is
            # reserved, so a forward label cannot consume the whole Lmax.
            # ----------------------------------------------------------
            forward_candidates = peca_msp_multilabel_candidates(
                search_graph=graph,
                physical_graph=graph,
                utility=utility,
                coords=coords,
                s=sink,
                t=target,
                Lmax=Lmax,
                beta=beta1,
                base=base,
                max_labels_per_node=max_labels_per_node,
                max_target_candidates=max_target_candidates,
                heuristic_mode=heuristic_mode,
                reserve_to=sink,
                cache=peca_cache,
            )

            if not forward_candidates:
                continue

            for fc in forward_candidates:

                Pf = list(fc.path)
                Lf = fc.length
                Lrem = Lmax - Lf

                if Lrem <= 0:
                    continue

                # ------------------------------------------------------
                # First attempt: penalized reverse search.
                # IMPORTANT: pen_graph changes search preference only.
                # Physical feasibility still uses the original graph.
                # ------------------------------------------------------
                pen_graph = penalize_path(graph, Pf)
                found_penalized_reverse = False

                for beta2 in betas:

                    reverse_candidates = _evaluate_reverse_search(
                        graph=graph,
                        utility=utility,
                        coords=coords,
                        sink=sink,
                        target=target,
                        Pf=Pf,
                        Lrem=Lrem,
                        beta2=beta2,
                        search_graph=pen_graph,
                        max_labels_per_node=max_labels_per_node,
                        max_target_candidates=max_target_candidates,
                        heuristic_mode=heuristic_mode,
                        base=base,
                        peca_cache=peca_cache,
                    )

                    if reverse_candidates:
                        found_penalized_reverse = True

                    for rc in reverse_candidates:

                        Pr = list(rc.path)
                        tour = Pf + Pr[1:]

                        # Final safety check uses TRUE physical length.
                        total_length = path_length(graph, tour)

                        if total_length > Lmax + 1e-9:
                            continue

                        score, _ = normalized_path_score(
                            graph,
                            tour,
                            base=base,
                            sink=sink,
                        )

                        if score > best_score_for_target:
                            best_score_for_target = score
                            best_tour_for_target = tour

                # ------------------------------------------------------
                # Preserve the spirit of the original PECA second pass:
                # if the penalized reverse search found NO feasible reverse
                # candidate for this Pf across all beta2 values, retry the
                # same forward path on the original (unpenalized) graph.
                # ------------------------------------------------------
                if fallback_unpenalized and not found_penalized_reverse:

                    for beta2 in betas:

                        reverse_candidates = _evaluate_reverse_search(
                            graph=graph,
                            utility=utility,
                            coords=coords,
                            sink=sink,
                            target=target,
                            Pf=Pf,
                            Lrem=Lrem,
                            beta2=beta2,
                            search_graph=graph,
                            max_labels_per_node=max_labels_per_node,
                            max_target_candidates=max_target_candidates,
                            heuristic_mode=heuristic_mode,
                            base=base,
                            peca_cache=peca_cache,
                        )

                        for rc in reverse_candidates:

                            Pr = list(rc.path)
                            tour = Pf + Pr[1:]
                            total_length = path_length(graph, tour)

                            if total_length > Lmax + 1e-9:
                                continue

                            score, _ = normalized_path_score(
                                graph,
                                tour,
                                base=base,
                                sink=sink,
                            )

                            if score > best_score_for_target:
                                best_score_for_target = score
                                best_tour_for_target = tour

        # --------------------------------------------------------------
        # This is the defining PECA-MST stopping rule:
        # return the best tour for the first target that is feasible.
        # --------------------------------------------------------------
        if best_tour_for_target is not None:
            return best_tour_for_target, target

    return None, None


def peca_mst_multilabel(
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
    peca_cache=None,
    pca_cache=None,
):
    """Integrated multi-label PECA-MST with the corrected PCA fallback.

    Return format intentionally matches the original peca_mst():
        (tour, target, TULS, type)

    type = 1 -> PECA multi-label tour selected
    type = 2 -> PCA tour selected
    """

    # Never use the sink itself as a target.
    targets = [t for t in targets if t != sink]

    if peca_cache is None:
        peca_cache = PECASearchCache(graph, coords)
    else:
        peca_cache.assert_graph(graph)

    if pca_cache is None:
        pca_cache = PCASearchCache(graph, coords)
    else:
        pca_cache.assert_graph(graph)

    # ---------------------------------------------------------------
    # Xi target ordering -- unchanged from the original PECA-MST.
    # ---------------------------------------------------------------
    if use_xi_ordering:
        C = max(utility.values()) + 1

        targets = sorted(
            targets,
            key=lambda t: (
                euclidean(coords[sink], coords[t]) * C
                + utility[t]
            ),
            reverse=True,
        )

    # ---------------------------------------------------------------
    # Improved PECA tour.
    # ---------------------------------------------------------------
    peca_tour, peca_target = compute_peca_tour_multilabel(
        graph,
        utility,
        coords,
        sink,
        targets,
        Lmax,
        betas=betas,
        max_labels_per_node=max_labels_per_node,
        max_target_candidates=max_target_candidates,
        heuristic_mode=heuristic_mode,
        base=base,
        fallback_unpenalized=fallback_unpenalized,
        peca_cache=peca_cache,
    )

    # ---------------------------------------------------------------
    # PCA fallback/reference with corrected separation of penalized
    # search cost and true physical Lmax distance.
    # ---------------------------------------------------------------
    pca_tour, pca_target = compute_pca_tour_corrected(
        graph,
        coords,
        sink,
        targets,
        Lmax,
        heuristic_mode=heuristic_mode,
        fallback_unpenalized=fallback_unpenalized,
        cache=pca_cache,
    )

    # ---------------------------------------------------------------
    # Compare complete-tour TULS using the EXISTING TULS function.
    # ---------------------------------------------------------------
    peca_score = float("-inf")
    pca_score = float("-inf")

    if peca_tour is not None:
        peca_score, _ = normalized_path_score(
            graph,
            peca_tour,
            base=base,
            sink=sink,
        )

    if pca_tour is not None:
        pca_score, _ = normalized_path_score(
            graph,
            pca_tour,
            base=base,
            sink=sink,
        )

    if peca_score >= pca_score:
        return peca_tour, peca_target, peca_score, 1

    return pca_tour, pca_target, pca_score, 2
