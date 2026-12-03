"""Corrected PCA-MSP / PCA-MST helpers with separate search and physical costs.

The original PCA reverse search uses a penalized graph to discourage reuse of
forward-path edges.  In that implementation, the inflated penalty weights also
consume Lmax, even though they are not physical travel distance.

This module separates the two meanings:

    physical_g : true travelled distance; used ONLY for Lmax feasibility
    search_g   : A*/Dijkstra search cost; may include edge penalties

Because two costs are present during the penalized reverse search, one scalar
'g' value per node is not always sufficient.  We therefore retain the
non-dominated (physical_g, search_g) labels at each node.  With an unpenalized
search graph, search_g == physical_g and the method reduces to the ordinary
shortest-path case.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import count
import heapq
import math
from typing import Dict, List, Optional, Tuple

from util import euclidean, penalize_path, path_length
from search_cache import PCASearchCache


EPS = 1e-12


@dataclass(eq=False)
class PCALabel:
    node: int
    physical_g: float
    search_g: float
    path: Tuple[int, ...]


@dataclass(frozen=True)
class PCAPathCandidate:
    path: Tuple[int, ...]
    length: float       # true physical length
    search_cost: float  # may include penalties


def _validate_graphs(search_graph, physical_graph):
    """Ensure both graphs contain the same directed adjacency structure."""

    if set(search_graph) != set(physical_graph):
        raise ValueError("search_graph and physical_graph must contain the same nodes")

    for u in physical_graph:
        p_neighbors = {v for v, _ in physical_graph[u]}
        s_neighbors = {v for v, _ in search_graph[u]}
        if p_neighbors != s_neighbors:
            raise ValueError(
                "search_graph and physical_graph must contain the same edges"
            )


def _edge_weight_lookup(graph):
    return {
        u: {v: w for v, w in nbrs}
        for u, nbrs in graph.items()
    }


def _dijkstra_distances_to_target(graph, target):
    """Shortest distances to target for an undirected positive-weight graph."""

    dist = {v: math.inf for v in graph}
    dist[target] = 0.0
    pq = [(0.0, target)]

    while pq:
        d, v = heapq.heappop(pq)
        if d > dist[v] + EPS:
            continue

        for u, w in graph[v]:
            nd = d + w
            if nd + EPS < dist[u]:
                dist[u] = nd
                heapq.heappush(pq, (nd, u))

    return dist


def _dominates(a: PCALabel, b: PCALabel) -> bool:
    """Pareto dominance in true physical cost and search/penalty cost."""

    no_worse = (
        a.physical_g <= b.physical_g + EPS
        and a.search_g <= b.search_g + EPS
    )
    strictly_better = (
        a.physical_g < b.physical_g - EPS
        or a.search_g < b.search_g - EPS
    )
    return no_worse and strictly_better


def pca_msp_dual_cost(
    *,
    search_graph,
    physical_graph,
    coords,
    s,
    t,
    Lmax,
    heuristic_mode="dijkstra",
    reserve_to=None,
    cache=None,
):
    """Find the minimum-search-cost path subject to a PHYSICAL distance budget.

    Parameters
    ----------
    search_graph : adjacency list
        Graph whose weights determine A*/Dijkstra search preference.  It may be
        penalized to discourage reuse of forward-path edges.
    physical_graph : adjacency list
        Original graph containing the true travelled edge distances.  Only
        these weights are used for Lmax feasibility.
    coords : dict
        Node coordinates.  Used only when heuristic_mode="euclidean".
    s, t : int
        Source and target nodes.
    Lmax : float
        Physical-distance budget available to this path stage.
    heuristic_mode : {"dijkstra", "euclidean"}
        Dijkstra is recommended for a graph-constrained mobile sink.
    reserve_to : int or None
        Optional mandatory node that must remain reachable after t.  During
        sink->target forward search set reserve_to=sink, so the shortest true
        target->sink distance is reserved before accepting a forward path.

    Returns
    -------
    PCAPathCandidate or None
        Among feasible paths, the candidate with minimum search cost; ties are
        broken by lower physical length.
    """

    if s not in physical_graph or t not in physical_graph:
        return None
    if s not in search_graph or t not in search_graph:
        return None
    if Lmax < 0:
        return None

    if cache is None:
        cache = PCASearchCache(physical_graph, coords)
    else:
        cache.assert_graph(physical_graph)

    cache.validate_search_graph(search_graph)
    physical_w = cache.physical_w

    # ---------------------------------------------------------------
    # Reserve mandatory PHYSICAL distance after reaching t.
    # ---------------------------------------------------------------
    reserve_distance = 0.0
    if reserve_to is not None:
        if reserve_to not in physical_graph:
            return None
        dist_to_reserve = cache.physical_distances_to_target(
            reserve_to
        )
        reserve_distance = dist_to_reserve.get(t, math.inf)
        if math.isinf(reserve_distance):
            return None

    physical_budget = Lmax - reserve_distance
    if physical_budget < -EPS:
        return None

    # ---------------------------------------------------------------
    # PHYSICAL heuristic is used only for safe Lmax pruning.
    # SEARCH heuristic is used only for OPEN ordering.
    # ---------------------------------------------------------------
    if heuristic_mode == "dijkstra":
        h_phys = cache.physical_distances_to_target(t)
        h_search = cache.search_distances_to_target(search_graph, t)
    elif heuristic_mode == "euclidean":
        h_phys = cache.euclidean_to_target(t)
        # Euclidean distance is still an admissible lower bound on the
        # penalized search cost because penalties only increase edge weights.
        h_search = h_phys
    else:
        raise ValueError(
            "heuristic_mode must be either 'dijkstra' or 'euclidean'"
        )

    if math.isinf(h_phys.get(s, math.inf)):
        return None
    if h_phys[s] > physical_budget + EPS:
        return None

    source = PCALabel(
        node=s,
        physical_g=0.0,
        search_g=0.0,
        path=(s,),
    )

    labels_at_node: Dict[int, List[PCALabel]] = {
        v: [] for v in physical_graph
    }
    labels_at_node[s].append(source)

    seq = count()
    OPEN = [(
        h_search[s],
        0.0,
        0.0,
        next(seq),
        source,
    )]

    best_target: Optional[PCALabel] = None

    while OPEN:
        f_search, _, _, _, label = heapq.heappop(OPEN)
        v = label.node

        # Label may have been removed by later dominance.
        if not any(label is active for active in labels_at_node[v]):
            continue

        # Once we have a target label, any OPEN label whose admissible search
        # lower bound is already worse cannot improve the target search cost.
        if (
            best_target is not None
            and f_search > best_target.search_g + EPS
        ):
            break

        if v == t:
            if (
                best_target is None
                or label.search_g < best_target.search_g - EPS
                or (
                    abs(label.search_g - best_target.search_g) <= EPS
                    and label.physical_g < best_target.physical_g - EPS
                )
            ):
                best_target = label
            continue

        for u, w_search in search_graph[v]:
            w_phys = physical_w[v][u]

            new_phys = label.physical_g + w_phys
            new_search = label.search_g + w_search

            # Safe physical feasibility pruning.
            if new_phys + h_phys[u] > physical_budget + EPS:
                continue

            new_label = PCALabel(
                node=u,
                physical_g=new_phys,
                search_g=new_search,
                path=label.path + (u,),
            )

            current = labels_at_node[u]

            # Reject if an existing label is no worse in both costs.
            if any(
                _dominates(old, new_label)
                or (
                    abs(old.physical_g - new_label.physical_g) <= EPS
                    and abs(old.search_g - new_label.search_g) <= EPS
                )
                for old in current
            ):
                continue

            # Remove labels dominated by the new one.
            labels_at_node[u] = [
                old for old in current
                if not _dominates(new_label, old)
            ]
            labels_at_node[u].append(new_label)

            heapq.heappush(
                OPEN,
                (
                    new_search + h_search[u],
                    new_search,
                    new_phys,
                    next(seq),
                    new_label,
                ),
            )

    if best_target is None:
        return None

    return PCAPathCandidate(
        path=best_target.path,
        length=best_target.physical_g,
        search_cost=best_target.search_g,
    )


def compute_pca_tour_corrected(
    graph,
    coords,
    sink,
    targets,
    Lmax,
    *,
    penalty_factor=5.0,
    heuristic_mode="dijkstra",
    fallback_unpenalized=True,
    cache=None,
):
    """Corrected conventional PCA tour with separate penalty/physical costs.

    The original two-pass target logic is preserved:

      Pass 1: for targets in order, compute the forward PCA path and first try
              a penalized reverse search.
      Pass 2: only if every penalized attempt failed, retry the stored forward
              paths in the original target order with an unpenalized reverse
              search.

    Thus this correction does not change the original target-order semantics;
    it only fixes how the reverse penalty interacts with Lmax.
    """

    ordered_targets = [t for t in targets if t != sink]

    if cache is None:
        cache = PCASearchCache(graph, coords)
    else:
        cache.assert_graph(graph)

    stored_forward = []  # [(target, PCAPathCandidate), ...]

    # ===============================================================
    # PASS 1: penalized reverse search
    # ===============================================================
    for target in ordered_targets:

        forward = pca_msp_dual_cost(
            search_graph=graph,
            physical_graph=graph,
            coords=coords,
            s=sink,
            t=target,
            Lmax=Lmax,
            heuristic_mode=heuristic_mode,
            reserve_to=sink,
            cache=cache,
        )

        if forward is None:
            continue

        Pf = list(forward.path)
        Lrem = Lmax - forward.length

        if Lrem <= EPS:
            continue

        stored_forward.append((target, forward))

        pen_graph = penalize_path(
            graph,
            Pf,
            penalty_factor=penalty_factor,
        )

        reverse = pca_msp_dual_cost(
            search_graph=pen_graph,
            physical_graph=graph,
            coords=coords,
            s=target,
            t=sink,
            Lmax=Lrem,
            heuristic_mode=heuristic_mode,
            reserve_to=None,
            cache=cache,
        )

        if reverse is None:
            continue

        Pr = list(reverse.path)
        tour = Pf + Pr[1:]

        # Final safety check uses the original graph only.
        if path_length(graph, tour) <= Lmax + EPS:
            return tour, target

    # ===============================================================
    # PASS 2: original unpenalized reverse fallback
    # ===============================================================
    if fallback_unpenalized:
        for target, forward in stored_forward:

            Pf = list(forward.path)
            Lrem = Lmax - forward.length

            reverse = pca_msp_dual_cost(
                search_graph=graph,
                physical_graph=graph,
                coords=coords,
                s=target,
                t=sink,
                Lmax=Lrem,
                heuristic_mode=heuristic_mode,
                reserve_to=None,
                cache=cache,
            )

            if reverse is None:
                continue

            Pr = list(reverse.path)
            tour = Pf + Pr[1:]

            if path_length(graph, tour) <= Lmax + EPS:
                return tour, target

    return None, None
