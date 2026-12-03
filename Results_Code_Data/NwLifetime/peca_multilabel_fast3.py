import heapq
import math
from dataclasses import dataclass, field
from itertools import count
from typing import Dict, List, Tuple, FrozenSet

from util import ALPHA, EPS, euclidean
from search_cache import PECASearchCache


@dataclass(eq=False)
class Label:
    """One bounded multi-label PECA search state.

    physical_g : true travelled distance, used only for Lmax feasibility.
    search_g   : search/penalty cost, used only to bias PECA priority.
    """
    node: int
    physical_g: float
    search_g: float
    weighted_score: int
    quality: float
    path: Tuple[int, ...]
    visited: FrozenSet[int]
    priority: float = field(default=0.0)


@dataclass(frozen=True)
class PathCandidate:
    """A feasible target-reaching path returned by the multi-label search."""
    path: Tuple[int, ...]
    length: float            # physical length
    search_cost: float       # possibly penalized search cost
    quality: float
    weighted_score: int
    priority: float


# ---------------------------------------------------------------------------
# Shortest physical distances
# ---------------------------------------------------------------------------
def _dijkstra_distances_to_target(graph, target):
    """Shortest distance from every node to target in a non-negative graph."""
    dist = {v: math.inf for v in graph}

    if target not in graph:
        return dist

    dist[target] = 0.0
    pq = [(0.0, target)]

    while pq:
        d, v = heapq.heappop(pq)
        if d > dist[v]:
            continue

        for u, w in graph[v]:
            nd = d + w
            if nd < dist[u]:
                dist[u] = nd
                heapq.heappush(pq, (nd, u))

    return dist


# ---------------------------------------------------------------------------
# Physical edge lookup
# ---------------------------------------------------------------------------
def _edge_weight_lookup(graph):
    """Return directed lookup {(u,v): w} for an adjacency-list graph."""
    lookup = {}
    for u, nbrs in graph.items():
        for v, w in nbrs:
            lookup[(u, v)] = w
    return lookup


def _validate_graphs(search_graph, physical_graph):
    """Ensure the search graph does not contain non-physical edges."""
    physical_edges = _edge_weight_lookup(physical_graph)

    for u, nbrs in search_graph.items():
        if u not in physical_graph:
            raise ValueError(
                f"Node {u} exists in search_graph but not in physical_graph"
            )

        for v, _ in nbrs:
            if (u, v) not in physical_edges:
                raise ValueError(
                    f"Search edge ({u}, {v}) does not exist in physical_graph"
                )


# ---------------------------------------------------------------------------
# Partial TULS-compatible quality
# ---------------------------------------------------------------------------
def _build_tuls_level_weights(physical_graph, base=100):
    """Build hierarchical degree-level weights from the physical graph.

    This is only the internal search-quality measure.  Final complete tours
    should still be evaluated by the paper's normalized_path_score().
    """
    degree_levels = sorted(
        {len(physical_graph[v]) for v in physical_graph},
        reverse=True
    )

    m = len(degree_levels)

    degree_weight = {
        degree: base ** (m - i - 1)
        for i, degree in enumerate(degree_levels)
    }

    node_weight = {
        v: degree_weight[len(physical_graph[v])]
        for v in physical_graph
    }

    max_weighted_score = sum(node_weight.values())
    denominator = max_weighted_score * max(len(physical_graph), 1)

    return node_weight, denominator


# ---------------------------------------------------------------------------
# Dominance and bounded label retention
# ---------------------------------------------------------------------------
def _dominates(a: Label, b: Label, tol=1e-12):
    """Conservative dominance, optimized with exact short-circuit semantics.

    This is logically equivalent to the validated cached implementation.
    Expensive visited-set subset testing is delayed until all scalar
    dominance conditions have already passed.
    """
    if a.node != b.node:
        return False

    # Scalar conditions first.  Most label pairs fail here, so we avoid an
    # unnecessary frozenset.issubset() call.
    if a.physical_g > b.physical_g + tol:
        return False

    if a.search_g > b.search_g + tol:
        return False

    if a.quality < b.quality - tol:
        return False

    # Future-routing freedom is the expensive condition; evaluate it last.
    if not a.visited.issubset(b.visited):
        return False

    return (
        a.physical_g < b.physical_g - tol
        or a.search_g < b.search_g - tol
        or a.quality > b.quality + tol
        or a.visited != b.visited
    )


def _limit_labels(labels: List[Label], max_labels: int):
    """FAST3 exact bounded-label retention.

    This preserves the validated FAST2 semantics but exploits the fact that
    labels_at_node is already bounded. With K=4, pruning normally sees at most
    5 labels, so generic sorting is unnecessary.

    Retention order remains exactly:
      1. first minimum physical_g,
      2. first minimum search_g,
      3. first maximum quality,
      4. best remaining labels in descending
         (priority, quality, -physical_g, -search_g),
         with stable tie behavior.
    """
    if max_labels <= 0:
        raise ValueError("max_labels_per_node must be >= 1")

    n = len(labels)

    if n <= max_labels:
        return labels

    # Preserve Python min/max FIRST-tie behavior.
    shortest = labels[0]
    lowest_search = labels[0]
    best_quality = labels[0]

    for i in range(1, n):
        label = labels[i]

        if label.physical_g < shortest.physical_g:
            shortest = label

        if label.search_g < lowest_search.search_g:
            lowest_search = label

        if label.quality > best_quality.quality:
            best_quality = label

    keep = [shortest]

    if len(keep) < max_labels and lowest_search is not shortest:
        keep.append(lowest_search)

    if (
        len(keep) < max_labels
        and best_quality is not shortest
        and best_quality is not lowest_search
    ):
        keep.append(best_quality)

    slots = max_labels - len(keep)

    if slots <= 0:
        return keep

    # At K=4, slots is at most 3. Repeated tiny scans are cheaper than
    # constructing/sorting a temporary list millions of times.
    selected_1 = None
    selected_2 = None
    selected_3 = None

    for slot_index in range(slots):

        best = None
        best_key = None

        for i in range(n):
            label = labels[i]

            # Exclude labels already preserved as extremes.
            if (
                label is shortest
                or label is lowest_search
                or label is best_quality
            ):
                continue

            # Exclude labels selected in earlier fill slots.
            if (
                label is selected_1
                or label is selected_2
                or label is selected_3
            ):
                continue

            key = (
                label.priority,
                label.quality,
                -label.physical_g,
                -label.search_g,
            )

            # Strict > preserves stable tie order: the first equal-key
            # label encountered remains selected.
            if best is None or key > best_key:
                best = label
                best_key = key

        if best is None:
            break

        keep.append(best)

        if slot_index == 0:
            selected_1 = best
        elif slot_index == 1:
            selected_2 = best
        else:
            selected_3 = best

    return keep


# ---------------------------------------------------------------------------
# Multi-label PECA-MSP
# ---------------------------------------------------------------------------
def peca_msp_multilabel_candidates(
        search_graph,
        physical_graph,
        utility,
        coords,
        s,
        t,
        Lmax,
        beta,
        alpha=ALPHA,
        base=100,
        max_labels_per_node=4,
        max_target_candidates=4,
        heuristic_mode="euclidean",
        reserve_to=None,
        cache=None):
    """Return a bounded set of feasible multi-label PECA paths from s to t.

    Parameters
    ----------
    search_graph : adjacency list
        Graph whose edge weights are used ONLY as search/penalty costs.
        For the normal forward search, use the original graph.  For a
        penalized return search, use penalize_path(physical_graph, Pf).

    physical_graph : adjacency list
        Original network graph.  Its edge weights are the true travelled
        distances and are the ONLY weights used for Lmax feasibility.

    utility : dict
        Retained for PECA API compatibility.  The internal accumulated path
        quality follows the degree-level TULS philosophy.

    coords : dict {node: (x,y)}
    s, t : source and target
    Lmax : physical-distance budget available to this search/tour stage
    beta : PECA distance-sensitivity parameter
    alpha : quality versus target-progress trade-off
    base : hierarchical TULS level base
    max_labels_per_node : active-label bound per node
    max_target_candidates : returned target-label bound
    heuristic_mode : "euclidean" or "dijkstra"
        IMPORTANT: the heuristic is computed on physical distance, never on
        penalized weights, because it participates in feasibility pruning.
    reserve_to : optional mandatory node after reaching t
        For a forward sink->target search in PECA-MST, set reserve_to=sink.
        The shortest PHYSICAL t->sink distance is reserved before searching.
        For the reverse target->sink leg, normally use reserve_to=None.

    Returns
    -------
    list[PathCandidate]
        Candidate paths ordered by descending partial quality.  Each candidate
        stores both true physical length and search/penalty cost.
    """

    if s not in physical_graph or t not in physical_graph:
        return []
    if s not in search_graph or t not in search_graph:
        return []
    if Lmax < 0:
        return []

    if cache is None:
        cache = PECASearchCache(physical_graph, coords)
    else:
        cache.assert_graph(physical_graph)

    cache.validate_search_graph(search_graph)
    physical_w = cache.physical_w

    # ------------------------------------------------------------------
    # Reserve minimum mandatory PHYSICAL distance after target.
    # ------------------------------------------------------------------
    reserve_distance = 0.0

    if reserve_to is not None:
        if reserve_to not in physical_graph:
            return []

        dist_to_reserve = cache.distances_to_target(reserve_to)
        reserve_distance = dist_to_reserve.get(t, math.inf)

        if math.isinf(reserve_distance):
            return []

    physical_budget = Lmax - reserve_distance

    if physical_budget < 0:
        return []

    # ------------------------------------------------------------------
    # h_phys(v): PHYSICAL lower bound to t.
    # It controls feasibility and target progress.
    # ------------------------------------------------------------------
    if heuristic_mode == "dijkstra":
        h_phys = cache.distances_to_target(t)

    elif heuristic_mode == "euclidean":
        h_phys = cache.euclidean_to_target(t)

    else:
        raise ValueError(
            "heuristic_mode must be either 'euclidean' or 'dijkstra'"
        )

    if math.isinf(h_phys[s]) or h_phys[s] > physical_budget:
        return []

    # ------------------------------------------------------------------
    # TULS-compatible partial quality setup uses the PHYSICAL topology.
    # ------------------------------------------------------------------
    node_weight, quality_denominator = cache.tuls_level_weights(
        base=base
    )

    source_weighted = node_weight[s]
    source_quality = (
        source_weighted / quality_denominator
        if quality_denominator > 0
        else 0.0
    )

    source_label = Label(
        node=s,
        physical_g=0.0,
        search_g=0.0,
        weighted_score=source_weighted,
        quality=source_quality,
        path=(s,),
        visited=frozenset({s}),
        priority=float("inf")
    )

    labels_at_node: Dict[int, List[Label]] = {
        v: [] for v in physical_graph
    }
    labels_at_node[s].append(source_label)

    seq = count()
    OPEN = [(-source_label.priority, next(seq), source_label)]

    # ------------------------------------------------------------------
    # Multi-label search
    # ------------------------------------------------------------------
    while OPEN:
        _, _, label = heapq.heappop(OPEN)
        v = label.node

        # This label may have been removed by later dominance/K-pruning.
        label_is_active = False
        for active in labels_at_node[v]:
            if label is active:
                label_is_active = True
                break

        if not label_is_active:
            continue

        # Keep target-reaching labels but do not expand beyond target.
        if v == t:
            continue

        for u, w_search in search_graph[v]:

            # Simple path within one MSP leg.
            if u in label.visited:
                continue

            w_phys = physical_w[(v, u)]

            physical_g_new = label.physical_g + w_phys
            search_g_new = label.search_g + w_search

            # ----------------------------------------------------------
            # Feasibility is based ONLY on true physical distance.
            # Penalized weights can never make a physically feasible path
            # infeasible, or vice versa.
            # ----------------------------------------------------------
            if (
                math.isinf(h_phys[u])
                or physical_g_new + h_phys[u] > physical_budget
            ):
                continue

            new_path = label.path + (u,)
            new_visited = label.visited | {u}

            new_weighted_score = (
                label.weighted_score + node_weight[u]
            )

            new_quality = (
                new_weighted_score * len(new_path) / quality_denominator
                if quality_denominator > 0
                else 0.0
            )

            # ----------------------------------------------------------
            # PECA priority
            # ----------------------------------------------------------
            # Physical f-ratio says how much of the true feasible budget the
            # label is consuming.
            if physical_budget > 0:
                physical_f_ratio = (
                    physical_g_new + h_phys[u]
                ) / physical_budget
                h_ratio_raw = h_phys[u] / physical_budget
                h_ratio = (
                    h_ratio_raw
                    if h_ratio_raw < 1.0
                    else 1.0
                )
            else:
                physical_f_ratio = 1.0
                h_ratio = 1.0

            # Search efficiency is 1 on an unpenalized path and falls below 1
            # when the search graph assigns extra cost to reused edges.
            # This is how edge penalties influence preference WITHOUT changing
            # physical Lmax accounting.
            if search_g_new > EPS:
                efficiency_raw = physical_g_new / search_g_new
                search_efficiency = (
                    efficiency_raw
                    if efficiency_raw < 1.0
                    else 1.0
                )
            else:
                search_efficiency = 1.0

            if beta > 0:
                quality_term = (
                    new_quality
                    / ((physical_f_ratio + EPS) ** beta)
                )
            else:
                quality_term = new_quality

            # Apply the penalty preference to both PECA components.  Thus even
            # beta=0 can still avoid heavily penalized/reused edges, while the
            # underlying feasibility remains purely physical.
            quality_term *= search_efficiency
            goal_term = (1.0 - h_ratio) * search_efficiency

            priority = (
                alpha * quality_term
                + (1.0 - alpha) * goal_term
            )

            candidate = Label(
                node=u,
                physical_g=physical_g_new,
                search_g=search_g_new,
                weighted_score=new_weighted_score,
                quality=new_quality,
                path=new_path,
                visited=new_visited,
                priority=priority
            )

            existing = labels_at_node[u]

            # Existing label dominates candidate -> reject candidate.
            rejected = False

            for old in existing:
                if _dominates(old, candidate):
                    rejected = True
                    break

            if rejected:
                continue

            # Candidate may dominate existing labels.
            survivors = []

            for old in existing:
                if not _dominates(candidate, old):
                    survivors.append(old)

            survivors.append(candidate)

            if len(survivors) <= max_labels_per_node:

                labels_at_node[u] = survivors

                heapq.heappush(
                    OPEN,
                    (-candidate.priority, next(seq), candidate)
                )

            else:

                survivors = _limit_labels(
                    survivors,
                    max_labels=max_labels_per_node
                )

                labels_at_node[u] = survivors

                candidate_is_active = False

                for active in survivors:
                    if candidate is active:
                        candidate_is_active = True
                        break

                if candidate_is_active:
                    heapq.heappush(
                        OPEN,
                        (-candidate.priority, next(seq), candidate)
                    )

    # ------------------------------------------------------------------
    # Build bounded target candidate set.
    # ------------------------------------------------------------------
    target_labels = list(labels_at_node[t])

    if not target_labels:
        return []

    if len(target_labels) > max_target_candidates:
        target_labels = _limit_labels(
            target_labels,
            max_labels=max_target_candidates
        )

    target_labels.sort(
        key=lambda L: (L.quality, -L.physical_g, -L.search_g),
        reverse=True
    )

    return [
        PathCandidate(
            path=L.path,
            length=L.physical_g,
            search_cost=L.search_g,
            quality=L.quality,
            weighted_score=L.weighted_score,
            priority=L.priority
        )
        for L in target_labels
    ]


def peca_msp_multilabel(
        search_graph,
        physical_graph,
        utility,
        coords,
        s,
        t,
        Lmax,
        beta,
        alpha=ALPHA,
        base=100,
        max_labels_per_node=4,
        heuristic_mode="euclidean",
        reserve_to=None,
        cache=None):
    """Compatibility wrapper returning the highest-quality candidate path."""

    candidates = peca_msp_multilabel_candidates(
        search_graph=search_graph,
        physical_graph=physical_graph,
        utility=utility,
        coords=coords,
        s=s,
        t=t,
        Lmax=Lmax,
        beta=beta,
        alpha=alpha,
        base=base,
        max_labels_per_node=max_labels_per_node,
        max_target_candidates=max_labels_per_node,
        heuristic_mode=heuristic_mode,
        reserve_to=reserve_to,
        cache=cache
    )

    if not candidates:
        return None

    return list(candidates[0].path)
