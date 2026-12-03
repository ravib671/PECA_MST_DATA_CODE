"""Lazy, per-algorithm-run caches for graph-constrained PECA/PCA searches.

The caches store ONLY deterministic static/repeated computations:
  * physical edge-weight lookup,
  * shortest physical distance maps to a destination,
  * Euclidean heuristic maps,
  * PECA's internal degree-level weight table,
  * graph-structure validation results,
  * PCA penalized-search Dijkstra maps for the same search graph/destination.

No complete tour, target solution, chromosome fitness, or PECA label-search result
is cached here.  Therefore algorithmic search semantics are unchanged.
"""

import heapq
import math


PCA_EPS = 1e-12


class PECASearchCache:
    """Cache matching the exact computations used by peca_multilabel_v3."""

    def __init__(self, physical_graph, coords):
        self.physical_graph = physical_graph
        self.coords = coords

        self.physical_w = {
            (u, v): w
            for u, nbrs in physical_graph.items()
            for v, w in nbrs
        }

        self._physical_dist = {}
        self._euclidean = {}
        self._tuls_setup = {}
        self._validated_search_graphs = {
            id(physical_graph): physical_graph
        }

        self.dijkstra_calls = 0
        self.dijkstra_hits = 0
        self.validation_hits = 0
        self.tuls_setup_hits = 0

    def assert_graph(self, physical_graph):
        if physical_graph is not self.physical_graph:
            raise ValueError(
                "PECASearchCache must be used with the same physical_graph object"
            )

    def validate_search_graph(self, search_graph):
        key = id(search_graph)
        if self._validated_search_graphs.get(key) is search_graph:
            self.validation_hits += 1
            return

        for u, nbrs in search_graph.items():
            if u not in self.physical_graph:
                raise ValueError(
                    f"Node {u} exists in search_graph but not in physical_graph"
                )
            for v, _ in nbrs:
                if (u, v) not in self.physical_w:
                    raise ValueError(
                        f"Search edge ({u}, {v}) does not exist in physical_graph"
                    )

        self._validated_search_graphs[key] = search_graph

    def distances_to_target(self, target):
        """Exact PECA-v3 Dijkstra logic, cached by destination."""
        if target in self._physical_dist:
            self.dijkstra_hits += 1
            return self._physical_dist[target]

        graph = self.physical_graph
        dist = {v: math.inf for v in graph}

        if target not in graph:
            self._physical_dist[target] = dist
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

        self._physical_dist[target] = dist
        self.dijkstra_calls += 1
        return dist

    def euclidean_to_target(self, target):
        if target not in self._euclidean:
            tx, ty = self.coords[target]
            self._euclidean[target] = {
                v: math.hypot(self.coords[v][0] - tx, self.coords[v][1] - ty)
                for v in self.physical_graph
            }
        return self._euclidean[target]

    def tuls_level_weights(self, base=100):
        """Exact internal PECA quality setup from peca_multilabel_v3."""
        if base in self._tuls_setup:
            self.tuls_setup_hits += 1
            return self._tuls_setup[base]

        graph = self.physical_graph
        degree_levels = sorted(
            {len(graph[v]) for v in graph},
            reverse=True,
        )
        m = len(degree_levels)

        degree_weight = {
            degree: base ** (m - i - 1)
            for i, degree in enumerate(degree_levels)
        }

        node_weight = {
            v: degree_weight[len(graph[v])]
            for v in graph
        }

        max_weighted_score = sum(node_weight.values())
        denominator = max_weighted_score * max(len(graph), 1)

        result = (node_weight, denominator)
        self._tuls_setup[base] = result
        return result

    def stats(self):
        return {
            "physical_dijkstra_calls": self.dijkstra_calls,
            "physical_dijkstra_hits": self.dijkstra_hits,
            "validation_hits": self.validation_hits,
            "tuls_setup_hits": self.tuls_setup_hits,
            "cached_destinations": len(self._physical_dist),
        }


class PCASearchCache:
    """Cache matching the exact computations used by pca_corrected.py."""

    def __init__(self, physical_graph, coords):
        self.physical_graph = physical_graph
        self.coords = coords

        self.physical_w = {
            u: {v: w for v, w in nbrs}
            for u, nbrs in physical_graph.items()
        }

        self._physical_dist = {}
        self._euclidean = {}
        self._search_dist = {}
        self._validated_search_graphs = {
            id(physical_graph): physical_graph
        }

        self.physical_dijkstra_calls = 0
        self.physical_dijkstra_hits = 0
        self.search_dijkstra_calls = 0
        self.search_dijkstra_hits = 0
        self.validation_hits = 0

    def assert_graph(self, physical_graph):
        if physical_graph is not self.physical_graph:
            raise ValueError(
                "PCASearchCache must be used with the same physical_graph object"
            )

    @staticmethod
    def _dijkstra(graph, target):
        dist = {v: math.inf for v in graph}
        dist[target] = 0.0
        pq = [(0.0, target)]

        while pq:
            d, v = heapq.heappop(pq)
            if d > dist[v] + PCA_EPS:
                continue

            for u, w in graph[v]:
                nd = d + w
                if nd + PCA_EPS < dist[u]:
                    dist[u] = nd
                    heapq.heappush(pq, (nd, u))

        return dist

    def validate_search_graph(self, search_graph):
        key = id(search_graph)
        if self._validated_search_graphs.get(key) is search_graph:
            self.validation_hits += 1
            return

        if set(search_graph) != set(self.physical_graph):
            raise ValueError(
                "search_graph and physical_graph must contain the same nodes"
            )

        for u in self.physical_graph:
            p_neighbors = set(self.physical_w[u])
            s_neighbors = {v for v, _ in search_graph[u]}
            if p_neighbors != s_neighbors:
                raise ValueError(
                    "search_graph and physical_graph must contain the same edges"
                )

        self._validated_search_graphs[key] = search_graph

    def physical_distances_to_target(self, target):
        if target in self._physical_dist:
            self.physical_dijkstra_hits += 1
            return self._physical_dist[target]

        result = self._dijkstra(self.physical_graph, target)
        self._physical_dist[target] = result
        self.physical_dijkstra_calls += 1
        return result

    def search_distances_to_target(self, search_graph, target):
        if search_graph is self.physical_graph:
            # The two original calls used the same deterministic Dijkstra on the
            # same graph. Reusing the physical map is result-equivalent.
            return self.physical_distances_to_target(target)

        graph_id = id(search_graph)
        key = (graph_id, target)
        cached = self._search_dist.get(key)
        if cached is not None and cached[0] is search_graph:
            self.search_dijkstra_hits += 1
            return cached[1]

        result = self._dijkstra(search_graph, target)
        self._search_dist[key] = (search_graph, result)
        self.search_dijkstra_calls += 1
        return result

    def euclidean_to_target(self, target):
        if target not in self._euclidean:
            tx, ty = self.coords[target]
            self._euclidean[target] = {
                v: math.hypot(self.coords[v][0] - tx, self.coords[v][1] - ty)
                for v in self.physical_graph
            }
        return self._euclidean[target]

    def stats(self):
        return {
            "physical_dijkstra_calls": self.physical_dijkstra_calls,
            "physical_dijkstra_hits": self.physical_dijkstra_hits,
            "search_dijkstra_calls": self.search_dijkstra_calls,
            "search_dijkstra_hits": self.search_dijkstra_hits,
            "validation_hits": self.validation_hits,
            "cached_physical_destinations": len(self._physical_dist),
            "cached_penalized_maps": len(self._search_dist),
        }
