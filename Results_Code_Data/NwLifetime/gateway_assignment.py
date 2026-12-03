"""
Gateway assignment and routing for SPT baseline and UGA.

Both methods use:
- the same sensor graph,
- the same gateway set,
- the same shortest-path distances/routes.

Only the gateway-assignment rule changes.

SPT baseline
------------
Each non-gateway sensor is assigned to the gateway with minimum
shortest-path distance.

UGA
---
Sensors are processed in descending order of their nearest-gateway
distance.  For sensor v and gateway g,

    C(v,g) = (1-alpha) * d(v,g)/d_max
             + alpha * L_g/L_ideal

where:
    d(v,g)  = shortest-path distance from v to g,
    d_max   = maximum finite sensor-to-gateway distance in the instance,
    L_g     = current gateway load,
    L_ideal = total number of non-sink sensors / K.

Gateway nodes are forced to themselves and contribute one packet to
their own gateway load.

The actual route after assignment is always the same shortest path used
by the SPT baseline.  Therefore, the comparison isolates the effect of
the gateway-assignment rule.
"""

from __future__ import annotations

import heapq
import math
from collections import defaultdict

import numpy as np


EPS = 1e-12


# ============================================================
# GRAPH HELPERS
# ============================================================

def _iter_edges(graph):
    """Yield directed edges (u, v, w) from common adjacency formats."""

    if isinstance(graph, dict):
        node_items = graph.items()
    else:
        node_items = enumerate(graph)

    for u, neighbors in node_items:

        if isinstance(neighbors, dict):
            for v, w in neighbors.items():
                yield u, v, float(w)

        else:
            for item in neighbors:
                if not isinstance(item, (tuple, list)) or len(item) < 2:
                    raise ValueError(
                        f"Unsupported adjacency item for node {u}: {item}"
                    )

                v, w = item[0], item[1]
                yield u, v, float(w)


def _all_nodes(graph):
    nodes = set()

    if isinstance(graph, dict):
        nodes.update(graph.keys())
    else:
        nodes.update(range(len(graph)))

    for u, v, _ in _iter_edges(graph):
        nodes.add(u)
        nodes.add(v)

    return sorted(nodes)


def _build_reverse_graph(graph):
    """
    Build reverse adjacency.

    Running Dijkstra from gateway g on this graph gives the original
    shortest-path distance from every sensor v to gateway g.
    """

    reverse = defaultdict(list)

    for u, v, w in _iter_edges(graph):

        if not math.isfinite(w) or w < 0:
            raise ValueError(
                f"Invalid edge weight on ({u}, {v}): {w}"
            )

        reverse[v].append((u, w))

        # Ensure nodes with no incoming edges still exist.
        reverse[u]

    return dict(reverse)


# ============================================================
# SHORTEST PATH MAPS
# ============================================================

def _dijkstra_reverse(reverse_graph, gateway):
    """
    Dijkstra from gateway over the reversed graph.

    Returns
    -------
    dist[node]
        Original-graph shortest distance node -> gateway.

    next_hop[node]
        Next original-graph node to follow from node toward gateway.
    """

    dist = {
        node: math.inf
        for node in reverse_graph
    }

    next_hop = {}

    if gateway not in dist:
        dist[gateway] = 0.0
        reverse_graph[gateway] = []
    else:
        dist[gateway] = 0.0

    pq = [(0.0, gateway)]

    while pq:

        d_u, u = heapq.heappop(pq)

        if d_u > dist[u] + EPS:
            continue

        for v, weight in reverse_graph.get(u, []):

            nd = d_u + weight

            if nd < dist.get(v, math.inf) - EPS:

                dist[v] = nd

                # Reverse edge u -> v represents original edge v -> u,
                # so u is the next hop from v toward the gateway.
                next_hop[v] = u

                heapq.heappush(
                    pq,
                    (nd, v),
                )

    return dist, next_hop


def precompute_gateway_shortest_paths(graph, gateways):
    """
    Precompute shortest-path maps for every gateway.
    """

    if not gateways:
        raise ValueError("At least one gateway is required.")

    if len(set(gateways)) != len(gateways):
        raise ValueError("Gateway IDs must be unique.")

    reverse_graph = _build_reverse_graph(graph)

    maps = {}

    for gateway in gateways:

        dist, next_hop = _dijkstra_reverse(
            reverse_graph,
            gateway,
        )

        maps[gateway] = {
            "dist": dist,
            "next_hop": next_hop,
        }

    return maps


def reconstruct_path_to_gateway(
    node,
    gateway,
    gateway_maps,
):
    """
    Reconstruct original-graph shortest path:
        node -> ... -> gateway
    """

    if node == gateway:
        return [gateway]

    next_hop = gateway_maps[gateway]["next_hop"]

    path = [node]
    current = node
    visited = {node}

    while current != gateway:

        if current not in next_hop:
            return None

        current = next_hop[current]

        if current in visited:
            raise RuntimeError(
                "Cycle detected while reconstructing shortest path."
            )

        visited.add(current)
        path.append(current)

    return path


# ============================================================
# COMMON PREPARATION
# ============================================================

def _prepare_nodes_and_maps(
    graph,
    gateways,
    sink,
    gateway_maps=None,
):
    nodes = _all_nodes(graph)

    gateways = list(gateways)
    gateway_set = set(gateways)

    if sink in gateway_set:
        raise ValueError("Sink cannot be a gateway.")

    for gateway in gateways:
        if gateway not in nodes:
            raise ValueError(
                f"Gateway {gateway} is not present in the graph."
            )

    sensors = [
        node
        for node in nodes
        if node != sink
    ]

    if gateway_maps is None:
        gateway_maps = precompute_gateway_shortest_paths(
            graph,
            gateways,
        )

    # Ensure every sensor can reach at least one gateway.
    for node in sensors:

        finite = [
            gateway_maps[g]["dist"].get(
                node,
                math.inf,
            )
            for g in gateways
            if math.isfinite(
                gateway_maps[g]["dist"].get(
                    node,
                    math.inf,
                )
            )
        ]

        if not finite:
            raise RuntimeError(
                f"Sensor node {node} cannot reach any gateway."
            )

    return (
        sensors,
        gateways,
        gateway_set,
        gateway_maps,
    )


# ============================================================
# SPT BASELINE
# ============================================================

def assign_spt(
    graph,
    gateways,
    sink=0,
    gateway_maps=None,
):
    """
    Conventional shortest-path-tree gateway assignment.

    Gateway nodes are assigned to themselves. Every other sensor is
    assigned to its nearest gateway by shortest-path distance.
    """

    (
        sensors,
        gateways,
        gateway_set,
        gateway_maps,
    ) = _prepare_nodes_and_maps(
        graph,
        gateways,
        sink,
        gateway_maps,
    )

    gateway_rank = {
        gateway: i
        for i, gateway in enumerate(gateways)
    }

    assignment = {}
    route_distance = {}
    routes = {}

    # Gateways own their locally generated packet.
    for gateway in gateways:
        assignment[gateway] = gateway
        route_distance[gateway] = 0.0
        routes[gateway] = [gateway]

    for node in sensors:

        if node in gateway_set:
            continue

        candidates = []

        for gateway in gateways:

            d = gateway_maps[gateway]["dist"].get(
                node,
                math.inf,
            )

            if math.isfinite(d):
                candidates.append(
                    (
                        d,
                        gateway_rank[gateway],
                        gateway,
                    )
                )

        d_best, _, g_best = min(candidates)

        assignment[node] = g_best
        route_distance[node] = d_best

        path = reconstruct_path_to_gateway(
            node,
            g_best,
            gateway_maps,
        )

        if path is None:
            raise RuntimeError(
                f"Could not reconstruct SPT path "
                f"from node {node} to gateway {g_best}."
            )

        routes[node] = path

    return {
        "method": "SPT",
        "assignment": assignment,
        "routes": routes,
        "route_distance": route_distance,
        "gateway_maps": gateway_maps,
        "processing_order": None,
        "d_max": None,
        "ideal_load": len(sensors) / len(gateways),
        "alpha": None,
    }


# ============================================================
# UGA
# ============================================================

def assign_uga(
    graph,
    gateways,
    sink=0,
    alpha=0.5,
    gateway_maps=None,
):
    """
    Load-aware UGA assignment.

    Sensors are processed from difficult/far to easy/near according to
    descending nearest-gateway shortest-path distance.

    Cost:
        (1-alpha) * normalized_distance
        + alpha * normalized_current_gateway_load
    """

    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must lie in [0, 1].")

    (
        sensors,
        gateways,
        gateway_set,
        gateway_maps,
    ) = _prepare_nodes_and_maps(
        graph,
        gateways,
        sink,
        gateway_maps,
    )

    gateway_rank = {
        gateway: i
        for i, gateway in enumerate(gateways)
    }

    # Global distance normalization.
    finite_distances = []

    for node in sensors:

        for gateway in gateways:

            d = gateway_maps[gateway]["dist"].get(
                node,
                math.inf,
            )

            if math.isfinite(d):
                finite_distances.append(d)

    d_max = max(finite_distances)

    if d_max <= EPS:
        d_max = 1.0

    ideal_load = (
        len(sensors)
        / len(gateways)
    )

    assignment = {}
    route_distance = {}
    routes = {}

    loads = {
        gateway: 0
        for gateway in gateways
    }

    # Every gateway is forced to itself and its own packet is counted.
    for gateway in gateways:

        assignment[gateway] = gateway
        route_distance[gateway] = 0.0
        routes[gateway] = [gateway]

        loads[gateway] += 1

    non_gateway_sensors = [
        node
        for node in sensors
        if node not in gateway_set
    ]

    nearest_distance = {}

    for node in non_gateway_sensors:

        nearest_distance[node] = min(
            gateway_maps[g]["dist"].get(
                node,
                math.inf,
            )
            for g in gateways
        )

    # Difficult/far sensors first. Node ID gives deterministic tie-break.
    processing_order = sorted(
        non_gateway_sensors,
        key=lambda node: (
            -nearest_distance[node],
            node,
        ),
    )

    for node in processing_order:

        candidates = []

        for gateway in gateways:

            d = gateway_maps[gateway]["dist"].get(
                node,
                math.inf,
            )

            if not math.isfinite(d):
                continue

            distance_term = (
                d / d_max
            )

            load_term = (
                loads[gateway]
                / ideal_load
            )

            cost = (
                (1.0 - alpha)
                * distance_term
                + alpha
                * load_term
            )

            # Tie-break:
            # 1. lower UGA cost
            # 2. shorter route
            # 3. lower current load
            # 4. earlier gateway in extracted tour order
            candidates.append(
                (
                    cost,
                    d,
                    loads[gateway],
                    gateway_rank[gateway],
                    gateway,
                )
            )

        (
            _,
            d_best,
            _,
            _,
            g_best,
        ) = min(candidates)

        assignment[node] = g_best
        route_distance[node] = d_best

        path = reconstruct_path_to_gateway(
            node,
            g_best,
            gateway_maps,
        )

        if path is None:
            raise RuntimeError(
                f"Could not reconstruct UGA path "
                f"from node {node} to gateway {g_best}."
            )

        routes[node] = path

        loads[g_best] += 1

    return {
        "method": "UGA",
        "assignment": assignment,
        "routes": routes,
        "route_distance": route_distance,
        "gateway_maps": gateway_maps,
        "processing_order": processing_order,
        "d_max": d_max,
        "ideal_load": ideal_load,
        "alpha": alpha,
    }


# ============================================================
# METRICS
# ============================================================

def evaluate_assignment(
    result,
    gateways,
):
    """
    Compute gateway-load and routing metrics.

    Gateway load includes each gateway's own generated packet.
    Average route length/hops exclude gateway self-routes because those
    packets require no sensor-to-gateway forwarding.
    """

    gateways = list(gateways)
    gateway_set = set(gateways)

    assignment = result["assignment"]
    routes = result["routes"]
    route_distance = result["route_distance"]

    loads = {
        gateway: 0
        for gateway in gateways
    }

    for node, gateway in assignment.items():

        if gateway not in loads:
            raise RuntimeError(
                f"Node {node} assigned to unknown gateway {gateway}."
            )

        loads[gateway] += 1

    load_values = np.array(
        [
            loads[gateway]
            for gateway in gateways
        ],
        dtype=float,
    )

    total_load = float(
        np.sum(load_values)
    )

    if total_load <= 0:
        jain = 0.0
    else:
        denominator = (
            len(gateways)
            * float(
                np.sum(
                    load_values ** 2
                )
            )
        )

        jain = (
            total_load ** 2
            / denominator
            if denominator > 0
            else 0.0
        )

    forwarded_nodes = [
        node
        for node in assignment
        if node not in gateway_set
    ]

    forwarded_distances = [
        route_distance[node]
        for node in forwarded_nodes
    ]

    hop_counts = [
        len(routes[node]) - 1
        for node in forwarded_nodes
    ]

    return {
        "gateway_loads": loads,

        "total_assigned_sensors":
            int(total_load),

        "max_gateway_load":
            int(np.max(load_values)),

        "min_gateway_load":
            int(np.min(load_values)),

        "mean_gateway_load":
            float(np.mean(load_values)),

        "gateway_load_sd":
            float(
                np.std(
                    load_values,
                    ddof=0,
                )
            ),

        "jain_fairness":
            float(jain),

        "forwarded_sensor_count":
            len(forwarded_nodes),

        "avg_route_distance":
            float(
                np.mean(
                    forwarded_distances
                )
            )
            if forwarded_distances
            else 0.0,

        "max_route_distance":
            float(
                np.max(
                    forwarded_distances
                )
            )
            if forwarded_distances
            else 0.0,

        "total_route_distance":
            float(
                np.sum(
                    forwarded_distances
                )
            ),

        "avg_hops":
            float(
                np.mean(
                    hop_counts
                )
            )
            if hop_counts
            else 0.0,

        "max_hops":
            int(
                np.max(
                    hop_counts
                )
            )
            if hop_counts
            else 0,
    }
