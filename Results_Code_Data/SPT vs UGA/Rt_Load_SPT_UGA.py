import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import heapq
import math

from graph_loader import load_graph_and_utilities
from peca_mst import peca_mst
from peca_mst_h import peca_mst_h
from util import path_length


def select_targets(coords,dim):
    cell_w = AREA / dim
    cell_h = AREA / dim
    cells = {}

    for v, (x, y) in coords.items():
        gx = min(int(x // cell_w), dim - 1)
        gy = min(int(y // cell_h), dim - 1)
        cells.setdefault((gx, gy), []).append(v)

    targets = [max(cell, key=lambda v: utility[v]) for cell in cells.values()]

    return targets

# # # ----------------------------------------
# # # Experiment Parameters
# # # ----------------------------------------

NETWORK_INSTANCES =  [3]
Lmax= 500
NETWORK_SIZES = [300]
GRID_SIZE = [6]
AREA = 200
sink = 0

import heapq
import math

n =  NETWORK_SIZES[0]

def dijkstra(graph, source):
    """
    Dijkstra shortest paths from one source.

    Returns
    -------
    dist   : shortest distance from source to every node
    parent : predecessor of every node in shortest-path tree
    """

    dist = {node: math.inf for node in graph}
    parent = {node: None for node in graph}

    dist[source] = 0.0

    pq = [(0.0, source)]

    while pq:

        d, u = heapq.heappop(pq)

        if d > dist[u]:
            continue

        for v, weight in graph[u]:

            new_dist = d + weight

            if new_dist < dist[v]:

                dist[v] = new_dist
                parent[v] = u

                heapq.heappush(
                    pq,
                    (new_dist, v)
                )

    return dist, parent



def compute_gateway_dijkstra(graph, gateways):

    gateway_info = {}

    for g in gateways:

        dist, parent = dijkstra(graph, g)

        gateway_info[g] = {
            "dist": dist,
            "parent": parent
        }

    return gateway_info

def nearest_gateway_assignment(
        graph,
        utility,
        gateways,
        gateway_info):

    assignment = {}

    for node in graph:

        # Gateway itself
        if node in gateways:
            assignment[node] = node
            continue

        best_gateway = min(
            gateways,
            key=lambda g:
                gateway_info[g]["dist"][node]
        )

        assignment[node] = best_gateway

    return assignment

def uga_assignment(
        graph,
        utility,
        gateways,
        gateway_info,
        lam=1.0):

    assignment = {}

    # Current utility load of each gateway
    gateway_load = {
        g: 0.0 for g in gateways
    }

    # Sensors = all non-gateway nodes
    sensors = [
        node for node in graph
        if node not in gateways
    ]

    # Assign high-utility sensors first
    sensors.sort(
        key=lambda v: utility[v],
        reverse=True
    )

    for node in sensors:

        best_gateway = None
        best_cost = math.inf

        for g in gateways:

            distance = gateway_info[g]["dist"][node]

            cost = (
                distance
                + lam * gateway_load[g]
            )

            if cost < best_cost:

                best_cost = cost
                best_gateway = g

        assignment[node] = best_gateway

        # Update gateway load
        gateway_load[best_gateway] += utility[node]

    # Gateways are assigned to themselves
    for g in gateways:
        assignment[g] = g

    return assignment, gateway_load

def reconstruct_path(node, gateway, parent):

    path = []

    current = node

    while current is not None:

        path.append(current)

        if current == gateway:
            break

        current = parent[current]

    # No path found
    if path[-1] != gateway:
        return None

    path.reverse()

    return path

def calculate_gateway_load(
        assignment,
        utility,
        gateways):

    load = {
        g: 0.0 for g in gateways
    }

    for node, gateway in assignment.items():

        if node in gateways:
            continue

        load[gateway] += utility[node]

    return load

def calculate_node_load(
        graph,
        utility,
        gateways,
        assignment,
        gateway_info):

    node_load = {
        node: 0.0
        for node in graph
    }

    for sensor, gateway in assignment.items():

        # Don't treat gateways as sensors
        if sensor in gateways:
            continue

        parent = gateway_info[gateway]["parent"]

        path = reconstruct_path(
            sensor,
            gateway,
            parent
        )

        if path is None:
            continue

        # Sensor's utility contributes to
        # every node carrying its traffic
        for node in path:

            node_load[node] += utility[sensor]

    return node_load


for instance in NETWORK_INSTANCES:

    DATA_DIR = f"data/{instance}"

    for dim in GRID_SIZE:

        print(f"Instance={instance}  GRID_SIZE={dim}")

        # ----------------------------------
        # Load graph and utilities
        # ----------------------------------

        graph, utility = load_graph_and_utilities(DATA_DIR, n, dim)

        # ----------------------------------
        # Load coordinates
        # ----------------------------------
        coords = {}
        with open(f"{DATA_DIR}/nodes_{n}_{dim}.csv") as f:

            reader = csv.DictReader(f)

            for row in reader:

                coords[int(row["node_id"])] = (
                    float(row["x"]),
                    float(row["y"])
                )

        targets = select_targets(coords,dim)
        tour, _, tuls, _ = peca_mst_h(
            graph,
            utility,
            coords,
            sink,
            targets,
            Lmax
        )

        gateways = tour[1:-1]
        gateway_info = compute_gateway_dijkstra(graph, gateways)

        # =========================================================
        # Dijkstra information
        # =========================================================

        gateway_info = compute_gateway_dijkstra(
            graph,
            gateways
        )


        # =========================================================
        # CASE 1: Conventional nearest-gateway SPT
        # =========================================================

        normal_assignment = nearest_gateway_assignment(
            graph,
            utility,
            gateways,
            gateway_info
        )

        normal_gateway_load = calculate_gateway_load(
            normal_assignment,
            utility,
            gateways
        )

        normal_node_load = calculate_node_load(
            graph,
            utility,
            gateways,
            normal_assignment,
            gateway_info
        )

        # =========================================================
        # CASE 2: UGA + SPT
        # =========================================================

        uga_assign, _ = uga_assignment(
            graph,
            utility,
            gateways,
            gateway_info,
            lam=1.0
        )

        uga_gateway_load = calculate_gateway_load(
            uga_assign,
            utility,
            gateways
        )

        uga_node_load = calculate_node_load(
            graph,
            utility,
            gateways,
            uga_assign,
            gateway_info
        )

        # print(normal_gateway_load)
        # print(normal_node_load)
        # print(uga_gateway_load)
        # print(uga_node_load)

# -------------------------------------------------
# Gateway IDs
# -------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------
# Gateway IDs and loads
# -------------------------------------------------

gateways = list(normal_gateway_load.keys())

normal_loads = [normal_gateway_load[g] for g in gateways]
uga_loads = [uga_gateway_load[g] for g in gateways]

x = np.arange(len(gateways))

# -------------------------------------------------
# Common Y-axis limit
# -------------------------------------------------

max_load = max(max(normal_loads), max(uga_loads))
y_max = max_load * 1.10

# -------------------------------------------------
# Create two side-by-side plots
# -------------------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5),
    sharey=True
)

# =================================================
# (a) Conventional SPT
# =================================================

axes[0].bar(
    x,
    normal_loads,
    width=0.65,
    edgecolor="black"
)

axes[0].set_xlabel("Gateway Node", fontsize=10)
axes[0].set_ylabel(
    "Utility-Weighted Gateway Load",
    fontsize=10
)

axes[0].set_xticks(x)
axes[0].set_xticklabels(
    gateways,
    rotation=45,
    fontsize=9
)

axes[0].set_ylim(0, y_max)

axes[0].grid(
    axis="y",
    linestyle="--",
    alpha=0.5
)

axes[0].set_title(
    "(a) Conventional SPT",
    fontsize=11
)


# =================================================
# (b) UGA + SPT
# =================================================

axes[1].bar(
    x,
    uga_loads,
    width=0.65,
    edgecolor="black"
)

axes[1].set_xlabel("Gateway Node", fontsize=10)

axes[1].set_xticks(x)
axes[1].set_xticklabels(
    gateways,
    rotation=45,
    fontsize=9
)

axes[1].set_ylim(0, y_max)

axes[1].grid(
    axis="y",
    linestyle="--",
    alpha=0.5
)

axes[1].set_title(
    "(b) UGA + SPT",
    fontsize=11
)

# -------------------------------------------------
# Layout and caption
# -------------------------------------------------

plt.tight_layout(rect=[0, 0.08, 1, 1])

plt.figtext(
    0.5,
    0.01,
    "Fig. X. Gateway load distribution for (a) conventional SPT "
    "and (b) UGA-based SPT.",
    ha="center",
    fontsize=10
)

plt.savefig(
    "gateway_load_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()