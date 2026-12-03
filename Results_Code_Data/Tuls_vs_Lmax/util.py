import heapq
import math
from collections import Counter

# ---------------- Parameters ----------------
ALPHA = 0.7    # utility vs goal trade-off
EPS = 1e-6         # numerical stability

def euclidean(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def path_length(graph, path):
    total = 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        for nbr, w in graph[u]:
            if nbr == v:
                total += w
                break
    return total

def reconstruct_path(parent, s, t):
    path = []
    v = t
    while v is not None:
        path.append(v)
        v = parent[v]
    return list(reversed(path))

def penalize_path(graph, path, penalty_factor=5.0):
    penalized = {}
    path_edges = set(zip(path[:-1], path[1:]))

    for u in graph:
        penalized[u] = []
        for v, w in graph[u]:
            if (u, v) in path_edges or (v, u) in path_edges:
                penalized[u].append((v, w * penalty_factor))
                #pass
            else:
                penalized[u].append((v, w))
    return penalized


def normalized_path_score(
        graph,
        path,
        base=100,
        sink=None):

    """
    Tour Utility Level Score (TULS)

    Rewards:
        1. visitation of higher-degree (higher-density) nodes
        2. larger number of distinct nodes covered

    Repeated traversal of a node is not counted as
    additional network coverage.
    """

    # --------------------------------------------------
    # Eligible network nodes
    # --------------------------------------------------

    network_nodes = [
        v for v in graph
        if v != sink
    ]

    if not network_nodes:
        return 0.0, ()

    # --------------------------------------------------
    # Distinct nodes covered by the tour
    # --------------------------------------------------

    visited = list(
        dict.fromkeys(
            v for v in path
            if v != sink
        )
    )

    if not visited:
        return 0.0, ()

    # --------------------------------------------------
    # Degree levels: high -> low
    # --------------------------------------------------

    degree_levels = sorted(
        {len(graph[v]) for v in network_nodes},
        reverse=True
    )

    m = len(degree_levels)

    # --------------------------------------------------
    # Tour signature
    # --------------------------------------------------

    freq_path = Counter(
        len(graph[v])
        for v in visited
    )

    signature = tuple(
        freq_path[d]
        for d in degree_levels
    )

    # --------------------------------------------------
    # Weighted score of visited nodes
    # --------------------------------------------------

    weighted_score = sum(
        signature[i]
        * (base ** (m - i - 1))
        for i in range(m)
    )

    # Explicit coverage reward
    score = weighted_score * len(visited)

    # --------------------------------------------------
    # Maximum graph-wide score
    # --------------------------------------------------

    freq_graph = Counter(
        len(graph[v])
        for v in network_nodes
    )

    graph_signature = tuple(
        freq_graph[d]
        for d in degree_levels
    )

    max_weighted_score = sum(
        graph_signature[i]
        * (base ** (m - i - 1))
        for i in range(m)
    )

    max_score = (
        max_weighted_score
        * len(network_nodes)
    )

    # --------------------------------------------------
    # Normalize
    # --------------------------------------------------

    normalized_score = (
        score / max_score
        if max_score > 0
        else 0.0
    )

    return normalized_score, signature


#Select targets

def select_targets(coords, dim, AREA, utility):
    GRID_SIZE = dim
    cell_w = AREA / GRID_SIZE
    cell_h = AREA / GRID_SIZE
    cells = {}

    for v, (x, y) in coords.items():
        gx = min(int(x // cell_w), GRID_SIZE - 1)
        gy = min(int(y // cell_h), GRID_SIZE - 1)
        cells.setdefault((gx, gy), []).append(v)

    #print(f"cells ={cells}")

    targets = [max(cell, key=lambda v: utility[v]) for cell in cells.values()]

    return targets