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


def pca_msp(graph, coords, s, t, Lmax):
    """
    Standard predictive A* using f = g + h
    """
    import heapq

    h = {v: float(f"{euclidean(coords[v], coords[t]):.2f}") for v in graph}
    g = {v: float("inf") for v in graph}
    parent = {v: None for v in graph}

    OPEN = []
    g[s] = 0.0
    heapq.heappush(OPEN, (h[s], s))

    while OPEN:
        _, v = heapq.heappop(OPEN)
        if v == t:
            if g[t] <= Lmax:
                return reconstruct_path(parent, s, t)
            return None

        for u, w in graph[v]:
            g_new = g[v] + w
            if g_new + h[u] > Lmax:
                continue
            if g_new < g[u]:
                g[u] = g_new
                parent[u] = v
                heapq.heappush(OPEN, (g[u] + h[u], u))

    return None

def peca_msp(graph,utility, coords, s, t, Lmax, beta):
    """
    Predictive Energy- and Constraint-Aware Modified Shortest Path (PECA-MSP)

    graph  : adjacency list {u: [(v, w_uv), ...]}
    utility: dict {v: U(v)}
    coords : dict {v: (x,y)}
    s      : source (sink)
    t      : target
    Lmax   : distance constraint
    beta   : trade-off parameter
    """

    # ---------- Precompute heuristic h ----------
    h = {v: float(f"{euclidean(coords[v], coords[t]):.2f}") for v in graph}

    # ---------- Initialization ----------
    g = {v: float("inf") for v in graph}
    parent = {v: None for v in graph}

    OPEN = []        # max-heap via negative score
    CLOSED = set()

    
    g[s] = 0.0
    heapq.heappush(OPEN, (-float("inf"), s))  # source has max priority

    # ---------- Main loop ----------
    while OPEN:
        rank, v = heapq.heappop(OPEN)

        if v in CLOSED:
            continue
        CLOSED.add(v)
        # ---------- Goal test ----------
        if v == t:
            path = reconstruct_path(parent, s, t)
            total_len = g[t]
            if total_len <= Lmax:
                return path
            else:
                break
        # ---------- Expand neighbors ----------
        for u, w in graph[v]:
            
            if u in CLOSED:
                continue

            g_new = g[v] + w
            f_new = g_new + h[u]

            # Predictive constraint pruning
            if f_new > Lmax:
                continue

            # ---------- ε-goal-biased scoring ----------
            if beta > 0:
                utility_term = utility[u] / ((f_new + EPS) ** beta)
            else:
                utility_term = utility[u]

            goal_term = 1.0 / (h[u] + EPS)
            score = ALPHA * utility_term + (1 - ALPHA) * goal_term

            # ---------- Relaxation ----------
         
            g[u] = g_new
            parent[u] = v
            heapq.heappush(OPEN, (-score, u))
     
    
    return None

def normalized_path_score(graph, path, base=100):
    """
    Computes the normalized utility-level score of a path.

    Returns:
        normalized_score : float
        signature        : tuple
    """

    # Degree levels (highest -> lowest)
    degree_levels = sorted(
        {len(graph[node]) for node in graph},
        reverse=True
    )

    # Count nodes in each degree level
    freq = Counter(len(graph[node]) for node in path)

    signature = tuple(
        freq[d] for d in degree_levels
    )

    m = len(degree_levels)

    # Weighted score
    score = sum(
        signature[i] * (base ** (m - i - 1))
        for i in range(m)
    )
    score = score * len(path)

    
    # Maximum possible path 

    max_path = [node for node in graph] + [0]


    # Count nodes in each degree level
    freq = Counter(len(graph[node]) for node in max_path)

    signature = tuple(
        freq[d] for d in degree_levels
    )

    # Weighted score
    max_score = sum(
        signature[i] * (base ** (m - i - 1))
        for i in range(m)
    )
    max_score = max_score * len(max_path) 

    normalized_score = (score / max_score) 
    return normalized_score, None