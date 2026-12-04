import random
import math
import csv
import os
from collections import deque
import numpy as np

# -----------------------------
# Global parameters
# -----------------------------
AREA_SIZE = 200
GRID_DIM = [5]

RC = 45.0
NETWORK_SIZES = [100, 120, 140, 160]
MAX_ATTEMPTS = 100

TOTAL_INSTANCES = 10

# -----------------------------
# Helper functions
# -----------------------------
def euclidean(p, q):
    return float(f"{math.hypot(p[0] - q[0], p[1] - q[1]):.2f}")


def build_graph(points):
    n = len(points)
    graph = [[] for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            d = euclidean(points[i], points[j])
            if d <= RC:
                graph[i].append((j, d))
                graph[j].append((i, d))

    return graph


def is_connected(graph):
    visited = set()
    q = deque([0])

    while q:
        u = q.popleft()
        if u not in visited:
            visited.add(u)
            for v, _ in graph[u]:
                q.append(v)

    return len(visited) == len(graph)


# -----------------------------
# Stratified deployment
# -----------------------------
def generate_stratified_points_fixed_grid(dim, n):

    NUM_CELLS = dim * dim
    CELL_W = AREA_SIZE / dim
    CELL_H = AREA_SIZE / dim

    base = n // NUM_CELLS
    remainder = n % NUM_CELLS

    points = []

    for gx in range(dim):
        for gy in range(dim):

            nodes_in_cell = base + (1 if remainder > 0 else 0)
            remainder = max(0, remainder - 1)

            x_min = gx * CELL_W
            x_max = (gx + 1) * CELL_W
            y_min = gy * CELL_H
            y_max = (gy + 1) * CELL_H

            # First node
            fixed_rng = random.Random(42)

            x = int(fixed_rng.uniform(x_min, x_max))
            y = int(fixed_rng.uniform(y_min, y_max))
            points.append((x, y))

            # Remaining nodes
            for _ in range(nodes_in_cell - 1):
                x = int(random.uniform(x_min, x_max))
                y = int(random.uniform(y_min, y_max))
                points.append((x, y))

    return points


# ==========================================================
# Generate multiple instances
# ==========================================================
for instance in range(1, TOTAL_INSTANCES + 1):

    print(f"\n========== Instance {instance} ==========")

    # Different random sequence for each instance
    random.seed()
    np.random.seed()

    # Create folder
    instance_folder = str(instance)
    os.makedirs(instance_folder, exist_ok=True)

    for dim in GRID_DIM:

        for n in NETWORK_SIZES:

            print(f"Generating n={n}")

            for attempt in range(1, MAX_ATTEMPTS + 1):

                points = generate_stratified_points_fixed_grid(dim, n)
                graph = build_graph(points)

                if is_connected(graph):

                    degrees = np.array([len(adj) for adj in graph])
                    utilities = degrees / degrees.max()

                    # ---------------- Nodes ----------------
                    with open(
                        os.path.join(instance_folder,
                                     f"nodes_{n}_{dim}.csv"),
                        "w",
                        newline=""
                    ) as f:

                        writer = csv.writer(f)
                        writer.writerow(["node_id", "x", "y"])

                        for i, (x, y) in enumerate(points):
                            writer.writerow([i, x, y])

                    # ---------------- Edges ----------------
                    with open(
                        os.path.join(instance_folder,
                                     f"edges_{n}_{dim}.csv"),
                        "w",
                        newline=""
                    ) as f:

                        writer = csv.writer(f)
                        writer.writerow(["u", "v", "weight"])

                        for u in range(n):
                            for v, wt in graph[u]:
                                if u < v:
                                    writer.writerow([u, v, wt])

                    # ---------------- Utility ----------------
                    with open(
                        os.path.join(instance_folder,
                                     f"utility_{n}_{dim}.csv"),
                        "w",
                        newline=""
                    ) as f:

                        writer = csv.writer(f)
                        writer.writerow(["node_id", "degree", "utility"])

                        for i in range(n):
                            writer.writerow(
                                [i,
                                 int(degrees[i]),
                                 float(utilities[i])]
                            )

                    print(f"   ✔ Connected network saved")
                    break

            else:
                raise RuntimeError(
                    f"Failed to generate connected network for n={n}"
                )

print("\nAll instances generated successfully.")