import csv

def load_graph_and_utilities(data_dir, n, dim):
    """
    Loads graph and utilities from CSV files.
    Returns:
        graph: adjacency list {u: [(v, w), ...]}
        utility: {node: utility_value}
    """

    graph = {}
    utility = {}

    # Load edges
    with open(f"{data_dir}/edges_{n}_{dim}.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            u = int(row["u"])
            v = int(row["v"])
            w = float(row["weight"])

            graph.setdefault(u, []).append((v, w))
            graph.setdefault(v, []).append((u, w))

    # Load utilities
    with open(f"{data_dir}/utility_{n}_{dim}.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            utility[int(row["node_id"])] = float(row["utility"])

    return graph, utility



