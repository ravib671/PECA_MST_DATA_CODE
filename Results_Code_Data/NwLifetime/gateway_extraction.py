
from math import isfinite

EPS = 1e-12


def _edge_weight(graph, u, v):
    neighbors = graph[u]

    if isinstance(neighbors, dict):
        if v not in neighbors:
            raise KeyError(f"Edge ({u}, {v}) not found in graph.")
        return float(neighbors[v])

    for item in neighbors:
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            nbr, weight = item[0], item[1]
            if nbr == v:
                return float(weight)

    raise KeyError(f"Edge ({u}, {v}) not found in graph.")


def _utility_value(utility, node):
    if isinstance(utility, dict):
        return float(utility[node])
    return float(utility[node])


def compute_tour_positions(graph, tour):
    if tour is None or len(tour) < 2:
        raise ValueError("Tour must contain at least two nodes.")

    occurrences = [{
        "occurrence_index": 0,
        "node": tour[0],
        "distance": 0.0,
    }]

    cumulative = 0.0

    for i in range(1, len(tour)):
        u = tour[i - 1]
        v = tour[i]

        w = _edge_weight(graph, u, v)

        if not isfinite(w) or w < 0:
            raise ValueError(f"Invalid edge weight on ({u}, {v}): {w}")

        cumulative += w

        occurrences.append({
            "occurrence_index": i,
            "node": v,
            "distance": cumulative,
        })

    return occurrences, cumulative


def extract_gateways_from_tour(
    graph,
    tour,
    utility,
    sink=0,
    k=5,
    return_details=False,
):
    """
    Divide the HPECA-MST tour into K equal cumulative-distance segments.
    Select one unique non-sink gateway from each segment.

    Primary criterion:
        highest utility

    Tie-break:
        occurrence nearest the segment midpoint

    Fallback:
        if a segment has no unused candidate, choose the unused tour-node
        occurrence nearest that segment midpoint.
    """

    if k <= 0:
        raise ValueError("k must be greater than 0.")

    occurrences, total_length = compute_tour_positions(graph, tour)

    if total_length <= EPS:
        raise ValueError("Tour length must be greater than 0.")

    unique_non_sink = {
        item["node"]
        for item in occurrences
        if item["node"] != sink
    }

    if len(unique_non_sink) < k:
        raise ValueError(
            f"Cannot extract {k} unique gateways: "
            f"tour contains only {len(unique_non_sink)} unique non-sink nodes."
        )

    segment_length = total_length / k

    selected = []
    selected_set = set()
    details = []

    all_candidates = [
        {
            **item,
            "utility": _utility_value(utility, item["node"]),
        }
        for item in occurrences
        if item["node"] != sink
    ]

    for segment_index in range(k):
        start = segment_index * segment_length
        end = (segment_index + 1) * segment_length
        midpoint = (start + end) / 2.0

        if segment_index < k - 1:
            in_segment = [
                item
                for item in all_candidates
                if start - EPS <= item["distance"] < end - EPS
            ]
        else:
            in_segment = [
                item
                for item in all_candidates
                if start - EPS <= item["distance"] <= end + EPS
            ]

        available = [
            item
            for item in in_segment
            if item["node"] not in selected_set
        ]

        fallback_used = False

        if available:
            best_occurrence_by_node = {}

            for item in available:
                node = item["node"]
                midpoint_distance = abs(item["distance"] - midpoint)

                old = best_occurrence_by_node.get(node)

                if (
                    old is None
                    or midpoint_distance < old["midpoint_distance"] - EPS
                ):
                    best_occurrence_by_node[node] = {
                        **item,
                        "midpoint_distance": midpoint_distance,
                    }

            candidate_nodes = list(best_occurrence_by_node.values())

            chosen = min(
                candidate_nodes,
                key=lambda item: (
                    -item["utility"],
                    item["midpoint_distance"],
                    item["node"],
                ),
            )

        else:
            fallback_used = True

            unused_occurrences = [
                item
                for item in all_candidates
                if item["node"] not in selected_set
            ]

            if not unused_occurrences:
                raise RuntimeError(
                    "No unused tour node remains for gateway fallback."
                )

            chosen = min(
                unused_occurrences,
                key=lambda item: (
                    abs(item["distance"] - midpoint),
                    -item["utility"],
                    item["node"],
                ),
            )

            chosen = {
                **chosen,
                "midpoint_distance": abs(chosen["distance"] - midpoint),
            }

        gateway = chosen["node"]

        selected.append(gateway)
        selected_set.add(gateway)

        details.append({
            "segment": segment_index + 1,
            "segment_start": start,
            "segment_end": end,
            "segment_midpoint": midpoint,
            "gateway": gateway,
            "utility": chosen["utility"],
            "tour_occurrence_index": chosen["occurrence_index"],
            "gateway_position": chosen["distance"],
            "distance_from_midpoint": chosen["midpoint_distance"],
            "fallback_used": fallback_used,
        })

    if len(selected) != k:
        raise RuntimeError(
            f"Expected {k} gateways but selected {len(selected)}."
        )

    if len(set(selected)) != k:
        raise RuntimeError("Duplicate gateway node IDs were selected.")

    if sink in selected:
        raise RuntimeError("Sink was incorrectly selected as a gateway.")

    if return_details:
        return selected, details

    return selected


def print_gateway_details(gateways, details):
    print("\n" + "=" * 104)
    print("GATEWAY EXTRACTION FROM HPECA-MST TOUR")
    print("=" * 104)

    print(
        f"{'Seg':>5}"
        f"{'Start':>11}"
        f"{'End':>11}"
        f"{'Mid':>11}"
        f"{'Gateway':>10}"
        f"{'Utility':>12}"
        f"{'Position':>12}"
        f"{'Fallback':>12}"
    )

    print("-" * 104)

    for row in details:
        print(
            f"{row['segment']:>5}"
            f"{row['segment_start']:>11.2f}"
            f"{row['segment_end']:>11.2f}"
            f"{row['segment_midpoint']:>11.2f}"
            f"{row['gateway']:>10}"
            f"{row['utility']:>12.6f}"
            f"{row['gateway_position']:>12.2f}"
            f"{str(row['fallback_used']):>12}"
        )

    print("=" * 104)
    print("Selected gateways:", gateways)


# Example:
#
# gateways, details = extract_gateways_from_tour(
#     graph=graph,
#     tour=hpeca_tour,
#     utility=utility,
#     sink=0,
#     k=5,
#     return_details=True,
# )
#
# print_gateway_details(gateways, details)
