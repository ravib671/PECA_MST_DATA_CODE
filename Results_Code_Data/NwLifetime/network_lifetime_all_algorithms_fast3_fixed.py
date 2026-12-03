import argparse, csv
from pathlib import Path
import numpy as np      



from graph_loader import load_graph_and_utilities
from search_cache import PECASearchCache, PCASearchCache
from util import normalized_path_score, path_length, select_targets
from peca_mst_multilabel_fast3 import peca_mst_multilabel
from peca_mst_h_multilabel_fast3 import peca_mst_h_multilabel
from peca_mst_te_multilabel_fast3 import peca_mst_te_multilabel
from peca_mst_ga_multilabel_fast3 import peca_mst_ga_multilabel
from gateway_extraction import extract_gateways_from_tour
from gateway_assignment import precompute_gateway_shortest_paths, assign_uga, evaluate_assignment
from energy_model_fixed import (
    compute_round_energy, DEFAULT_INITIAL_ENERGY_J, DEFAULT_PACKET_BITS,
    DEFAULT_E_ELEC, DEFAULT_E_FS, DEFAULT_E_MP, DEFAULT_CONTACT_DISTANCE_M,
)

NETWORK_SIZES = [100, 150, 200, 250]
NETWORK_INSTANCES = [1, 2, 3, 4, 5]
GRID_SIZE, AREA, Lmax, sink = 6, 200, 500, 0
K, UGA_ALPHA = 5, 0.4

INITIAL_ENERGY_J = DEFAULT_INITIAL_ENERGY_J
PACKET_BITS = DEFAULT_PACKET_BITS
E_ELEC, E_FS, E_MP = DEFAULT_E_ELEC, DEFAULT_E_FS, DEFAULT_E_MP
CONTACT_DISTANCE_M = DEFAULT_CONTACT_DISTANCE_M

BETAS = (0, 0.5, 1, 1.5, 2)
MAX_LABELS_PER_NODE = 4
MAX_TARGET_CANDIDATES = 4
HEURISTIC_MODE = "dijkstra"
FALLBACK_UNPENALIZED = True
BASE = 100

GA_POP_SIZE = 20
GA_GENERATIONS = 80
GA_P_CROSSOVER = 0.8
GA_P_MUT = 0.3
GA_TOURNAMENT_SIZE = 3
GA_ELITISM = 1
GA_PATIENCE = 20
GA_TE_TOLERANCE = 0.01

ALG_PECA = "PECA-MST"
ALG_H = "HPECA-MST"
ALG_TE = "TE-PECA-MST"
ALG_GA = "PECA-MST-GA"
ALGORITHMS = [ALG_PECA, ALG_H, ALG_TE, ALG_GA]

RAW_FIELDS = [
    "network_size","instance","algorithm","target","tuls","tour_length","path_type",
    "k","alpha","gateways","max_gateway_load","gateway_load_sd","jain_fairness",
    "avg_route_distance","avg_hops","initial_energy_j","packet_bits",
    "threshold_distance_m","contact_distance_m","total_energy_per_round_j",
    "avg_node_energy_per_round_j","node_energy_sd_j","max_node_energy_per_round_j",
    "max_energy_node","max_energy_node_role","avg_gateway_energy_per_round_j",
    "max_gateway_energy_per_round_j","avg_relay_energy_per_round_j","relay_node_count",
    "fnd_rounds_continuous","fnd_completed_rounds","ga_generations",
    "ga_stop_reason","ga_unique_evaluations",
]

SUMMARY_FIELDS = [
    "network_size","algorithm","instances","avg_tuls","avg_tour_length",
    "avg_fnd_rounds_continuous","std_fnd_rounds_continuous","avg_fnd_completed_rounds",
    "lifetime_gain_vs_peca_percent","avg_total_energy_per_round_j",
    "avg_max_node_energy_per_round_j","avg_node_energy_sd_j",
    "avg_max_gateway_energy_per_round_j","avg_max_gateway_load",
    "avg_jain_fairness","avg_route_distance","gateway_bottleneck_fraction",
]

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true")
    return p.parse_args()

def load_coordinates(data_dir, n):
    coords = {}
    fn = Path(data_dir) / f"nodes_{n}_{GRID_SIZE}.csv"
    with open(fn, newline="") as f:
        for r in csv.DictReader(f):
            coords[int(r["node_id"])] = (float(r["x"]), float(r["y"]))
    return coords

def common_kwargs(graph, utility, coords, targets):
    return dict(
        graph=graph, utility=utility, coords=coords, sink=sink, targets=targets,
        Lmax=Lmax, betas=BETAS, max_labels_per_node=MAX_LABELS_PER_NODE,
        max_target_candidates=MAX_TARGET_CANDIDATES, heuristic_mode=HEURISTIC_MODE,
        base=BASE, fallback_unpenalized=FALLBACK_UNPENALIZED,
    )

def validate_tour(graph, tour, reported_tuls):
    if tour is None:
        raise RuntimeError("No feasible tour returned.")
    tuls, _ = normalized_path_score(graph, tour, base=BASE, sink=sink)
    length = path_length(graph, tour)
    if length > Lmax + 1e-7:
        raise RuntimeError(f"Tour violates Lmax: {length}")
    if abs(tuls - float(reported_tuls)) > 1e-8:
        raise RuntimeError(f"TULS mismatch: {reported_tuls} vs {tuls}")
    return tuls, length

def run_standard(fn, graph, utility, coords, targets):
    pc = PECASearchCache(graph, coords)
    qc = PCASearchCache(graph, coords)
    tour, target, reported, path_type = fn(
        **common_kwargs(graph, utility, coords, targets),
        peca_cache=pc, pca_cache=qc,
    )
    tuls, length = validate_tour(graph, tour, reported)
    return {
        "tour": tour, "target": target, "tuls": tuls, "tour_length": length,
        "path_type": path_type, "ga_generations": "", "ga_stop_reason": "",
        "ga_unique_evaluations": "",
    }

def run_ga(graph, utility, coords, targets, te_tuls, seed):
    pc = PECASearchCache(graph, coords)
    qc = PCASearchCache(graph, coords)
    reported, tour, target, details = peca_mst_ga_multilabel(
        graph=graph, utility=utility, coords=coords, sink=sink, targets=targets,
        Lmax=Lmax, pop_size=GA_POP_SIZE, generations=GA_GENERATIONS,
        p_crossover=GA_P_CROSSOVER, p_mut=GA_P_MUT,
        tournament_size=GA_TOURNAMENT_SIZE, elitism=GA_ELITISM, betas=BETAS,
        max_labels_per_node=MAX_LABELS_PER_NODE,
        max_target_candidates=MAX_TARGET_CANDIDATES,
        heuristic_mode=HEURISTIC_MODE, base=BASE,
        fallback_unpenalized=FALLBACK_UNPENALIZED,
        te_tuls=te_tuls, te_tolerance=GA_TE_TOLERANCE, patience=GA_PATIENCE,
        random_seed=seed, log_file=None, population_log_file=None,
        return_details=True, peca_cache=pc, pca_cache=qc,
    )
    tuls, length = validate_tour(graph, tour, reported)
    details = details or {}
    return {
        "tour": tour, "target": target, "tuls": tuls, "tour_length": length,
        "path_type": "GA",
        "ga_generations": details.get("generations_executed", ""),
        "ga_stop_reason": details.get("stop_reason", ""),
        "ga_unique_evaluations": details.get(
            "unique_evaluations", details.get("evaluations", "")
        ),
    }


def remove_sink_from_routing_graph(graph, sink_node):
    """
    Return a routing-only copy in which the mobile sink cannot be used
    as an intermediate relay for sensor-to-gateway paths.
    """
    if isinstance(graph, dict):
        new_graph = {}

        for u, neighbors in graph.items():

            if u == sink_node:
                continue

            if isinstance(neighbors, dict):
                new_graph[u] = {
                    v: w
                    for v, w in neighbors.items()
                    if v != sink_node
                }
            else:
                new_graph[u] = [
                    item
                    for item in neighbors
                    if not (
                        isinstance(item, (tuple, list))
                        and len(item) >= 1
                        and item[0] == sink_node
                    )
                ]

        return new_graph

    # List-based adjacency: preserve node indices but remove all
    # edges to/from the sink; the sink adjacency becomes empty.
    new_graph = []

    for u, neighbors in enumerate(graph):

        if u == sink_node:
            new_graph.append([])
            continue

        if isinstance(neighbors, dict):
            new_graph.append({
                v: w
                for v, w in neighbors.items()
                if v != sink_node
            })
        else:
            new_graph.append([
                item
                for item in neighbors
                if not (
                    isinstance(item, (tuple, list))
                    and len(item) >= 1
                    and item[0] == sink_node
                )
            ])

    return new_graph

def evaluate_lifetime(graph, utility, tr):
    gateways = extract_gateways_from_tour(
        graph=graph, tour=tr["tour"], utility=utility, sink=sink,
        k=K, return_details=False,
    )
    # Node 0 represents the mobile sink's start/end location.
    # It must not act as a sensor relay during sensor-to-gateway routing.
    routing_graph = remove_sink_from_routing_graph(
        graph,
        sink,
    )

    maps = precompute_gateway_shortest_paths(
        routing_graph,
        gateways,
    )

    uga = assign_uga(
        graph=routing_graph,
        gateways=gateways,
        sink=sink,
        alpha=UGA_ALPHA,
        gateway_maps=maps,
    )

    am = evaluate_assignment(
        uga,
        gateways,
    )

    en = compute_round_energy(
        graph=routing_graph, routing_result=uga, gateways=gateways, sink=sink,
        initial_energy_j=INITIAL_ENERGY_J, packet_bits=PACKET_BITS,
        e_elec=E_ELEC, e_fs=E_FS, e_mp=E_MP,
        contact_distance_m=CONTACT_DISTANCE_M,
    )
    return gateways, am, en

def make_row(n, inst, alg, tr, gateways, am, en):
    return {
        "network_size": n, "instance": inst, "algorithm": alg,
        "target": tr["target"], "tuls": tr["tuls"], "tour_length": tr["tour_length"],
        "path_type": tr["path_type"], "k": K, "alpha": UGA_ALPHA,
        "gateways": ",".join(str(g) for g in gateways),
        "max_gateway_load": am["max_gateway_load"],
        "gateway_load_sd": am["gateway_load_sd"],
        "jain_fairness": am["jain_fairness"],
        "avg_route_distance": am["avg_route_distance"], "avg_hops": am["avg_hops"],
        "initial_energy_j": en["initial_energy_j"], "packet_bits": en["packet_bits"],
        "threshold_distance_m": en["threshold_distance_m"],
        "contact_distance_m": en["contact_distance_m"],
        "total_energy_per_round_j": en["total_energy_per_round_j"],
        "avg_node_energy_per_round_j": en["avg_node_energy_per_round_j"],
        "node_energy_sd_j": en["node_energy_sd_j"],
        "max_node_energy_per_round_j": en["max_node_energy_per_round_j"],
        "max_energy_node": en["max_energy_node"],
        "max_energy_node_role": en["max_energy_node_role"],
        "avg_gateway_energy_per_round_j": en["avg_gateway_energy_per_round_j"],
        "max_gateway_energy_per_round_j": en["max_gateway_energy_per_round_j"],
        "avg_relay_energy_per_round_j": en["avg_relay_energy_per_round_j"],
        "relay_node_count": en["relay_node_count"],
        "fnd_rounds_continuous": en["fnd_rounds_continuous"],
        "fnd_completed_rounds": en["fnd_completed_rounds"],
        "ga_generations": tr["ga_generations"],
        "ga_stop_reason": tr["ga_stop_reason"],
        "ga_unique_evaluations": tr["ga_unique_evaluations"],
    }

def init_raw(path, resume):
    if resume and path.exists():
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RAW_FIELDS)
        w.writeheader()

def append_row(path, row):
    with open(path, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=RAW_FIELDS).writerow(row)

def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

def run_experiment(raw_csv, resume):
    init_raw(raw_csv, resume)
    old = read_rows(raw_csv)
    done = {(int(r["network_size"]), int(r["instance"]), r["algorithm"]) for r in old}
    old_te = {
        (int(r["network_size"]), int(r["instance"])): float(r["tuls"])
        for r in old if r["algorithm"] == ALG_TE
    }

    total = len(NETWORK_SIZES) * len(NETWORK_INSTANCES) * len(ALGORITHMS)
    count = 0

    print("\n" + "="*115)
    print("FINAL FAST3 NETWORK-LIFETIME EXPERIMENT")
    print("="*115)
    print("Network sizes :", NETWORK_SIZES)
    print("Instances     :", NETWORK_INSTANCES)
    print("Algorithms    :", ALGORITHMS)
    print("K / alpha     :", K, "/", UGA_ALPHA)
    print("Energy/node   :", INITIAL_ENERGY_J, "J")
    print("Packet size   :", PACKET_BITS, "bits")
    print("GA population :", GA_POP_SIZE)
    print("="*115)

    for n in NETWORK_SIZES:
        print(f"\n### N = {n} ###")

        for inst in NETWORK_INSTANCES:
            data_dir = f"data/{inst}"
            graph, utility = load_graph_and_utilities(data_dir, n, GRID_SIZE)
            coords = load_coordinates(data_dir, n)
            targets = select_targets(coords, GRID_SIZE, AREA, utility)
            targets = [t for t in targets if t != sink]
            te_tuls = old_te.get((n, inst))

            specs = [
                (ALG_PECA, peca_mst_multilabel),
                (ALG_H, peca_mst_h_multilabel),
                (ALG_TE, peca_mst_te_multilabel),
            ]

            for alg, fn in specs:
                count += 1
                key = (n, inst, alg)

                if key in done:
                    print(f"[{count}/{total}] N={n} I={inst} {alg}: complete")
                    continue

                print(f"[{count}/{total}] N={n} I={inst} {alg} ... ", end="", flush=True)
                tr = run_standard(fn, graph, utility, coords, targets)

                if alg == ALG_TE:
                    te_tuls = tr["tuls"]
                    old_te[(n, inst)] = te_tuls

                gateways, am, en = evaluate_lifetime(graph, utility, tr)
                row = make_row(n, inst, alg, tr, gateways, am, en)
                append_row(raw_csv, row)
                done.add(key)

                print(
                    f"FND={en['fnd_rounds_continuous']:.2f}  "
                    f"MaxE={en['max_node_energy_per_round_j']:.6f} J  "
                    f"TULS={tr['tuls']:.6f}"
                )

            count += 1
            key = (n, inst, ALG_GA)

            if key in done:
                print(f"[{count}/{total}] N={n} I={inst} {ALG_GA}: complete")
                continue

            if te_tuls is None:
                raise RuntimeError("TE TULS unavailable for GA.")

            print(f"[{count}/{total}] N={n} I={inst} {ALG_GA} ... ", end="", flush=True)
            tr = run_ga(graph, utility, coords, targets, te_tuls, 42 + inst)
            gateways, am, en = evaluate_lifetime(graph, utility, tr)
            row = make_row(n, inst, ALG_GA, tr, gateways, am, en)
            append_row(raw_csv, row)
            done.add(key)

            print(
                f"FND={en['fnd_rounds_continuous']:.2f}  "
                f"MaxE={en['max_node_energy_per_round_j']:.6f} J  "
                f"TULS={tr['tuls']:.6f}  Gen={tr['ga_generations']}"
            )

def mean(rows, key):
    return float(np.mean([float(r[key]) for r in rows]))

def sd(rows, key):
    return float(np.std([float(r[key]) for r in rows], ddof=1)) if len(rows) > 1 else 0.0

def build_summary(rows):
    out = []

    for n in NETWORK_SIZES:
        rows_n = [r for r in rows if int(r["network_size"]) == n]
        peca = [r for r in rows_n if r["algorithm"] == ALG_PECA]
        peca_fnd = mean(peca, "fnd_rounds_continuous") if peca else None

        for alg in ALGORITHMS:
            s = [r for r in rows_n if r["algorithm"] == alg]
            if not s:
                continue

            fnd = mean(s, "fnd_rounds_continuous")
            gain = 0.0 if not peca_fnd else 100.0 * (fnd - peca_fnd) / peca_fnd
            gw_bottlenecks = sum(r["max_energy_node_role"] == "gateway" for r in s)

            out.append({
                "network_size": n,
                "algorithm": alg,
                "instances": len(s),
                "avg_tuls": mean(s, "tuls"),
                "avg_tour_length": mean(s, "tour_length"),
                "avg_fnd_rounds_continuous": fnd,
                "std_fnd_rounds_continuous": sd(s, "fnd_rounds_continuous"),
                "avg_fnd_completed_rounds": mean(s, "fnd_completed_rounds"),
                "lifetime_gain_vs_peca_percent": gain,
                "avg_total_energy_per_round_j": mean(s, "total_energy_per_round_j"),
                "avg_max_node_energy_per_round_j": mean(s, "max_node_energy_per_round_j"),
                "avg_node_energy_sd_j": mean(s, "node_energy_sd_j"),
                "avg_max_gateway_energy_per_round_j": mean(s, "max_gateway_energy_per_round_j"),
                "avg_max_gateway_load": mean(s, "max_gateway_load"),
                "avg_jain_fairness": mean(s, "jain_fairness"),
                "avg_route_distance": mean(s, "avg_route_distance"),
                "gateway_bottleneck_fraction": gw_bottlenecks / len(s),
            })

    return out

def save_summary(path, summary):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(summary)

def print_summary(summary):
    print("\n" + "="*140)
    print("NETWORK LIFETIME - ALL FAST3 ALGORITHMS")
    print("="*140)
    print(
        f"{'N':>6}{'Algorithm':<16}{'Avg FND':>12}{'FND SD':>11}{'Gain %':>10}"
        f"{'Total E':>13}{'Max Node E':>13}{'Energy SD':>12}"
        f"{'Max GW Load':>13}{'Jain':>10}{'Avg Dist':>11}"
    )
    print("-"*140)

    for r in summary:
        print(
            f"{r['network_size']:>6}{r['algorithm']:<16}"
            f"{r['avg_fnd_rounds_continuous']:>12.2f}"
            f"{r['std_fnd_rounds_continuous']:>11.2f}"
            f"{r['lifetime_gain_vs_peca_percent']:>10.2f}"
            f"{r['avg_total_energy_per_round_j']:>13.6f}"
            f"{r['avg_max_node_energy_per_round_j']:>13.6f}"
            f"{r['avg_node_energy_sd_j']:>12.6f}"
            f"{r['avg_max_gateway_load']:>13.2f}"
            f"{r['avg_jain_fairness']:>10.4f}"
            f"{r['avg_route_distance']:>11.2f}"
        )
    print("="*140)

def main():
    args = parse_args()
    raw = Path("network_lifetime_all_algorithms_fast3_raw.csv")
    summary_csv = Path("network_lifetime_all_algorithms_fast3_summary.csv")

    run_experiment(raw, args.resume)
    rows = read_rows(raw)
    summary = build_summary(rows)
    save_summary(summary_csv, summary)
    print_summary(summary)

    print("\nRaw CSV     :", raw)
    print("Summary CSV :", summary_csv)

if __name__ == "__main__":
    main()
