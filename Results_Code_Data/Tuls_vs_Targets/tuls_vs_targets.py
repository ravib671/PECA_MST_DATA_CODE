import os
import csv
import numpy as np
import matplotlib.pyplot as plt

from graph_loader import load_graph_and_utilities
from peca_mst import peca_mst
from peca_mst_te import peca_mst_te
from peca_mst_ga import peca_mst_ga
from peca_mst_h import peca_mst_h
from util import path_length


# # ----------------------------------------
# # Experiment Parameters
# # ----------------------------------------

NETWORK_INSTANCES =  [1,2,3,4,5,6,7,8,9,10]
Lmax= 500
NETWORK_SIZES = [160]
GRID_SIZE = [2,3,4,5,6]
AREA = 200
sink = 0

# # ----------------------------------------
# # Store TULS values
# # ----------------------------------------


results = {
    "PECA-MST": {L: [] for L in GRID_SIZE },
    "TE-PECA-MST": {L: [] for L in GRID_SIZE },
    "HPECA-MST": {L: [] for L in GRID_SIZE },
    "PECA-MST-GA": {L: [] for L in GRID_SIZE }
}

# # ========================================
# # Main Experiment
# # ========================================

n = NETWORK_SIZES [0]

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

        # ----------------------------------
        # Select Targets
        # ----------------------------------

        targets = select_targets(coords,dim)


        # ==================================
        # PECA-MST
        # ==================================

        tour, _, tuls, _ = peca_mst(
            graph,
            utility,
            coords,
            sink,
            targets,
            Lmax
        )

        if tour is not None:
            results["PECA-MST"][dim].append(tuls)
        else:
            results["PECA-MST"][dim].append(0)


        # ==================================
        # Target Exhaustive PECA-MST
        # ==================================

        tour, _, tuls, _ = peca_mst_te(
            graph,
            utility,
            coords,
            sink,
            targets,
            Lmax )

        if tour is not None:
            results["TE-PECA-MST"][dim].append(tuls)
        else:
            results["TE-PECA-MST"][dim].append(0)

        # ==================================
        # Hiearchical PECA-MST
        # ==================================

        tour, _, tuls, _ = peca_mst_h(
            graph,
            utility,
            coords,
            sink,
            targets,
            Lmax
        )

        if tour is not None:
            results["HPECA-MST"][dim].append(tuls)
        else:
            results["HPECA-MST"][dim].append(0)

     # ==================================
        # PECA-MST-GA
        # ==================================

        tuls, tour, _ = peca_mst_ga(
            graph,
            utility,
            coords,
            sink,
            targets,
            Lmax
        )


        if tour is not None:
            results["PECA-MST-GA"][dim].append(tuls)
        else:
            results["PECA-MST-GA"][dim].append(0)


avg_results = {}

for alg in results:
    avg_results[alg] = []

    for dim in GRID_SIZE:
        values = results[alg][dim]
        avg_results[alg].append(np.mean(values) if values else 0)


# #-----------------------------------------------------------------------------------
GRID_SIZE = [2,3,4,5,6]
GRID_SIZE = [g*g for g in GRID_SIZE]
x_labels = GRID_SIZE
x = np.arange(len(x_labels))

# Bar graph

plt.figure(figsize=(8,5))
width = 0.15

plt.bar(x - 1.5*width, avg_results["PECA-MST"],
        width, edgecolor='black', label="PECA-MST")

plt.bar(x - 0.5*width, avg_results["HPECA-MST"],
        width, edgecolor='black', label="HPECA-MST")

plt.bar(x + 0.5*width, avg_results["TE-PECA-MST"],
        width, edgecolor='black', label="TE-PECA-MST")

plt.bar(x + 1.5*width, avg_results["PECA-MST-GA"],
        width, edgecolor='black', label="PECA-MST-GA")

plt.xticks(x, x_labels, fontsize=9)
plt.yticks(fontsize=9)

plt.xlabel("Number of Targets ($T_n$)", fontsize=10)
plt.ylabel("Average TULS", fontsize=10)

plt.grid(axis='y', linestyle='--', alpha=0.5)

plt.legend(
    loc='upper center',
    bbox_to_anchor=(0.5, 1.15),
    ncol=2,
    fontsize=9,
    frameon=True
)

plt.tight_layout(rect=[0, 0.08, 1, 1])
plt.figtext(
    0.5, 0.01,
    "Fig. X. Comparison of the average TULS of under varying numbers of Targets.",
    ha="center",
    fontsize=10,
    wrap=True
)
plt.savefig("tuls_vs_non.png",  bbox_inches="tight")

plt.show()


