
"""
Plot and compact-table generator for the final network-lifetime experiment.

Input
-----
network_lifetime_all_algorithms_fast3_summary.csv

Outputs
-------
network_lifetime_fnd_vs_network_size.png (also SVG and EPS)
network_lifetime_compact_table.csv

The figure shows mean FND versus network size for:
- PECA-MST
- HPECA-MST
- TE-PECA-MST
- PECA-MST-GA

Error bars show the FND standard deviation across network instances.
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

FONT_SIZE = 10
FONT_FAMILY = "Times New Roman"
LABEL_FORMAT = "%.3f"
LABEL_PADDING = 3
LABEL_ROTATION = 0
SHOW_DATA_LABELS = False
BORDER_WIDTH = 1.0
LEGEND_BORDER_WIDTH = 1.2

plt.rcParams.update({
    "font.family": FONT_FAMILY,
    "font.size": FONT_SIZE,
    "font.weight": "normal",
    "axes.labelsize": FONT_SIZE,
    "axes.titlesize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE,
    "mathtext.fontset": "custom",
    "mathtext.rm": FONT_FAMILY,
    "mathtext.it": FONT_FAMILY + ":italic",
    "mathtext.bf": FONT_FAMILY + ":bold",
    "svg.fonttype": "none",
    "ps.fonttype": 42,
})


INPUT_CSV = Path(
    "network_lifetime_all_algorithms_fast3_summary.csv"
)

FIGURE_FILE = Path(
    "network_lifetime_fnd_vs_network_size.png"
)

TABLE_FILE = Path(
    "network_lifetime_compact_table.csv"
)

ALGORITHM_ORDER = [
    "PECA-MST",
    "HPECA-MST",
    "TE-PECA-MST",
    "PECA-MST-GA",
]



ALGORITHM_MARKERS = {
    "PECA-MST": "o",       # Circle
    "HPECA-MST": "s",      # Square
    "TE-PECA-MST": "^",    # Triangle
    "PECA-MST-GA": "D",    # Diamond
}

linestyles = {
    "PECA-MST": "-",
    "HPECA-MST": "--",
    "TE-PECA-MST": "-.",
    "PECA-MST-GA": ":",
}

def read_summary(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def create_compact_table(rows):
    fields = [
        "network_size",
        "algorithm",
        "avg_fnd_rounds",
        "fnd_sd",
        "avg_max_node_energy_per_round_j",
        "avg_total_energy_per_round_j",
        "avg_route_distance",
    ]

    compact = []

    for row in rows:
        compact.append({
            "network_size":
                int(row["network_size"]),

            "algorithm":
                row["algorithm"],

            "avg_fnd_rounds":
                float(row["avg_fnd_rounds_continuous"]),

            "fnd_sd":
                float(row["std_fnd_rounds_continuous"]),

            "avg_max_node_energy_per_round_j":
                float(row["avg_max_node_energy_per_round_j"]),

            "avg_total_energy_per_round_j":
                float(row["avg_total_energy_per_round_j"]),

            "avg_route_distance":
                float(row["avg_route_distance"]),
        })

    compact.sort(
        key=lambda r: (
            r["network_size"],
            ALGORITHM_ORDER.index(r["algorithm"])
            if r["algorithm"] in ALGORITHM_ORDER
            else 999,
        )
    )

    with open(TABLE_FILE, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )
        writer.writeheader()
        writer.writerows(compact)

    return compact


def create_fnd_plot(compact):

    markers = {
        "PECA-MST": "o",       # Circle
        "HPECA-MST": "s",      # Square
        "TE-PECA-MST": "^",    # Triangle
        "PECA-MST-GA": "D",    # Diamond
    }

    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    print("Algorithms found in CSV:")
    print(sorted(set(row["algorithm"] for row in compact)))

    for idx, algorithm in enumerate(ALGORITHM_ORDER):

        selected = [
            row for row in compact
            if row["algorithm"].strip() == algorithm
        ]

        selected.sort(key=lambda r: r["network_size"])

        print(f"{algorithm}: {len(selected)} data points")

        if not selected:
            continue

        x = np.array([
            row["network_size"] for row in selected
        ], dtype=float)

        y = np.array([
            row["avg_fnd_rounds"] for row in selected
        ], dtype=float)

        yerr = np.array([
            row["fnd_sd"] for row in selected
        ], dtype=float)

        # Plot each algorithm separately
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            fmt=f"-{markers[algorithm]}",
            markersize=7,
            linewidth=1.8,
            capsize=3,
            label=algorithm,
        )

        if SHOW_DATA_LABELS:
            # Stagger labels around markers to reduce overlap.
            dx, dy = [(-5, 1), (5, -1), (5, 1), (-5, -1)][idx]
            for xi, yi in zip(x, y):
                if np.isfinite(yi):
                    ax.annotate(
                        LABEL_FORMAT % yi, (xi, yi),
                        xytext=(dx + np.sign(dx) * LABEL_PADDING,
                                dy * (LABEL_PADDING + 4)),
                        textcoords="offset points",
                        ha="left" if dx > 0 else "right",
                        va="bottom" if dy > 0 else "top",
                        rotation=LABEL_ROTATION,
                        color="black",
                    )

    ax.set_xlabel("Network size ")
    ax.set_ylabel("Network lifetime (FND rounds)")

    ax.set_xticks(sorted({
        row["network_size"] for row in compact
    }))

    ax.grid(True, alpha=0.25)

    legend = ax.legend(loc="best", frameon=True, edgecolor="black",
                       framealpha=1)
    legend.get_frame().set_linewidth(LEGEND_BORDER_WIDTH)
    ax.margins(x=0.12, y=0.12)
    fig.tight_layout(pad=0.8)
    fig.add_artist(Rectangle(
        (0.005, 0.005), 0.99, 0.99,
        transform=fig.transFigure, fill=False,
        edgecolor="black", linewidth=BORDER_WIDTH,
        clip_on=False,
    ))
    # Keep the full canvas so the outer border is not cropped.
    for ext in ("png", "svg", "eps"):
        fig.savefig(FIGURE_FILE.with_suffix("." + ext), dpi=600,
                    facecolor="white", bbox_inches=None)

    plt.close(fig)


def print_compact_table(compact):
    print(
        "\n"
        + "=" * 112
    )

    print(
        "COMPACT NETWORK-LIFETIME TABLE"
    )

    print(
        "=" * 112
    )

    print(
        f"{'N':>6}"
        f"{'Algorithm':<16}"
        f"{'FND':>10}"
        f"{'SD':>9}"
        f"{'Max Node E':>16}"
        f"{'Total E':>14}"
        f"{'Avg Dist':>12}"
    )

    print(
        "-" * 112
    )

    for row in compact:

        print(
            f"{row['network_size']:>6}"
            f"{row['algorithm']:<16}"
            f"{row['avg_fnd_rounds']:>10.2f}"
            f"{row['fnd_sd']:>9.2f}"
            f"{row['avg_max_node_energy_per_round_j']:>16.6f}"
            f"{row['avg_total_energy_per_round_j']:>14.6f}"
            f"{row['avg_route_distance']:>12.2f}"
        )

    print(
        "=" * 112
    )


def main():

    rows = read_summary(
        INPUT_CSV
    )

    compact = create_compact_table(
        rows
    )

    create_fnd_plot(
        compact
    )

    print_compact_table(
        compact
    )

    print(
        "\nFigure saved as:",
        FIGURE_FILE,
    )

    print(
        "Compact table saved as:",
        TABLE_FILE,
    )


if __name__ == "__main__":
    main()
