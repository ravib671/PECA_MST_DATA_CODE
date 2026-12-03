import csv
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Global font settings (change here only)
FONT_SIZE = 10
FONT_FAMILY = "Times New Roman"

BAR_COLORS = {
    "PECA-MST":    "#4C78A8",  # Blue
    "HPECA-MST":   "#F2A541",  # Orange
    "TE-PECA-MST": "#59A14F",  # Green
    "PECA-MST-GA": "#E15759",  # Red
}

BAR_HATCHES = {
    "PECA-MST": "//",
    "HPECA-MST": "\\\\",
    "TE-PECA-MST": "xx",
    "PECA-MST-GA": "..",
}

BAR_WIDTH = 0.21
BAR_EDGE_WIDTH = 0.8
HATCH_LINE_WIDTH = 0.6

plt.rcParams["hatch.linewidth"] = HATCH_LINE_WIDTH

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
})


NETWORK_SIZES = [100, 120, 140, 160]

ALGORITHMS = (
    "PECA-MST",
    "HPECA-MST",
    "TE-PECA-MST",
    "PECA-MST-GA",
)

FIGURE_FILE = Path("tuls_vs_network_size_fast3_bar.png")


def load_summary_from_csv(
    filename="tuls_vs_network_size_fast3_summary.csv"
):

    summary = []

    with open(filename, newline="") as f:

        reader = csv.DictReader(f)

        for row in reader:

            summary.append({
                "network_size": int(row["network_size"]),
                "algorithm": row["algorithm"],
                "instances": int(row["instances"]),
                "mean_tuls": float(row["mean_tuls"]),
                "std_tuls": float(row["std_tuls"]),
                "min_tuls": float(row["min_tuls"]),
                "max_tuls": float(row["max_tuls"]),
                "mean_runtime_s": float(row["mean_runtime_s"]),
            })

    return summary


def plot_tuls(summary):

    # Get network sizes actually available in the CSV
    network_sizes = sorted(
        set(row["network_size"] for row in summary)
    )

    print("Network sizes found in summary:", network_sizes)

    plt.figure(figsize=(9, 5))

    x = np.arange(len(network_sizes))
    width = BAR_WIDTH

    offsets = {
        "PECA-MST": -1.5 * width,
        "HPECA-MST": -0.5 * width,
        "TE-PECA-MST": 0.5 * width,
        "PECA-MST-GA": 1.5 * width,
    }

    for algorithm in ALGORITHMS:

        # Create N -> mean TULS mapping
        values = {
            row["network_size"]: row["mean_tuls"]
            for row in summary
            if row["algorithm"] == algorithm
        }

        # Keep same x positions for every algorithm.
        # np.nan handles any missing network-size result safely.
        y = [
            values.get(n, np.nan)
            for n in network_sizes
        ]

        print(algorithm, y)

        bars = plt.bar(
            x + offsets[algorithm],
            y,
            width,
            color=BAR_COLORS[algorithm],
            hatch=BAR_HATCHES[algorithm],
            edgecolor="black",
            linewidth=BAR_EDGE_WIDTH,
            label=algorithm,
        )

        plt.bar_label(
            bars,
            fmt="%.3f",
            padding=3,
            fontsize=FONT_SIZE,
            fontfamily=FONT_FAMILY,
            fontweight="normal",
            color="black",
        )

    plt.margins(y=0.12)

    plt.xticks(
        x,
        network_sizes,
    )

    plt.yticks()

    plt.xlabel(
        "Number of Nodes ($N$)",
    )

    plt.ylabel(
        "Average TULS",
    )

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.4,
    )

    # plt.legend(
    #     loc="upper center",
    #     bbox_to_anchor=(0.5, 1.16),
    #     ncol=2,
    #     frameon=True,
    # )

    legend = plt.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.25),
        ncol=2,
        frameon=True,
        edgecolor="black",
    )
    legend.get_frame().set_linewidth(1.2)

    plt.tight_layout()

    # plt.savefig(
    #     FIGURE_FILE,
    #     dpi=300,
    #     bbox_inches="tight",
    # )

    from matplotlib.patches import Rectangle

    fig = plt.gcf()

    fig.add_artist(
        Rectangle(
            (0, 0), 1, 1,
            transform=fig.transFigure,
            fill=False,
            edgecolor='black',
            linewidth=1.0,
            clip_on=False
        )
    )
    plt.savefig("Fig4.svg", bbox_inches="tight")
    plt.savefig("Fig4.png", dpi=600, bbox_inches="tight")
    plt.savefig("Fig4.eps", format="eps", bbox_inches="tight")
    plt.show()


# ---------------------------------------------------------
# Read existing results and generate only the new bar graph
# ---------------------------------------------------------

summary = load_summary_from_csv()

plot_tuls(summary)