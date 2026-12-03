import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# Global customization
FONT_SIZE = 10
FONT_FAMILY = "Times New Roman"
LABEL_FORMAT = "%.3f"
LABEL_PADDING = 3
BORDER_WIDTH = 1.0
SHOW_DATA_LABELS = False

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

line_bar = "10"

SUMMARY_FILE = Path("tuls_vs_Lmax_fast3_summary.csv")
if line_bar == "10":
    FIGURE_FILE = Path("tuls_vs_Lmax_fast3_line.png")
else:
    FIGURE_FILE = Path("tuls_vs_Lmax_fast3_bar.png")

LMAX_VALUES = [600, 500, 400, 300, 200, 100]

ALGORITHMS = (
    "PECA-MST",
    "HPECA-MST",
    "TE-PECA-MST",
    "PECA-MST-GA",
)


def load_summary_from_csv(
    filename=SUMMARY_FILE
):

    summary = []

    with open(filename, newline="") as f:

        reader = csv.DictReader(f)

        for row in reader:

            summary.append({
                "Lmax": int(row["Lmax"]),
                "algorithm": row["algorithm"],
                "mean_tuls": float(row["mean_tuls"]),
            })

    return summary

def finish_figure(filename):
    legend = plt.legend(loc="upper center", bbox_to_anchor=(0.5, 1.25),
                        ncol=2, frameon=True, edgecolor="black")
    legend.get_frame().set_linewidth(1.2)
    plt.margins(y=0.15)
    fig = plt.gcf()
    fig.tight_layout(pad=0.8)
    fig.add_artist(Rectangle((0.005, 0.005), 0.99, 0.99,
                             transform=fig.transFigure, fill=False,
                             edgecolor="black", linewidth=BORDER_WIDTH,
                             clip_on=False))
    # Keep the complete figure canvas so the outer border is not cropped.
    for ext in ("png", "svg", "eps"):
        fig.savefig(Path(filename).with_suffix("." + ext), dpi=600,
                    facecolor="white", bbox_inches=None)
    plt.show()


# Line

def plot_tuls_line(summary):

    lmax_values = [600, 500, 400, 300, 200, 100]

    plt.figure(figsize=(8, 5))

    markers = {
        "PECA-MST": "o",
        "HPECA-MST": "s",
        "TE-PECA-MST": "^",
        "PECA-MST-GA": "D",
    }

    for algorithm in ALGORITHMS:

        values = {
            row["Lmax"]: row["mean_tuls"]
            for row in summary
            if row["algorithm"] == algorithm
        }

        y = [
            values.get(Lmax, np.nan)
            for Lmax in lmax_values
        ]

        plt.plot(
            lmax_values,
            y,
            marker=markers[algorithm],
            linewidth=2,
            markersize=6,
            label=algorithm,
        )

        if SHOW_DATA_LABELS:
            # Stagger offsets to reduce overlap between nearby series.
            offset = LABEL_PADDING + ALGORITHMS.index(algorithm) * (FONT_SIZE + 2)
            for xv, yv in zip(lmax_values, y):
                if np.isfinite(yv):
                    plt.annotate(LABEL_FORMAT % yv, (xv, yv),
                                 xytext=(0, offset), textcoords="offset points",
                                 ha="center", va="bottom", color="black")

    plt.xticks(lmax_values)

    # Display Lmax from 600 down to 100
    plt.gca().invert_xaxis()

    plt.yticks()

    plt.xlabel("Maximum tour length $L_{max}$")
    plt.ylabel("Average TULS")

    plt.grid(
        True,
        linestyle="--",
        alpha=0.5,
    )

    finish_figure("tuls_vs_Lmax_fast3_line.png")

# bar

def plot_tuls_bar(summary):

    available_lmax = {
        row["Lmax"]
        for row in summary
    }

    lmax_values = [
        value
        for value in LMAX_VALUES
        if value in available_lmax
    ]

    extras = sorted(
        available_lmax.difference(lmax_values),
        reverse=True,
    )

    lmax_values.extend(extras)

    print("Lmax values found in summary:", lmax_values)

    plt.figure(figsize=(9, 5))

    x = np.arange(len(lmax_values))
    width = 0.18

    offsets = {
        "PECA-MST": -1.5 * width,
        "HPECA-MST": -0.5 * width,
        "TE-PECA-MST": 0.5 * width,
        "PECA-MST-GA": 1.5 * width,
    }

    for algorithm in ALGORITHMS:

        values = {
            row["Lmax"]: row["mean_tuls"]
            for row in summary
            if row["algorithm"] == algorithm
        }

        y = [
            values.get(Lmax, np.nan)
            for Lmax in lmax_values
        ]

        print(algorithm, y)

        bars = plt.bar(
            x + offsets[algorithm],
            y,
            width,
            edgecolor="black",
            label=algorithm,
        )

        if SHOW_DATA_LABELS:
            plt.bar_label(bars, fmt=LABEL_FORMAT, padding=LABEL_PADDING,
                          color="black")

    plt.xticks(
        x,
        lmax_values,
    )

    plt.yticks()

    plt.xlabel("Maximum tour length $L_{max}$")
    plt.ylabel("Average TULS")

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.4,
    )

    finish_figure("tuls_vs_Lmax_fast3_bar.png")

if __name__ == "__main__":

    summary = load_summary_from_csv()
    if line_bar == "10":
        plot_tuls_line(summary)
    else:
        plot_tuls_bar(summary)

    print(f"\nFigure saved as: {FIGURE_FILE}")

