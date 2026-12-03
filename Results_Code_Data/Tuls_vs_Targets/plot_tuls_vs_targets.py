import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# Global appearance settings
FONT_SIZE = 10
FONT_FAMILY = "Times New Roman"
LABEL_FORMAT = "%.2f"
LABEL_PADDING = 3
LABEL_ROTATION = 0
SHOW_DATA_LABELS = True
BORDER_WIDTH = 1.0
LEGEND_BORDER_WIDTH = 1.2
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
width = BAR_WIDTH 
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
    "ps.fonttype": 42,
})

SUMMARY_FILE = Path("tuls_vs_targets_fast3_summary.csv")
FIGURE_FILE = Path("tuls_vs_targets_fast3_bar.png")

GRID_SIZE = [2, 3, 4, 5, 6]

ALGORITHMS = (
    "PECA-MST",
    "HPECA-MST",
    "TE-PECA-MST",
    "PECA-MST-GA",
)


def load_summary_from_csv(filename=SUMMARY_FILE):
    summary = []

    with open(filename, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            summary.append({
                "grid_dim": int(row["grid_dim"]),
                "nominal_targets": int(row["nominal_targets"]),
                "algorithm": row["algorithm"],
                "mean_tuls": float(row["mean_tuls"]),
            })

    return summary


def plot_tuls(summary):
    target_values = [g * g for g in GRID_SIZE]

    available_targets = {
        row["nominal_targets"]
        for row in summary
    }

    target_values = [
        t for t in target_values
        if t in available_targets
    ]

    x = np.arange(len(target_values))
    width = 0.21

    offsets = {
        "PECA-MST": -1.5 * width,
        "HPECA-MST": -0.5 * width,
        "TE-PECA-MST": 0.5 * width,
        "PECA-MST-GA": 1.5 * width,
    }

    fig = plt.figure(figsize=(8, 5))

    for algorithm in ALGORITHMS:
        values = {
            row["nominal_targets"]: row["mean_tuls"]
            for row in summary
            if row["algorithm"] == algorithm
        }

        y = [
            values.get(target_count, np.nan)
            for target_count in target_values
        ]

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

        if SHOW_DATA_LABELS:
            plt.bar_label(bars, labels=[LABEL_FORMAT % v if np.isfinite(v) else "" for v in y],
                          padding=LABEL_PADDING, fontsize=FONT_SIZE,
                          fontfamily=FONT_FAMILY, fontweight="normal",
                          rotation=LABEL_ROTATION, color="black")

    plt.margins(y=0.12)
    plt.xticks(x, target_values)
    plt.yticks()

    plt.xlabel("Number of Targets ($T_n$)")
    plt.ylabel("Average TULS")

    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.5,
    )

    legend = plt.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.25),
        ncol=2,
        frameon=True,
        edgecolor="black",
    )
    legend.get_frame().set_linewidth(LEGEND_BORDER_WIDTH)

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.99])

    # Border around the entire figure, including legend and axis labels.
    fig.add_artist(Rectangle(
        (0.005, 0.005), 0.99, 0.99,
        transform=fig.transFigure, fill=False,
        edgecolor="black", linewidth=BORDER_WIDTH, clip_on=False,
    ))

    # Keep the full canvas so the outer border is not clipped.
    for ext in ("png", "svg", "eps"):
        fig.savefig(FIGURE_FILE.with_suffix("." + ext), dpi=600,
                    bbox_inches=None, facecolor="white")

    plt.show()


if __name__ == "__main__":
    summary = load_summary_from_csv()
    plot_tuls(summary)
    print(f"\nFigure saved as: {FIGURE_FILE}")
