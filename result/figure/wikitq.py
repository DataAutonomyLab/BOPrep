# Plot the numerical series embedded in the original figure script.
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch


# AutoPrep: (model name, average cost, accuracy trials)
autoprep_trials = [
    ("qwen3-coder-flash", 0.000939359, [0.755, 0.705, 0.720]),
    ("gpt-5.1-codex-mini", 0.002847704, [0.765, 0.745, 0.705]),
    ("gemini-3-flash-preview", 0.003673745, [0.725, 0.720, 0.680]),
    ("claude-haiku-4.5", 0.004712274, [0.670, 0.740, 0.715]),
    ("qwen3-coder-plus", 0.004991015, [0.675, 0.730, 0.695]),
    ("gemini-3.1-pro-preview", 0.010579726, [0.685, 0.775, 0.715]),
    ("gpt-5.3-codex", 0.011504177, [0.675, 0.715, 0.740]),
    ("claude-sonnet-4.6", 0.015974627, [0.675, 0.725, 0.750]),
]

# BQ-Prep/BOPrep: (budget label, actual cost, accuracy trials)
bqprep_trials = [
    ("B=0.001", 0.000871609, [0.680, 0.735, 0.760]),
    ("B=0.002", 0.001329593, [0.730, 0.755, 0.785]),
    ("B=0.004", 0.002283515, [0.720, 0.770, 0.780]),
    ("B=0.006", 0.002634693, [0.710, 0.770, 0.800]),
    ("B=0.008", 0.002859626, [0.745, 0.760, 0.780]),
    ("B=0.010", 0.003086370, [0.750, 0.765, 0.790]),
    ("B=0.012", 0.003285490, [0.785, 0.810, 0.745]),
    ("B=0.016", 0.003563620, [0.810, 0.780, 0.765]),
]

# Use the same percentage conversion as the original script.
autoprep_trials = [
    (label, cost, [100 * value for value in values])
    for label, cost, values in autoprep_trials
]
bqprep_trials = [
    (label, cost, [100 * value for value in values])
    for label, cost, values in bqprep_trials
]


# Original piecewise visual x-axis mapping.
X_BREAKS = np.array([0.001, 0.002, 0.004, 0.006, 0.010])
X_SCALES = np.array([0.45, 0.80, 2.20, 0.80, 0.25, 0.25])


def map_x(values):
    values = np.asarray(values, dtype=float)
    mapped = values * X_SCALES[0]
    previous_break = 0.0
    mapped_at_previous_break = 0.0

    for index, current_break in enumerate(X_BREAKS):
        in_segment = (values > previous_break) & (values <= current_break)
        mapped = np.where(
            in_segment,
            mapped_at_previous_break
            + (values - previous_break) * X_SCALES[index],
            mapped,
        )
        mapped_at_previous_break += (
            current_break - previous_break
        ) * X_SCALES[index]
        previous_break = current_break

    return np.where(
        values > X_BREAKS[-1],
        mapped_at_previous_break
        + (values - X_BREAKS[-1]) * X_SCALES[-1],
        mapped,
    )


def draw_boxplots(ax, trials, face_color, edge_color, box_width=0.00026):
    for _, cost, accuracies in trials:
        boxplot = ax.boxplot(
            [accuracies],
            positions=[float(map_x(cost))],
            widths=box_width,
            patch_artist=True,
            showfliers=False,
            manage_ticks=False,
            zorder=3,
        )

        for box in boxplot["boxes"]:
            box.set(
                facecolor=to_rgba(face_color, 0.25),
                edgecolor=edge_color,
                linewidth=1.8,
            )
        for whisker in boxplot["whiskers"]:
            whisker.set(color=edge_color, linewidth=1.2)
        for cap in boxplot["caps"]:
            cap.set(color=edge_color, linewidth=1.2)
        for median in boxplot["medians"]:
            median.set(color=edge_color, linewidth=1.8)


def add_labels(ax, trials, label_config, color):
    for label, cost, accuracies in trials:
        config = label_config[label]
        anchor_y = min(accuracies) if config["va"] == "top" else max(accuracies)
        ax.annotate(
            label,
            (float(map_x(cost)), anchor_y),
            xytext=(config["dx"], config["dy"]),
            textcoords="offset points",
            ha=config["ha"],
            va=config["va"],
            fontsize=17,
            color=color,
            clip_on=False,
        )


AUTO_COLOR = "#E3963E"
AUTO_EDGE_COLOR = "#B5681D"
BQ_COLOR = "#4C78A8"
BQ_EDGE_COLOR = "#2F5F8F"
AUTO_LABEL_COLOR = "#753B00"
BQ_LABEL_COLOR = "#153E63"


auto_label_config = {
    "qwen3-coder-flash": {"dx": 0, "dy": -4, "ha": "left", "va": "top"},
    "gpt-5.1-codex-mini": {"dx": 40, "dy": -4, "ha": "center", "va": "top"},
    "gemini-3-flash-preview": {"dx": -20, "dy": -4, "ha": "center", "va": "top"},
    "claude-haiku-4.5": {"dx": 46, "dy": 4, "ha": "right", "va": "bottom"},
    "qwen3-coder-plus": {"dx": 60, "dy": -4, "ha": "center", "va": "top"},
    "gemini-3.1-pro-preview": {"dx": -42, "dy": 4, "ha": "left", "va": "bottom"},
    "gpt-5.3-codex": {"dx": 25, "dy": -4, "ha": "center", "va": "top"},
    "claude-sonnet-4.6": {"dx": 48, "dy": 4, "ha": "right", "va": "bottom"},
}

bq_label_config = {
    "B=0.001": {"dx": -15, "dy": -4, "ha": "left", "va": "top"},
    "B=0.002": {"dx": 0, "dy": 4, "ha": "center", "va": "bottom"},
    "B=0.004": {"dx": 0, "dy": 4, "ha": "center", "va": "bottom"},
    "B=0.006": {"dx": 0, "dy": 4, "ha": "center", "va": "bottom"},
    "B=0.008": {"dx": 6.5, "dy": 2, "ha": "center", "va": "bottom"},
    "B=0.010": {"dx": -12, "dy": 2, "ha": "center", "va": "bottom"},
    "B=0.012": {"dx": 0, "dy": 4, "ha": "center", "va": "bottom"},
    "B=0.016": {"dx": 40, "dy": -4, "ha": "right", "va": "top"},
}


def main():
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 20,
            "axes.labelsize": 20,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "legend.fontsize": 20,
        }
    )

    # Both datasets are drawn on this single Axes.
    fig, ax = plt.subplots(figsize=(13.5, 6.5))

    draw_boxplots(ax, autoprep_trials, AUTO_COLOR, AUTO_EDGE_COLOR)
    draw_boxplots(ax, bqprep_trials, BQ_COLOR, BQ_EDGE_COLOR)

    all_costs = [item[1] for item in autoprep_trials + bqprep_trials]
    ax.set_xlim(
        float(map_x(min(all_costs))) - 0.0005,
        float(map_x(max(all_costs))) + 0.0005,
    )
    ax.set_ylim(66.0, 82.0)
    ax.set_yticks(np.arange(66, 82, 3))

    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Avg. Implementation Cost per Question ($)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    real_xticks = [0.001, 0.002, 0.004, 0.006, 0.010, 0.016]
    ax.set_xticks(map_x(real_xticks))
    ax.set_xticklabels([f"{value:.3f}" for value in real_xticks])

    '''
    legend_handles = [
        Patch(
            facecolor=to_rgba(AUTO_COLOR, 0.25),
            edgecolor=AUTO_EDGE_COLOR,
            linewidth=1.8,
            label="AutoPrep",
        ),
        Patch(
            facecolor=to_rgba(BQ_COLOR, 0.25),
            edgecolor=BQ_EDGE_COLOR,
            linewidth=1.8,
            label="BOPrep",
        ),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=False, ncols=2)
    '''

    add_labels(ax, autoprep_trials, auto_label_config, AUTO_LABEL_COLOR)
    add_labels(ax, bqprep_trials, bq_label_config, BQ_LABEL_COLOR)

    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.17, top=0.96)

    output_dir = Path(__file__).resolve().parent
    fig.savefig(output_dir / "wikitq.pdf", bbox_inches="tight")
    fig.savefig(
        output_dir / "wikitq.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
