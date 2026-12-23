# Plot the numerical series embedded in the original figure script.
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch


# AutoPrep: (model name, average cost, accuracy trials)
autoprep_trials = [
    ("qwen3-coder-flash", 0.00289504, [0.56, 0.62, 0.44]),
    ("gpt-5.1-codex-mini", 0.008474066, [0.66, 0.62, 0.52]),
    ("gemini-3-flash-preview", 0.00488366, [0.60, 0.62, 0.52]),
    ("claude-haiku-4.5", 0.01095919, [0.58, 0.62, 0.50]),
    ("qwen3-coder-plus", 0.0102822, [0.60, 0.64, 0.48]),
    ("gemini-3.1-pro-preview", 0.01934286, [0.64, 0.62, 0.56]),
    ("gpt-5.3-codex", 0.02688891, [0.66, 0.62, 0.48]),
    ("claude-sonnet-4.6", 0.02976173, [0.64, 0.68, 0.50]),
]

# BQ-Prep / Ours: (budget label, actual executor cost, accuracy trials)
bqprep_trials = [
    ("B=0.002", 0.001072667, [0.62, 0.70, 0.46]),
    ("B=0.004", 0.001507905, [0.62, 0.68, 0.48]),
    ("B=0.008", 0.001910000, [0.66, 0.70, 0.52]),
    ("B=0.012", 0.002006356, [0.66, 0.70, 0.52]),
    ("B=0.016", 0.002325642, [0.66, 0.72, 0.52]),
    ("B=0.020", 0.002399769, [0.66, 0.70, 0.54]),
    ("B=0.024", 0.002452662, [0.64, 0.72, 0.54]),
    ("B=0.028", 0.002606622, [0.66, 0.72, 0.54]),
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
X_BREAKS = np.array([0.001, 0.002, 0.003, 0.004, 0.006, 0.010, 0.016, 0.024])
X_SCALES = np.array([0.8, 4.0, 13.0, 0.4, 1.0, 1.0, 0.8, 0.28, 0.4])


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


def draw_boxplots(ax, trials, face_color, edge_color, box_width=0.00066):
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


AUTO_COLOR = "#A67BD8"
AUTO_EDGE_COLOR = "#6F42A5"
BQ_COLOR = "#4C78A8"
BQ_EDGE_COLOR = "#2F5F8F"
AUTO_LABEL_COLOR = "#4E2A6E"
BQ_LABEL_COLOR = "#153E63"


auto_label_config = {
    "qwen3-coder-flash": {"dx": -58, "dy": -4, "ha": "left", "va": "top"},
    "gpt-5.1-codex-mini": {"dx": -25, "dy": 4, "ha": "center", "va": "bottom"},
    "gemini-3-flash-preview": {"dx": -14, "dy": 4, "ha": "center", "va": "bottom"},
    "claude-haiku-4.5": {"dx": 58, "dy": -2, "ha": "center", "va": "top"},
    "qwen3-coder-plus": {"dx": 20, "dy": -4, "ha": "right", "va": "top"},
    "gemini-3.1-pro-preview": {"dx": -36, "dy": 2, "ha": "center", "va": "bottom"},
    "gpt-5.3-codex": {"dx": -20, "dy": -4, "ha": "center", "va": "top"},
    "claude-sonnet-4.6": {"dx": 5, "dy": 4, "ha": "right", "va": "bottom"},
}

bq_label_config = {
    "B=0.002": {"dx": 64, "dy": -4, "ha": "right", "va": "top"},
    "B=0.004": {"dx": 0, "dy": 4, "ha": "center", "va": "bottom"},
    "B=0.008": {"dx": 0, "dy": -4, "ha": "center", "va": "top"},
    "B=0.012": {"dx": 30, "dy": 4, "ha": "center", "va": "bottom"},
    "B=0.016": {"dx": -20, "dy": -4, "ha": "center", "va": "top"},
    "B=0.020": {"dx": 25, "dy": -4, "ha": "center", "va": "top"},
    "B=0.024": {"dx": 0, "dy": 4, "ha": "center", "va": "bottom"},
    "B=0.028": {"dx": 0, "dy": 4, "ha": "left", "va": "bottom"},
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

    # Both original subplots are drawn on this single Axes.
    fig, ax = plt.subplots(figsize=(13.5, 6.5))

    draw_boxplots(ax, autoprep_trials, AUTO_COLOR, AUTO_EDGE_COLOR)
    draw_boxplots(ax, bqprep_trials, BQ_COLOR, BQ_EDGE_COLOR)

    all_costs = [item[1] for item in autoprep_trials + bqprep_trials]
    ax.set_xlim(
        float(map_x(min(all_costs))) - 0.0004,
        float(map_x(max(all_costs))) + 0.0005,
    )
    ax.set_ylim(40.0, 75.0)
    ax.set_yticks(np.arange(40, 75, 10))

    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Avg. Implementation Cost per Question ($)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    real_xticks = [0.001, 0.002, 0.004, 0.008, 0.012, 0.016, 0.030]
    ax.set_xticks(map_x(real_xticks))
    ax.set_xticklabels([f"{value:.3f}" for value in real_xticks])

    '''
    legend_handles = [
        Patch(
            facecolor=to_rgba(AUTO_COLOR, 0.25),
            edgecolor=AUTO_EDGE_COLOR,
            linewidth=1.8,
            label="AutoPrep$^+$",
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
    fig.savefig(output_dir / "bird.pdf", bbox_inches="tight")
    fig.savefig(
        output_dir / "bird.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
