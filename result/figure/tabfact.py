import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch


# AutoPrep: (model name, average cost, five accuracy trials)
autoprep_trials = [
    ("qwen3-coder-flash", 0.000565209, [0.825, 0.840, 0.855, 0.850, 0.855]),
    ("gpt-5.1-codex-mini", 0.002370060, [0.840, 0.850, 0.840, 0.875, 0.845]),
    ("gemini-3-flash-preview", 0.003534797, [0.790, 0.840, 0.875, 0.855, 0.805]),
    ("claude-haiku-4.5", 0.008409671, [0.800, 0.810, 0.815, 0.870, 0.830]),
    ("qwen3-coder-plus", 0.006342595, [0.795, 0.830, 0.845, 0.855, 0.790]),
    ("gemini-3.1-pro-preview", 0.008048973, [0.835, 0.860, 0.865, 0.850, 0.870]),
    ("gpt-5.3-codex", 0.010294919, [0.785, 0.800, 0.825, 0.860, 0.785]),
    ("claude-sonnet-4.6", 0.024873784, [0.775, 0.815, 0.805, 0.860, 0.800]),
]

# NL2SQL mean costs and the five TabFact accuracies for each budget.
results_dir = Path(__file__).resolve().parents[1] / "tabfact" / "NL2SQL"
budget_costs = {
    "0.0005": 0.000385354,
    "0.002": 0.001264915,
    "0.004": 0.001886350,
    "0.006": 0.002391797,
    "0.008": 0.003189383,
    "0.010": 0.003886154,
    "0.016": 0.004386354,
    "0.024": 0.004536480,
}


def read_accuracy(budget, run):
    path = results_dir / f"run{run}_B_{budget}.json"
    record = json.loads(path.read_text(encoding="utf-8-sig"))
    config = record["config"]
    if config["run"] != run or config["budget_usd"] != float(budget) or config["system"] != "NL2SQL":
        raise ValueError(f"Unexpected run configuration in {path}")
    return record["metrics"]["accuracy"]


bqprep_trials = [
    (f"B={budget}", cost, [read_accuracy(budget, run) for run in range(1, 6)])
    for budget, cost in budget_costs.items()
]


# Display accuracy as percentages.
autoprep_trials = [
    (label, cost, [100 * value for value in values])
    for label, cost, values in autoprep_trials
]
bqprep_trials = [
    (label, cost, [100 * value for value in values])
    for label, cost, values in bqprep_trials
]


# Keep the original piecewise x-axis mapping so that tightly clustered low-cost
# results remain readable. Tick labels below still show the real cost values.
X_BREAKS = np.array([0.001, 0.004, 0.005, 0.006, 0.010, 0.016])
X_SCALES = np.array([0.6, 2.2, 4.5, 0.8, 1.0, 0.23, 0.18])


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

    mapped = np.where(
        values > X_BREAKS[-1],
        mapped_at_previous_break
        + (values - X_BREAKS[-1]) * X_SCALES[-1],
        mapped,
    )
    return mapped


def draw_boxplots(ax, trials, face_color, edge_color, box_width=0.00040):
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

# Label offsets are in points and can be adjusted independently if data changes.
auto_label_config = {
    "qwen3-coder-flash": {"dx": -8, "dy": -3, "ha": "left", "va": "top"},
    "gpt-5.1-codex-mini": {"dx": -8, "dy": -3, "ha": "center", "va": "top"},
    "gemini-3-flash-preview": {"dx": 0, "dy": -3, "ha": "center", "va": "top"},
    "claude-haiku-4.5": {"dx": 62, "dy": -3, "ha": "right", "va": "top"},
    "qwen3-coder-plus": {"dx": -8, "dy": -3, "ha": "center", "va": "top"},
    "gemini-3.1-pro-preview": {"dx": -42, "dy": 3, "ha": "left", "va": "bottom"},
    "gpt-5.3-codex": {"dx": 0, "dy": -3, "ha": "center", "va": "top"},
    "claude-sonnet-4.6": {"dx": 40, "dy": -84, "ha": "right", "va": "bottom"},
}

bq_label_config = {
    "B=0.0005": {"dx": -8, "dy": -2, "ha": "left", "va": "top"},
    "B=0.002": {"dx": -8, "dy": 3, "ha": "center", "va": "bottom"},
    "B=0.004": {"dx": 0, "dy": 3, "ha": "center", "va": "bottom"},
    "B=0.006": {"dx": 0, "dy": 3, "ha": "center", "va": "bottom"},
    "B=0.008": {"dx": 0, "dy": -2, "ha": "center", "va": "top"},
    "B=0.010": {"dx": 0, "dy": 3, "ha": "center", "va": "bottom"},
    "B=0.016": {"dx": 8, "dy": 3, "ha": "right", "va": "bottom"},
    "B=0.024": {"dx": -4, "dy": -2, "ha": "left", "va": "top"},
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

    # One figure and one Axes: both original subplots are now overlaid here.
    fig, ax = plt.subplots(figsize=(13.5, 6.5))

    draw_boxplots(ax, autoprep_trials, AUTO_COLOR, AUTO_EDGE_COLOR)
    draw_boxplots(ax, bqprep_trials, BQ_COLOR, BQ_EDGE_COLOR)

    all_costs = [item[1] for item in autoprep_trials + bqprep_trials]
    ax.set_xlim(
        float(map_x(min(all_costs))) - 0.00030,
        float(map_x(max(all_costs))) + 0.00055,
    )
    # Preserve the original y-axis scale. The lower subplot used 76.0 and both
    # original subplots used 95.0 as the upper bound.
    ax.set_ylim(76.0, 95.0)
    ax.set_yticks([77, 80, 83, 86, 89, 92, 95.0])

    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Avg. Implementation Cost per Question ($)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    real_xticks = [0.0005, 0.002, 0.004, 0.006, 0.010, 0.016, 0.024]
    ax.set_xticks(map_x(real_xticks))
    ax.set_xticklabels([f"{value:.4f}" if value < 0.001 else f"{value:.3f}" for value in real_xticks])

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

    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.16, top=0.96)

    output_dir = Path(__file__).resolve().parent
    fig.savefig(output_dir / "tabfact.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "tabfact.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
