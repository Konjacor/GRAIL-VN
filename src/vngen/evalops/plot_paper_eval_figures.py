from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DIM_LABELS = {
    "plot": "Plot",
    "character_fidelity": "Character",
    "state_consistency": "State",
    "narrative_coherence": "Coherence",
    "branch_quality": "Branch",
    "overall": "Overall",
}

GROUP_LABELS = {
    "baseline": "Baseline",
    "iterative_full": "Iterative Full",
    "mcts_full": "LBP Full",
}

DEFAULT_JUDGE_FILES = [
    "judge_iterative_vs_baseline.json",
    "judge_mcts_vs_baseline.json",
    "judge_mcts_vs_iterative.json",
]


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _pretty_group(name: str) -> str:
    return GROUP_LABELS.get(name, name)


def plot_judge_results(
    judge_paths: list[Path],
    out_path: Path,
    panel_width: float = 2.8,
    panel_height: float = 3.2,
) -> None:
    comparisons = []
    for p in judge_paths:
        data = _load_json(p)
        group_a = _pretty_group(data.get("group_a", "A"))
        group_b = _pretty_group(data.get("group_b", "B"))
        comparisons.append((f"{group_a} vs {group_b}", data))

    if not comparisons:
        raise ValueError("No judge comparison JSON provided")

    dims = [
        "plot",
        "character_fidelity",
        "state_consistency",
        "narrative_coherence",
        "branch_quality",
        "overall",
    ]

    n_comp = len(comparisons)
    fig_width = max(panel_width * n_comp, 4.8)
    fig, axes = plt.subplots(1, n_comp, figsize=(fig_width, panel_height), sharey=True)
    if n_comp == 1:
        axes = [axes]

    for ax, (title, data) in zip(axes, comparisons):
        per_dim = data.get("per_dimension", {})
        x = np.arange(len(dims))

        win = []
        draw = []
        lose = []
        for d in dims:
            c = per_dim.get(d, {"win": 0, "draw": 0, "lose": 0})
            total = max(c.get("win", 0) + c.get("draw", 0) + c.get("lose", 0), 1)
            win.append(c.get("win", 0) / total * 100)
            draw.append(c.get("draw", 0) / total * 100)
            lose.append(c.get("lose", 0) / total * 100)

        ax.bar(x, win, label="Win", color="#4CAF50")
        ax.bar(x, draw, bottom=win, label="Draw", color="#9E9E9E")
        ax.bar(x, lose, bottom=np.array(win) + np.array(draw), label="Lose", color="#F44336")

        ax.set_title(title, fontsize=9, pad=4)
        ax.set_xticks(x)
        ax.set_xticklabels([DIM_LABELS[d] for d in dims], rotation=25, ha="right", fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", linestyle="--", alpha=0.25)

    axes[0].set_ylabel("Percentage (%)", fontsize=9)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=8)
    fig.subplots_adjust(top=0.80, bottom=0.22, left=0.08, right=0.98, wspace=0.22)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_goal_results(
    goal_path: Path,
    out_path: Path,
    fig_width: float = 3.4,
    fig_height: float = 2.6,
) -> None:
    data = _load_json(goal_path)
    per_group_avg = data.get("per_group_avg", {})
    if not per_group_avg:
        raise ValueError(f"No per_group_avg found in {goal_path}")

    preferred_order = ["baseline", "iterative_full", "mcts_full"]
    groups = [g for g in preferred_order if g in per_group_avg] + [
        g for g in per_group_avg.keys() if g not in preferred_order
    ]
    vals = [per_group_avg[g] for g in groups]
    display_groups = [_pretty_group(g) for g in groups]

    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    bars = ax.bar(x, vals, width=0.58, color=["#6A5ACD", "#1E88E5", "#43A047", "#FB8C00"][: len(groups)])

    ax.set_xticks(x)
    ax.set_xticklabels(display_groups, rotation=15, ha="right", fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Goal Achievement", fontsize=9)

    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.subplots_adjust(bottom=0.24, left=0.16, right=0.98, top=0.95)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot figures for judge and goal experiments")
    parser.add_argument(
        "--judge_json",
        nargs="+",
        type=str,
        default=None,
        help="One or more judge comparison JSON files from run_judge_eval.py",
    )
    parser.add_argument(
        "--goal_json",
        type=str,
        default=None,
        help="Goal achievement JSON file from run_goal_eval.py",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=str(Path(__file__).parent / "experiment_results" / "figures"),
        help="Output figure directory",
    )
    parser.add_argument(
        "--judge_panel_width",
        type=float,
        default=2.8,
        help="Width (inches) per judge comparison panel",
    )
    parser.add_argument(
        "--judge_panel_height",
        type=float,
        default=3.2,
        help="Height (inches) for judge figure panels",
    )
    parser.add_argument(
        "--goal_width",
        type=float,
        default=3.4,
        help="Goal figure width (inches)",
    )
    parser.add_argument(
        "--goal_height",
        type=float,
        default=2.6,
        help="Goal figure height (inches)",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).parent / "experiment_results"
    judge_dir = base_dir / "judge"
    goal_dir = base_dir / "goal"

    judge_paths = [Path(p) for p in args.judge_json] if args.judge_json else [
        judge_dir / fname for fname in DEFAULT_JUDGE_FILES
    ]
    judge_paths = [p for p in judge_paths if p.exists()]

    goal_path = Path(args.goal_json) if args.goal_json else (goal_dir / "goal_achievement.json")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    did_plot = False

    if judge_paths:
        plot_judge_results(
            judge_paths,
            out_dir / "judge_pairwise_wdl.png",
            panel_width=args.judge_panel_width,
            panel_height=args.judge_panel_height,
        )
        print(f"Saved: {out_dir / 'judge_pairwise_wdl.png'}")
        did_plot = True
    else:
        print("Skip judge figure: no valid judge JSON found.")

    if goal_path.exists():
        plot_goal_results(
            goal_path,
            out_dir / "goal_achievement.png",
            fig_width=args.goal_width,
            fig_height=args.goal_height,
        )
        print(f"Saved: {out_dir / 'goal_achievement.png'}")
        did_plot = True
    else:
        print(f"Skip goal figure: file not found -> {goal_path}")

    if not did_plot:
        raise SystemExit("No input data found for judge or goal plots.")


if __name__ == "__main__":
    main()
