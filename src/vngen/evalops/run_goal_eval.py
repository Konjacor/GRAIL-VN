"""
Goal Achievement Evaluation Script (run_goal_eval.py).

Evaluates whether generated narratives successfully achieve the goals
specified in the Brief, following CoDi/CoSER methodology.

Scoring: 0 = unmet, 0.5 = partially achieved, 1 = fully achieved.

Usage::

    python -m vngen.evalops.run_goal_eval \\
        --briefs briefs/sample_briefs.json \\
        --scripts_dir evalops_results/scripts \\
        --groups mcts_full iterative_full baseline
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class GoalEvalResult:
    """Goal achievement result for a single Brief + group."""
    experiment_id: str = ""
    group: str = ""
    brief_id: str = ""
    goals: list[str] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)  # 0, 0.5, or 1.0 per goal
    avg_score: float = 0.0
    reasoning: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "group": self.group,
            "brief_id": self.brief_id,
            "goals": self.goals,
            "scores": self.scores,
            "avg_score": round(self.avg_score, 4),
        }


# ---------------------------------------------------------------------------
# Prompt Construction
# ---------------------------------------------------------------------------

def _build_goal_eval_prompt(
    script_text: str,
    goals: list[str],
    max_chars: int = 10000,
) -> tuple[str, str]:
    """Build system + user prompt for goal achievement evaluation."""
    system_prompt = (
        "You are an expert narrative analyst. You will be given a visual novel script "
        "and a list of narrative goals that the story was supposed to achieve. "
        "Your task is to evaluate whether each goal was achieved.\n\n"
        "Scoring:\n"
        "- 1.0 = Goal fully achieved\n"
        "- 0.5 = Goal partially achieved (mentioned but not fully developed)\n"
        "- 0.0 = Goal not achieved at all\n\n"
        "Respond in JSON format with a list of evaluations."
    )

    goals_str = "\n".join(f"{i+1}. {g}" for i, g in enumerate(goals))

    user_prompt = (
        f"## Narrative Goals\n{goals_str}\n\n"
        f"## Generated Script\n{script_text[:max_chars]}\n\n"
        "## Your Evaluation\n"
        "For each goal, provide a score (0, 0.5, or 1.0) and brief reasoning.\n"
        "Output JSON:\n"
        "{\n"
        '  "evaluations": [\n'
        '    {"goal_index": 1, "reasoning": "...", "score": 1.0},\n'
        '    {"goal_index": 2, "reasoning": "...", "score": 0.5}\n'
        "  ]\n"
        "}"
    )

    return system_prompt, user_prompt


# ---------------------------------------------------------------------------
# Core Evaluation
# ---------------------------------------------------------------------------

def evaluate_goal_achievement(
    evaluator,
    script_text: str,
    goals: list[str],
    experiment_id: str,
    group: str,
    brief_id: str,
    max_chars: int = 10000,
) -> GoalEvalResult:
    """Evaluate goal achievement for a single script."""
    result = GoalEvalResult(
        experiment_id=experiment_id,
        group=group,
        brief_id=brief_id,
        goals=goals,
    )

    if not goals:
        logger.warning("No goals defined for brief %s, skipping", brief_id)
        return result

    system_prompt, user_prompt = _build_goal_eval_prompt(
        script_text,
        goals,
        max_chars=max_chars,
    )

    try:
        from pydantic import BaseModel, Field

        class GoalScore(BaseModel):
            goal_index: int
            reasoning: str
            score: float

        class GoalEvalOutput(BaseModel):
            evaluations: list[GoalScore]

        output = evaluator.generate_structured(
            GoalEvalOutput, system_prompt, user_prompt,
            temperature=0.0,
            max_tokens=4096,  # Must be large enough for N goals * reasoning
        )

        result.scores = [0.0] * len(goals)
        result.reasoning = ["Not evaluated"] * len(goals)
        for eval_item in output.evaluations:
            idx = eval_item.goal_index - 1
            if idx < 0 or idx >= len(goals):
                logger.debug(
                    "Ignoring out-of-range goal_index=%s for %s/%s",
                    eval_item.goal_index, group, brief_id,
                )
                continue
            # Clamp and snap to the evaluation rubric {0, 0.5, 1}.
            clamped = max(0.0, min(1.0, eval_item.score))
            score = min((0.0, 0.5, 1.0), key=lambda candidate: abs(candidate - clamped))
            result.scores[idx] = score
            result.reasoning[idx] = eval_item.reasoning

        result.avg_score = sum(result.scores) / len(goals)

    except Exception as exc:
        logger.warning("Goal evaluation failed for %s/%s: %s", group, brief_id, exc)
        result.scores = [0.0] * len(goals)
        result.reasoning = [f"Error: {exc}"] * len(goals)
        result.avg_score = 0.0

    return result


def run_goal_evaluation(
    evaluator,
    briefs: list[dict],  # [{id, goals, ...}]
    group_scripts: dict[str, dict[str, str]],  # {group: {brief_id: script_text}}
    max_chars: int = 10000,
) -> list[GoalEvalResult]:
    """
    Run goal achievement evaluation across all groups and briefs.

    Args:
        evaluator: LLM agent with generate_structured() method.
        briefs: List of brief dicts (must contain 'id' and 'goals' fields).
        group_scripts: {group_name: {brief_id: script_text}}.

    Returns:
        List of GoalEvalResult.
    """
    all_results: list[GoalEvalResult] = []

    for group_name, scripts in group_scripts.items():
        logger.info("Evaluating goal achievement for group: %s", group_name)

        for brief in briefs:
            brief_id = brief["id"]
            goals = brief.get("goals", [])

            if brief_id not in scripts:
                logger.warning("No script found for %s/%s, skipping", group_name, brief_id)
                continue

            experiment_id = f"{group_name}_{brief_id}"
            result = evaluate_goal_achievement(
                evaluator=evaluator,
                script_text=scripts[brief_id],
                goals=goals,
                experiment_id=experiment_id,
                group=group_name,
                brief_id=brief_id,
                max_chars=max_chars,
            )
            all_results.append(result)

            logger.info(
                "  %s: avg_score=%.2f (%s)",
                brief_id, result.avg_score,
                "/".join(f"{s:.1f}" for s in result.scores),
            )

    return all_results


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_goal_results(
    results: list[GoalEvalResult],
    output_path: Path,
) -> None:
    """Export goal achievement results to JSON."""
    # Per-group summary
    groups: dict[str, list[float]] = {}
    for r in results:
        groups.setdefault(r.group, []).append(r.avg_score)

    summary = {
        "total_evaluations": len(results),
        "per_group_avg": {
            g: round(sum(scores) / len(scores), 4) if scores else 0.0
            for g, scores in groups.items()
        },
        "details": [r.to_dict() for r in results],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info("Goal achievement results exported: %s", output_path)


# ---------------------------------------------------------------------------
# CLI Entry
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from dotenv import load_dotenv

    project_root = Path(__file__).resolve().parents[3]
    load_dotenv(project_root / ".env", override=False)

    parser = argparse.ArgumentParser(description="Goal Achievement Evaluation")
    parser.add_argument(
        "--briefs", type=str,
        default=str(Path(__file__).parent / "briefs" / "all_briefs.json"),
        help="Brief JSON file path (must contain 'goals' field)",
    )
    parser.add_argument(
        "--scripts_dir", type=str,
        default=str(Path(__file__).parent / "experiment_results" / "ablation" / "scripts"),
        help="Directory containing compiled scripts",
    )
    parser.add_argument(
        "--groups", nargs="+",
        # default=["mcts_full", "iterative_full", "graph_only_iterative"], # text_memory_iterative no_graph_bulk
        default=["mcts_full", "text_memory_iterative", "no_graph_bulk"],
        help="Groups to evaluate",
    )
    parser.add_argument(
        "--evaluator",
        type=str,
        default="qwen",
        help="Evaluator LLM provider (should differ from generator)",
    )
    parser.add_argument(
        "--max_chars",
        type=int,
        default=80000000,
        help="Max characters from each script passed to the evaluator",
    )
    parser.add_argument(
        "--output", type=str,
        default=str(Path(__file__).parent / "experiment_results" / "goal" / "goal_achievement.json"),
        help="Output JSON path",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = output_path.parent / "run_goal_eval.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
    )

    # Load briefs
    with open(args.briefs, "r", encoding="utf-8") as f:
        briefs = json.load(f)

    # Load scripts for each group
    from vngen.evalops.run_judge_eval import load_scripts_from_dir
    scripts_dir = Path(args.scripts_dir)
    group_scripts = {}
    for group in args.groups:
        scripts = load_scripts_from_dir(scripts_dir, group)
        if scripts:
            group_scripts[group] = scripts
        else:
            logger.warning("No scripts found for group: %s", group)

    if not group_scripts:
        logger.error("No scripts loaded. Run ablation experiments first.")
        exit(1)

    # Build evaluator
    import os
    os.environ["LLM_PROVIDER"] = args.evaluator
    from vngen.config.settings import get_settings
    get_settings.cache_clear()

    from vngen.agents.base_agent import BaseAgent
    from vngen.llm.factory import build_provider
    evaluator_provider = build_provider()
    evaluator = BaseAgent(provider=evaluator_provider)

    # Run evaluation
    results = run_goal_evaluation(
        evaluator,
        briefs,
        group_scripts,
        max_chars=args.max_chars,
    )

    # Export
    export_goal_results(results, Path(args.output))

    # Print summary
    groups_avgs: dict[str, list[float]] = {}
    for r in results:
        groups_avgs.setdefault(r.group, []).append(r.avg_score)

    print(f"\n{'='*50}")
    print("Goal Achievement Summary")
    print(f"{'='*50}")
    for group, scores in groups_avgs.items():
        avg = sum(scores) / len(scores) if scores else 0
        print(f"  {group:25s} | Avg Goal Achievement: {avg*100:.1f}%")
    print(f"{'='*50}")
