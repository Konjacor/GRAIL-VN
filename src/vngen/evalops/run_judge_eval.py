"""
LLM-as-Judge Pairwise Evaluation Script (run_judge_eval.py).

Implements the AB/BA dual testing protocol for AIIDE 2026 paper,
comparing VNGen Full vs Baseline generated stories using an LLM evaluator.

Evaluation dimensions:
    - Plot: Story structure coherence and causal logic
    - Character Fidelity: Character consistency across scenes
    - State Consistency: State coherence across branches (VNGen original)
    - Narrative Coherence: Scene transitions and setup/payoff continuity
    - Branch Quality: Branch condition reasonableness (VNGen original)
    - Overall: Comprehensive preference

Usage::

    # Compare mcts_full vs baseline with length-normalized digests
    python -m vngen.evalops.run_judge_eval \\
        --group_a mcts_full --group_b baseline \\
        --scripts_dir evalops_results/scripts

    # Use full formatted scripts instead of digests
    python -m vngen.evalops.run_judge_eval \\
        --group_a mcts_full --group_b baseline \\
        --script_mode full \\
        --max_chars 80000000

    # Use a specific evaluator model
    python -m vngen.evalops.run_judge_eval \\
        --group_a mcts_full --group_b baseline \\
        --evaluator gemini
"""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Evaluation Dimensions
# ---------------------------------------------------------------------------

EVAL_DIMENSIONS = [
    "plot",
    "character_fidelity",
    "state_consistency",
    "narrative_coherence",
    "branch_quality",
    "overall",
]

DIMENSION_DESCRIPTIONS = {
    "plot": (
        "Plot: Does the story have a coherent structure with purposeful events "
        "and no logical inconsistencies? Are events causally connected?"
    ),
    "character_fidelity": (
        "Character Fidelity: Do the characters behave consistently with their "
        "established profiles? Do they speak and act in ways that match their "
        "personality, flaws, and relationships across all scenes?"
    ),
    "state_consistency": (
        "State Consistency: Are character states (affection, inventory, emotions, "
        "relationship stages) maintained consistently throughout the story and "
        "across different branches? Are there any state contradictions?"
    ),
    "narrative_coherence": (
        "Narrative Coherence: Do scenes transition naturally? Are earlier setup, "
        "character motivations, and narrative events followed through later? Does "
        "the script avoid abrupt jumps or unexplained changes between scenes?"
    ),
    "branch_quality": (
        "Branch Quality: Are the branching conditions reasonable and well-motivated? "
        "Do different narrative paths offer meaningfully distinct experiences? "
        "Are branch transitions smooth and logical?"
    ),
    "overall": (
        "Overall: Considering all aspects above, which story is overall preferred "
        "as a visual novel script?"
    ),
}

# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class PairwiseResult:
    """Result of a single pairwise comparison (one Brief, one dimension)."""
    brief_id: str = ""
    dimension: str = ""
    order: str = ""  # "AB" or "BA"
    winner: str = ""  # "A", "B", or "draw"
    reasoning: str = ""


@dataclass
class ComparisonSummary:
    """Aggregated comparison results across all Briefs."""
    group_a: str = ""
    group_b: str = ""
    total_briefs: int = 0
    per_dimension: dict[str, dict[str, int]] = field(default_factory=dict)
    # per_dimension[dim] = {"win": N, "draw": N, "lose": N}

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_a": self.group_a,
            "group_b": self.group_b,
            "total_briefs": self.total_briefs,
            "per_dimension": self.per_dimension,
        }


# ---------------------------------------------------------------------------
# Prompt Construction
# ---------------------------------------------------------------------------

def _build_judge_prompt(
    story_a: str,
    story_b: str,
    dimension: str,
    max_chars: int = 8000,
) -> tuple[str, str]:
    """Build system + user prompt for LLM-as-Judge evaluation."""
    system_prompt = (
        "You are an expert narrative critic and judge. You will be presented with "
        "two visual novel scripts (Story A and Story B) generated from the same "
        "creative brief. Your task is to compare them on a specific quality dimension "
        "and determine which one is better.\n\n"
        "Rules:\n"
        "1. Be objective and fair. Focus only on the specified dimension.\n"
        "2. If both stories are equally good (or bad) on this dimension, say 'draw'.\n"
        "3. Respond in JSON format with 'reasoning' first, then 'winner' ('A', 'B', or 'draw').\n"
        "4. Your reasoning should be concise (1-2 sentences).\n"
        "5. CRITICAL DEBIASING RULE: Do NOT favor a story simply because it is longer or has more scenes. "
        "Evaluate strictly based on narrative density, coherence, and the quality of the content. "
        "A concise, well-structured story is vastly superior to a long, incoherent, or bloated one."
    )

    dim_desc = DIMENSION_DESCRIPTIONS.get(dimension, dimension)

    user_prompt = (
        f"## Evaluation Dimension\n{dim_desc}\n\n"
        f"## Story A\n{story_a[:max_chars]}\n\n"  # Truncate to avoid token limits
        f"## Story B\n{story_b[:max_chars]}\n\n"
        "## Your Judgment\n"
        "Please compare Story A and Story B on the dimension above.\n"
        "Output JSON: {\"reasoning\": \"...\", \"winner\": \"A\" or \"B\" or \"draw\"}"
    )

    return system_prompt, user_prompt


# ---------------------------------------------------------------------------
# Core Evaluation Logic
# ---------------------------------------------------------------------------

def _evaluate_pair_single_order(
    evaluator,
    story_a: str,
    story_b: str,
    dimension: str,
    brief_id: str,
    order: str,
    max_chars: int = 8000,
) -> PairwiseResult:
    """Evaluate a single pair in a single order (AB or BA)."""
    if order == "BA":
        actual_a, actual_b = story_b, story_a
    else:
        actual_a, actual_b = story_a, story_b

    system_prompt, user_prompt = _build_judge_prompt(
        actual_a,
        actual_b,
        dimension,
        max_chars=max_chars,
    )

    try:
        from pydantic import BaseModel, Field

        class JudgeOutput(BaseModel):
            reasoning: str = Field(description="Brief reasoning")
            winner: str = Field(description="'A', 'B', or 'draw'")

        result = evaluator.generate_structured(
            JudgeOutput, system_prompt, user_prompt,
            temperature=0.0,
            max_tokens=4096,
        )

        # Remap winner if order was reversed
        winner = result.winner.strip().upper()
        if order == "BA":
            if winner == "A":
                winner = "B"
            elif winner == "B":
                winner = "A"
            # DRAW stays as DRAW — no swap needed

        # Normalize: only "A" and "B" are valid winners; everything else is draw
        if winner not in ("A", "B"):
            winner_normalized = "draw"
        else:
            winner_normalized = winner.lower()  # "a" or "b"

        return PairwiseResult(
            brief_id=brief_id,
            dimension=dimension,
            order=order,
            winner=winner_normalized,
            reasoning=result.reasoning,
        )

    except Exception as exc:
        logger.warning("Judge evaluation failed for %s/%s: %s", brief_id, dimension, exc)
        return PairwiseResult(
            brief_id=brief_id,
            dimension=dimension,
            order=order,
            winner="draw",
            reasoning=f"Evaluation error: {exc}",
        )


def evaluate_pair_ab_ba(
    evaluator,
    story_a: str,
    story_b: str,
    dimension: str,
    brief_id: str,
    max_chars: int = 8000,
) -> str:
    """
    Evaluate a pair with AB/BA protocol. Returns final verdict: 'win', 'draw', 'lose'.

    - 'win': Story A wins in both orders
    - 'lose': Story B wins in both orders
    - 'draw': Disagreement or both say draw
    """
    result_ab = _evaluate_pair_single_order(
        evaluator, story_a, story_b, dimension, brief_id, "AB", max_chars=max_chars
    )
    result_ba = _evaluate_pair_single_order(
        evaluator, story_a, story_b, dimension, brief_id, "BA", max_chars=max_chars
    )

    # Resolve: both must agree for a definitive win/lose
    if result_ab.winner == "a" and result_ba.winner == "a":
        return "win"
    elif result_ab.winner == "b" and result_ba.winner == "b":
        return "lose"
    else:
        return "draw"


def _evaluate_brief_dimension_worker(
    brief_id: str,
    dimension: str,
    story_a: str,
    story_b: str,
    evaluator_name: str,
    max_chars: int,
) -> tuple[str, str, str]:
    """Evaluate one (brief, dimension) task. Returns (brief_id, dimension, verdict)."""
    from vngen.agents.base_agent import BaseAgent
    from vngen.llm.factory import build_provider

    evaluator = BaseAgent(provider=build_provider(evaluator_name))
    verdict = evaluate_pair_ab_ba(
        evaluator=evaluator,
        story_a=story_a,
        story_b=story_b,
        dimension=dimension,
        brief_id=brief_id,
        max_chars=max_chars,
    )
    return brief_id, dimension, verdict


def run_pairwise_comparison(
    evaluator,
    group_a_scripts: dict[str, str],  # {brief_id: script_text}
    group_b_scripts: dict[str, str],
    group_a_name: str = "mcts_full",
    group_b_name: str = "baseline",
    dimensions: list[str] | None = None,
    max_chars: int = 8000,
    workers: int = 1,
    evaluator_name: str = "qwen",
) -> ComparisonSummary:
    """
    Run full pairwise comparison across all Briefs and dimensions.

    Args:
        evaluator: LLM agent instance with generate_structured() method.
        group_a_scripts: {brief_id: compiled_script_json_text} for group A.
        group_b_scripts: {brief_id: compiled_script_json_text} for group B.
        group_a_name: Name of group A (for display).
        group_b_name: Name of group B (for display).
        dimensions: Evaluation dimensions. None = all.

    Returns:
        ComparisonSummary with win/draw/lose counts per dimension.
    """
    dims = dimensions or EVAL_DIMENSIONS
    common_briefs = sorted(set(group_a_scripts.keys()) & set(group_b_scripts.keys()))

    if not common_briefs:
        logger.warning("No common brief IDs between the two groups!")
        return ComparisonSummary(
            group_a=group_a_name,
            group_b=group_b_name,
        )

    logger.info(
        "Starting pairwise comparison: %s vs %s (%d briefs, %d dimensions)",
        group_a_name, group_b_name, len(common_briefs), len(dims),
    )

    summary = ComparisonSummary(
        group_a=group_a_name,
        group_b=group_b_name,
        total_briefs=len(common_briefs),
        per_dimension={dim: {"win": 0, "draw": 0, "lose": 0} for dim in dims},
    )

    tasks = [
        (brief_id, dim, group_a_scripts[brief_id], group_b_scripts[brief_id])
        for brief_id in common_briefs
        for dim in dims
    ]

    if workers <= 1:
        for index, (brief_id, dim, story_a, story_b) in enumerate(tasks, 1):
            logger.info("[%d/%d] Evaluating %s / %s", index, len(tasks), brief_id, dim)
            verdict = evaluate_pair_ab_ba(
                evaluator=evaluator,
                story_a=story_a,
                story_b=story_b,
                dimension=dim,
                brief_id=brief_id,
                max_chars=max_chars,
            )
            summary.per_dimension[dim][verdict] += 1
            logger.info("  %s / %s: %s", brief_id, dim, verdict)
        return summary

    logger.info("Running %d judge tasks with %d workers", len(tasks), workers)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_task = {
            executor.submit(
                _evaluate_brief_dimension_worker,
                brief_id,
                dim,
                story_a,
                story_b,
                evaluator_name,
                max_chars,
            ): (brief_id, dim)
            for brief_id, dim, story_a, story_b in tasks
        }

        completed = 0
        for future in as_completed(future_to_task):
            brief_id, dim = future_to_task[future]
            completed += 1
            try:
                _, _, verdict = future.result()
            except Exception as exc:
                logger.warning("Judge task failed for %s/%s: %s", brief_id, dim, exc)
                verdict = "draw"
            summary.per_dimension[dim][verdict] += 1
            logger.info("[%d/%d] %s / %s: %s", completed, len(tasks), brief_id, dim, verdict)

    return summary


# ---------------------------------------------------------------------------
# Script Formatting & Loading
# ---------------------------------------------------------------------------

def _sample_beats(beats: list[dict[str, Any]], max_beats: int = 3) -> list[dict[str, Any]]:
    """Return a small, position-balanced beat sample from one scene."""
    if len(beats) <= max_beats:
        return beats
    if max_beats <= 1:
        return [beats[0]]
    if max_beats == 2:
        return [beats[0], beats[-1]]
    return [beats[0], beats[len(beats) // 2], beats[-1]]


def _format_full_script_for_eval(data: dict[str, Any]) -> str:
    """Convert parsed JSON script into readable screenplay text."""
    lines = []

    meta = data.get("metadata", {})
    if meta:
        lines.append("=== SCRIPT METADATA ===")
        lines.append(f"Theme: {meta.get('theme', '')}")
        lines.append(f"Goal: {meta.get('goal', '')}")
        lines.append(f"Worldview: {meta.get('worldview', '')}")
        lines.append(f"Core Rules: {meta.get('core_rules', '')}\n")

    for chapter in data.get("chapters", []):
        lines.append(f"=== CHAPTER: {chapter.get('id', '')} ===")
        lines.append(f"Summary: {chapter.get('summary', '')}\n")
        for scene in chapter.get("scenes", []):
            lines.append(f"--- SCENE: {scene.get('id', '')} ---")
            lines.append(f"Background: {scene.get('background', '')}")
            lines.append(f"Scene Summary: {scene.get('scene_summary', '')}")
            lines.append(f"Event Summary: {scene.get('event_summary', '')}")
            lines.append("Dialogues & Actions:")
            for beat in scene.get("beats", []):
                speaker = beat.get("speaker", "None")
                text = beat.get("text", "")
                action = beat.get("action", "")
                lines.append(f"  [{speaker}]: {text} *(Action: {action})*")

            transitions = scene.get("transitions", [])
            if transitions:
                lines.append("Branches / Transitions:")
                for transition in transitions:
                    cond = transition.get("condition") or "Automatic"
                    lines.append(
                        f"  -> Leads to [{transition.get('to_scene_id')}] (Condition: {cond})"
                    )
            lines.append("")
    return "\n".join(lines)


def _format_digest_script_for_eval(data: dict[str, Any]) -> str:
    """
    Convert parsed JSON script into a length-controlled evaluation digest.

    The digest keeps global structure, scene summaries, all branch conditions, and a
    small position-balanced dialogue/action sample per scene. This avoids rewarding
    a method simply because it produced many more beats while preserving the signals
    needed by the judge.
    """
    chapters = data.get("chapters", [])
    scenes = [scene for chapter in chapters for scene in chapter.get("scenes", [])]
    beats = [beat for scene in scenes for beat in scene.get("beats", [])]
    transitions = [
        transition
        for scene in scenes
        for transition in scene.get("transitions", [])
    ]

    lines = [
        "=== LENGTH-NORMALIZED EVALUATION DIGEST ===",
        "Note: This digest summarizes the full generated script with the same extraction",
        "policy for both systems: metadata, chapter/scene summaries, all transitions,",
        "and a small first/middle/last sample of dialogue/action beats per scene.",
        f"Source Stats: chapters={len(chapters)}, scenes={len(scenes)}, beats={len(beats)}, "
        f"transitions={len(transitions)}",
        "",
    ]

    meta = data.get("metadata", {})
    if meta:
        lines.append("=== SCRIPT METADATA ===")
        for key in ("theme", "goal", "worldview", "core_rules"):
            value = meta.get(key)
            if value:
                lines.append(f"{key.replace('_', ' ').title()}: {value}")
        lines.append("")

    for chapter in chapters:
        lines.append(f"=== CHAPTER: {chapter.get('id', '')} ===")
        summary = chapter.get("summary")
        if summary:
            lines.append(f"Chapter Summary: {summary}")

        for scene in chapter.get("scenes", []):
            lines.append(f"--- SCENE: {scene.get('id', '')} ---")
            background = scene.get("background")
            if background:
                lines.append(f"Background: {background}")
            scene_summary = scene.get("scene_summary")
            if scene_summary:
                lines.append(f"Scene Summary: {scene_summary}")
            event_summary = scene.get("event_summary")
            if event_summary:
                lines.append(f"Event Summary: {event_summary}")

            scene_beats = scene.get("beats", [])
            if scene_beats:
                lines.append(
                    f"Dialogue/Action Sample ({min(len(scene_beats), 3)} of {len(scene_beats)} beats):"
                )
                for beat in _sample_beats(scene_beats):
                    speaker = beat.get("speaker", "None")
                    text = beat.get("text", "")
                    action = beat.get("action", "")
                    lines.append(f"  [{speaker}]: {text} *(Action: {action})*")

            scene_transitions = scene.get("transitions", [])
            if scene_transitions:
                lines.append("Branches / Transitions:")
                for transition in scene_transitions:
                    cond = transition.get("condition") or "Automatic"
                    lines.append(
                        f"  -> Leads to [{transition.get('to_scene_id')}] (Condition: {cond})"
                    )
            lines.append("")
    return "\n".join(lines)


def format_script_for_eval(script_json_str: str, script_mode: str = "digest") -> str:
    """Convert raw JSON script into judge input text."""
    try:
        data = json.loads(script_json_str)
        if script_mode == "full":
            return _format_full_script_for_eval(data)
        if script_mode == "digest":
            return _format_digest_script_for_eval(data)
        raise ValueError(f"Unsupported script_mode: {script_mode}")
    except Exception as exc:
        logger.warning("Failed to format script, falling back to raw JSON: %s", exc)
        return script_json_str

# ---------------------------------------------------------------------------
# Script Loading

def load_scripts_from_dir(
    scripts_dir: Path,
    group_name: str,
    script_mode: str = "digest",
) -> dict[str, str]:
    """Load compiled scripts from experiment results directory."""
    group_dir = scripts_dir / group_name
    if not group_dir.exists():
        logger.warning("Scripts directory not found: %s", group_dir)
        return {}

    scripts = {}
    for script_file in sorted(group_dir.glob("*.json")):
        # Extract brief_id from filename (e.g., "mcts_full_campus_01.json" -> "campus_01")
        raw_name = script_file.stem
        # Remove group prefix if present
        if raw_name.startswith(group_name + "_"):
            brief_id = raw_name[len(group_name) + 1:]
        else:
            brief_id = raw_name

        with script_file.open("r", encoding="utf-8") as f:
            raw_text = f.read()
            scripts[brief_id] = format_script_for_eval(raw_text, script_mode=script_mode)

    logger.info("Loaded %d scripts from %s (%s mode)", len(scripts), group_dir, script_mode)
    return scripts


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_comparison_results(
    summary: ComparisonSummary,
    output_path: Path,
) -> None:
    """Export comparison results to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary.to_dict(), f, ensure_ascii=False, indent=2)
    logger.info("Comparison results exported: %s", output_path)


# ---------------------------------------------------------------------------
# CLI Entry
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from dotenv import load_dotenv

    project_root = Path(__file__).resolve().parents[3]
    load_dotenv(project_root / ".env", override=False)

    parser = argparse.ArgumentParser(description="LLM-as-Judge Pairwise Evaluation")
    parser.add_argument("--group_a", type=str, default="mcts_full", help="Group A name")
    parser.add_argument("--group_b", type=str, default="baseline", help="Group B name")
    parser.add_argument(
        "--scripts_dir",
        type=str,
        default=str(Path(__file__).parent / "experiment_results" / "ablation" / "scripts"),
        help="Directory containing compiled scripts",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).parent / "experiment_results" / "judge" / "judge_comparison.json"),
        help="Output JSON path",
    )
    parser.add_argument(
        "--evaluator",
        type=str,
        default="qwen",
        help="Evaluator LLM provider (should differ from generator)",
    )
    parser.add_argument(
        "--script_mode",
        choices=("digest", "full"),
        default="digest",
        help=(
            "How to format scripts before judging: 'digest' uses a length-normalized "
            "summary with sampled beats; 'full' includes the full formatted script."
        ),
    )
    parser.add_argument(
        "--max_chars",
        type=int,
        default=12000,
        help="Max characters from each formatted script passed to the evaluator",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=20,
        help="Number of concurrent judge tasks. Use 1 for serial evaluation.",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = output_path.parent / "run_judge_eval.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
    )

    scripts_dir = Path(args.scripts_dir)

    # Load scripts
    group_a_scripts = load_scripts_from_dir(scripts_dir, args.group_a, args.script_mode)
    group_b_scripts = load_scripts_from_dir(scripts_dir, args.group_b, args.script_mode)

    if not group_a_scripts or not group_b_scripts:
        logger.error("Cannot load scripts. Run ablation experiments first.")
        exit(1)

    # Build evaluator agent
    from vngen.agents.base_agent import BaseAgent
    from vngen.llm.factory import build_provider

    # Override provider for evaluator
    import os
    os.environ["LLM_PROVIDER"] = args.evaluator
    from vngen.config.settings import get_settings
    get_settings.cache_clear()

    evaluator_provider = build_provider()
    evaluator = BaseAgent(provider=evaluator_provider)

    # Run comparison
    comparison = run_pairwise_comparison(
        evaluator=evaluator,
        group_a_scripts=group_a_scripts,
        group_b_scripts=group_b_scripts,
        group_a_name=args.group_a,
        group_b_name=args.group_b,
        max_chars=args.max_chars,
        workers=max(1, args.workers),
        evaluator_name=args.evaluator,
    )

    # Export
    export_comparison_results(comparison, Path(args.output))

    # Print summary
    print(f"\n{'='*60}")
    print(f"Comparison: {args.group_a} vs {args.group_b}")
    print(f"Total Briefs: {comparison.total_briefs}")
    print(f"{'='*60}")
    for dim, counts in comparison.per_dimension.items():
        total = sum(counts.values())
        win_pct = counts['win'] / total * 100 if total > 0 else 0
        draw_pct = counts['draw'] / total * 100 if total > 0 else 0
        lose_pct = counts['lose'] / total * 100 if total > 0 else 0
        print(f"  {dim:25s} | Win: {win_pct:5.1f}% | Draw: {draw_pct:5.1f}% | Lose: {lose_pct:5.1f}%")
    print(f"{'='*60}")
