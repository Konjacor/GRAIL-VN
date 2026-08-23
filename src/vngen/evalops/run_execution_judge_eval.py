"""
Execution-aware VN artifact evaluation script.

This evaluator complements reader-facing pairwise Judge evaluation. It asks an
external LLM to inspect each generated script as a branching visual-novel runtime
artifact and report concrete flaws, rather than choosing the more entertaining
story.

Usage::

    python -m vngen.evalops.run_execution_judge_eval \
        --groups mcts_full text_memory_iterative graph_only_iterative \
        --evaluator qwen
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


DIMENSIONS = [
    "branch_executability",
    "state_traceability",
    "scene_topology_clarity",
    "runtime_artifact_usability",
]

TRUNCATION_FALSE_POSITIVE_MARKERS = (
    "not defined in the provided runtime view",
    "not shown in the runtime view",
    "not shown in view",
    "not visible in the view",
    "not included in the view",
    "undefined transition target",
    "undefined scene target",
    "missing target scene",
)


DIMENSION_DESCRIPTIONS = {
    "branch_executability": (
        "Branch Executability: branch conditions should be explicit, understandable, "
        "and usable as runtime transitions in a visual novel. The target scene should "
        "match the stated condition, and player-choice consequences should be clear."
    ),
    "state_traceability": (
        "State Traceability: character knowledge, emotions, relationships, items, and "
        "intentions should change in ways that are traceable to prior scenes or beats. "
        "Flag cases where a character suddenly knows, owns, feels, or decides something "
        "without adequate narrative support."
    ),
    "scene_topology_clarity": (
        "Scene Topology Clarity: scene-to-scene flow should be clear enough to support "
        "a branching VN graph. Flag abrupt jumps, unclear endings, unreachable-feeling "
        "scenes, contradictory scene summaries, or transitions that do not match scene content."
    ),
    "runtime_artifact_usability": (
        "Runtime Artifact Usability: the script should be maintainable as an executable "
        "branching VN artifact. It should expose enough structural signals for downstream "
        "systems or authors to continue generation, evaluate branches, and track story state."
    ),
}


@dataclass
class RuntimeViewStats:
    scene_count: int = 0
    beat_count: int = 0
    transition_count: int = 0
    branch_transition_count: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "scene_count": self.scene_count,
            "beat_count": self.beat_count,
            "transition_count": self.transition_count,
            "branch_transition_count": self.branch_transition_count,
        }


@dataclass
class ExecutionJudgeResult:
    group: str = ""
    brief_id: str = ""
    runtime_view_chars: int = 0
    runtime_view_stats: RuntimeViewStats = field(default_factory=RuntimeViewStats)
    flaw_counts: dict[str, int] = field(default_factory=dict)
    severe_flaw_counts: dict[str, int] = field(default_factory=dict)
    severity_sums: dict[str, int] = field(default_factory=dict)
    flaws: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "group": self.group,
            "brief_id": self.brief_id,
            "runtime_view_chars": self.runtime_view_chars,
            "runtime_view_stats": self.runtime_view_stats.to_dict(),
            "flaw_counts": self.flaw_counts,
            "severe_flaw_counts": self.severe_flaw_counts,
            "severity_sums": self.severity_sums,
            "flaws": self.flaws,
            "error": self.error,
        }


def _safe_str(value: Any, limit: int | None = None) -> str:
    text = "" if value is None else str(value).strip()
    if limit is not None and len(text) > limit:
        return text[:limit].rstrip() + "..."
    return text


def _is_truncation_false_positive(flaw: dict[str, Any]) -> bool:
    text = " ".join(
        _safe_str(flaw.get(key)).lower()
        for key in ("instance", "type")
        if flaw.get(key) is not None
    )
    return any(marker in text for marker in TRUNCATION_FALSE_POSITIVE_MARKERS)


def build_runtime_eval_view(
    script_json_str: str,
    max_scenes: int = 8,
    max_beats_per_scene: int = 3,
    max_text_chars_per_beat: int = 220,
) -> tuple[str, RuntimeViewStats]:
    """Build a compact, deterministic runtime-oriented script view."""
    data = json.loads(script_json_str)
    lines: list[str] = []

    metadata = data.get("metadata", {}) or {}
    lines.append("=== CREATIVE / WORLD CONTEXT ===")
    for key in ("theme", "goal", "worldview", "core_rules", "tone"):
        if metadata.get(key):
            lines.append(f"{key}: {_safe_str(metadata.get(key), 900)}")

    stats = RuntimeViewStats()
    scene_count = 0

    lines.append("\n=== RUNTIME SCRIPT VIEW ===")
    for chapter in data.get("chapters", []) or []:
        if scene_count >= max_scenes:
            break
        chapter_id = _safe_str(chapter.get("id"))
        lines.append(f"\n## Chapter {chapter_id}")
        if chapter.get("summary"):
            lines.append(f"chapter_summary: {_safe_str(chapter.get('summary'), 900)}")

        for scene in chapter.get("scenes", []) or []:
            if scene_count >= max_scenes:
                break
            scene_count += 1
            stats.scene_count += 1
            scene_id = _safe_str(scene.get("id"))

            lines.append(f"\n### Scene {scene_id}")
            lines.append(f"branch_status: {_safe_str(scene.get('branch_status'))}")
            lines.append(f"is_ending: {scene.get('is_ending', False)}")
            if scene.get("ending_type"):
                lines.append(f"ending_type: {_safe_str(scene.get('ending_type'))}")
            if scene.get("background"):
                lines.append(f"background: {_safe_str(scene.get('background'), 500)}")
            if scene.get("event_summary"):
                lines.append(f"event_summary: {_safe_str(scene.get('event_summary'), 700)}")
            if scene.get("scene_summary"):
                lines.append(f"scene_summary: {_safe_str(scene.get('scene_summary'), 700)}")

            beats = scene.get("beats", []) or []
            visible_beats = beats[:max_beats_per_scene]
            stats.beat_count += len(visible_beats)
            lines.append("beats:")
            for beat in visible_beats:
                beat_id = _safe_str(beat.get("id") or beat.get("beat_id"))
                speaker = _safe_str(beat.get("speaker"))
                text = _safe_str(beat.get("text"), max_text_chars_per_beat)
                action = _safe_str(beat.get("action"), max_text_chars_per_beat)
                expression = _safe_str(beat.get("expression"))
                lines.append(f"- {beat_id} | speaker={speaker} | expression={expression}")
                if text:
                    lines.append(f"  text: {text}")
                if action:
                    lines.append(f"  action: {action}")
                state_changes = beat.get("state_transitions") or beat.get("expected_state_changes") or []
                if state_changes:
                    lines.append(f"  declared_state_changes: {_safe_str(state_changes, 500)}")
            if len(beats) > max_beats_per_scene:
                lines.append(f"- ... {len(beats) - max_beats_per_scene} additional beats omitted")

            transitions = scene.get("transitions", []) or []
            stats.transition_count += len(transitions)
            stats.branch_transition_count += sum(
                1 for transition in transitions
                if _safe_str(transition.get("type")).upper() == "BRANCH"
            )
            lines.append("outgoing_transitions:")
            if not transitions:
                lines.append("- none")
            for transition in transitions:
                condition_parts = []
                for key in (
                    "condition",
                    "condition_field",
                    "condition_op",
                    "condition_value",
                    "condition_character",
                ):
                    if transition.get(key) not in (None, ""):
                        condition_parts.append(f"{key}: {_safe_str(transition.get(key), 240)}")
                condition_text = "; ".join(condition_parts) if condition_parts else "condition: none"
                lines.append(
                    f"- type: {_safe_str(transition.get('type'))} -> "
                    f"{_safe_str(transition.get('to_scene_id'))} | {condition_text}"
                )

    lines.append("\n=== OMITTED CONTENT NOTE ===")
    lines.append(
        f"This view includes the first {scene_count} scenes in compiled order, "
        f"with up to {max_beats_per_scene} beats per scene. Evaluate only visible "
        "runtime-artifact evidence; do not infer hidden graph state."
    )
    return "\n".join(lines), stats


def _build_execution_judge_prompt(runtime_view: str) -> tuple[str, str]:
    dimension_text = "\n".join(
        f"- {name}: {desc}" for name, desc in DIMENSION_DESCRIPTIONS.items()
    )
    system_prompt = (
        "You are evaluating generated visual novel scripts as executable branching "
        "runtime artifacts, not as literary prose. Identify concrete flaws in the "
        "provided script view.\n\n"
        "Important rules:\n"
        "1. Do not reward a script for being longer, more literary, or more entertaining.\n"
        "2. A fluent story can still have severe runtime-artifact flaws if branches, "
        "state changes, or scene topology are not explicit enough to support execution.\n"
        "3. Do not prefer a script because it uses graph, schema, state-machine, or "
        "formal terminology. Evaluate only the visible script evidence.\n"
        "4. Do NOT report flaws caused only by the runtime view being truncated. If a target "
        "scene or beat is not shown in the view, treat it as out of scope, not as a flaw.\n"
        "5. Do NOT report JSON syntax or formatting errors for the runtime view, because the "
        "view is a textual rendering rather than raw JSON.\n"
        "6. Multiple ending scenes are allowed in branching VN scripts. Only flag ending scenes "
        "when a scene is simultaneously marked as an ending and still appears to require further "
        "runtime continuation in the visible view.\n"
        "7. Do NOT treat mixed Chinese/English text as a flaw unless it directly makes a branch, "
        "state update, or scene transition impossible to interpret.\n"
        "8. Report only concrete, script-level flaws. If no concrete flaw is visible for a "
        "dimension, return an empty flaw list for that dimension.\n"
        "9. Severity is 1 (minor), 2 (small), 3 (moderate), 4 (serious), 5 (severe)."
    )
    user_prompt = (
        "## Evaluation Dimensions\n"
        f"{dimension_text}\n\n"
        "## Evidence Requirement\n"
        "Each flaw must cite a concrete visible scene id, beat id, transition target, or quoted phrase from the runtime view. "
        "Do not report vague issues such as 'could be clearer' without visible evidence.\n\n"
        "## Output JSON Format\n"
        "Return JSON exactly in this shape:\n"
        "{\n"
        '  "branch_executability": {"flaws": [{"instance": "...", "type": "...", "severity": 3}]},\n'
        '  "state_traceability": {"flaws": []},\n'
        '  "scene_topology_clarity": {"flaws": []},\n'
        '  "runtime_artifact_usability": {"flaws": []}\n'
        "}\n\n"
        "## Script Runtime View\n"
        f"{runtime_view}\n\n"
        "## Your Flaw Analysis\n"
    )
    return system_prompt, user_prompt


def evaluate_runtime_artifact(
    evaluator,
    runtime_view: str,
    runtime_view_stats: RuntimeViewStats,
    group: str,
    brief_id: str,
    max_tokens: int = 8192,
) -> ExecutionJudgeResult:
    result = ExecutionJudgeResult(
        group=group,
        brief_id=brief_id,
        runtime_view_chars=len(runtime_view),
        runtime_view_stats=runtime_view_stats,
        flaw_counts={dim: 0 for dim in DIMENSIONS},
        severe_flaw_counts={dim: 0 for dim in DIMENSIONS},
        severity_sums={dim: 0 for dim in DIMENSIONS},
        flaws={dim: [] for dim in DIMENSIONS},
    )

    system_prompt, user_prompt = _build_execution_judge_prompt(runtime_view)

    try:
        from pydantic import BaseModel, Field

        class RuntimeFlaw(BaseModel):
            instance: str = Field(description="Concrete evidence from the script view")
            type: str = Field(description="Short flaw type label")
            severity: int = Field(description="Integer severity from 1 to 5")

        class DimensionFlaws(BaseModel):
            flaws: list[RuntimeFlaw] = Field(default_factory=list)

        class ExecutionJudgeOutput(BaseModel):
            branch_executability: DimensionFlaws
            state_traceability: DimensionFlaws
            scene_topology_clarity: DimensionFlaws
            runtime_artifact_usability: DimensionFlaws

        output = evaluator.generate_structured(
            ExecutionJudgeOutput,
            system_prompt,
            user_prompt,
            temperature=0.0,
            max_tokens=max_tokens,
        )

        for dim in DIMENSIONS:
            dim_output = getattr(output, dim)
            normalized_flaws: list[dict[str, Any]] = []
            for flaw in dim_output.flaws:
                severity = max(1, min(5, int(flaw.severity)))
                flaw_dict = {
                    "instance": flaw.instance,
                    "type": flaw.type,
                    "severity": severity,
                }
                if not _is_truncation_false_positive(flaw_dict):
                    normalized_flaws.append(flaw_dict)
            result.flaws[dim] = normalized_flaws
            result.flaw_counts[dim] = len(normalized_flaws)
            result.severe_flaw_counts[dim] = sum(
                1 for flaw in normalized_flaws if int(flaw.get("severity", 0)) >= 4
            )
            result.severity_sums[dim] = sum(
                int(flaw.get("severity", 0)) for flaw in normalized_flaws
            )
    except Exception as exc:
        logger.warning("Execution-aware judge failed for %s/%s: %s", group, brief_id, exc)
        result.error = str(exc)

    return result


def load_runtime_views_from_dir(
    scripts_dir: Path,
    group_name: str,
    max_scenes: int,
    max_beats_per_scene: int,
    max_view_chars: int,
    max_scripts: int = 0,
) -> dict[str, tuple[str, RuntimeViewStats]]:
    group_dir = scripts_dir / group_name
    if not group_dir.exists():
        logger.warning("Scripts directory not found: %s", group_dir)
        return {}

    views: dict[str, tuple[str, RuntimeViewStats]] = {}
    for index, script_file in enumerate(sorted(group_dir.glob("*.json")), start=1):
        if max_scripts and index > max_scripts:
            break
        raw_name = script_file.stem
        if raw_name.startswith(group_name + "_"):
            brief_id = raw_name[len(group_name) + 1:]
        else:
            brief_id = raw_name

        try:
            raw_text = script_file.read_text(encoding="utf-8")
            view, stats = build_runtime_eval_view(
                raw_text,
                max_scenes=max_scenes,
                max_beats_per_scene=max_beats_per_scene,
            )
            if len(view) > max_view_chars:
                view = view[:max_view_chars].rstrip() + "\n\n[Runtime view truncated by max_view_chars.]"
            views[brief_id] = (view, stats)
        except Exception as exc:
            logger.warning("Failed to build runtime view for %s: %s", script_file, exc)

    logger.info("Loaded %d runtime views from %s", len(views), group_dir)
    return views


def summarize_results(results: list[ExecutionJudgeResult]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for group in sorted({r.group for r in results}):
        rows_all = [r for r in results if r.group == group]
        rows = [r for r in rows_all if not r.error]
        n = len(rows)
        if not rows_all:
            continue
        total_scenes = sum(r.runtime_view_stats.scene_count for r in rows)
        total_beats = sum(r.runtime_view_stats.beat_count for r in rows)
        total_transitions = sum(r.runtime_view_stats.transition_count for r in rows)
        total_branch_transitions = sum(r.runtime_view_stats.branch_transition_count for r in rows)
        group_summary: dict[str, Any] = {
            "run_count": len(rows_all),
            "evaluated_count": n,
            "error_count": len(rows_all) - n,
            "avg_runtime_view_chars": round(sum(r.runtime_view_chars for r in rows) / n, 2) if n > 0 else None,
            "avg_visible_scenes": round(total_scenes / n, 4) if n > 0 else None,
            "avg_visible_beats": round(total_beats / n, 4) if n > 0 else None,
            "avg_visible_transitions": round(total_transitions / n, 4) if n > 0 else None,
            "avg_visible_branch_transitions": round(total_branch_transitions / n, 4) if n > 0 else None,
            "total_visible_scenes": total_scenes,
            "total_visible_beats": total_beats,
            "total_visible_transitions": total_transitions,
            "total_visible_branch_transitions": total_branch_transitions,
            "dimensions": {},
        }
        total_flaws = 0
        total_severe = 0
        total_severity = 0
        for dim in DIMENSIONS:
            flaw_count = sum(r.flaw_counts.get(dim, 0) for r in rows)
            severe_count = sum(r.severe_flaw_counts.get(dim, 0) for r in rows)
            severity_sum = sum(r.severity_sums.get(dim, 0) for r in rows)
            total_flaws += flaw_count
            total_severe += severe_count
            total_severity += severity_sum
            group_summary["dimensions"][dim] = {
                "flaw_count": flaw_count,
                "avg_flaws_per_script": round(flaw_count / n, 4) if n > 0 else None,
                "severe_flaw_count": severe_count,
                "avg_severe_flaws_per_script": round(severe_count / n, 4) if n > 0 else None,
                "severity_sum": severity_sum,
                "avg_severity_score_per_script": round(severity_sum / n, 4) if n > 0 else None,
                "flaws_per_visible_scene": round(flaw_count / total_scenes, 4) if total_scenes > 0 else None,
                "flaws_per_visible_transition": round(flaw_count / total_transitions, 4) if total_transitions > 0 else None,
                "severe_flaws_per_visible_transition": round(severe_count / total_transitions, 4) if total_transitions > 0 else None,
            }
        group_summary["total_flaw_count"] = total_flaws
        group_summary["avg_total_flaws_per_script"] = round(total_flaws / n, 4) if n > 0 else None
        group_summary["total_flaws_per_visible_scene"] = round(total_flaws / total_scenes, 4) if total_scenes > 0 else None
        group_summary["total_flaws_per_visible_transition"] = round(total_flaws / total_transitions, 4) if total_transitions > 0 else None
        group_summary["branch_flaws_per_visible_branch_transition"] = round(
            group_summary["dimensions"]["branch_executability"]["flaw_count"] / total_branch_transitions,
            4,
        ) if total_branch_transitions > 0 else None
        group_summary["total_severe_flaw_count"] = total_severe
        group_summary["avg_total_severe_flaws_per_script"] = round(total_severe / n, 4) if n > 0 else None
        group_summary["total_severe_flaws_per_visible_transition"] = round(total_severe / total_transitions, 4) if total_transitions > 0 else None
        group_summary["total_severity_sum"] = total_severity
        group_summary["avg_total_severity_score_per_script"] = round(total_severity / n, 4) if n > 0 else None
        group_summary["total_severity_per_visible_transition"] = round(total_severity / total_transitions, 4) if total_transitions > 0 else None
        summary[group] = group_summary
    return summary


def evaluate_runtime_artifact_task(
    group: str,
    brief_id: str,
    runtime_view: str,
    runtime_view_stats: RuntimeViewStats,
    evaluator_name: str,
    max_tokens: int,
) -> ExecutionJudgeResult:
    """Evaluate one script in an isolated thread task."""
    from vngen.agents.base_agent import BaseAgent
    from vngen.llm.factory import build_provider

    evaluator_provider = build_provider(evaluator_name)
    evaluator = BaseAgent(provider=evaluator_provider)
    return evaluate_runtime_artifact(
        evaluator=evaluator,
        runtime_view=runtime_view,
        runtime_view_stats=runtime_view_stats,
        group=group,
        brief_id=brief_id,
        max_tokens=max_tokens,
    )


def export_results(results: list[ExecutionJudgeResult], output_path: Path) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize_results(results)
    payload = {
        "dimensions": DIMENSIONS,
        "summary": summary,
        "results": [r.to_dict() for r in results],
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = output_path.with_suffix(".summary.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "group",
            "run_count",
            "evaluated_count",
            "error_count",
            "avg_runtime_view_chars",
            "avg_visible_scenes",
            "avg_visible_beats",
            "avg_visible_transitions",
            "avg_visible_branch_transitions",
            "avg_total_flaws_per_script",
            "total_flaws_per_visible_scene",
            "total_flaws_per_visible_transition",
            "branch_flaws_per_visible_branch_transition",
            "avg_total_severe_flaws_per_script",
            "total_severe_flaws_per_visible_transition",
            "avg_total_severity_score_per_script",
            "total_severity_per_visible_transition",
        ]
        for dim in DIMENSIONS:
            fieldnames.extend([
                f"{dim}_avg_flaws",
                f"{dim}_avg_severe_flaws",
                f"{dim}_avg_severity_score",
            ])
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for group, row in summary.items():
            out_row = {
                "group": group,
                "run_count": row["run_count"],
                "evaluated_count": row["evaluated_count"],
                "error_count": row["error_count"],
                "avg_runtime_view_chars": row["avg_runtime_view_chars"],
                "avg_visible_scenes": row["avg_visible_scenes"],
                "avg_visible_beats": row["avg_visible_beats"],
                "avg_visible_transitions": row["avg_visible_transitions"],
                "avg_visible_branch_transitions": row["avg_visible_branch_transitions"],
                "avg_total_flaws_per_script": row["avg_total_flaws_per_script"],
                "total_flaws_per_visible_scene": row["total_flaws_per_visible_scene"],
                "total_flaws_per_visible_transition": row["total_flaws_per_visible_transition"],
                "branch_flaws_per_visible_branch_transition": row["branch_flaws_per_visible_branch_transition"],
                "avg_total_severe_flaws_per_script": row["avg_total_severe_flaws_per_script"],
                "total_severe_flaws_per_visible_transition": row["total_severe_flaws_per_visible_transition"],
                "avg_total_severity_score_per_script": row["avg_total_severity_score_per_script"],
                "total_severity_per_visible_transition": row["total_severity_per_visible_transition"],
            }
            for dim in DIMENSIONS:
                dim_row = row["dimensions"][dim]
                out_row[f"{dim}_avg_flaws"] = dim_row["avg_flaws_per_script"]
                out_row[f"{dim}_avg_severe_flaws"] = dim_row["avg_severe_flaws_per_script"]
                out_row[f"{dim}_avg_severity_score"] = dim_row["avg_severity_score_per_script"]
            writer.writerow(out_row)

    logger.info("Execution-aware judge results exported: %s", output_path)
    logger.info("Execution-aware judge summary CSV exported: %s", csv_path)
    return payload


if __name__ == "__main__":
    from dotenv import load_dotenv

    project_root = Path(__file__).resolve().parents[3]
    load_dotenv(project_root / ".env", override=False)

    parser = argparse.ArgumentParser(description="Execution-aware VN runtime artifact judge")
    parser.add_argument(
        "--groups",
        nargs="+",
        default=["mcts_full", "text_memory_iterative", "graph_only_iterative"],
        help="Ablation groups to evaluate",
    )
    parser.add_argument(
        "--scripts_dir",
        type=str,
        default=str(Path(__file__).parent / "experiment_results" / "ablation" / "scripts"),
        help="Directory containing compiled scripts",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).parent / "experiment_results" / "execution_judge" / "execution_judge_results.json"),
        help="Output JSON path",
    )
    parser.add_argument("--evaluator", type=str, default="qwen", help="Evaluator LLM provider")
    parser.add_argument("--max_scripts", type=int, default=0, help="Max scripts per group to evaluate (0=all)")
    parser.add_argument("--max_scenes", type=int, default=8, help="Max scenes included in runtime view")
    parser.add_argument("--max_beats_per_scene", type=int, default=9, help="Max beats shown per scene")
    parser.add_argument("--max_view_chars", type=int, default=8000000, help="Max runtime view characters")
    parser.add_argument("--max_tokens", type=int, default=8192, help="Max evaluator output tokens")
    parser.add_argument("--workers", type=int, default=20, help="Concurrent evaluator calls (1=serial)")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = output_path.parent / "run_execution_judge_eval.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")],
    )

    scripts_dir = Path(args.scripts_dir)
    group_views = {
        group: load_runtime_views_from_dir(
            scripts_dir,
            group,
            max_scenes=args.max_scenes,
            max_beats_per_scene=args.max_beats_per_scene,
            max_view_chars=args.max_view_chars,
            max_scripts=args.max_scripts,
        )
        for group in args.groups
    }

    if not any(group_views.values()):
        logger.error("No scripts loaded. Run ablation experiments first.")
        raise SystemExit(1)

    tasks: list[tuple[str, str, str, RuntimeViewStats]] = []
    for group in args.groups:
        views = group_views.get(group, {})
        for brief_id, view_payload in sorted(views.items()):
            runtime_view, runtime_view_stats = view_payload
            tasks.append((group, brief_id, runtime_view, runtime_view_stats))

    worker_count = max(1, min(args.workers, len(tasks))) if tasks else 1
    logger.info(
        "Running %d execution-aware judge tasks with %d worker(s)",
        len(tasks),
        worker_count,
    )

    all_results: list[ExecutionJudgeResult] = []
    if worker_count == 1:
        for index, (group, brief_id, runtime_view, runtime_view_stats) in enumerate(tasks, start=1):
            logger.info("[%d/%d] Execution-aware judge: %s/%s", index, len(tasks), group, brief_id)
            all_results.append(
                evaluate_runtime_artifact_task(
                    group=group,
                    brief_id=brief_id,
                    runtime_view=runtime_view,
                    runtime_view_stats=runtime_view_stats,
                    evaluator_name=args.evaluator,
                    max_tokens=args.max_tokens,
                )
            )
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            future_to_task = {
                executor.submit(
                    evaluate_runtime_artifact_task,
                    group,
                    brief_id,
                    runtime_view,
                    runtime_view_stats,
                    args.evaluator,
                    args.max_tokens,
                ): (group, brief_id)
                for group, brief_id, runtime_view, runtime_view_stats in tasks
            }
            for index, future in enumerate(as_completed(future_to_task), start=1):
                group, brief_id = future_to_task[future]
                logger.info("[%d/%d] Execution-aware judge finished: %s/%s", index, len(tasks), group, brief_id)
                try:
                    all_results.append(future.result())
                except Exception as exc:
                    logger.exception("Execution-aware judge task crashed: %s/%s", group, brief_id)
                    all_results.append(ExecutionJudgeResult(group=group, brief_id=brief_id, error=str(exc)))

    all_results.sort(key=lambda r: (r.group, r.brief_id))
    payload = export_results(all_results, output_path)

    def _fmt(value: Any) -> str:
        return "N/A" if value is None else f"{float(value):.3f}"

    print(f"\n{'=' * 72}")
    print("Execution-Aware VN Artifact Judge Summary")
    print(f"Groups: {', '.join(args.groups)}")
    print(f"{'=' * 72}")
    for group, row in payload["summary"].items():
        print(
            f"{group:25s} | scripts={row['run_count']:3d} | "
            f"avg flaws={_fmt(row['avg_total_flaws_per_script'])} | "
            f"avg severe={_fmt(row['avg_total_severe_flaws_per_script'])} | "
            f"avg severity={_fmt(row['avg_total_severity_score_per_script'])} | "
            f"flaws/scene={_fmt(row['total_flaws_per_visible_scene'])} | "
            f"flaws/trans={_fmt(row['total_flaws_per_visible_transition'])}"
        )
    print(f"{'=' * 72}")
