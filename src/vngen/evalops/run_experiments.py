"""
批量实验运行器 (run_experiments.py)。

用于为学术论文自动化执行多次生成实验并收集评估指标。

功能：
    1. 批量运行 Orchestrator（同一 brief 或不同 brief）
    2. 对每次运行的结果进行编译和评估
    3. 将评估指标导出为 CSV 文件和 Pandas DataFrame

使用方式::

    # 作为脚本直接运行
    python -m vngen.evalops.run_experiments

    # 或在代码中调用
    from vngen.evalops.run_experiments import run_batch_experiments
    df = run_batch_experiments(briefs=["校园故事", "悬疑推理"], runs_per_brief=3)
"""

from __future__ import annotations

import csv
import json
import logging
import time
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from vngen.compiler.script_compiler import CompiledScript, ScriptCompiler
from vngen.evalops.metrics import (
    EvalResult,
    evaluate_single,
    PCRMetricSummary,
    summarize_pcr_trace,
    compute_connectivity_metrics,
)
from vngen.graph.graph_engine import GraphEngine
from vngen.llm.base import BaseLLMProvider
from vngen.orchestration.pcr import collect_pcr_trace
from vngen.orchestration.orchestrator import (
    OrchestrationResult,
    Orchestrator,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 实验配置
# ---------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    """
    批量实验配置。

    Attributes:
        briefs: 创作需求列表（每个 brief 将运行 runs_per_brief 次）。
        runs_per_brief: 每个 brief 的运行次数。
        output_dir: 结果输出目录。
        clear_graph_between_runs: 每次运行前是否清空图谱。
    """

    briefs: list[str] = field(default_factory=lambda: ["默认创作需求"])
    runs_per_brief: int = 1
    output_dir: str = str(Path(__file__).parent / "experiment_results" / "single")
    clear_graph_between_runs: bool = True


# ---------------------------------------------------------------------------
# 单次运行结果
# ---------------------------------------------------------------------------

@dataclass
class SingleRunResult:
    """
    单次实验运行的完整结果。

    Attributes:
        experiment_id: 实验编号。
        brief: 使用的创作需求。
        orchestration_result: Orchestrator 输出。
        compiled_script: 编译后的脚本（编译失败时为 None）。
        compiled_script_path: 编译脚本保存路径（保存失败或未编译时为 None）。
        eval_result: 评估指标结果。
        pcr_metrics: PCR/STVR/CPR 聚合指标。
        duration_seconds: 运行耗时（秒）。
    """

    experiment_id: str = ""
    brief: str = ""
    orchestration_result: OrchestrationResult | None = None
    compiled_script: CompiledScript | None = None
    compiled_script_path: str | None = None
    eval_result: EvalResult | None = None
    pcr_metrics: PCRMetricSummary | None = None
    duration_seconds: float = 0.0


# ---------------------------------------------------------------------------
# 批量实验执行
# ---------------------------------------------------------------------------

def run_batch_experiments(
    engine: GraphEngine,
    provider: BaseLLMProvider,
    config: ExperimentConfig | None = None,
) -> list[SingleRunResult]:
    """
    执行批量实验。

    流程::

        for brief in config.briefs:
            for run in range(config.runs_per_brief):
                1. (可选) 清空图谱
                2. 运行 Orchestrator
                3. 编译脚本
                4. 评估指标
                5. 收集结果

    Args:
        engine: GraphEngine 实例。
        provider: LLM Provider 实例。
        config: 实验配置。

    Returns:
        所有单次运行结果的列表。
    """
    config = config or ExperimentConfig()
    results: list[SingleRunResult] = []
    run_counter = 0

    total_runs = len(config.briefs) * config.runs_per_brief
    logger.info("=" * 70)
    logger.info("开始批量实验: %d 个 brief × %d 次 = %d 次运行",
                len(config.briefs), config.runs_per_brief, total_runs)
    logger.info("=" * 70)

    for brief_idx, brief in enumerate(config.briefs):
        for run_idx in range(config.runs_per_brief):
            run_counter += 1
            experiment_id = f"exp_{brief_idx + 1}_{run_idx + 1}"

            logger.info(
                "\n[%d/%d] 实验 '%s' — brief: %s",
                run_counter, total_runs, experiment_id, brief[:50],
            )

            # 动态设置 experiment_id 以启用隔离，并执行清理
            engine._experiment_id = experiment_id
            if config.clear_graph_between_runs:
                engine.cleanup_experiment()

            run_result = _execute_single_run(
                engine=engine,
                provider=provider,
                brief=brief,
                experiment_id=experiment_id,
                output_dir=Path(config.output_dir),
            )

            results.append(run_result)

    # ---- 导出结果 ----
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _export_csv(results, output_dir / "results.csv")
    _export_summary(results, output_dir / "summary.json")

    logger.info("=" * 70)
    logger.info("批量实验完成: %d 次运行", len(results))
    logger.info("结果已导出到: %s", output_dir)
    logger.info("=" * 70)

    return results


def results_to_dataframe(results: list[SingleRunResult]):
    """
    将实验结果转换为 Pandas DataFrame。

    Args:
        results: SingleRunResult 列表。

    Returns:
        pandas.DataFrame: 每行对应一次实验的指标。

    Raises:
        ImportError: pandas 未安装。
    """
    import pandas as pd

    rows = []
    for r in results:
        row = {
            "experiment_id": r.experiment_id,
            "brief": r.brief,
            "duration_seconds": r.duration_seconds,
            "compiled_script_path": r.compiled_script_path,
            "orchestration_success": (
                r.orchestration_result.success
                if r.orchestration_result else False
            ),
            "orchestration_errors": (
                len(r.orchestration_result.errors)
                if r.orchestration_result else 0
            ),
            "jit_triggered_scene_count": (
                r.orchestration_result.jit_triggered_scene_count
                if r.orchestration_result else 0
            ),
            "jit_created_character_count": (
                r.orchestration_result.jit_created_character_count
                if r.orchestration_result else 0
            ),
            "jit_character_integration_count": (
                r.orchestration_result.jit_character_integration_count
                if r.orchestration_result else 0
            ),
            "jit_character_total_count": (
                r.orchestration_result.jit_character_total_count
                if r.orchestration_result else 0
            ),
        }

        if r.eval_result:
            row.update(r.eval_result.to_dict())
        if r.pcr_metrics:
            row.update(r.pcr_metrics.to_dict())

        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 内部函数
# ---------------------------------------------------------------------------

def _execute_single_run(
    engine: GraphEngine,
    provider: BaseLLMProvider,
    brief: str,
    experiment_id: str,
    output_dir: Path,
) -> SingleRunResult:
    """执行单次实验。"""
    result = SingleRunResult(
        experiment_id=experiment_id,
        brief=brief,
    )

    start_time = time.time()

    try:
        # 2. 运行 Orchestrator
        orchestrator = Orchestrator(engine, provider)
        with collect_pcr_trace() as pcr_events:
            orch_result = orchestrator.run(brief)
        result.pcr_metrics = summarize_pcr_trace(pcr_events)
        result.orchestration_result = orch_result

        # 3. 编译脚本
        if orch_result.planner_output:
            compiler = ScriptCompiler(engine)
            script = compiler.compile(orch_result.planner_output.global_id)
            result.compiled_script = script

            # 3.1 保存编译脚本
            scripts_dir = output_dir / "scripts"
            scripts_dir.mkdir(parents=True, exist_ok=True)
            script_path = scripts_dir / f"{experiment_id}.json"
            ScriptCompiler.save(script, str(script_path))
            result.compiled_script_path = str(script_path)

            # 4. 评估指标（传入 global_id 以启用 BCC 计算）
            eval_r = evaluate_single(
                engine, script, experiment_id,
                global_id=orch_result.planner_output.global_id,
            )
            result.eval_result = eval_r

            connectivity = compute_connectivity_metrics(engine, script, orch_result.planner_output.global_id)
            result.pcr_metrics.scene_count = connectivity["scene_count"]
            result.pcr_metrics.beat_count = connectivity["beat_count"]
            result.pcr_metrics.isolated_scene_count = connectivity["isolated_scene_count"]
            result.pcr_metrics.isolated_beat_count = connectivity["isolated_beat_count"]
            result.pcr_metrics.cross_scene_beat_link_count = connectivity["cross_scene_beat_link_count"]
            result.pcr_metrics.cross_scene_beat_link_possible = connectivity["cross_scene_beat_link_possible"]
            result.pcr_metrics.cross_chapter_beat_link_count = connectivity["cross_chapter_beat_link_count"]
            result.pcr_metrics.cross_chapter_beat_link_possible = connectivity["cross_chapter_beat_link_possible"]

            graph_dump_path = output_dir / "graph_snapshots" / f"{experiment_id}.json"
            _export_graph_snapshot(engine, orch_result.planner_output.global_id, graph_dump_path)

    except Exception as exc:
        logger.error("实验 '%s' 执行异常: %s", experiment_id, exc)
        result.orchestration_result = OrchestrationResult(
            success=False, errors=[str(exc)]
        )

    result.duration_seconds = time.time() - start_time

    logger.info(
        "实验 '%s' 完成 (%.1fs)",
        experiment_id, result.duration_seconds,
    )

    return result





def _export_graph_snapshot(engine: GraphEngine, global_id: str, output_path: Path) -> None:
    """导出指定 global_id 子图快照到本地 JSON。"""
    with engine.client.session(engine.settings.neo4j_database) as session:
        eid_filter = ", _experiment_id: $eid" if engine._experiment_id else ""
        node_records = session.run(
            f"""
            MATCH (n {{global_id: $global_id{eid_filter}}})
            RETURN elementId(n) AS element_id, labels(n) AS labels, properties(n) AS properties
            """,
            global_id=global_id,
            eid=engine._experiment_id,
        )
        rel_records = session.run(
            f"""
            MATCH (a {{global_id: $global_id{eid_filter}}})-[r]->(b {{global_id: $global_id{eid_filter}}})
            RETURN elementId(r) AS element_id,
                   type(r) AS rel_type,
                   elementId(a) AS start_element_id,
                   elementId(b) AS end_element_id,
                   properties(r) AS properties
            """,
            global_id=global_id,
            eid=engine._experiment_id,
        )

        snapshot = {
            "global_id": global_id,
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "nodes": [
                {
                    "element_id": rec["element_id"],
                    "labels": rec["labels"],
                    "properties": rec["properties"],
                }
                for rec in node_records
            ],
            "relationships": [
                {
                    "element_id": rec["element_id"],
                    "type": rec["rel_type"],
                    "start_element_id": rec["start_element_id"],
                    "end_element_id": rec["end_element_id"],
                    "properties": rec["properties"],
                }
                for rec in rel_records
            ],
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=2)

    logger.info(
        "图快照已导出: %s (nodes=%d, rels=%d)",
        output_path,
        len(snapshot["nodes"]),
        len(snapshot["relationships"]),
    )


def _export_csv(results: list[SingleRunResult], path: Path) -> None:
    """将评估指标导出为 CSV 文件。"""
    if not results:
        return

    # 收集所有 eval_result 行
    rows: list[dict[str, Any]] = []
    for r in results:
        row: dict[str, Any] = {
            "experiment_id": r.experiment_id,
            "brief": r.brief,
            "duration_seconds": round(r.duration_seconds, 2),
            "compiled_script_path": r.compiled_script_path or "",
            "jit_triggered_scene_count": r.orchestration_result.jit_triggered_scene_count if r.orchestration_result else 0,
            "jit_created_character_count": r.orchestration_result.jit_created_character_count if r.orchestration_result else 0,
            "jit_character_integration_count": r.orchestration_result.jit_character_integration_count if r.orchestration_result else 0,
            "jit_character_total_count": r.orchestration_result.jit_character_total_count if r.orchestration_result else 0,
        }

        if r.eval_result:
            row.update(r.eval_result.to_dict())
        else:
            row["compilation_passed"] = False
        if r.pcr_metrics:
            row.update(r.pcr_metrics.to_dict())

        rows.append(row)

    # 写 CSV
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    logger.info("CSV 已导出: %s (%d 行)", path, len(rows))


def _export_summary(results: list[SingleRunResult], path: Path) -> None:
    """将实验摘要导出为 JSON 文件。"""
    # 计算聚合指标
    eval_results = [r.eval_result for r in results if r.eval_result]
    total = len(results)
    compiled = sum(1 for e in eval_results if e.compilation_passed)
    total_bugs = sum(e.logic_bug_count for e in eval_results)
    # 使用 EvalResult.total_check_points（由 _check_script_logic 实际计算），
    # 与 logic_bug_count 保持同一分母，保证 logic_bug_rate 语义正确
    total_checks = sum(e.total_check_points for e in eval_results)
    pcr_summaries = [r.pcr_metrics for r in results if r.pcr_metrics]
    total_state_checks = sum(p.state_transition_checks for p in pcr_summaries)
    total_state_matches = sum(p.state_transition_matches for p in pcr_summaries)
    total_pcr_tasks = sum(p.pcr_task_count for p in pcr_summaries)
    total_pcr_first_pass = sum(p.pcr_first_pass_count for p in pcr_summaries)
    total_pcr_retries = sum(p.pcr_retry_count_total for p in pcr_summaries)
    total_pcr_retried_tasks = sum(p.pcr_retried_task_count for p in pcr_summaries)
    total_pcr_l1_tasks = sum(p.pcr_l1_task_count for p in pcr_summaries)
    total_pcr_l1_first_pass = sum(p.pcr_l1_first_pass_count for p in pcr_summaries)
    total_pcr_l1b_tasks = sum(p.pcr_l1b_task_count for p in pcr_summaries)
    total_pcr_l1b_first_pass = sum(p.pcr_l1b_first_pass_count for p in pcr_summaries)
    total_pcr_l2_tasks = sum(p.pcr_l2_task_count for p in pcr_summaries)
    total_pcr_l2_first_pass = sum(p.pcr_l2_first_pass_count for p in pcr_summaries)
    total_pcr_constraint_exceptions = sum(p.pcr_constraint_exception_count for p in pcr_summaries)
    total_format_violations = sum(p.format_violation_count for p in pcr_summaries)
    total_semantic_violations = sum(p.semantic_violation_count for p in pcr_summaries)
    total_retry_format_tasks = sum(p.retry_format_task_count for p in pcr_summaries)
    total_retry_semantic_tasks = sum(p.retry_semantic_task_count for p in pcr_summaries)
    total_retry_mixed_tasks = sum(p.retry_mixed_task_count for p in pcr_summaries)
    total_scene_count = sum(p.scene_count for p in pcr_summaries)
    total_beat_count = sum(p.beat_count for p in pcr_summaries)
    total_isolated_scene_count = sum(p.isolated_scene_count for p in pcr_summaries)
    total_isolated_beat_count = sum(p.isolated_beat_count for p in pcr_summaries)
    total_cross_scene_beat_link_count = sum(p.cross_scene_beat_link_count for p in pcr_summaries)
    total_cross_scene_beat_link_possible = sum(p.cross_scene_beat_link_possible for p in pcr_summaries)
    total_cross_chapter_beat_link_count = sum(p.cross_chapter_beat_link_count for p in pcr_summaries)
    total_cross_chapter_beat_link_possible = sum(p.cross_chapter_beat_link_possible for p in pcr_summaries)
    total_jit_triggered_scene_count = sum((r.orchestration_result.jit_triggered_scene_count if r.orchestration_result else 0) for r in results)
    total_jit_character_integration_count = sum((r.orchestration_result.jit_character_integration_count if r.orchestration_result else 0) for r in results)
    total_jit_character_total_count = sum((r.orchestration_result.jit_character_total_count if r.orchestration_result else 0) for r in results)
    total_has_path_start_to_end = sum(e.has_path_start_to_end for e in eval_results)
    total_reachable_scene_count = sum(e.reachable_scene_count_from_start for e in eval_results)
    total_unreachable_scene_count = sum(e.unreachable_scene_count for e in eval_results)
    total_scenes_for_reachability = sum(e.total_scenes for e in eval_results)

    summary = {
        "total_experiments": total,
        "compilation_rate": compiled / total if total > 0 else 0.0,
        "logic_bug_rate": total_bugs / total_checks if total_checks > 0 else 0.0,
        "stvr": total_state_matches / total_state_checks if total_state_checks > 0 else 0.0,
        "state_transition_checks": total_state_checks,
        "state_transition_matches": total_state_matches,
        "cpr_at_1": total_pcr_first_pass / total_pcr_tasks if total_pcr_tasks > 0 else 0.0,
        "pcr_task_count": total_pcr_tasks,
        "pcr_first_pass_count": total_pcr_first_pass,
        "pcr_retry_count_total": total_pcr_retries,
        "pcr_retried_task_count": total_pcr_retried_tasks,
        "pcr_l1_task_count": total_pcr_l1_tasks,
        "pcr_l1_first_pass_count": total_pcr_l1_first_pass,
        "cpr_l1_at_1": total_pcr_l1_first_pass / total_pcr_l1_tasks if total_pcr_l1_tasks > 0 else 0.0,
        "pcr_l1b_task_count": total_pcr_l1b_tasks,
        "pcr_l1b_first_pass_count": total_pcr_l1b_first_pass,
        "cpr_l1b_at_1": total_pcr_l1b_first_pass / total_pcr_l1b_tasks if total_pcr_l1b_tasks > 0 else 0.0,
        "pcr_l2_task_count": total_pcr_l2_tasks,
        "pcr_l2_first_pass_count": total_pcr_l2_first_pass,
        "cpr_l2_at_1": total_pcr_l2_first_pass / total_pcr_l2_tasks if total_pcr_l2_tasks > 0 else 0.0,
        "pcr_constraint_exception_count": total_pcr_constraint_exceptions,
        "format_violation_count": total_format_violations,
        "semantic_violation_count": total_semantic_violations,
        "retry_format_task_count": total_retry_format_tasks,
        "retry_semantic_task_count": total_retry_semantic_tasks,
        "retry_mixed_task_count": total_retry_mixed_tasks,
        "total_logic_bugs": total_bugs,
        "total_check_points": total_checks,
        "scene_count": total_scene_count,
        "beat_count": total_beat_count,
        "isolated_scene_count": total_isolated_scene_count,
        "isolated_beat_count": total_isolated_beat_count,
        "cross_scene_beat_link_count": total_cross_scene_beat_link_count,
        "cross_scene_beat_link_possible": total_cross_scene_beat_link_possible,
        "cross_scene_beat_link_coverage": (
            total_cross_scene_beat_link_count / total_cross_scene_beat_link_possible
            if total_cross_scene_beat_link_possible > 0 else 0.0
        ),
        "cross_chapter_beat_link_count": total_cross_chapter_beat_link_count,
        "cross_chapter_beat_link_possible": total_cross_chapter_beat_link_possible,
        "cross_chapter_beat_link_coverage": (
            total_cross_chapter_beat_link_count / total_cross_chapter_beat_link_possible
            if total_cross_chapter_beat_link_possible > 0 else 0.0
        ),
        "has_path_start_to_end_rate": (
            total_has_path_start_to_end / len(eval_results)
            if len(eval_results) > 0 else 0.0
        ),
        "reachable_scene_count_from_start": total_reachable_scene_count,
        "unreachable_scene_count": total_unreachable_scene_count,
        "scene_reachability_rate": (
            total_reachable_scene_count / total_scenes_for_reachability
            if total_scenes_for_reachability > 0 else 0.0
        ),
        "jit_trigger_rate": (
            total_jit_triggered_scene_count / total_scenes_for_reachability
            if total_scenes_for_reachability > 0 else 0.0
        ),
        "jit_character_integration_rate": (
            total_jit_character_integration_count / total_jit_character_total_count
            if total_jit_character_total_count > 0 else 0.0
        ),
        "jit_triggered_scene_count": total_jit_triggered_scene_count,
        "jit_character_integration_count": total_jit_character_integration_count,
        "jit_character_total_count": total_jit_character_total_count,
        "avg_duration_seconds": (
            sum(r.duration_seconds for r in results) / total
            if total > 0 else 0.0
        ),
        "per_experiment": [
            {
                "experiment_id": r.experiment_id,
                "brief": r.brief,
                "duration_seconds": round(r.duration_seconds, 2),
                "compiled_script_path": r.compiled_script_path,
                **(r.eval_result.to_dict() if r.eval_result else {}),
                **(r.pcr_metrics.to_dict() if r.pcr_metrics else {}),
            }
            for r in results
        ],
    }

    with path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.info("摘要已导出: %s", path)


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    # 入口处加载项目根目录 .env，确保 Provider 能读取到 API Key
    project_root = Path(__file__).resolve().parents[3]
    load_dotenv(project_root / ".env", override=False)

    default_output_dir = Path(__file__).parent / "experiment_results" / "single"
    default_output_dir.mkdir(parents=True, exist_ok=True)
    log_path = default_output_dir / "run_experiments.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
    )

    # 默认使用 Mock Provider 进行测试
    from vngen.llm.factory import build_provider

    logger.info("VNGen 批量实验运行器")
    logger.info("使用 LLM Provider: %s", "由 .env LLM_PROVIDER 决定")

    engine = GraphEngine()
    provider = build_provider()

    exp_config = ExperimentConfig(
        briefs=["一个勇敢的冒险者误打误撞闯进无人之地，在探险中拯救失落王国的故事"],
        runs_per_brief=1,
    )

    try:
        run_results = run_batch_experiments(engine, provider, exp_config)

        # 尝试输出 DataFrame（需要 pandas）
        try:
            df = results_to_dataframe(run_results)
            print("\n实验结果 DataFrame:")
            print(df.to_string(index=False))
        except ImportError:
            logger.info("pandas 未安装，跳过 DataFrame 输出")

    finally:
        engine.close()
