"""
评估指标计算模块 (Evaluation Metrics)。

为学术论文提供自动化的评估指标计算：

    1. **编译通过率 (Compilation Rate)**
       成功编译且没有任何 Schema 错误的剧本图谱百分比。

    2. **逻辑 Bug 率 (Logic Bug Rate)**
       检查结构化脚本中可自动检测的叙事拓扑问题，例如空场景、
       非终止场景缺少出边、无效 transition 引用和 BRANCH 缺少条件。

    3. **状态迁移合法率 / PCR 约束通过率 (STVR / CPR)**
       通过 PCR trace 汇总 Actor 状态路径校验与各 PCR 任务首次约束通过情况。

设计考量：
    - 指标定义为纯函数，输入为 CompiledScript 或 ValidationReport
    - 易于扩展新指标（只需新增函数）
    - 输出为标准 Python dict，方便下游转换为 CSV/DataFrame
"""

from __future__ import annotations

import logging
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from vngen.compiler.script_compiler import CompiledScript
from vngen.graph.graph_engine import GraphEngine, ValidationReport

logger = logging.getLogger(__name__)

_FORMAT_VIOLATION_KEYWORDS: tuple[str, ...] = (
    "json", "schema", "字段", "field", "格式", "解析", "不能为空", "缺少", "type", "类型",
)


# ---------------------------------------------------------------------------
# 单次实验的评估结果
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    """
    单次实验的评估指标结果。

    Attributes:
        experiment_id: 实验编号。
        compilation_passed: 编译是否通过（图谱 Schema 校验无错误）。
        schema_node_errors: Schema 节点校验错误数。
        schema_relation_errors: Schema 关系校验错误数。
        logic_bugs: 逻辑 Bug 列表。
        logic_bug_count: 逻辑 Bug 总数。
        total_beats: 总 Beat 数。
        total_scenes: 总 Scene 数。
        total_chapters: 总 Chapter 数。
        bcc_rate: 分支条件覆盖率（Branch Condition Coverage）。
            已填写结构化 condition_predicate 的 BRANCH 数 / 总 BRANCH 数。
    """

    experiment_id: str = ""
    compilation_passed: bool = True
    schema_node_errors: int = 0
    schema_relation_errors: int = 0
    logic_bugs: list[str] = field(default_factory=list)
    logic_bug_count: int = 0
    total_check_points: int = 0   # _check_script_logic 实际执行的检查点数，与 logic_bug_count 同分母
    total_beats: int = 0
    total_scenes: int = 0
    total_chapters: int = 0
    bcc_rate: float = 0.0
    has_path_start_to_end: int = 0
    reachable_scene_count_from_start: int = 0
    unreachable_scene_count: int = 0
    scene_reachability_rate: float = 0.0
    # 章内可达率（Intra-Chapter Reachability Rate, ICRR）
    # 各章独立 BFS，不依赖虚拟跨章边，测量"每章内分支结构是否完整连通"
    intra_chapter_reachability_rate: float = 0.0
    intra_chapter_reachable_scene_count: int = 0
    intra_chapter_unreachable_scene_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """转换为字典，方便导出 CSV / DataFrame。"""
        return {
            "experiment_id": self.experiment_id,
            "compilation_passed": self.compilation_passed,
            "schema_node_errors": self.schema_node_errors,
            "schema_relation_errors": self.schema_relation_errors,
            "logic_bug_count": self.logic_bug_count,
            "total_check_points": self.total_check_points,
            "total_beats": self.total_beats,
            "total_scenes": self.total_scenes,
            "total_chapters": self.total_chapters,
            "bcc_rate": self.bcc_rate,
            "has_path_start_to_end": self.has_path_start_to_end,
            "reachable_scene_count_from_start": self.reachable_scene_count_from_start,
            "unreachable_scene_count": self.unreachable_scene_count,
            "scene_reachability_rate": self.scene_reachability_rate,
            "intra_chapter_reachability_rate": self.intra_chapter_reachability_rate,
            "intra_chapter_reachable_scene_count": self.intra_chapter_reachable_scene_count,
            "intra_chapter_unreachable_scene_count": self.intra_chapter_unreachable_scene_count,
        }


@dataclass
class PCRMetricSummary:
    """一次实验运行内的 PCR 与状态迁移统计。"""

    pcr_task_count: int = 0
    pcr_first_pass_count: int = 0
    pcr_constraint_attempts: int = 0
    pcr_constraint_passes: int = 0
    pcr_retry_count_total: int = 0
    pcr_retried_task_count: int = 0
    pcr_l1_task_count: int = 0
    pcr_l1_first_pass_count: int = 0
    pcr_l1b_task_count: int = 0
    pcr_l1b_first_pass_count: int = 0
    pcr_l2_task_count: int = 0
    pcr_l2_first_pass_count: int = 0
    pcr_final_pass_count: int = 0
    pcr_first_fail_task_count: int = 0
    pcr_repair_success_count: int = 0
    pcr_timeout_count: int = 0
    pcr_constraint_exception_count: int = 0
    pcr_violation_topk: dict[str, int] = field(default_factory=dict)
    retry_format_task_count: int = 0
    retry_semantic_task_count: int = 0
    retry_mixed_task_count: int = 0
    pcr_l1_violation_event_count: int = 0
    pcr_l1b_violation_event_count: int = 0
    pcr_l2_violation_event_count: int = 0
    state_transition_checks: int = 0
    state_transition_matches: int = 0
    state_transition_mismatches: int = 0
    format_violation_count: int = 0
    semantic_violation_count: int = 0
    scene_count: int = 0
    beat_count: int = 0
    isolated_scene_count: int = 0
    isolated_beat_count: int = 0
    cross_scene_beat_link_count: int = 0
    cross_scene_beat_link_possible: int = 0
    cross_chapter_beat_link_count: int = 0
    cross_chapter_beat_link_possible: int = 0

    @property
    def cpr_at_1(self) -> float:
        """首次约束通过率（Constraint Pass Rate @ 1）。"""
        if self.pcr_task_count == 0:
            return 0.0
        return self.pcr_first_pass_count / self.pcr_task_count

    @property
    def stvr(self) -> float:
        """状态迁移合法率（State Transition Validity Rate）。"""
        if self.state_transition_checks == 0:
            return 0.0
        return self.state_transition_matches / self.state_transition_checks

    @property
    def cross_scene_beat_link_coverage(self) -> float:
        if self.cross_scene_beat_link_possible == 0:
            return 0.0
        return self.cross_scene_beat_link_count / self.cross_scene_beat_link_possible

    @property
    def cross_chapter_beat_link_coverage(self) -> float:
        if self.cross_chapter_beat_link_possible == 0:
            return 0.0
        return self.cross_chapter_beat_link_count / self.cross_chapter_beat_link_possible

    @property
    def cpr_l1_at_1(self) -> float:
        if self.pcr_l1_task_count == 0:
            return 0.0
        return self.pcr_l1_first_pass_count / self.pcr_l1_task_count

    @property
    def cpr_l1b_at_1(self) -> float:
        if self.pcr_l1b_task_count == 0:
            return 0.0
        return self.pcr_l1b_first_pass_count / self.pcr_l1b_task_count

    @property
    def cpr_l2_at_1(self) -> float:
        if self.pcr_l2_task_count == 0:
            return 0.0
        return self.pcr_l2_first_pass_count / self.pcr_l2_task_count

    @property
    def final_pass_rate(self) -> float:
        if self.pcr_task_count == 0:
            return 0.0
        return self.pcr_final_pass_count / self.pcr_task_count

    @property
    def repair_success_rate(self) -> float:
        if self.pcr_first_fail_task_count == 0:
            return 0.0
        return self.pcr_repair_success_count / self.pcr_first_fail_task_count

    @property
    def avg_attempts_per_task(self) -> float:
        if self.pcr_task_count == 0:
            return 0.0
        return self.pcr_constraint_attempts / self.pcr_task_count

    @property
    def avg_retries_per_task(self) -> float:
        if self.pcr_task_count == 0:
            return 0.0
        return self.pcr_retry_count_total / self.pcr_task_count

    @property
    def retried_task_rate(self) -> float:
        if self.pcr_task_count == 0:
            return 0.0
        return self.pcr_retried_task_count / self.pcr_task_count

    @property
    def pcr_violation_event_count_total(self) -> int:
        return (
            self.pcr_l1_violation_event_count
            + self.pcr_l1b_violation_event_count
            + self.pcr_l2_violation_event_count
        )

    def to_dict(self) -> dict[str, Any]:
        top_items = sorted(self.pcr_violation_topk.items(), key=lambda kv: kv[1], reverse=True)[:10]
        return {
            "pcr_task_count": self.pcr_task_count,
            "pcr_first_pass_count": self.pcr_first_pass_count,
            "pcr_constraint_attempts": self.pcr_constraint_attempts,
            "pcr_constraint_passes": self.pcr_constraint_passes,
            "pcr_retry_count_total": self.pcr_retry_count_total,
            "pcr_retried_task_count": self.pcr_retried_task_count,
            "pcr_l1_task_count": self.pcr_l1_task_count,
            "pcr_l1_first_pass_count": self.pcr_l1_first_pass_count,
            "cpr_l1_at_1": self.cpr_l1_at_1,
            "pcr_l1b_task_count": self.pcr_l1b_task_count,
            "pcr_l1b_first_pass_count": self.pcr_l1b_first_pass_count,
            "cpr_l1b_at_1": self.cpr_l1b_at_1,
            "pcr_l2_task_count": self.pcr_l2_task_count,
            "pcr_l2_first_pass_count": self.pcr_l2_first_pass_count,
            "cpr_l2_at_1": self.cpr_l2_at_1,
            "pcr_final_pass_count": self.pcr_final_pass_count,
            "final_pass_rate": self.final_pass_rate,
            "pcr_first_fail_task_count": self.pcr_first_fail_task_count,
            "pcr_repair_success_count": self.pcr_repair_success_count,
            "repair_success_rate": self.repair_success_rate,
            "avg_attempts_per_task": self.avg_attempts_per_task,
            "avg_retries_per_task": self.avg_retries_per_task,
            "retried_task_rate": self.retried_task_rate,
            "pcr_timeout_count": self.pcr_timeout_count,
            "pcr_constraint_exception_count": self.pcr_constraint_exception_count,
            "pcr_violation_topk": {k: v for k, v in top_items},
            "retry_format_task_count": self.retry_format_task_count,
            "retry_semantic_task_count": self.retry_semantic_task_count,
            "retry_mixed_task_count": self.retry_mixed_task_count,
            "pcr_l1_violation_event_count": self.pcr_l1_violation_event_count,
            "pcr_l1b_violation_event_count": self.pcr_l1b_violation_event_count,
            "pcr_l2_violation_event_count": self.pcr_l2_violation_event_count,
            "pcr_violation_event_count_total": self.pcr_violation_event_count_total,
            "cpr_at_1": self.cpr_at_1,
            "state_transition_checks": self.state_transition_checks,
            "state_transition_matches": self.state_transition_matches,
            "state_transition_mismatches": self.state_transition_mismatches,
            "format_violation_count": self.format_violation_count,
            "semantic_violation_count": self.semantic_violation_count,
            "stvr": self.stvr,
            "scene_count": self.scene_count,
            "beat_count": self.beat_count,
            "isolated_scene_count": self.isolated_scene_count,
            "isolated_beat_count": self.isolated_beat_count,
            "cross_scene_beat_link_count": self.cross_scene_beat_link_count,
            "cross_scene_beat_link_possible": self.cross_scene_beat_link_possible,
            "cross_scene_beat_link_coverage": self.cross_scene_beat_link_coverage,
            "cross_chapter_beat_link_count": self.cross_chapter_beat_link_count,
            "cross_chapter_beat_link_possible": self.cross_chapter_beat_link_possible,
            "cross_chapter_beat_link_coverage": self.cross_chapter_beat_link_coverage,
        }


# ---------------------------------------------------------------------------
# 指标计算函数
# ---------------------------------------------------------------------------

def compute_compilation_rate(reports: list[ValidationReport]) -> float:
    """
    计算编译通过率。

    编译通过率 = 成功编译且无 Schema 错误的实验数 / 总实验数

    Args:
        reports: 多次实验的 ValidationReport 列表。

    Returns:
        0.0 ~ 1.0 之间的通过率。
    """
    if not reports:
        return 0.0

    passed = sum(1 for r in reports if r.is_valid)
    rate = passed / len(reports)

    logger.info(
        "编译通过率: %d/%d = %.2f%%",
        passed, len(reports), rate * 100,
    )
    return rate


def compute_bcc(engine: GraphEngine, global_id: str) -> float:
    """
    计算分支条件覆盖率（Branch Condition Coverage）。

    BCC = 已填写结构化 condition_predicate 的 BRANCH 数 / 总 BRANCH 数

    condition_predicate 存储为展平字段：condition_field 非空即表示已填写。

    Args:
        engine: GraphEngine 实例。
        global_id: Global 节点 ID，限定统计范围在本故事内。

    Returns:
        0.0 ~ 1.0 之间的覆盖率；无 BRANCH 时返回 0.0。
    """
    eid_filter = ", _experiment_id: $eid" if engine._experiment_id else ""
    query = (
        f"MATCH (g:Global {{id: $gid{eid_filter}}})-[:HAS_CHAPTER]->(:Chapter)"
        "-[:HAS_SCENE]->(s:Scene)-[r:BRANCH]->(:Scene) "
        "RETURN count(r) AS total, "
        "count(CASE WHEN r.condition_field IS NOT NULL AND r.condition_field <> '' THEN 1 END) AS parsed"
    )
    with engine.client.session(engine.settings.neo4j_database) as session:
        row = session.run(query, gid=global_id, eid=engine._experiment_id).single()
        if row is None:
            return 0.0
        total = row["total"]
        if total == 0:
            return 0.0
        parsed = row["parsed"]
        rate = parsed / total

    logger.info(
        "BCC (Branch Condition Coverage): %d/%d = %.2f%%",
        parsed, total, rate * 100,
    )
    return rate


def summarize_pcr_trace(events: list[Any]) -> PCRMetricSummary:
    """
    将 PCR trace 事件聚合为论文实验所需的 CPR/STVR 指标。

    CPR@1 以“每个 PCR 任务第一次约束检查是否通过”为分子；STVR 以 Actor
    状态路径校验中提交的 state_transitions 为分母，统计 from_value 与图谱当前值
    一致的比例。若某运行没有启用状态路径约束，STVR 分母为 0。
    """
    summary = PCRMetricSummary()

    def _is_format_violation(msg: str) -> bool:
        lowered = msg.lower()
        return any(k in lowered for k in _FORMAT_VIOLATION_KEYWORDS)
    first_event_by_task: dict[str, Any] = {}
    attempts_by_task: dict[str, int] = {}
    task_final_pass: dict[str, bool] = {}
    task_has_format_violation: dict[str, bool] = {}
    task_has_semantic_violation: dict[str, bool] = {}
    first_event_by_layer_l1: dict[str, Any] = {}
    first_event_by_layer_l1b: dict[str, Any] = {}
    first_event_by_layer_l2: dict[str, Any] = {}

    for event in events:
        summary.pcr_constraint_attempts += 1
        if event.passed:
            summary.pcr_constraint_passes += 1
        first_event_by_task.setdefault(event.task_name, event)
        attempts_by_task[event.task_name] = attempts_by_task.get(event.task_name, 0) + 1
        task_final_pass[event.task_name] = task_final_pass.get(event.task_name, False) or bool(event.passed)

        metrics = event.metrics or {}
        layer = str(metrics.get("constraint_layer", "")).lower()
        if layer == "l1":
            first_event_by_layer_l1.setdefault(event.task_name, event)
        elif layer == "l1b":
            first_event_by_layer_l1b.setdefault(event.task_name, event)
        elif layer == "l2":
            first_event_by_layer_l2.setdefault(event.task_name, event)
        # judge_applied=True 表示 Actor 约束中 Judge 已触发（基础层仍为 l1/l1b）
        # 需要同时计入 L2，实现"l1/l1b 任务中有多少还过了 Judge"的双重计数。
        if metrics.get("judge_applied"):
            first_event_by_layer_l2.setdefault(event.task_name, event)

        summary.state_transition_checks += int(metrics.get("state_transition_checks", 0) or 0)
        summary.state_transition_matches += int(metrics.get("state_transition_matches", 0) or 0)
        summary.state_transition_mismatches += int(metrics.get("state_transition_mismatches", 0) or 0)

        if metrics.get("constraint_exception"):
            summary.pcr_constraint_exception_count += 1
            if "timeout" in str(metrics.get("constraint_exception", "")).lower():
                summary.pcr_timeout_count += 1

        if isinstance(getattr(event, "violations", None), list):
            event_has_format_violation = False
            event_has_semantic_violation = False
            has_nonempty_violation = False
            for v in event.violations:
                normalized = str(v).strip()
                if not normalized:
                    continue
                has_nonempty_violation = True
                normalized = re.sub(r"\s+", " ", normalized)
                summary.pcr_violation_topk[normalized] = summary.pcr_violation_topk.get(normalized, 0) + 1
                if _is_format_violation(normalized):
                    summary.format_violation_count += 1
                    event_has_format_violation = True
                else:
                    summary.semantic_violation_count += 1
                    event_has_semantic_violation = True

            if event_has_format_violation:
                task_has_format_violation[event.task_name] = True
            if event_has_semantic_violation:
                task_has_semantic_violation[event.task_name] = True

            if has_nonempty_violation:
                if layer == "l1":
                    summary.pcr_l1_violation_event_count += 1
                if layer == "l1b":
                    summary.pcr_l1b_violation_event_count += 1
                if layer == "l2" or metrics.get("judge_applied"):
                    summary.pcr_l2_violation_event_count += 1

    summary.pcr_task_count = len(first_event_by_task)
    summary.pcr_first_pass_count = sum(1 for event in first_event_by_task.values() if event.passed)
    summary.pcr_final_pass_count = sum(1 for passed in task_final_pass.values() if passed)
    summary.pcr_first_fail_task_count = sum(1 for event in first_event_by_task.values() if not event.passed)
    summary.pcr_repair_success_count = sum(
        1
        for task_name, event in first_event_by_task.items()
        if not event.passed and task_final_pass.get(task_name, False)
    )
    summary.pcr_retry_count_total = sum(max(0, c - 1) for c in attempts_by_task.values())
    summary.pcr_retried_task_count = sum(1 for c in attempts_by_task.values() if c > 1)
    summary.pcr_l1_task_count = len(first_event_by_layer_l1)
    summary.pcr_l1_first_pass_count = sum(
        1 for event in first_event_by_layer_l1.values() if event.passed and event.attempt == 1
    )
    summary.pcr_l1b_task_count = len(first_event_by_layer_l1b)
    summary.pcr_l1b_first_pass_count = sum(
        1 for event in first_event_by_layer_l1b.values() if event.passed and event.attempt == 1
    )
    summary.pcr_l2_task_count = len(first_event_by_layer_l2)
    summary.pcr_l2_first_pass_count = sum(
        1 for event in first_event_by_layer_l2.values() if event.passed and event.attempt == 1
    )
    summary.retry_format_task_count = sum(
        1 for task_name, attempts in attempts_by_task.items()
        if attempts > 1 and task_has_format_violation.get(task_name, False)
    )
    summary.retry_semantic_task_count = sum(
        1 for task_name, attempts in attempts_by_task.items()
        if attempts > 1 and task_has_semantic_violation.get(task_name, False)
    )
    summary.retry_mixed_task_count = sum(
        1 for task_name, attempts in attempts_by_task.items()
        if attempts > 1
        and task_has_format_violation.get(task_name, False)
        and task_has_semantic_violation.get(task_name, False)
    )
    return summary


def compute_logic_bug_rate(
    scripts: list[CompiledScript],
    engines: list[GraphEngine] | None = None,
) -> float:
    """
    计算逻辑 Bug 率。

    逻辑 Bug 率 = 总逻辑 Bug 数 / 总检查点数

    当前检查项：
        1. 孤立场景：Scene 没有任何 NEXT 或 BRANCH 出边（排除最终场景）
        2. 空场景：Scene 没有任何 Beat
        3. 状态引用无效：Beat 的 state_update 引用了不存在的 Character

    Args:
        scripts: 编译后的脚本列表。
        engines: 可选，对应的 GraphEngine 列表（用于深度状态检查）。

    Returns:
        0.0 ~ 1.0 之间的 Bug 率。
    """
    total_checks = 0
    total_bugs = 0

    for script in scripts:
        bugs, checks = _check_script_logic(script)
        total_bugs += bugs
        total_checks += checks

    if total_checks == 0:
        return 0.0

    rate = total_bugs / total_checks

    logger.info(
        "逻辑 Bug 率: %d/%d = %.2f%%",
        total_bugs, total_checks, rate * 100,
    )
    return rate


def evaluate_single(
    engine: GraphEngine,
    script: CompiledScript,
    experiment_id: str = "",
    global_id: str = "",
) -> EvalResult:
    """
    对单次实验的生成结果进行完整评估。

    结合 Schema 校验和逻辑检查，输出 EvalResult。

    Args:
        engine: GraphEngine 实例（用于 Schema 校验）。
        script: 编译后的脚本。
        experiment_id: 实验编号。
        global_id: Global 节点 ID，用于 BCC 计算；为空时跳过 BCC。

    Returns:
        EvalResult: 单次实验的评估结果。
    """
    result = EvalResult(experiment_id=experiment_id)

    # ---- Schema 校验 ----
    validation_report = engine.validate_graph_against_schema()
    result.compilation_passed = validation_report.is_valid
    result.schema_node_errors = len(validation_report.node_errors)
    result.schema_relation_errors = len(validation_report.relation_errors)

    # ---- 统计量 ----
    result.total_chapters = len(script.chapters)
    result.total_scenes = sum(len(ch.scenes) for ch in script.chapters)
    result.total_beats = sum(
        len(sc.beats)
        for ch in script.chapters
        for sc in ch.scenes
    )

    # ---- 逻辑 Bug 检查（单次遍历同时获取计数和描述）----
    _bug_count, _check_count, _bug_msgs = _inspect_script_logic(script)
    result.logic_bugs = _bug_msgs
    result.logic_bug_count = _bug_count
    result.total_check_points = _check_count

    # ---- BCC（分支条件覆盖率）----
    if global_id:
        result.bcc_rate = compute_bcc(engine, global_id)

    # ---- PRR 类可达性指标 ----
    reachability = compute_scene_reachability_metrics(script)
    result.has_path_start_to_end = int(reachability["has_path_start_to_end"])
    result.reachable_scene_count_from_start = int(reachability["reachable_scene_count_from_start"])
    result.unreachable_scene_count = int(reachability["unreachable_scene_count"])
    result.scene_reachability_rate = float(reachability["scene_reachability_rate"])

    # ---- ICRR 章内可达率（各章独立 BFS，无虚拟跨章边）----
    icrr = compute_intra_chapter_reachability_metrics(script)
    result.intra_chapter_reachability_rate = float(icrr["intra_chapter_reachability_rate"])
    result.intra_chapter_reachable_scene_count = int(icrr["intra_chapter_reachable_scene_count"])
    result.intra_chapter_unreachable_scene_count = int(icrr["intra_chapter_unreachable_scene_count"])

    logger.info(
        "实验 '%s' 评估完成: compilation=%s, logic_bugs=%d, bcc=%.2f, "
        "chapters=%d, scenes=%d, beats=%d",
        experiment_id,
        result.compilation_passed,
        result.logic_bug_count,
        result.bcc_rate,
        result.total_chapters,
        result.total_scenes,
        result.total_beats,
    )

    return result


# ---------------------------------------------------------------------------
# 内部：逻辑检查辅助函数
# ---------------------------------------------------------------------------

def _check_script_logic(script: CompiledScript) -> tuple[int, int]:
    """
    检查单个脚本的逻辑 Bug（仅返回计数，供 compute_logic_bug_rate 使用）。

    Returns:
        (bug_count, check_count) 元组。
    """
    bugs, checks, _ = _inspect_script_logic(script)
    return bugs, checks


def _collect_logic_bugs(script: CompiledScript) -> list[str]:
    """
    收集脚本中的所有逻辑 Bug 描述（供 evaluate_single 使用）。

    Returns:
        Bug 描述字符串列表。
    """
    _, _, bug_messages = _inspect_script_logic(script)
    return bug_messages


def compute_scene_reachability_metrics(script: CompiledScript) -> dict[str, float | int]:
    """
    计算场景可达性指标。

    在 VN 的多章节结构中，Scene 间的 NEXT/BRANCH 边只存在于同一章节内部；
    章节间的衔接通过 Beat 级 NEXT_BEAT 边实现，CompiledScene.transitions 中
    不含跨章 Scene→Scene 的边。因此，若仅跟随 transitions 做 BFS，第 2-N 章
    的所有 Scene 都会被错误地标记为"不可达"，导致 scene_reachability_rate
    虚低（典型值 10-25%）。

    修复方法：为每对相邻章节，将当前章末尾的"出口 Scene"（无出边且非结局）
    虚拟连接到下一章第一个 Scene，从而允许 BFS 跨章遍历完整故事图。
    """
    all_scenes = [scene for chapter in script.chapters for scene in chapter.scenes]
    total_scenes = len(all_scenes)
    if total_scenes == 0:
        return {
            "has_path_start_to_end": 0,
            "reachable_scene_count_from_start": 0,
            "unreachable_scene_count": 0,
            "scene_reachability_rate": 0.0,
        }

    scene_by_id = {scene.id: scene for scene in all_scenes}
    
    # 确定故事起始 Scene：优先使用以 _1 结尾的，其次找章内无入边的，最后退化为第一个
    start_scene = None
    if script.chapters and script.chapters[0].scenes:
        first_ch_scenes = script.chapters[0].scenes
        start_candidates = [s for s in first_ch_scenes if s.id.endswith("_1")]
        if start_candidates:
            start_scene = start_candidates[0]
        else:
            in_edges = {t.to_scene_id for s in first_ch_scenes for t in s.transitions}
            entry_points = [s for s in first_ch_scenes if s.id not in in_edges]
            start_scene = entry_points[0] if entry_points else first_ch_scenes[0]
    if not start_scene:
        start_scene = all_scenes[0]

    # 构建 Scene 级邻接表（仅包含显式 NEXT/BRANCH 边）
    adjacency: dict[str, set[str]] = {scene.id: set() for scene in all_scenes}
    for scene in all_scenes:
        for transition in scene.transitions:
            if transition.to_scene_id in scene_by_id:
                adjacency[scene.id].add(transition.to_scene_id)

    # 补充跨章虚拟边：每章末尾无出边的 Scene → 下一章首个 Scene
    # 这反映了 VN 的实际播放逻辑：一章内所有路径结束后自然进入下一章。
    # 注意：此循环只遍历非末章（range(chapters-1)），因此章内被标记 is_ending=True
    # 的场景（如 chapter_end / cliffhanger）是章节过渡，而非真正的故事终点，
    # 同样需要虚拟边连接到下一章，不应排除。
    for ch_idx in range(len(script.chapters) - 1):
        curr_ch_scenes = script.chapters[ch_idx].scenes
        next_ch_scenes = script.chapters[ch_idx + 1].scenes
        if not curr_ch_scenes or not next_ch_scenes:
            continue
        # 寻找下一章的实际起点 Scene ID
        next_candidates = [s for s in next_ch_scenes if s.id.endswith("_1")]
        if next_candidates:
            next_ch_start_id = next_candidates[0].id
        else:
            in_edges = {t.to_scene_id for s in next_ch_scenes for t in s.transitions}
            entry_points = [s.id for s in next_ch_scenes if s.id not in in_edges]
            next_ch_start_id = entry_points[0] if entry_points else next_ch_scenes[0].id

        for scene in curr_ch_scenes:
            # 出口 Scene：无出边、且非 latent（条件分支评估为 false 的隐藏场景）
            # is_ending=True 的章末过渡场景也需要虚拟边（不再排除）
            if (
                len(adjacency[scene.id]) == 0
                and scene.branch_status != "latent"
            ):
                adjacency[scene.id].add(next_ch_start_id)

    # BFS 从第一章第一个 Scene 出发
    reachable: set[str] = set()
    queue: deque[str] = deque([start_scene.id])
    while queue:
        current = queue.popleft()
        if current in reachable:
            continue
        reachable.add(current)
        for nxt in adjacency.get(current, set()):
            if nxt not in reachable:
                queue.append(nxt)

    ending_scene_ids = {scene.id for scene in all_scenes if scene.is_ending}
    if not ending_scene_ids:
        ending_scene_ids = {all_scenes[-1].id}

    has_path_start_to_end = int(any(scene_id in reachable for scene_id in ending_scene_ids))
    reachable_scene_count = len(reachable)
    unreachable_scene_count = max(0, total_scenes - reachable_scene_count)

    return {
        "has_path_start_to_end": has_path_start_to_end,
        "reachable_scene_count_from_start": reachable_scene_count,
        "unreachable_scene_count": unreachable_scene_count,
        "scene_reachability_rate": reachable_scene_count / total_scenes if total_scenes > 0 else 0.0,
    }


def compute_intra_chapter_reachability_metrics(script: CompiledScript) -> dict[str, float | int]:
    """
    计算章内场景可达率（Intra-Chapter Scene Reachability Rate, ICRR）。

    对每个章节单独执行 BFS，只跟随章节内部的 Scene 级边（NEXT / BRANCH / GOTO），
    不依赖任何虚拟跨章边。度量"每章内的分支结构是否完整连通"。

    与 compute_scene_reachability_metrics 的区别：
    - 全局 PRR（scene_reachability_rate）：从故事起点出发、借助虚拟跨章边遍历全图，
      受跨章衔接质量影响。
    - 章内 ICRR（intra_chapter_reachability_rate）：各章独立 BFS，不受跨章衔接影响，
      纯粹反映单章内分支拓扑的连通性，适合对比不同消融组在"章节内叙事质量"上的差异。

    Returns:
        {
            "intra_chapter_reachability_rate": 各章章内可达率的均值（0-1），
            "intra_chapter_reachable_scene_count": 全局累计章内可达场景数，
            "intra_chapter_unreachable_scene_count": 全局累计章内不可达场景数，
        }
    """
    if not script.chapters:
        return {
            "intra_chapter_reachability_rate": 0.0,
            "intra_chapter_reachable_scene_count": 0,
            "intra_chapter_unreachable_scene_count": 0,
        }

    chapter_rates: list[float] = []
    total_reachable = 0
    total_unreachable = 0

    for chapter in script.chapters:
        scenes = chapter.scenes
        if not scenes:
            continue

        scene_ids = {scene.id for scene in scenes}
        # 仅保留指向本章内场景的边
        adjacency: dict[str, set[str]] = {scene.id: set() for scene in scenes}
        for scene in scenes:
            for transition in scene.transitions:
                if transition.to_scene_id in scene_ids:
                    adjacency[scene.id].add(transition.to_scene_id)

        # BFS 从本章起始 Scene 出发
        start_candidates = [s for s in scenes if s.id.endswith("_1")]
        if start_candidates:
            start_id = start_candidates[0].id
        else:
            in_edges = {t.to_scene_id for s in scenes for t in s.transitions}
            entry_points = [s.id for s in scenes if s.id not in in_edges]
            start_id = entry_points[0] if entry_points else scenes[0].id
        reachable: set[str] = set()
        queue: deque[str] = deque([start_id])
        while queue:
            current = queue.popleft()
            if current in reachable:
                continue
            reachable.add(current)
            for nxt in adjacency.get(current, set()):
                if nxt not in reachable:
                    queue.append(nxt)

        n = len(scenes)
        r = len(reachable)
        total_reachable += r
        total_unreachable += (n - r)
        chapter_rates.append(r / n if n > 0 else 1.0)

    avg_rate = sum(chapter_rates) / len(chapter_rates) if chapter_rates else 0.0
    return {
        "intra_chapter_reachability_rate": avg_rate,
        "intra_chapter_reachable_scene_count": total_reachable,
        "intra_chapter_unreachable_scene_count": total_unreachable,
    }


def compute_connectivity_metrics(
    engine: GraphEngine,
    script: CompiledScript,
    global_id: str,
) -> dict[str, int]:
    scene_count = sum(len(ch.scenes) for ch in script.chapters)
    beat_count = sum(len(sc.beats) for ch in script.chapters for sc in ch.scenes)

    scene_boundaries: set[tuple[str, str]] = set()
    chapter_boundaries: set[tuple[str, str]] = set()

    for chapter_idx, chapter in enumerate(script.chapters):
        for scene_idx, scene in enumerate(chapter.scenes):
            if scene_idx + 1 < len(chapter.scenes):
                scene_boundaries.add((scene.id, chapter.scenes[scene_idx + 1].id))
        if chapter_idx + 1 < len(script.chapters):
            chapter_boundaries.add((chapter.id, script.chapters[chapter_idx + 1].id))

    cross_scene_beat_link_possible = len(scene_boundaries)
    cross_chapter_beat_link_possible = len(chapter_boundaries)

    scene_ids = [sc.id for ch in script.chapters for sc in ch.scenes]
    if not scene_ids:
        return {
            "scene_count": 0,
            "beat_count": 0,
            "isolated_scene_count": 0,
            "isolated_beat_count": 0,
            "cross_scene_beat_link_count": 0,
            "cross_scene_beat_link_possible": 0,
            "cross_chapter_beat_link_count": 0,
            "cross_chapter_beat_link_possible": 0,
        }

    eid_filter = ", _experiment_id: $eid" if engine._experiment_id else ""
    with engine.client.session(engine.settings.neo4j_database) as session:
        isolated_scene_row = session.run(
            f"""
            MATCH (g:Global {{id: $gid{eid_filter}}})-[:HAS_CHAPTER]->(:Chapter)-[:HAS_SCENE]->(s:Scene)
            WHERE NOT (s)-[:NEXT|BRANCH]->(:Scene)
              AND NOT (:Scene)-[:NEXT|BRANCH]->(s)
            RETURN count(s) AS cnt
            """,
            gid=global_id,
            eid=engine._experiment_id,
        ).single()

        isolated_beat_row = session.run(
            f"""
            MATCH (g:Global {{id: $gid{eid_filter}}})-[:HAS_CHAPTER]->(:Chapter)-[:HAS_SCENE]->(:Scene)-[:HAS_BEAT]->(b:Beat)
            WHERE NOT (b)-[:NEXT_BEAT]->(:Beat)
              AND NOT (:Beat)-[:NEXT_BEAT]->(b)
            RETURN count(b) AS cnt
            """,
            gid=global_id,
            eid=engine._experiment_id,
        ).single()

        bridge_rows = session.run(
            f"""
            MATCH (g:Global {{id: $gid{eid_filter}}})-[:HAS_CHAPTER]->(c1:Chapter)-[:HAS_SCENE]->(s1:Scene)-[:HAS_BEAT]->(b1:Beat)
            MATCH (b1)-[:NEXT_BEAT]->(b2:Beat)<-[:HAS_BEAT]-(s2:Scene)<-[:HAS_SCENE]-(c2:Chapter)<-[:HAS_CHAPTER]-(g)
            RETURN DISTINCT c1.id AS from_chapter, s1.id AS from_scene, c2.id AS to_chapter, s2.id AS to_scene
            """,
            gid=global_id,
            eid=engine._experiment_id,
        )

        cross_scene_bridges: set[tuple[str, str]] = set()
        cross_chapter_bridges: set[tuple[str, str]] = set()
        for row in bridge_rows:
            scene_pair = (row["from_scene"], row["to_scene"])
            chapter_pair = (row["from_chapter"], row["to_chapter"])

            if scene_pair in scene_boundaries:
                cross_scene_bridges.add(scene_pair)
            if chapter_pair in chapter_boundaries:
                cross_chapter_bridges.add(chapter_pair)

    return {
        "scene_count": scene_count,
        "beat_count": beat_count,
        "isolated_scene_count": int((isolated_scene_row or {}).get("cnt", 0)),
        "isolated_beat_count": int((isolated_beat_row or {}).get("cnt", 0)),
        "cross_scene_beat_link_count": len(cross_scene_bridges),
        "cross_scene_beat_link_possible": cross_scene_beat_link_possible,
        "cross_chapter_beat_link_count": len(cross_chapter_bridges),
        "cross_chapter_beat_link_possible": cross_chapter_beat_link_possible,
    }


def _inspect_script_logic(script: CompiledScript) -> tuple[int, int, list[str]]:
    """
    单次遍历脚本，同时返回 bug 计数、check 计数和 bug 描述列表。

    Returns:
        (bug_count, check_count, bug_messages) 三元组。
    """
    bug_count = 0
    check_count = 0
    bug_messages: list[str] = []

    for ch in script.chapters:
        all_scene_ids = {sc.id for sc in ch.scenes}

        for i, scene in enumerate(ch.scenes):
            is_last_scene = (i == len(ch.scenes) - 1)

            # 检查 1：空场景（没有 Beat），latent 场景是有意跳过的，不计
            check_count += 1
            if len(scene.beats) == 0 and scene.branch_status != "latent":
                bug_count += 1
                bug_messages.append(f"空场景: Scene '{scene.id}' 没有任何 Beat")

            # 检查 2：非最终场景是否有出边，latent 和结局场景没有出边，不计
            if not is_last_scene and scene.branch_status != "latent" and not scene.is_ending:
                check_count += 1
                if len(scene.transitions) == 0:
                    bug_count += 1
                    bug_messages.append(
                        f"孤立场景: Scene '{scene.id}' 不是最终场景但没有出边"
                    )

            # 检查 3：transition 引用的 scene_id 是否存在
            # 检查 4：BRANCH 必须有 condition
            for t in scene.transitions:
                check_count += 1
                if t.to_scene_id not in all_scene_ids:
                    bug_count += 1
                    bug_messages.append(
                        f"无效引用: Scene '{scene.id}' 的 transition "
                        f"引用了不存在的 '{t.to_scene_id}'"
                    )
                if t.type == "BRANCH":
                    check_count += 1
                    if not t.condition:
                        bug_count += 1
                        bug_messages.append(
                            f"缺少条件: Scene '{scene.id}' 的 BRANCH "
                            f"到 '{t.to_scene_id}' 没有 condition"
                        )

    return bug_count, check_count, bug_messages
