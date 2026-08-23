"""
Plan-Constrain-Realize (PCR) 通用管线。

这是 VNGen 多智能体系统的核心编排范式，将内容生成分解为三个阶段：

    1. **Plan（规划）** — 生成结构化意图（如 Beat 大纲、场景走向）
    2. **Constrain（约束检查）** — 对照图谱状态机检查可执行性
       （库存是否满足、分支条件是否合法、角色约束等）
    3. **Realize（实现）** — 在满足约束的条件下生成最终内容并回写图谱

设计考量：
    - PCR 被抽象为可复用的工具函数，不依赖任何特定 Agent
    - 内置重试机制：如果 Constrain 阶段检查失败，可自动重新 Plan
    - 每个阶段的逻辑由调用方通过回调函数注入，保持最大灵活性

适用场景：
    - Actor 生成 Beat（先规划对话走向 → 检查角色状态约束 → 生成最终台词）
    - Director 生成 Scene（先规划场景跳转 → 检查分支条件合法性 → 创建场景节点）
    - Artist/Musician 生成资源 Prompt（先确认风格上下文 → 检查一致性约束 → 生成提示词）
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Generic, Iterator, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")  # Plan 阶段输出类型
R = TypeVar("R")  # Realize 阶段输出类型


# ---------------------------------------------------------------------------
# 约束检查结果
# ---------------------------------------------------------------------------

@dataclass
class ConstraintResult:
    """
    约束检查的结果。

    Attributes:
        passed: 是否通过约束检查。
        violations: 违规项列表（每项为描述字符串）。
        suggestions: 对 Plan 的修正建议（Constrain 失败时提供给重新 Plan 的上下文）。
        metrics: 约束阶段产生的可选统计信息，用于实验评测聚合。
    """

    passed: bool = True
    violations: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class PCRResult(Generic[R]):
    """
    PCR 管线的最终输出。

    Attributes:
        success: 整个管线是否成功完成。
        output: Realize 阶段的输出（成功时有值）。
        attempts: 总尝试次数。
        final_violations: 最后一次 Constrain 的违规列表（失败时有值）。
    """

    success: bool
    output: R | None = None
    attempts: int = 1
    final_violations: list[str] = field(default_factory=list)


@dataclass
class PCRTraceEvent:
    """一次 PCR 约束检查尝试的轻量级记录。"""

    task_name: str
    attempt: int
    passed: bool
    violation_count: int = 0
    violations: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


class ConstraintFeedback(dict):
    """兼容 dict 访问和字符串 prompt 注入的约束反馈对象。"""

    def __init__(self, violations: list[str], suggestions: list[str] | None = None) -> None:
        super().__init__(
            violations=violations,
            suggestions=suggestions or [],
        )

    def __str__(self) -> str:
        feedback_lines = ["违规项："] + [f"  - {v}" for v in self["violations"]]
        if self["suggestions"]:
            feedback_lines += ["修正建议："] + [f"  - {s}" for s in self["suggestions"]]
        return "\n".join(feedback_lines)


_ACTIVE_PCR_TRACE: ContextVar[list[PCRTraceEvent] | None] = ContextVar(
    "active_pcr_trace",
    default=None,
)


@contextmanager
def collect_pcr_trace() -> Iterator[list[PCRTraceEvent]]:
    """
    收集当前上下文内所有 PCR 约束检查事件。

    该 collector 主要供实验评测使用，不影响生成逻辑。ContextVar 使并发测试或嵌套
    调用时不会污染其他运行。
    """
    events: list[PCRTraceEvent] = []
    token = _ACTIVE_PCR_TRACE.set(events)
    try:
        yield events
    finally:
        _ACTIVE_PCR_TRACE.reset(token)


def _record_trace_event(event: PCRTraceEvent) -> None:
    events = _ACTIVE_PCR_TRACE.get()
    if events is not None:
        events.append(event)


# ---------------------------------------------------------------------------
# 类型别名：三个阶段的回调函数签名
# ---------------------------------------------------------------------------

# Plan 函数：(上下文) → 结构化意图
PlanFn = Callable[[dict[str, Any]], T]

# Constrain 函数：(plan 结果, 上下文) → 约束检查结果
ConstrainFn = Callable[[T, dict[str, Any]], ConstraintResult]

# Realize 函数：(plan 结果, 上下文) → 最终产出
RealizeFn = Callable[[T, dict[str, Any]], R]


# ---------------------------------------------------------------------------
# PCR 执行器
# ---------------------------------------------------------------------------

def run_pcr(
    task_name: str,
    plan_fn: PlanFn,
    constrain_fn: ConstrainFn,
    realize_fn: RealizeFn,
    context: dict[str, Any] | None = None,
    max_retries: int = 2,
) -> PCRResult:
    """
    执行 Plan-Constrain-Realize 管线。

    流程::

        for attempt in range(1 + max_retries):
            1. plan = plan_fn(context)
            2. constraint = constrain_fn(plan, context)
            3. if constraint.passed:
                   output = realize_fn(plan, context)
                   return PCRResult(success=True, output=output)
               else:
                   context["constraint_feedback"] = constraint
                   retry...

    Args:
        task_name: 任务名称（用于日志标识）。
        plan_fn: Plan 阶段的回调函数。
        constrain_fn: Constrain 阶段的回调函数。
        realize_fn: Realize 阶段的回调函数。
        context: 共享上下文字典，贯穿三个阶段。
        max_retries: Constrain 失败时的最大重试次数（不含首次）。

    Returns:
        PCRResult: 包含成功/失败状态和最终输出。
    """
    ctx = context or {}
    last_violations: list[str] = []

    for attempt in range(1 + max_retries):
        logger.info(
            "[PCR] 任务 '%s' — 第 %d/%d 次尝试",
            task_name, attempt + 1, max_retries + 1,
        )

        # ---- 阶段 1：Plan ----
        try:
            plan = plan_fn(ctx)
            logger.info("[PCR] Plan 阶段完成")
        except Exception as exc:
            logger.error("[PCR] Plan 阶段异常 (task=%s, attempt=%d): %s", task_name, attempt + 1, exc)
            last_violations = [f"Plan 阶段异常（LLM 解析失败）: {exc}"]
            # Plan 异常（空 JSON、Pydantic 解析失败等）是 LLM 暂时性失败，可重试。
            # 与 Constrain 异常保持一致：continue 进入下次重试，最后一次才放弃。
            if attempt < max_retries:
                logger.warning("[PCR] Plan 异常，将重试 (task=%s)", task_name)
                ctx["constraint_feedback"] = ConstraintFeedback(last_violations)
                continue
            return PCRResult(
                success=False,
                output=None,
                attempts=attempt + 1,
                final_violations=last_violations,
            )

        # ---- 阶段 2：Constrain ----
        try:
            constraint = constrain_fn(plan, ctx)
        except Exception as exc:
            logger.error("[PCR] Constrain 阶段异常 (task=%s): %s", task_name, exc)
            last_violations = [f"Constrain 阶段异常: {exc}"]
            _record_trace_event(PCRTraceEvent(
                task_name=task_name,
                attempt=attempt + 1,
                passed=False,
                violation_count=1,
                violations=[f"Constrain 阶段异常: {exc}"],
                metrics={"constraint_exception": str(exc)},
            ))
            ctx["constraint_feedback"] = ConstraintFeedback(last_violations)
            continue

        _record_trace_event(PCRTraceEvent(
            task_name=task_name,
            attempt=attempt + 1,
            passed=constraint.passed,
            violation_count=len(constraint.violations),
            violations=list(constraint.violations),
            metrics=dict(constraint.metrics),
        ))

        if constraint.passed:
            logger.info("[PCR] Constrain 阶段通过，进入 Realize")

            # ---- 阶段 3：Realize ----
            try:
                output = realize_fn(plan, ctx)
                logger.info("[PCR] Realize 阶段完成，任务 '%s' 成功", task_name)
                return PCRResult(
                    success=True,
                    output=output,
                    attempts=attempt + 1,
                )
            except Exception as exc:
                logger.error("[PCR] Realize 阶段异常 (task=%s): %s", task_name, exc)
                return PCRResult(
                    success=False,
                    output=None,
                    attempts=attempt + 1,
                    final_violations=[f"Realize 阶段异常: {exc}"],
                )
        else:
            # Constrain 失败，记录违规并准备重试
            last_violations = constraint.violations
            logger.warning(
                "[PCR] Constrain 阶段未通过（违规 %d 项）: %s",
                len(constraint.violations),
                constraint.violations,
            )
            logger.info(
                "[PGCR_CASE][RETRY] task=%s attempt=%d layer=%s violations=%s suggestions=%s",
                task_name,
                attempt + 1,
                str((constraint.metrics or {}).get("constraint_layer_effective") or (constraint.metrics or {}).get("constraint_layer") or "unknown").upper(),
                constraint.violations,
                constraint.suggestions,
            )

            # 注入上下文，让下一轮 Plan 能参考；该对象可作为 dict 读取，也可转成字符串放入 prompt。
            ctx["constraint_feedback"] = ConstraintFeedback(
                constraint.violations,
                constraint.suggestions,
            )

    # 所有重试耗尽
    logger.error(
        "[PCR] 任务 '%s' 在 %d 次尝试后仍未通过约束检查",
        task_name, max_retries + 1,
    )
    return PCRResult(
        success=False,
        output=None,
        attempts=max_retries + 1,
        final_violations=last_violations,
    )
