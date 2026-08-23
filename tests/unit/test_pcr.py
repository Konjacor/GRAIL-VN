"""
PCR 管线单元测试。

使用纯函数回调验证 Plan-Constrain-Realize 的三阶段流程：
    - 一次通过（Constrain 成功）
    - 重试后通过（首次 Constrain 失败，重试成功）
    - 完全失败（所有重试耗尽）
"""

from __future__ import annotations

import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_project_root / "src"))

from vngen.orchestration.pcr import ConstraintResult, PCRResult, run_pcr


# ---------------------------------------------------------------------------
# 一次通过
# ---------------------------------------------------------------------------

def test_pcr_passes_on_first_attempt() -> None:
    """Constrain 首次通过时，直接进入 Realize 并返回成功。"""
    result = run_pcr(
        task_name="test_pass",
        plan_fn=lambda ctx: {"plan": "ok"},
        constrain_fn=lambda plan, ctx: ConstraintResult(passed=True),
        realize_fn=lambda plan, ctx: {"output": "done"},
        max_retries=2,
    )

    assert result.success is True
    assert result.output == {"output": "done"}
    assert result.attempts == 1


# ---------------------------------------------------------------------------
# 重试后通过
# ---------------------------------------------------------------------------

def test_pcr_retries_and_passes() -> None:
    """首次 Constrain 失败，第二次通过。"""
    call_count = {"n": 0}

    def constrain_with_retry(plan, ctx):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return ConstraintResult(
                passed=False,
                violations=["第一次不过"],
                suggestions=["修正建议"],
            )
        return ConstraintResult(passed=True)

    result = run_pcr(
        task_name="test_retry",
        plan_fn=lambda ctx: "plan_data",
        constrain_fn=constrain_with_retry,
        realize_fn=lambda plan, ctx: "final_output",
        max_retries=2,
    )

    assert result.success is True
    assert result.output == "final_output"
    assert result.attempts == 2


# ---------------------------------------------------------------------------
# 完全失败
# ---------------------------------------------------------------------------

def test_pcr_exhausts_retries() -> None:
    """所有重试耗尽后返回失败。"""
    result = run_pcr(
        task_name="test_fail",
        plan_fn=lambda ctx: "plan",
        constrain_fn=lambda plan, ctx: ConstraintResult(
            passed=False, violations=["始终不过"]
        ),
        realize_fn=lambda plan, ctx: "never_reached",
        max_retries=1,
    )

    assert result.success is False
    assert result.output is None
    assert result.attempts == 2  # 首次 + 1 次重试
    assert "始终不过" in result.final_violations


# ---------------------------------------------------------------------------
# 约束反馈注入
# ---------------------------------------------------------------------------

def test_pcr_injects_constraint_feedback() -> None:
    """Constrain 失败时，反馈应被注入到 context 中供下次 Plan 使用。"""
    received_feedback = {}

    def plan_with_feedback(ctx):
        if "constraint_feedback" in ctx:
            received_feedback.update(ctx["constraint_feedback"])
        return "plan"

    call_count = {"n": 0}

    def constrain_fail_then_pass(plan, ctx):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return ConstraintResult(
                passed=False,
                violations=["问题A"],
                suggestions=["建议X"],
            )
        return ConstraintResult(passed=True)

    run_pcr(
        task_name="test_feedback",
        plan_fn=plan_with_feedback,
        constrain_fn=constrain_fail_then_pass,
        realize_fn=lambda plan, ctx: "done",
        max_retries=2,
    )

    assert "violations" in received_feedback
    assert received_feedback["violations"] == ["问题A"]
    assert received_feedback["suggestions"] == ["建议X"]


# ---------------------------------------------------------------------------
# Plan 阶段异常
# ---------------------------------------------------------------------------

def test_pcr_returns_failure_on_plan_error() -> None:
    """Plan 阶段抛出异常时应返回失败结果，供上层编排收集错误。"""
    result = run_pcr(
        task_name="test_plan_error",
        plan_fn=lambda ctx: (_ for _ in ()).throw(
            ValueError("plan 故障")
        ),
        constrain_fn=lambda plan, ctx: ConstraintResult(passed=True),
        realize_fn=lambda plan, ctx: "ok",
    )

    assert result.success is False
    assert result.output is None
    assert result.final_violations == ["Plan 阶段异常: plan 故障"]
