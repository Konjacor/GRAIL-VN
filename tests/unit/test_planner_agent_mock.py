"""
Planner Agent 单元测试（使用 Mock Provider）。

验证 Planner 的完整管线：Mock LLM → JSON 修复 → PlannerOutput 校验。
"""

from __future__ import annotations

import sys
from pathlib import Path

from vngen.llm.providers.deepseek_provider import DeepSeekProvider

_project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "src"))

from tests.fixtures.mini_graph_payloads import MOCK_PLANNER_RESPONSE
from vngen.agents.planner_agent import PlannerAgent
from vngen.llm.providers.mock_provider import MockProvider


def test_planner_agent_generates_multiple_chapters() -> None:
    """Planner 应返回包含多个 Chapter 的 PlannerOutput。"""
    agent = PlannerAgent(provider=MockProvider(fixed_response=MOCK_PLANNER_RESPONSE))
    result = agent.run("日常校园故事")

    assert result

    assert result.global_id == "g1"
    assert result.theme == "mystery"
    assert result.goal == "find truth"
    assert len(result.chapters) == 2
    assert result.chapters[0].chapter_id == "c1"
    assert result.chapters[1].chapter_id == "c2"


def test_planner_output_chapter_summaries() -> None:
    """每个 Chapter 应包含有意义的 summary。"""
    agent = PlannerAgent(provider=MockProvider(fixed_response=MOCK_PLANNER_RESPONSE))
    result = agent.run("悬疑推理故事")

    for chapter in result.chapters:
        assert isinstance(chapter.summary, str)
        assert len(chapter.summary) > 0
