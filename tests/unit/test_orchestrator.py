"""
Orchestrator 集成测试（使用 MockProvider + Mock Neo4j）。

验证完整的编排链路：Planner → Director → Actor 都能成功执行，
并正确调用 GraphEngine 的写入方法。
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

_project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "src"))

from tests.fixtures.mini_graph_payloads import (
    MOCK_ACTOR_PLAN_RESPONSE,
    MOCK_ACTOR_REALIZE_RESPONSE,
    MOCK_ACTOR_RESPONSE,
    MOCK_ARTIST_RESPONSE,
    MOCK_DIRECTOR_PLAN_RESPONSE,
    MOCK_DIRECTOR_REALIZE_RESPONSE,
    MOCK_MUSICIAN_RESPONSE,
    MOCK_PLANNER_RESPONSE,
)
from tests.unit.conftest import MockSession
from vngen.llm.providers.mock_provider import MockProvider
from vngen.orchestration.orchestrator import (
    Orchestrator,
)
from vngen.config.settings import get_settings
from vngen.graph.graph_engine import GraphEngine


def _make_engine() -> GraphEngine:
    """创建一个 Mock 化的 GraphEngine。"""
    schema_path = (
        Path(__file__).resolve().parents[2]
        / "src" / "vngen" / "config" / "schema.yaml"
    )
    engine = GraphEngine(schema_path=schema_path)
    session = MockSession()

    # query_context_for_llm 返回空结果（mock 场景下无需真实图谱数据）
    result_mock = MagicMock()
    result_mock.single.return_value = None
    session.run.return_value = result_mock

    engine.client.session = MagicMock(return_value=session)
    return engine


def test_orchestrator_full_pipeline_with_mock(monkeypatch) -> None:
    """
    使用 MockProvider 的全链路测试。

    验证 Orchestrator 能走通 Planner → Director → Actor → Artist → Musician。

    编排是深度优先的：
      Planner
      → Director(c1)
        → Actor(s1_1), Artist(s1_1), Musician(s1_1)
        → Actor(s1_2), Artist(s1_2), Musician(s1_2)
      → Director(c2)
        → Actor(s1_1), Artist(s1_1), Musician(s1_1)
        → Actor(s1_2), Artist(s1_2), Musician(s1_2)
    """
    monkeypatch.setenv("GENERATION_MODE", "bulk")
    monkeypatch.setenv("PLAN_MODE", "free")
    monkeypatch.setenv("ENABLE_NARRATOR", "false")
    monkeypatch.setenv("ENABLE_COMPRESSOR", "false")
    monkeypatch.setenv("ENABLE_JIT_CASTING", "false")
    monkeypatch.setenv("ENABLE_JIT_CHARACTER_BOOST", "false")
    monkeypatch.setenv("ENABLE_BRANCH_EVALUATION", "false")
    monkeypatch.setenv("ENABLE_ARTIST", "true")
    monkeypatch.setenv("ENABLE_MUSICIAN", "true")
    monkeypatch.setenv("TARGET_SCENE_COUNT", "0")
    monkeypatch.setenv("TARGET_BEAT_COUNT", "0")
    monkeypatch.setenv("ENABLE_CONSTRAIN_JUDGE", "false")
    get_settings.cache_clear()

    mock = MockProvider(response_queue=[
        # Planner
        MOCK_PLANNER_RESPONSE,
        # Director for c1
        MOCK_DIRECTOR_PLAN_RESPONSE,
        MOCK_DIRECTOR_REALIZE_RESPONSE,
        # Actor for s1_1 (c1), Artist for s1_1 (c1), Musician for s1_1 (c1)
        MOCK_ACTOR_PLAN_RESPONSE,
        MOCK_ACTOR_REALIZE_RESPONSE,
        MOCK_ARTIST_RESPONSE,
        MOCK_MUSICIAN_RESPONSE,
        # Actor for s1_2 (c1), Artist for s1_2 (c1), Musician for s1_2 (c1)
        MOCK_ACTOR_PLAN_RESPONSE,
        MOCK_ACTOR_REALIZE_RESPONSE,
        MOCK_ARTIST_RESPONSE,
        MOCK_MUSICIAN_RESPONSE,
        # Director for c2
        MOCK_DIRECTOR_PLAN_RESPONSE,
        MOCK_DIRECTOR_REALIZE_RESPONSE,
        # Actor for s1_1 (c2), Artist for s1_1 (c2), Musician for s1_1 (c2)
        MOCK_ACTOR_PLAN_RESPONSE,
        MOCK_ACTOR_REALIZE_RESPONSE,
        MOCK_ARTIST_RESPONSE,
        MOCK_MUSICIAN_RESPONSE,
        # Actor for s1_2 (c2), Artist for s1_2 (c2), Musician for s1_2 (c2)
        MOCK_ACTOR_PLAN_RESPONSE,
        MOCK_ACTOR_REALIZE_RESPONSE,
        MOCK_ARTIST_RESPONSE,
        MOCK_MUSICIAN_RESPONSE,
    ])

    engine = _make_engine()
    orchestrator = Orchestrator(
        engine=engine,
        provider=mock,
    )

    result = orchestrator.run("校园日常温馨故事")

    # 验证基本结构
    assert result.planner_output is not None
    assert result.planner_output.global_id == "g1"
    assert len(result.planner_output.chapters) == 2

    # 验证 Director 输出（2 个 Chapter 各一次）
    assert len(result.director_outputs) == 2

    # 验证 Actor 输出（每个 Director 产生 2 个 Scene，共 4 个）
    assert len(result.actor_outputs) == 4

    # 验证 Artist 和 Musician 输出
    assert len(result.artist_outputs) == 4
    assert len(result.musician_outputs) == 4


def test_orchestrator_without_artist_musician(monkeypatch) -> None:
    """禁用 Artist 和 Musician 时，应正常完成且不产生资源提示词。"""
    monkeypatch.setenv("GENERATION_MODE", "bulk")
    monkeypatch.setenv("PLAN_MODE", "free")
    monkeypatch.setenv("ENABLE_NARRATOR", "false")
    monkeypatch.setenv("ENABLE_COMPRESSOR", "false")
    monkeypatch.setenv("ENABLE_JIT_CASTING", "false")
    monkeypatch.setenv("ENABLE_JIT_CHARACTER_BOOST", "false")
    monkeypatch.setenv("ENABLE_BRANCH_EVALUATION", "false")
    monkeypatch.setenv("ENABLE_ARTIST", "false")
    monkeypatch.setenv("ENABLE_MUSICIAN", "false")
    monkeypatch.setenv("TARGET_SCENE_COUNT", "0")
    monkeypatch.setenv("TARGET_BEAT_COUNT", "0")
    monkeypatch.setenv("ENABLE_CONSTRAIN_JUDGE", "false")
    get_settings.cache_clear()

    mock = MockProvider(response_queue=[
        # Planner
        MOCK_PLANNER_RESPONSE,
        # Director for c1
        MOCK_DIRECTOR_PLAN_RESPONSE,
        MOCK_DIRECTOR_REALIZE_RESPONSE,
        # Actor for s1_1 (c1), Actor for s1_2 (c1)
        MOCK_ACTOR_PLAN_RESPONSE,
        MOCK_ACTOR_REALIZE_RESPONSE,
        MOCK_ACTOR_PLAN_RESPONSE,
        MOCK_ACTOR_REALIZE_RESPONSE,
        # Director for c2
        MOCK_DIRECTOR_PLAN_RESPONSE,
        MOCK_DIRECTOR_REALIZE_RESPONSE,
        # Actor for s1_1 (c2), Actor for s1_2 (c2)
        MOCK_ACTOR_PLAN_RESPONSE,
        MOCK_ACTOR_REALIZE_RESPONSE,
        MOCK_ACTOR_PLAN_RESPONSE,
        MOCK_ACTOR_REALIZE_RESPONSE,
    ])

    engine = _make_engine()
    orchestrator = Orchestrator(
        engine=engine,
        provider=mock,
    )

    result = orchestrator.run("简单故事")

    assert result.planner_output is not None
    assert len(result.artist_outputs) == 0
    assert len(result.musician_outputs) == 0
    assert len(result.actor_outputs) == 4


def test_orchestrator_graph_writes(monkeypatch) -> None:
    """验证 Orchestrator 确实调用了 GraphEngine 的写入方法。"""
    monkeypatch.setenv("GENERATION_MODE", "bulk")
    monkeypatch.setenv("PLAN_MODE", "free")
    monkeypatch.setenv("ENABLE_NARRATOR", "false")
    monkeypatch.setenv("ENABLE_COMPRESSOR", "false")
    monkeypatch.setenv("ENABLE_JIT_CASTING", "false")
    monkeypatch.setenv("ENABLE_JIT_CHARACTER_BOOST", "false")
    monkeypatch.setenv("ENABLE_BRANCH_EVALUATION", "false")
    monkeypatch.setenv("ENABLE_ARTIST", "false")
    monkeypatch.setenv("ENABLE_MUSICIAN", "false")
    monkeypatch.setenv("TARGET_SCENE_COUNT", "0")
    monkeypatch.setenv("TARGET_BEAT_COUNT", "0")
    monkeypatch.setenv("ENABLE_CONSTRAIN_JUDGE", "false")
    get_settings.cache_clear()

    mock = MockProvider(response_queue=[
        MOCK_PLANNER_RESPONSE,
        MOCK_DIRECTOR_PLAN_RESPONSE,
        MOCK_DIRECTOR_REALIZE_RESPONSE,
        MOCK_ACTOR_PLAN_RESPONSE,
        MOCK_ACTOR_REALIZE_RESPONSE,
        MOCK_ACTOR_PLAN_RESPONSE,
        MOCK_ACTOR_REALIZE_RESPONSE,
        MOCK_DIRECTOR_PLAN_RESPONSE,
        MOCK_DIRECTOR_REALIZE_RESPONSE,
        MOCK_ACTOR_PLAN_RESPONSE,
        MOCK_ACTOR_REALIZE_RESPONSE,
        MOCK_ACTOR_PLAN_RESPONSE,
        MOCK_ACTOR_REALIZE_RESPONSE,
    ])

    engine = _make_engine()
    orchestrator = Orchestrator(
        engine=engine,
        provider=mock,
    )

    result = orchestrator.run("测试故事")

    # session.run 应该被调用多次（upsert_node + upsert_edge）
    session = engine.client.session.return_value
    assert session.run.call_count > 0, "应有图谱写入操作"

    # 验证调用次数 > 总节点数（Global + 2 Chapter + 4 Scene + 8 Beat + 关系）
    assert session.run.call_count >= 10
