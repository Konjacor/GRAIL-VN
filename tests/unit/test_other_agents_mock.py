"""
Director / Actor / Artist / Musician Agent 单元测试（使用 Mock Provider）。

验证每个 Agent 的完整管线：Mock LLM → JSON 修复 → 结构化输出校验。
所有测试使用 fixtures/mini_graph_payloads.py 中的预定义 Mock 响应。
"""

from __future__ import annotations

import sys
from pathlib import Path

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
)
from vngen.agents.actor_agent import ActorAgent
from vngen.agents.artist_agent import ArtistAgent
from vngen.agents.director_agent import DirectorAgent
from vngen.agents.musician_agent import MusicianAgent
from vngen.llm.providers.mock_provider import MockProvider


# ---------------------------------------------------------------------------
# Director Agent 测试
# ---------------------------------------------------------------------------

class TestDirectorAgent:
    """Director Agent 相关测试。"""

    def test_generates_multiple_scenes(self) -> None:
        """Director 应返回包含多个 Scene 的 DirectorOutput。"""
        agent = DirectorAgent(
            provider=MockProvider(response_queue=[
                MOCK_DIRECTOR_PLAN_RESPONSE,
                MOCK_DIRECTOR_REALIZE_RESPONSE,
            ])
        )
        result = agent.run("第一章开端", "{}")

        assert len(result.scenes) == 2
        assert result.scenes[0].scene_id == "s1_1"
        assert result.scenes[1].scene_id == "s1_2"

    def test_generates_transitions(self) -> None:
        """Director 应返回场景之间的流转关系。"""
        agent = DirectorAgent(
            provider=MockProvider(response_queue=[
                MOCK_DIRECTOR_PLAN_RESPONSE,
                MOCK_DIRECTOR_REALIZE_RESPONSE,
            ])
        )
        result = agent.run("第一章开端", "{}")

        assert len(result.transitions) == 1
        assert result.transitions[0].type == "NEXT"
        assert result.transitions[0].from_scene_id == "s1_1"
        assert result.transitions[0].to_scene_id == "s1_2"
        assert result.transitions[0].condition is None


# ---------------------------------------------------------------------------
# Actor Agent 测试
# ---------------------------------------------------------------------------

class TestActorAgent:
    """Actor Agent 相关测试。"""

    def test_generates_multiple_beats(self) -> None:
        """Actor 应返回包含多个 Beat 的 ActorOutput。"""
        agent = ActorAgent(
            provider=MockProvider(response_queue=[
                MOCK_ACTOR_PLAN_RESPONSE,
                MOCK_ACTOR_REALIZE_RESPONSE,
            ])
        )
        result = agent.run("教室相遇", '{"Alice": {}}', "不能跳过关键事件")

        assert len(result.beats) == 2
        assert result.beats[0].beat_id == "b1_1_1"
        assert result.beats[0].speaker == "Alice"
        assert result.beats[1].speaker == "Bob"

    def test_beat_state_updates(self) -> None:
        """Beat 应包含正确的状态变更信息。"""
        agent = ActorAgent(
            provider=MockProvider(response_queue=[
                MOCK_ACTOR_PLAN_RESPONSE,
                MOCK_ACTOR_REALIZE_RESPONSE,
            ])
        )
        result = agent.run("教室相遇", '{"Alice": {}}', "")

        # 第一个 beat 有状态更新
        assert len(result.beats[0].state_updates) == 1
        assert result.beats[0].state_updates[0].character_name == "Alice"
        assert result.beats[0].state_updates[0].key == "affection_score"

        # 第二个 beat 没有状态更新
        assert len(result.beats[1].state_updates) == 0


# ---------------------------------------------------------------------------
# Artist Agent 测试
# ---------------------------------------------------------------------------

class TestArtistAgent:
    """Artist Agent 相关测试。"""

    def test_generates_visual_prompts(self) -> None:
        """Artist 应返回完整的视觉资源提示词。"""
        agent = ArtistAgent(
            provider=MockProvider(fixed_response=MOCK_ARTIST_RESPONSE)
        )
        result = agent.run("校园早晨场景")

        assert len(result.background_prompt) > 0
        assert len(result.character_sprite_prompts) > 0
        assert len(result.expression_prompts) > 0
        assert len(result.prop_prompts) > 0


# ---------------------------------------------------------------------------
# Musician Agent 测试
# ---------------------------------------------------------------------------

class TestMusicianAgent:
    """Musician Agent 相关测试。"""

    def test_generates_audio_prompts(self) -> None:
        """Musician 应返回完整的音频资源提示词。"""
        agent = MusicianAgent(
            provider=MockProvider(fixed_response=MOCK_MUSICIAN_RESPONSE)
        )
        result = agent.run("温暖日常对话")

        assert len(result.bgm_prompt) > 0
        assert "Alice" in result.voice_prompt_map
        assert len(result.sfx_prompts) > 0


# ---------------------------------------------------------------------------
# MockProvider 功能测试
# ---------------------------------------------------------------------------

class TestMockProvider:
    """MockProvider 的队列和计数功能。"""

    def test_response_queue(self) -> None:
        """响应队列应按顺序返回不同的响应。"""
        mock = MockProvider(
            response_queue=[
                MOCK_PLANNER_RESPONSE := '{"global_id":"g1","theme":"t","goal":"g","chapters":[{"chapter_id":"c1","summary":"s"}]}',
                MOCK_DIRECTOR_PLAN_RESPONSE,
            ]
        )

        from vngen.llm.base import LLMRequest

        req = LLMRequest(system_prompt="", user_prompt="")

        first = mock.generate_text(req)
        second = mock.generate_text(req)

        assert "global_id" in first
        assert "scenes" in second

    def test_call_counter(self) -> None:
        """调用计数器应正确递增。"""
        mock = MockProvider()
        from vngen.llm.base import LLMRequest

        req = LLMRequest(system_prompt="", user_prompt="")

        assert mock.call_count == 0
        mock.generate_text(req)
        assert mock.call_count == 1
        mock.generate_text(req)
        assert mock.call_count == 2
