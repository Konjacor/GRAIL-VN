"""
ScriptCompiler 单元测试。

直接使用 Pydantic 模型构建 CompiledScript，
验证序列化和数据结构的正确性。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_project_root / "src"))

from vngen.compiler.script_compiler import (
    CompiledBeat,
    CompiledChapter,
    CompiledScene,
    CompiledScript,
    CompiledTransition,
    ScriptCompiler,
)


def _build_sample_script() -> CompiledScript:
    """构建一个用于测试的样例脚本。"""
    return CompiledScript(
        metadata={
            "global_id": "g1",
            "theme": "校园日常",
            "goal": "寻找真相",
        },
        chapters=[
            CompiledChapter(
                id="c1",
                summary="第一章：入学",
                scenes=[
                    CompiledScene(
                        id="s1_1",
                        background="教室",
                        bgm="calm",
                        event_summary="相遇",
                        beats=[
                            CompiledBeat(
                                id="b1_1_1",
                                speaker="Alice",
                                text="你好",
                                action="挥手",
                                expression="smile",
                            ),
                            CompiledBeat(
                                id="b1_1_2",
                                speaker="Bob",
                                text="你也好",
                                action="点头",
                                expression="neutral",
                            ),
                        ],
                        transitions=[
                            CompiledTransition(
                                to_scene_id="s1_2",
                                type="NEXT",
                            ),
                        ],
                    ),
                    CompiledScene(
                        id="s1_2",
                        background="走廊",
                        bgm="tense",
                        event_summary="发现线索",
                        beats=[
                            CompiledBeat(
                                id="b1_2_1",
                                speaker="Alice",
                                text="看这个",
                                expression="surprise",
                            ),
                        ],
                        transitions=[],  # 最终场景
                    ),
                ],
            ),
        ],
    )


class TestCompiledScript:
    """CompiledScript 数据结构测试。"""

    def test_script_structure(self) -> None:
        """验证脚本的层级结构。"""
        script = _build_sample_script()

        assert script.metadata["global_id"] == "g1"
        assert len(script.chapters) == 1
        assert len(script.chapters[0].scenes) == 2
        assert len(script.chapters[0].scenes[0].beats) == 2
        assert len(script.chapters[0].scenes[0].transitions) == 1

    def test_to_json_roundtrip(self) -> None:
        """验证 JSON 序列化/反序列化的往返一致性。"""
        script = _build_sample_script()
        json_str = ScriptCompiler.to_json(script)
        parsed = json.loads(json_str)

        assert parsed["metadata"]["theme"] == "校园日常"
        assert len(parsed["chapters"]) == 1
        assert parsed["chapters"][0]["scenes"][0]["beats"][0]["speaker"] == "Alice"

    def test_beat_count(self) -> None:
        """验证 Beat 总数统计。"""
        script = _build_sample_script()
        total_beats = sum(
            len(sc.beats)
            for ch in script.chapters
            for sc in ch.scenes
        )
        assert total_beats == 3

    def test_empty_script(self) -> None:
        """空脚本应可正常序列化。"""
        script = CompiledScript()
        json_str = ScriptCompiler.to_json(script)
        parsed = json.loads(json_str)
        assert parsed["metadata"] == {}
        assert parsed["chapters"] == []
