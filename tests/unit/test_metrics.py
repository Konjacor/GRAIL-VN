"""
评估指标单元测试。

验证 Compilation Rate 和 Logic Bug Rate 的计算逻辑。
"""

from __future__ import annotations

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
)
from vngen.evalops.metrics import (
    EvalResult,
    _collect_logic_bugs,
    compute_compilation_rate,
    compute_logic_bug_rate,
)
from vngen.graph.graph_engine import ValidationReport


# ---------------------------------------------------------------------------
# Compilation Rate 测试
# ---------------------------------------------------------------------------

class TestCompilationRate:
    """编译通过率测试。"""

    def test_all_pass(self) -> None:
        """全部通过时通过率为 1.0。"""
        reports = [
            ValidationReport(valid_nodes=5, valid_relations=3),
            ValidationReport(valid_nodes=4, valid_relations=2),
        ]
        rate = compute_compilation_rate(reports)
        assert rate == 1.0

    def test_partial_pass(self) -> None:
        """部分通过时通过率为比例值。"""
        reports = [
            ValidationReport(valid_nodes=5, valid_relations=3),
            ValidationReport(
                valid_nodes=3,
                valid_relations=1,
                node_errors=[{"error": "bad node"}],
            ),
        ]
        rate = compute_compilation_rate(reports)
        assert rate == 0.5

    def test_all_fail(self) -> None:
        """全部失败时通过率为 0.0。"""
        reports = [
            ValidationReport(node_errors=[{"error": "e1"}]),
            ValidationReport(relation_errors=[{"error": "e2"}]),
        ]
        rate = compute_compilation_rate(reports)
        assert rate == 0.0

    def test_empty_reports(self) -> None:
        """空列表返回 0.0。"""
        assert compute_compilation_rate([]) == 0.0


# ---------------------------------------------------------------------------
# Logic Bug Rate 测试
# ---------------------------------------------------------------------------

def _make_script(
    beats_per_scene: int = 2,
    has_transitions: bool = True,
    invalid_ref: bool = False,
    branch_without_condition: bool = False,
) -> CompiledScript:
    """构建参数化的测试脚本。"""
    beats = [
        CompiledBeat(id=f"b{i}", speaker="A", text="hi")
        for i in range(beats_per_scene)
    ]

    transitions = []
    if has_transitions:
        transitions.append(
            CompiledTransition(to_scene_id="s2", type="NEXT")
        )
    if invalid_ref:
        transitions.append(
            CompiledTransition(to_scene_id="nonexistent", type="NEXT")
        )
    if branch_without_condition:
        transitions.append(
            CompiledTransition(to_scene_id="s2", type="BRANCH", condition=None)
        )

    return CompiledScript(
        chapters=[
            CompiledChapter(
                id="c1",
                summary="test",
                scenes=[
                    CompiledScene(
                        id="s1",
                        beats=beats,
                        transitions=transitions,
                    ),
                    CompiledScene(
                        id="s2",
                        beats=beats,
                        transitions=[],  # 最终场景
                    ),
                ],
            ),
        ],
    )


class TestLogicBugRate:
    """逻辑 Bug 率测试。"""

    def test_clean_script(self) -> None:
        """没有 Bug 的脚本应返回 0.0。"""
        script = _make_script()
        rate = compute_logic_bug_rate([script])
        assert rate == 0.0

    def test_empty_scene_bug(self) -> None:
        """空场景应被检测为 Bug。"""
        script = _make_script(beats_per_scene=0)
        bugs = _collect_logic_bugs(script)
        assert any("空场景" in b for b in bugs)

    def test_orphan_scene_bug(self) -> None:
        """非最终场景没有出边应被检测为 Bug。"""
        script = _make_script(has_transitions=False)
        bugs = _collect_logic_bugs(script)
        assert any("孤立场景" in b for b in bugs)

    def test_invalid_transition_ref(self) -> None:
        """引用不存在的 scene_id 应被检测为 Bug。"""
        script = _make_script(invalid_ref=True)
        bugs = _collect_logic_bugs(script)
        assert any("无效引用" in b for b in bugs)

    def test_branch_without_condition(self) -> None:
        """BRANCH 没有 condition 应被检测为 Bug。"""
        script = _make_script(branch_without_condition=True)
        bugs = _collect_logic_bugs(script)
        assert any("缺少条件" in b for b in bugs)


# ---------------------------------------------------------------------------
# EvalResult 测试
# ---------------------------------------------------------------------------

class TestEvalResult:
    """EvalResult 数据类测试。"""

    def test_to_dict(self) -> None:
        """to_dict 应包含所有关键指标。"""
        result = EvalResult(
            experiment_id="exp_1",
            compilation_passed=True,
            schema_node_errors=0,
            schema_relation_errors=1,
            logic_bug_count=2,
            total_beats=10,
            total_scenes=3,
            total_chapters=1,
        )
        d = result.to_dict()

        assert d["experiment_id"] == "exp_1"
        assert d["compilation_passed"] is True
        assert d["logic_bug_count"] == 2
        assert d["total_beats"] == 10


# ---------------------------------------------------------------------------
# Reachability Metrics 测试
# ---------------------------------------------------------------------------

class TestReachability:
    """可达性指标测试。"""

    def test_reachability_with_proper_start_scene(self) -> None:
        """测试使用正确的起始场景进行可达性计算。"""
        from vngen.evalops.metrics import (
            compute_scene_reachability_metrics,
            compute_intra_chapter_reachability_metrics,
        )
        
        # 构建一个 2 章、每章 2 场景的脚本。
        # Chapter 1: s_c1_setup_1 (start) -> s_c1_explore
        # Chapter 2: s_c2_reaction_1 (start) -> s_c2_react_a
        # 注意：s_c2_react_a 字母序排在 s_c2_reaction_1 前面，所以若使用旧的 alphabetical 逻辑会错把 s_c2_react_a 当做起点导致不可达。
        script = CompiledScript(
            chapters=[
                CompiledChapter(
                    id="c1",
                    scenes=[
                        CompiledScene(
                            id="s_c1_setup_1",
                            transitions=[CompiledTransition(to_scene_id="s_c1_explore", type="NEXT")],
                        ),
                        CompiledScene(
                            id="s_c1_explore",
                            transitions=[],
                        ),
                    ],
                ),
                CompiledChapter(
                    id="c2",
                    scenes=[
                        CompiledScene(
                            id="s_c2_react_a",
                            transitions=[],
                        ),
                        CompiledScene(
                            id="s_c2_reaction_1",
                            transitions=[CompiledTransition(to_scene_id="s_c2_react_a", type="NEXT")],
                        ),
                    ],
                ),
            ]
        )

        res_global = compute_scene_reachability_metrics(script)
        res_intra = compute_intra_chapter_reachability_metrics(script)

        # 所有的 4 个场景在拓扑上都应该可达：
        # s_c1_setup_1 -> s_c1_explore -> (virtual edge to Chapter 2 start: s_c2_reaction_1) -> s_c2_react_a
        assert res_global["reachable_scene_count_from_start"] == 4
        assert res_global["scene_reachability_rate"] == 1.0

        # 每章单独 BFS 也应该是 100% 可达
        assert res_intra["intra_chapter_reachability_rate"] == 1.0

