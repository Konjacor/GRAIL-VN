"""
脚本编译器 (Script Compiler)。

职责：
    遍历 Neo4j 中已生成的图谱，按照 Global → Chapter → Scene → Beat
    的层级结构，编译为可执行的标准 JSON 脚本。

输出格式可被以下引擎直接解析：
    - Ren'Py（通过转换脚本）
    - Unity（通过 JSON 反序列化）
    - 自研 Web 播放器（直接使用）

编译流程::

    1. 查询 Global 节点 → metadata
    2. 沿 HAS_CHAPTER 遍历所有 Chapter
    3. 沿 HAS_SCENE 遍历每个 Chapter 下的所有 Scene
    4. 沿 HAS_BEAT 遍历每个 Scene 下的所有 Beat
    5. 沿 NEXT/BRANCH 收集每个 Scene 的流转关系
    6. 组装为结构化 JSON

设计考量：
    - 编译过程为纯读取操作，不修改图谱
    - 使用 Pydantic 模型定义输出 Schema，保证格式一致性
    - 支持编译结果的 Schema 校验
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

_JSON_BUNDLE_FIELDS = (
    "character_sprite_prompts_json",
    "character_anchor_refs_json",
    "voice_prompt_map_json",
    "character_voice_refs_json",
)

from pydantic import BaseModel, Field

from vngen.graph.graph_engine import GraphEngine

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 编译输出 Schema
# ---------------------------------------------------------------------------

class CompiledBeat(BaseModel):
    """编译后的 Beat（最小叙事单元）。"""

    id: str
    speaker: str = ""
    text: str = ""
    action: str = ""
    expression: str = ""


class CompiledTransition(BaseModel):
    """编译后的场景流转。"""

    to_scene_id: str
    type: str  # "NEXT" 或 "BRANCH"
    condition: Optional[str] = None
    # 结构化条件谓词（展平存储），供下游引擎做运行时分支评估
    condition_field: str = ""       # affection_score / relationship_stage 等
    condition_op: str = ""          # >= / <= / == / != / contains / not_contains
    condition_value: str = ""       # 比较值（统一字符串）
    condition_character: str = ""   # 评估哪个角色（空字符串=主角）


class CompiledScene(BaseModel):
    """编译后的场景。"""

    id: str
    background: str = ""
    bgm: str = ""
    event_summary: str = ""    # Director 规划时的意图描述
    scene_summary: str = ""    # Compressor(Scene) 从 beats 提炼的事实摘要（可能为空）
    branch_status: str = "active"  # "active"=当前可达路径 / "latent"=条件分支评估为 false（无完整 beats）
    is_ending: bool = False         # 是否为结局场景
    ending_type: str = ""           # 结局类型，如 "happy" / "bad" / "neutral"
    beats: list[CompiledBeat] = Field(default_factory=list)
    transitions: list[CompiledTransition] = Field(default_factory=list)
    asset_bundle: Optional[dict[str, Any]] = Field(
        default=None,
        description="关联的资产包（background_prompt/bgm_prompt/sprite_prompts 等），由 Artist/Musician 生成",
    )


class CompiledChapter(BaseModel):
    """编译后的章节。"""

    id: str
    summary: str = ""
    scenes: list[CompiledScene] = Field(default_factory=list)


class CompiledScript(BaseModel):
    """
    编译后的完整脚本。

    这是 ScriptCompiler 的最终输出，可直接序列化为 JSON 文件
    供下游引擎解析。
    """

    metadata: dict[str, Any] = Field(default_factory=dict)
    chapters: list[CompiledChapter] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# ScriptCompiler 主体
# ---------------------------------------------------------------------------

class ScriptCompiler:
    """
    图谱 → 可执行 JSON 脚本编译器。

    使用示例::

        engine = GraphEngine()
        compiler = ScriptCompiler(engine)
        script = compiler.compile(global_id="g1")
        compiler.save(script, "output/script.json")
        engine.close()

    Args:
        engine: GraphEngine 实例，用于读取图谱数据。
    """

    def __init__(self, engine: GraphEngine) -> None:
        self.engine = engine

    def compile(self, global_id: str) -> CompiledScript:
        """
        编译指定 Global 节点下的完整故事脚本。

        遍历顺序：Global → Chapters → Scenes → Beats + Transitions

        Args:
            global_id: 目标 Global 节点的 ID。

        Returns:
            CompiledScript: 结构化的完整脚本。
        """
        logger.info("开始编译脚本: Global ID = %s", global_id)

        # ---- 1. 获取 Global 元数据 ----
        metadata = self._query_global_metadata(global_id)

        # ---- 2. 获取所有 Chapter ----
        chapter_rows = self._query_children(
            parent_label="Global",
            parent_pk_field="id",
            parent_pk_value=global_id,
            rel_type="HAS_CHAPTER",
            child_label="Chapter",
        )

        compiled_chapters: list[CompiledChapter] = []

        for ch_props in chapter_rows:
            chapter_id = ch_props.get("id", "")
            logger.info("  编译 Chapter: %s", chapter_id)

            # ---- 3. 获取 Chapter 下的所有 Scene ----
            scene_rows = self._query_children(
                parent_label="Chapter",
                parent_pk_field="id",
                parent_pk_value=chapter_id,
                rel_type="HAS_SCENE",
                child_label="Scene",
            )

            compiled_scenes: list[CompiledScene] = []

            for sc_props in scene_rows:
                scene_id = sc_props.get("id", "")
                logger.info("    编译 Scene: %s", scene_id)

                # ---- 4. 获取 Scene 下的所有 Beat ----
                beat_rows = self._query_children(
                    parent_label="Scene",
                    parent_pk_field="id",
                    parent_pk_value=scene_id,
                    rel_type="HAS_BEAT",
                    child_label="Beat",
                    order_by="c.order, c.id",
                )

                compiled_beats = [
                    CompiledBeat(
                        id=b.get("id", ""),
                        speaker=b.get("speaker", ""),
                        text=b.get("text", ""),
                        action=b.get("action", ""),
                        expression=b.get("expression", ""),
                    )
                    for b in beat_rows
                ]

                # ---- 5. 获取 Scene 的流转关系 ----
                transitions = self._query_scene_transitions(scene_id)

                # ---- 6. 获取关联的 AssetBundle（可选，不存在时为 None）----
                asset_bundle = self._query_asset_bundle(scene_id)

                compiled_scenes.append(CompiledScene(
                    id=scene_id,
                    background=sc_props.get("background", ""),
                    bgm=sc_props.get("bgm", ""),
                    event_summary=sc_props.get("event_summary", ""),
                    scene_summary=sc_props.get("scene_summary", ""),
                    branch_status=sc_props.get("branch_status", "active"),
                    is_ending=sc_props.get("is_ending", False),
                    ending_type=sc_props.get("ending_type", ""),
                    beats=compiled_beats,
                    transitions=transitions,
                    asset_bundle=asset_bundle,
                ))

            compiled_chapters.append(CompiledChapter(
                id=chapter_id,
                summary=ch_props.get("summary", ""),
                scenes=compiled_scenes,
            ))

        script = CompiledScript(
            metadata=metadata,
            chapters=compiled_chapters,
        )

        logger.info(
            "编译完成: %d 章, %d 场景, %d 台词",
            len(script.chapters),
            sum(len(ch.scenes) for ch in script.chapters),
            sum(
                len(sc.beats)
                for ch in script.chapters
                for sc in ch.scenes
            ),
        )

        return script

    # ------------------------------------------------------------------
    # 序列化输出
    # ------------------------------------------------------------------

    @staticmethod
    def to_json(script: CompiledScript, indent: int = 2) -> str:
        """
        将编译结果序列化为 JSON 字符串。

        Args:
            script: 编译后的脚本对象。
            indent: JSON 缩进空格数。

        Returns:
            格式化的 JSON 字符串。
        """
        return script.model_dump_json(indent=indent)

    @staticmethod
    def save(script: CompiledScript, output_path: str) -> None:
        """
        将编译结果保存为 JSON 文件。

        Args:
            script: 编译后的脚本对象。
            output_path: 输出文件路径。
        """
        from pathlib import Path
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as f:
            f.write(ScriptCompiler.to_json(script))

        logger.info("脚本已保存到: %s", output_path)

    # ------------------------------------------------------------------
    # 内部查询方法
    # ------------------------------------------------------------------

    def _query_global_metadata(self, global_id: str) -> dict[str, Any]:
        """查询 Global 节点的元数据。"""
        eid_filter = ", _experiment_id: $eid" if self.engine._experiment_id else ""
        with self.engine.client.session(self.engine.settings.neo4j_database) as session:
            result = session.run(
                f"MATCH (g:Global {{id: $gid{eid_filter}}}) RETURN properties(g) AS props",
                gid=global_id,
                eid=self.engine._experiment_id,
            ).single()

            if result is None:
                logger.warning("Global 节点 '%s' 不存在", global_id)
                return {"global_id": global_id}

            props = dict(result["props"])
            return {
                "global_id": props.get("id", global_id),
                "theme": props.get("theme", ""),
                "goal": props.get("goal", ""),
                "worldview": props.get("worldview", ""),
                "core_rules": props.get("core_rules", ""),
                "tone": props.get("tone", ""),
            }

    def _query_children(
        self,
        parent_label: str,
        parent_pk_field: str,
        parent_pk_value: str,
        rel_type: str,
        child_label: str,
        order_by: str = "c.id",
    ) -> list[dict[str, Any]]:
        """
        查询指定父节点通过指定关系连接的所有子节点属性。

        Args:
            parent_label: 父节点标签。
            parent_pk_field: 父节点主键字段名。
            parent_pk_value: 父节点主键值。
            rel_type: 关系类型。
            child_label: 子节点标签。
            order_by: 排序字段表达式，默认 "c.id"。

        Returns:
            子节点属性字典列表。
        """
        eid_filter = ", _experiment_id: $eid" if self.engine._experiment_id else ""
        query = (
            f"MATCH (p:{parent_label} {{{parent_pk_field}: $pk_value{eid_filter}}})"
            f"-[:{rel_type}]->"
            f"(c:{child_label}) "
            "RETURN properties(c) AS props "
            f"ORDER BY {order_by}"
        )

        with self.engine.client.session(self.engine.settings.neo4j_database) as session:
            rows = session.run(
                query, pk_value=parent_pk_value, eid=self.engine._experiment_id,
            )
            return [dict(row["props"]) for row in rows]

    def _query_scene_transitions(
        self, scene_id: str
    ) -> list[CompiledTransition]:
        """
        查询指定 Scene 的所有流转关系（NEXT + BRANCH）。

        Args:
            scene_id: 场景 ID。

        Returns:
            CompiledTransition 列表。
        """
        eid_filter = ", _experiment_id: $eid" if self.engine._experiment_id else ""
        query = (
            f"MATCH (s:Scene {{id: $sid{eid_filter}}})-[r]->(t:Scene) "
            "WHERE type(r) IN ['NEXT', 'BRANCH'] "
            "RETURN type(r) AS rel_type, t.id AS to_id, "
            "       properties(r) AS props "
            "ORDER BY to_id"
        )

        transitions: list[CompiledTransition] = []

        with self.engine.client.session(self.engine.settings.neo4j_database) as session:
            rows = session.run(
                query, sid=scene_id, eid=self.engine._experiment_id,
            )
            for row in rows:
                props = row["props"]
                transitions.append(CompiledTransition(
                    to_scene_id=row["to_id"],
                    type=row["rel_type"],
                    condition=props.get("condition"),
                    condition_field=props.get("condition_field", ""),
                    condition_op=props.get("condition_op", ""),
                    condition_value=props.get("condition_value", ""),
                    condition_character=props.get("condition_character", ""),
                ))

        return transitions

    def _query_asset_bundle(self, scene_id: str) -> Optional[dict[str, Any]]:
        """
        查询指定 Scene 的关联 AssetBundle。

        Args:
            scene_id: 场景 ID。

        Returns:
            AssetBundle 属性字典，如果不存在则返回 None。
        """
        eid_filter = ", _experiment_id: $eid" if self.engine._experiment_id else ""
        query = (
            f"MATCH (s:Scene {{id: $sid{eid_filter}}})-[:HAS_ASSET_BUNDLE]->(ab:AssetBundle) "
            "RETURN properties(ab) AS props"
        )

        with self.engine.client.session(self.engine.settings.neo4j_database) as session:
            result = session.run(
                query, sid=scene_id, eid=self.engine._experiment_id,
            ).single()
            if result is None:
                return None
            bundle = dict(result["props"])
            # 将 JSON 字符串字段反序列化为 dict，方便下游直接使用
            for field in _JSON_BUNDLE_FIELDS:
                raw = bundle.get(field)
                if isinstance(raw, str):
                    try:
                        bundle[field] = json.loads(raw)
                    except json.JSONDecodeError as e:
                        logger.warning(
                            "AssetBundle 字段 '%s' JSON 反序列化失败 (scene=%s, error=%s)，已降级为空 dict。"
                            "原始值: %.100s",
                            field, scene_id, e, raw,
                        )
                        bundle[field] = {}
            return bundle
