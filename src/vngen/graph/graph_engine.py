"""
图状态管理器 (Graph State Manager)

本模块是整个 VNGen 系统的"单一事实源（Single Source of Truth）"，
负责所有与 Neo4j 图数据库的 CRUD 交互、状态追踪和 Schema 合规性检查。

核心设计思想：
    1. 所有写操作先经过 Pydantic 校验再落库，保证数据一致性。
    2. 图的 Schema 由 SchemaRegistry 从 YAML 配置动态加载，
       不在本模块硬编码任何节点/边类型。
    3. 对外提供统一接口，Agent 层只通过本模块与图谱交互。

依赖关系：
    config.settings  → 数据库连接参数
    schema.registry  → 动态 Schema 模型
    graph.neo4j_client → 驱动封装
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

import logging

from neo4j import ManagedTransaction

from vngen.config.settings import get_settings
from vngen.graph.neo4j_client import Neo4jClient
from vngen.schema.graph_models import ContextQueryResult, NodeRef
from vngen.schema.registry import SchemaRegistry

_logger = logging.getLogger(__name__)

# Character 节点中允许通过 apply_state_update() 修改的字段及其类型
_MUTABLE_CHARACTER_FIELDS: dict[str, str] = {
    "affection_score": "int",
    "inventory": "list[str]",
}

# NarrativeState 节点的默认初始状态
_DEFAULT_NARRATIVE_STATE: dict[str, Any] = {
    "emotional_state": "平静",
    "relationship_stage": "陌生人",
    "active_flags": [],
    "affection_score_snapshot": 0,
}


# ---------------------------------------------------------------------------
# 图校验结果数据类
# ---------------------------------------------------------------------------

@dataclass
class ValidationReport:
    """
    图谱 Schema 合规性检查结果。

    用于 EvalOps 计算 Compilation Rate 等指标。
    """

    # 校验通过的节点/关系计数
    valid_nodes: int = 0
    valid_relations: int = 0

    # 校验失败的详细信息
    node_errors: list[dict[str, Any]] = field(default_factory=list)
    relation_errors: list[dict[str, Any]] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """整体是否通过校验。"""
        return len(self.node_errors) == 0 and len(self.relation_errors) == 0

    @property
    def total_errors(self) -> int:
        """总错误数。"""
        return len(self.node_errors) + len(self.relation_errors)


# ---------------------------------------------------------------------------
# GraphEngine 主体
# ---------------------------------------------------------------------------

class GraphEngine:
    """
    图谱状态管理器 —— 系统内单一事实源。

    职责：
        - 管理 Neo4j 连接生命周期
        - 基于 SchemaRegistry 校验所有写入数据
        - 提供统一的 CRUD 和上下文查询接口

    使用示例::

        engine = GraphEngine()
        engine.upsert_node("Character", {"name": "Alice", "affection_score": 0})
        ctx = engine.query_context_for_llm("Alice", node_type="Character")
        engine.close()

    Args:
        schema_path: 可选，schema.yaml 文件路径。默认使用包内置的配置。
    """

    def __init__(
        self,
        schema_path: Path | None = None,
        experiment_id: str = "",
    ) -> None:
        settings = get_settings()

        self.settings = settings
        # 实验级数据隔离标识。设置后：
        #   - upsert_node 的 MERGE 会同时匹配 _experiment_id
        #   - 所有查询会附加 _experiment_id 过滤条件
        #   - cleanup_experiment() 可按此标识精确删除本实验的全部数据
        # 为空字符串时行为与旧版完全一致（无隔离，向后兼容）。
        self._experiment_id: str = experiment_id
        # 默认路径使用模块级缓存（同一进程内多次实例化不重复解析 YAML）
        if schema_path is None:
            self.registry = SchemaRegistry.get_default()
        else:
            self.registry = SchemaRegistry(schema_path=schema_path)
        self.client = Neo4jClient(
            uri=settings.neo4j_uri,
            user=settings.neo4j_user,
            password=settings.neo4j_password,
        )

    # ------------------------------------------------------------------
    # 生命周期管理
    # ------------------------------------------------------------------

    def close(self) -> None:
        """释放 Neo4j 驱动资源。应在使用结束后调用。"""
        self.client.close()

    def cleanup_experiment(self) -> None:
        """
        清理本实验的全部数据（按 _experiment_id 精确删除）。

        仅在设置了 experiment_id 时生效；未设置时为安全起见不执行任何操作。
        """
        if not self._experiment_id:
            return
        with self.client.session(self.settings.neo4j_database) as session:
            session.run(
                "MATCH (n {_experiment_id: $eid}) DETACH DELETE n",
                eid=self._experiment_id,
            )
        _logger.info("实验数据已清理: experiment_id=%s", self._experiment_id)

    # ------------------------------------------------------------------
    # 初始化：批量导入种子数据
    # ------------------------------------------------------------------

    def init_graph(self, seed_data: dict[str, list[dict[str, Any]]]) -> None:
        """
        从种子数据初始化图谱。

        seed_data 格式示例::

            {
                "nodes": [
                    {"type": "Global", "properties": {"id": "g1", "theme": "...", "goal": "..."}},
                    {"type": "Character", "properties": {"name": "Alice"}}
                ],
                "relations": [
                    {
                        "type": "HAS_CHAPTER",
                        "from": {"node_type": "Global", "primary_key_field": "id", "primary_key_value": "g1"},
                        "to": {"node_type": "Chapter", "primary_key_field": "id", "primary_key_value": "c1"},
                        "properties": {}
                    }
                ]
            }

        Args:
            seed_data: 包含 "nodes" 和 "relations" 两个键的字典。
        """
        # 先写入所有节点，确保关系的端点存在
        for node in seed_data.get("nodes", []):
            self.upsert_node(node_type=node["type"], properties=node["properties"])

        # 再写入所有关系
        for rel in seed_data.get("relations", []):
            self.upsert_edge(
                rel_type=rel["type"],
                from_node=NodeRef.model_validate(rel["from"]),
                to_node=NodeRef.model_validate(rel["to"]),
                properties=rel.get("properties", {}),
            )

    # ------------------------------------------------------------------
    # 节点 CRUD
    # ------------------------------------------------------------------

    def upsert_node(self, node_type: str, properties: dict[str, Any]) -> None:
        """
        校验并写入（或更新）一个节点到 Neo4j。

        使用 MERGE 语义：若主键相同的节点已存在则更新属性，否则创建新节点。

        Args:
            node_type: 节点类型标签，必须在 schema.yaml 中定义。
            properties: 节点属性字典，将通过 Pydantic 模型校验。

        Raises:
            KeyError: node_type 不在 Schema 中。
            ValidationError: properties 校验失败。
        """
        # 先过 Pydantic 校验，保证数据类型和必填字段
        validated = self.registry.validate_node(node_type, properties).model_dump()
        pk_field = self.registry.node_primary_key(node_type)
        pk_value = validated[pk_field]

        # 实验隔离：将 _experiment_id 加入 MERGE 匹配键和属性
        if self._experiment_id:
            validated["_experiment_id"] = self._experiment_id
            merge_clause = (
                f"MERGE (n:{node_type} {{{pk_field}: $pk_value, "
                "_experiment_id: $eid}) "
                "SET n += $props"
            )
        else:
            merge_clause = (
                f"MERGE (n:{node_type} {{{pk_field}: $pk_value}}) "
                "SET n += $props"
            )

        with self.client.session(self.settings.neo4j_database) as session:
            session.run(
                merge_clause,
                pk_value=pk_value,
                props=validated,
                eid=self._experiment_id,
            )

    # ------------------------------------------------------------------
    # 关系 CRUD
    # ------------------------------------------------------------------

    def upsert_edge(
        self,
        rel_type: str,
        from_node: NodeRef,
        to_node: NodeRef,
        properties: dict[str, Any] | None = None,
    ) -> None:
        """
        校验并写入（或更新）一条关系到 Neo4j。

        会检查：
            1. 关系属性是否符合 Schema 定义
            2. from/to 节点类型是否与 Schema 中声明的端点一致

        Args:
            rel_type: 关系类型，如 "HAS_CHAPTER"、"NEXT" 等。
            from_node: 起始节点引用。
            to_node: 目标节点引用。
            properties: 关系属性字典（如 BRANCH 边的 condition 字段）。

        Raises:
            ValueError: 端点类型不匹配 Schema 定义。
            ValidationError: 关系属性校验失败。
        """
        rel_props = properties or {}

        # 校验关系属性
        self.registry.validate_relation(rel_type, rel_props)

        # 校验端点类型是否匹配 Schema 声明
        from_type, to_type = self.registry.relation_endpoints(rel_type)
        if from_node.node_type != from_type or to_node.node_type != to_type:
            raise ValueError(
                f"关系 {rel_type} 声明的端点类型为 {from_type}->{to_type}，"
                f"但实际传入 {from_node.node_type}->{to_node.node_type}"
            )

        # 实验隔离：端点 MATCH 需附加 _experiment_id 过滤
        eid_filter = ", _experiment_id: $eid" if self._experiment_id else ""

        with self.client.session(self.settings.neo4j_database) as session:
            session.run(
                (
                    f"MATCH (a:{from_node.node_type} {{{from_node.primary_key_field}: $from_id{eid_filter}}}) "
                    f"MATCH (b:{to_node.node_type} {{{to_node.primary_key_field}: $to_id{eid_filter}}}) "
                    f"MERGE (a)-[r:{rel_type}]->(b) "
                    "SET r += $props"
                ),
                from_id=from_node.primary_key_value,
                to_id=to_node.primary_key_value,
                props=rel_props,
                eid=self._experiment_id,
            )

    # ------------------------------------------------------------------
    # 状态增量更新
    # ------------------------------------------------------------------

    def update_state(self, node_ref: NodeRef, patch: dict[str, Any]) -> None:
        """
        对指定节点做增量状态更新。

        流程：
            1. 读取当前节点属性
            2. 合并 patch（patch 中的字段覆盖已有值）
            3. 对合并后的属性做 Pydantic 校验
            4. 写回数据库

        Args:
            node_ref: 目标节点的引用。
            patch: 要更新的属性子集。

        Raises:
            ValueError: 目标节点不存在。
            ValidationError: 合并后的属性不符合 Schema。
        """
        # 捕获外部变量供事务函数使用
        registry = self.registry
        node_type = node_ref.node_type
        pk_field = node_ref.primary_key_field
        pk_value = node_ref.primary_key_value

        def _tx_fn(tx: ManagedTransaction) -> None:
            # 第一步：读取当前节点属性
            eid_filter = ", _experiment_id: $eid" if self._experiment_id else ""
            result = tx.run(
                (
                    f"MATCH (n:{node_type} "
                    f"{{{pk_field}: $node_id{eid_filter}}}) "
                    "RETURN n"
                ),
                node_id=pk_value,
                eid=self._experiment_id,
            ).single()

            if result is None:
                raise ValueError(
                    f"节点未找到: {node_type}"
                    f"({pk_field}={pk_value})"
                )

            # 第二步：合并现有属性与增量补丁
            existing_props = dict(result["n"])
            merged = {**existing_props, **patch}

            # 第三步：用 Pydantic 模型校验合并后的完整属性
            validated = registry.validate_node(node_type, merged).model_dump()

            # 第四步：写回数据库
            tx.run(
                (
                    f"MATCH (n:{node_type} "
                    f"{{{pk_field}: $node_id{eid_filter}}}) "
                    "SET n += $props"
                ),
                node_id=pk_value,
                props=validated,
                eid=self._experiment_id,
            )

        with self.client.session(self.settings.neo4j_database) as session:
            session.execute_write(_tx_fn)

    def apply_state_update(
        self,
        character_name: str,
        key: str,
        op: str,
        value: str,
    ) -> dict[str, Any]:
        """
        将 StateUpdate 应用到 Character 节点。

        支持操作：
            set    — 直接赋值（value 字符串会按字段类型转换）
            add    — 数值加减（value 为带符号字符串，如 "+1" 或 "-2"）
            append — 向 list[str] 字段追加一项（幂等，已存在不重复添加）
            remove — 从 list[str] 字段移除一项

        key 必须在白名单 _MUTABLE_CHARACTER_FIELDS 中。不在白名单的 key
        会记录 warning 并静默跳过，不抛异常，避免阻断主流程。

        Returns:
            包含应用结果的字典：{"status": "applied"|"skipped", "reason": str}。

        Args:
            character_name: 角色主键（name 字段）。
            key: 要操作的属性名。
            op: 操作类型（set/add/append/remove）。
            value: 操作值（统一字符串格式）。

        Raises:
            ValueError: Character 节点不存在，或 op 不合法。
        """
        if key not in _MUTABLE_CHARACTER_FIELDS:
            _logger.warning(
                "apply_state_update: key '%s' 不在可变字段白名单，跳过 (character=%s)",
                key, character_name,
            )
            return {"status": "skipped", "reason": f"key '{key}' not mutable"}

        field_type = _MUTABLE_CHARACTER_FIELDS[key]
        registry = self.registry

        def _tx_fn(tx: ManagedTransaction) -> None:
            eid_filter = ", _experiment_id: $eid" if self._experiment_id else ""
            result = tx.run(
                f"MATCH (n:Character {{name: $name{eid_filter}}}) RETURN n",
                name=character_name,
                eid=self._experiment_id,
            ).single()

            if result is None:
                raise ValueError(f"Character '{character_name}' 不存在")

            existing_props = dict(result["n"])
            current = existing_props.get(key)

            if op == "set":
                new_val: Any = int(value) if field_type == "int" else value

            elif op == "add":
                delta_str = value.lstrip("+")
                try:
                    delta: int | float = int(delta_str)
                except ValueError:
                    delta = float(delta_str)
                new_val = (current if current is not None else 0) + delta

            elif op == "append":
                current_list = list(current) if current else []
                if value not in current_list:
                    current_list.append(value)
                new_val = current_list

            elif op == "remove":
                current_list = list(current) if current else []
                new_val = [item for item in current_list if item != value]

            else:
                raise ValueError(
                    f"不支持的 op: '{op}'，合法值: set / add / append / remove"
                )

            merged = {**existing_props, key: new_val}
            validated = registry.validate_node("Character", merged).model_dump()

            tx.run(
                f"MATCH (n:Character {{name: $name{eid_filter}}}) SET n += $props",
                name=character_name,
                props=validated,
                eid=self._experiment_id,
            )

        with self.client.session(self.settings.neo4j_database) as session:
            session.execute_write(_tx_fn)

        return {"status": "applied", "reason": "ok"}

    # ------------------------------------------------------------------
    # LLM 上下文查询
    # ------------------------------------------------------------------

    def query_context_for_llm(
        self,
        node_id: str,
        node_type: str | None = None,
        hops: int = 2,
    ) -> ContextQueryResult:
        """
        检索指定节点周围 N 跳范围内的局部子图，供 LLM Prompt 使用。

        返回一个压缩后的结构化 JSON 对象，包含：
            - 中心节点 ID
            - 周围所有节点（含标签和属性）
            - 所有关系（含类型、起止节点 ID 和属性）

        设计说明：
            - 使用可变长度路径 `[*1..N]` 收集局部子图
            - N 跳参数通过 f-string 嵌入（Neo4j 不支持可变长度关系的参数绑定）
            - 支持指定 node_type 以精确匹配特定标签的节点（如 Character 的主键是 name）

        Args:
            node_id: 中心节点的主键值。
            node_type: 可选，节点标签。指定后用 (c:Label) 匹配，
                       不指定则用 (c) 全局搜索 id 属性。
            hops: 向外扩展的跳数，默认 2。

        Returns:
            ContextQueryResult: 包含 nodes 和 relations 的结构化结果。
            如果中心节点不存在，返回空列表。
        """
        # 根据是否指定 node_type，构建不同的中心节点匹配子句
        eid_filter = ", _experiment_id: $eid" if self._experiment_id else ""
        if node_type is not None:
            # 指定了节点类型时，用该类型的主键字段精确匹配
            pk_field = self.registry.node_primary_key(node_type)
            match_clause = f"MATCH (c:{node_type} {{{pk_field}: $node_id{eid_filter}}})"
        else:
            # 未指定时，回退为按 id 属性全局搜索（适用于大部分节点）
            match_clause = f"MATCH (c {{id: $node_id{eid_filter}}})"

        # 注意：Neo4j 可变长度关系 [*1..N] 不支持 $ 参数绑定，
        # 必须用 f-string 将整数值直接嵌入 Cypher 语句。
        # hops 已在函数签名中限定为 int 类型，不存在注入风险。
        query = (
            f"{match_clause} "
            "CALL (c) { "
            f"  MATCH p=(c)-[*1..{hops}]-(n) "
            "  RETURN collect(p) AS paths "
            "} "
            "UNWIND paths AS path "
            "UNWIND nodes(path) AS node "
            "UNWIND relationships(path) AS rel "
            "RETURN collect(DISTINCT node) AS nodes, "
            "       collect(DISTINCT rel) AS rels"
        )

        with self.client.session(self.settings.neo4j_database) as session:
            row = session.run(
                query, node_id=node_id, eid=self._experiment_id,
            ).single()

            if row is None:
                return ContextQueryResult(
                    center_node_id=node_id, nodes=[], relations=[]
                )

            # 将 Neo4j 节点对象转为可序列化的字典
            nodes = [
                {
                    "_node_id": node.id,  # 暴露 Neo4j 内部 ID 以便与关系的 start/end 对齐
                    "labels": list(node.labels),
                    "properties": dict(node),
                }
                for node in row["nodes"]
            ]

            # 将 Neo4j 关系对象转为可序列化的字典
            # 注意：start_node.id 和 end_node.id 是 Neo4j 内部 ID，
            #       用于标识关系的方向，不是业务主键。
            relations = [
                {
                    "type": rel.type,
                    "start": rel.start_node.id,
                    "end": rel.end_node.id,
                    "properties": dict(rel),
                }
                for rel in row["rels"]
            ]

            return ContextQueryResult(
                center_node_id=node_id,
                nodes=nodes,
                relations=relations,
            )

    # ------------------------------------------------------------------
    # 分层检索接口（Phase 1 GraphRAG）
    #
    # 以下方法为不同 Agent 提供针对性的上下文检索能力，
    # 避免单一 query_context_for_llm 的"一刀切"问题。
    # ------------------------------------------------------------------

    def get_temporal_context(
        self,
        scene_id: str,
        lookback: int = 3,
    ) -> list[dict[str, Any]]:
        """
        时序追溯检索：沿 NEXT 关系逆向回溯最近 N 个场景。

        用于 Actor Agent 获取近期剧情上下文，保持对话的情境连贯性。
        只返回 Scene 节点的摘要信息，不包含底层 Beat 细节。

        Cypher 逻辑：从当前场景出发，沿 ``<-[:NEXT|BRANCH]-`` 方向
        逆向遍历最多 lookback 跳，收集路径上的所有 Scene 节点。
        同时支持 BRANCH 到达的场景，避免分支场景上下文断裂。

        Args:
            scene_id: 当前场景的 ID。
            lookback: 最大回溯跳数，默认 3。

        Returns:
            按时间正序排列的 Scene 属性字典列表（最旧的在前）。
            如果当前场景不存在或没有前序场景，返回空列表。
        """
        # lookback 为 int，通过 f-string 嵌入无注入风险
        # 用 path + length(path) 排序：距离 current 越远 = 越早发生，倒序排列后即正序
        # DISTINCT prev 去重（同一 prev 可经多条路径到达 current）
        eid_filter = ", _experiment_id: $eid" if self._experiment_id else ""
        query = (
            f"MATCH (current:Scene {{id: $scene_id{eid_filter}}}) "
            f"OPTIONAL MATCH path = (prev:Scene)-[:NEXT|BRANCH*1..{lookback}]->(current) "
            "WITH prev, min(length(path)) AS dist "
            "WHERE prev IS NOT NULL "
            "RETURN prev, dist ORDER BY dist DESC"
        )

        with self.client.session(self.settings.neo4j_database) as session:
            rows = session.run(
                query, scene_id=scene_id, eid=self._experiment_id,
            ).data()

        return [dict(row["prev"]) for row in rows]

    def get_macro_context(self, global_id: str) -> dict[str, Any]:
        """
        层级俯视检索：获取 Global 世界观 + 全部 Chapter 摘要。

        用于 Director Agent 宏观把握故事走向，不包含任何 Scene/Beat 细节。
        返回的 Chapter 摘要按 chapter_id 排序，便于 LLM 理解叙事进度。

        Args:
            global_id: Global 节点的 ID。

        Returns:
            包含 global_props 和 chapters 两个键的字典。
            如果 Global 节点不存在，返回空字典。
        """
        eid_filter = ", _experiment_id: $eid" if self._experiment_id else ""
        query = (
            f"MATCH (g:Global {{id: $global_id{eid_filter}}}) "
            "OPTIONAL MATCH (g)-[:HAS_CHAPTER]->(ch:Chapter) "
            "RETURN g, collect(ch) AS chapters"
        )

        with self.client.session(self.settings.neo4j_database) as session:
            row = session.run(
                query, global_id=global_id, eid=self._experiment_id,
            ).single()

            if row is None:
                return {}

            global_node = row["g"]
            chapters = [
                dict(ch)
                for ch in row["chapters"]
                if ch is not None
            ]
            chapters.sort(key=lambda c: c.get("id", ""))

            return {
                "global_props": dict(global_node),
                "chapters": chapters,
            }

    def get_character_profiles(self, global_id: str) -> list[dict[str, Any]]:
        """
        角色人设检索：获取与 Global 节点关联的所有 Character 人设卡。

        通过 HAS_CHARACTER 关系精确查询，比 2 跳邻居检索更高效且无噪声。

        Args:
            global_id: Global 节点的 ID。

        Returns:
            角色属性字典列表。如果没有关联角色，返回空列表。
        """
        eid_filter = ", _experiment_id: $eid" if self._experiment_id else ""
        query = (
            f"MATCH (g:Global {{id: $global_id{eid_filter}}})-[:HAS_CHARACTER]->(c:Character) "
            "RETURN collect(c) AS characters"
        )

        with self.client.session(self.settings.neo4j_database) as session:
            row = session.run(
                query, global_id=global_id, eid=self._experiment_id,
            ).single()

            if row is None:
                return []

            return [
                dict(c)
                for c in row["characters"]
                if c is not None
            ]

    def upsert_asset_bundle(
        self,
        scene_id: str,
        artist_output: dict[str, Any] | None = None,
        musician_output: dict[str, Any] | None = None,
    ) -> str:
        """
        将 Artist/Musician 的输出合并写入 AssetBundle 节点，
        建立 Scene -[HAS_ASSET_BUNDLE]-> AssetBundle 关系。

        支持分两次写入（Artist 先，Musician 后），MERGE + SET n += 保证幂等。

        Args:
            scene_id: 关联的 Scene 节点 ID。
            artist_output: ArtistOutput.model_dump() 的结果（可选）。
            musician_output: MusicianOutput.model_dump() 的结果（可选）。

        Returns:
            AssetBundle 节点的 id（格式 "asset_{scene_id}"）。
        """
        bundle_id = f"asset_{scene_id}"

        # 只收集本次实际传入的字段，避免 validate_node 补全的默认空值
        # 在 SET n += 时覆盖对方（Artist/Musician）已写入的字段。
        # id / scene_id 是必填标识字段，始终包含。
        props: dict[str, Any] = {"id": bundle_id, "scene_id": scene_id}

        if artist_output:
            props["background_prompt"] = artist_output.get("background_prompt", "")
            sprite_prompts = artist_output.get("character_sprite_prompts") or {}
            # character_sprite_prompts 是 dict[str, str]，序列化为 JSON 字符串存储
            props["character_sprite_prompts_json"] = json.dumps(sprite_prompts, ensure_ascii=False)
            props["expression_prompts"] = artist_output.get("expression_prompts", [])
            props["prop_prompts"] = artist_output.get("prop_prompts", [])
            anchor_refs = artist_output.get("character_anchor_refs") or {}
            # 完整 dict 序列化为 JSON 字符串，保留角色名→差分 prompt 的映射
            props["character_anchor_refs_json"] = json.dumps(anchor_refs, ensure_ascii=False)
            # values 列表供快速访问（无需反序列化）
            props["image_diff_prompts"] = list(anchor_refs.values())

        if musician_output:
            props["bgm_prompt"] = musician_output.get("bgm_prompt", "")
            voice_prompt_map = musician_output.get("voice_prompt_map") or {}
            # voice_prompt_map 是完整声线描述（TTS 直接可用），序列化为 JSON 字符串存储
            props["voice_prompt_map_json"] = json.dumps(voice_prompt_map, ensure_ascii=False)
            props["sfx_prompts"] = musician_output.get("sfx_prompts", [])
            voice_refs = musician_output.get("character_voice_refs") or {}
            props["character_voice_refs_json"] = json.dumps(voice_refs, ensure_ascii=False)
            props["audio_diff_prompts"] = list(voice_refs.values())

        # 只写入 props 中实际提供的字段，避免 validate_node().model_dump() 补全的
        # 空默认值在 SET n += 时覆盖已有数据（Artist 覆盖 Musician 或反之）。
        validated = self.registry.validate_node("AssetBundle", props).model_dump(
            exclude_unset=True
        )

        # 将节点 MERGE 和关系 MERGE 合并进同一事务，避免节点创建成功但关系失败时产生孤立节点
        eid_filter = ", _experiment_id: $eid" if self._experiment_id else ""
        if self._experiment_id:
            validated["_experiment_id"] = self._experiment_id

        def _tx_fn(tx: ManagedTransaction) -> None:
            tx.run(
                f"MERGE (ab:AssetBundle {{id: $bid{eid_filter}}}) SET ab += $props",
                bid=bundle_id,
                props=validated,
                eid=self._experiment_id,
            )
            tx.run(
                f"MATCH (s:Scene {{id: $sid{eid_filter}}}) "
                f"MATCH (ab:AssetBundle {{id: $bid{eid_filter}}}) "
                "MERGE (s)-[:HAS_ASSET_BUNDLE]->(ab)",
                sid=scene_id,
                bid=bundle_id,
                eid=self._experiment_id,
            )

        with self.client.session(self.settings.neo4j_database) as session:
            session.execute_write(_tx_fn)

        _logger.info(
            "AssetBundle 已写入: %s (scene=%s)", bundle_id, scene_id
        )
        return bundle_id

    def get_scene_summaries_for_chapter(
        self,
        scene_ids: list[str],
    ) -> list[str]:
        """
        批量获取指定 Scene 节点的摘要，保持传入顺序。

        优先返回 Compressor 精炼的 scene_summary，降级到 Director 的 event_summary。
        用于 Compressor(Chapter) 阶段收集已压缩的场景摘要，
        比 query_context_for_llm(hops=0) 更直接、更可靠。

        Args:
            scene_ids: Scene 节点 ID 列表（有序）。

        Returns:
            与 scene_ids 顺序对应的摘要列表（空字符串表示未找到）。
        """
        if not scene_ids:
            return []

        # 优先读 Compressor 精炼的 scene_summary，降级到 Director 的 event_summary
        if self._experiment_id:
            query = (
                "UNWIND $ids AS sid "
                "OPTIONAL MATCH (s:Scene {id: sid, _experiment_id: $eid}) "
                "RETURN sid, coalesce(nullif(s.scene_summary, ''), s.event_summary, '') AS summary"
            )
        else:
            query = (
                "UNWIND $ids AS sid "
                "OPTIONAL MATCH (s:Scene {id: sid}) "
                "RETURN sid, coalesce(nullif(s.scene_summary, ''), s.event_summary, '') AS summary"
            )

        with self.client.session(self.settings.neo4j_database) as session:
            rows = session.run(
                query, ids=scene_ids, eid=self._experiment_id,
            ).data()

        # 保持原始顺序，过滤掉空摘要
        id_to_summary = {r["sid"]: r["summary"] for r in rows}
        return [id_to_summary.get(sid, "") for sid in scene_ids]

    # ------------------------------------------------------------------
    # 叙事状态机查询与写入（Narrative State Machine）
    # ------------------------------------------------------------------

    def get_current_narrative_state(
        self,
        character_name: str,
        global_id: str,  # noqa: ARG002  保留以备未来做跨作品隔离
    ) -> dict[str, Any]:
        """
        获取角色的当前叙事状态快照（通过 HAS_CURRENT_STATE 指针，O(1)）。

        如果该角色尚无 NarrativeState 节点（故事开始前），返回默认初始状态。

        Args:
            character_name: 角色名称（Character.name）。
            global_id: 预留参数，当前未使用（未来可用于跨作品隔离）。

        Returns:
            NarrativeState 属性字典，保证包含 emotional_state / relationship_stage /
            active_flags / affection_score_snapshot 四个字段。
        """
        eid_filter = ", _experiment_id: $eid" if self._experiment_id else ""
        query = (
            f"MATCH (c:Character {{name: $name{eid_filter}}})-[:HAS_CURRENT_STATE]->(ns:NarrativeState) "
            "RETURN properties(ns) AS props"
        )
        with self.client.session(self.settings.neo4j_database) as session:
            row = session.run(
                query, name=character_name, eid=self._experiment_id,
            ).single()
            if row is None:
                _logger.debug(
                    "角色 '%s' 尚无 NarrativeState，返回默认初始状态", character_name
                )
                return dict(_DEFAULT_NARRATIVE_STATE)
            return dict(row["props"])

    def evaluate_branch_condition(
        self,
        from_scene_id: str,
        global_id: str,
        protagonist_name: str,
    ) -> dict[str, bool]:
        """
        评估从 from_scene_id 出发的所有 BRANCH 条件真值。

        根据当前 NarrativeState 和 Character 属性，逐条评估 BRANCH 关系上的
        结构化谓词（condition_field/condition_op/condition_value）。

        Args:
            from_scene_id: 分支起点场景 ID。
            global_id: 故事 ID，用于读取角色档案。
            protagonist_name: 主角名称（无 condition_character 时使用）。

        Returns:
            { to_scene_id: True/False } 映射。True=当前状态满足条件（应走此分支）。
            无结构化谓词的 BRANCH 默认 True（向后兼容）。
        """
        from vngen.agents.director_agent import ConditionPredicate  # 避免循环导入

        eid_filter = ", _experiment_id: $eid" if self._experiment_id else ""
        query = (
            f"MATCH (s:Scene {{id: $sid{eid_filter}}})-[r:BRANCH]->(t:Scene) "
            "RETURN t.id AS to_id, properties(r) AS props"
        )
        profiles = self.get_character_profiles(global_id)
        results: dict[str, bool] = {}

        # 先消费游标，避免在 session 内嵌套调用其他 session（get_current_narrative_state）
        with self.client.session(self.settings.neo4j_database) as session:
            branch_rows = session.run(
                query, sid=from_scene_id, eid=self._experiment_id,
            ).data()

        for row in branch_rows:
            props = dict(row["props"])
            field = props.get("condition_field", "")
            op = props.get("condition_op", "")
            raw_v = props.get("condition_value", "")
            char_name = props.get("condition_character", "") or protagonist_name

            if not field or not op:
                # 无结构化谓词，向后兼容默认 True
                results[row["to_id"]] = True
                continue

            try:
                value: Union[str, int] = int(raw_v) if field == "affection_score" else raw_v
                pred = ConditionPredicate(character=char_name, field=field, op=op, value=value)
                ns = self.get_current_narrative_state(char_name, global_id)
                char = next((p for p in profiles if p["name"] == char_name), {})
                results[row["to_id"]] = pred.evaluate(ns, char)
            except Exception:
                results[row["to_id"]] = True  # 解析失败默认 True

        return results

    def create_narrative_state_snapshot(
        self,
        character_name: str,
        scene_id: str,
        state_patch: dict[str, Any],
        trigger_beat_id: str,
        trigger_description: str = "",
    ) -> str:
        """
        场景结束后创建新的 NarrativeState 快照，建立 TRANSITIONS_TO 关系，
        原子性地更新 HAS_CURRENT_STATE 指针。

        state_patch 支持以下键：
            emotional_state: str        — 直接覆盖
            relationship_stage: str     — 直接覆盖
            add_flags: list[str]        — 向 active_flags 追加（幂等）
            remove_flags: list[str]     — 从 active_flags 移除

        Args:
            character_name: 角色名称。
            scene_id: 触发状态变化的场景 ID。
            state_patch: 要变更的状态字段（只含本场景有变化的字段）。
            trigger_beat_id: 最后触发状态迁移的 beat ID。
            trigger_description: 状态迁移的自然语言描述。

        Returns:
            新建 NarrativeState 节点的 id。
        """
        new_state_id = f"ns_{character_name}_{scene_id}"
        registry = self.registry

        def _tx_fn(tx: ManagedTransaction) -> None:
            # 1. 读取角色当前好感度（用于快照）
            eid_filter = ", _experiment_id: $eid" if self._experiment_id else ""
            char_result = tx.run(
                f"MATCH (c:Character {{name: $name{eid_filter}}}) RETURN c.affection_score AS score",
                name=character_name,
                eid=self._experiment_id,
            ).single()
            affection = char_result["score"] if char_result else 0

            # 2. 查找旧状态节点
            old_result = tx.run(
                f"MATCH (c:Character {{name: $name{eid_filter}}})-[:HAS_CURRENT_STATE]->(old:NarrativeState) "
                "RETURN old.id AS old_id, properties(old) AS old_props",
                name=character_name,
                eid=self._experiment_id,
            ).single()

            if old_result:
                old_state_id = old_result["old_id"]
                old_props = dict(old_result["old_props"])
            else:
                # 首次创建：先建立默认前驱节点（仅作 TRANSITIONS_TO 起点，不挂 HAS_CURRENT_STATE）
                old_state_id = f"ns_{character_name}_init"
                old_props = dict(_DEFAULT_NARRATIVE_STATE)
                init_props = {
                    "id": old_state_id,
                    "character_name": character_name,
                    "scene_id": "__init__",
                    **_DEFAULT_NARRATIVE_STATE,
                }
                if self._experiment_id:
                    init_props["_experiment_id"] = self._experiment_id

                tx.run(
                    f"MERGE (ns:NarrativeState {{id: $sid{eid_filter}}}) ON CREATE SET ns += $props",
                    sid=old_state_id,
                    props=init_props,
                    eid=self._experiment_id,
                )

            # 3. 合并 patch，特殊处理 active_flags 的 add/remove
            patch = dict(state_patch)
            new_flags = list(old_props.get("active_flags") or [])
            for flag in patch.pop("add_flags", []):
                if flag not in new_flags:
                    new_flags.append(flag)
            for flag in patch.pop("remove_flags", []):
                new_flags = [f for f in new_flags if f != flag]

            merged = {
                **old_props,
                **patch,
                "id": new_state_id,
                "character_name": character_name,
                "scene_id": scene_id,
                "active_flags": new_flags,
                "affection_score_snapshot": affection,
            }
            if self._experiment_id:
                merged["_experiment_id"] = self._experiment_id
            validated = registry.validate_node("NarrativeState", merged).model_dump()

            # 4. 创建新 NarrativeState 节点
            tx.run(
                f"MERGE (ns:NarrativeState {{id: $sid{eid_filter}}}) SET ns += $props",
                sid=new_state_id,
                props=validated,
                eid=self._experiment_id,
            )

            # 5. 建立 TRANSITIONS_TO 关系
            tx.run(
                f"MATCH (old:NarrativeState {{id: $old_id{eid_filter}}}) "
                f"MATCH (new:NarrativeState {{id: $new_id{eid_filter}}}) "
                "MERGE (old)-[r:TRANSITIONS_TO]->(new) "
                "SET r.trigger_beat_id = $beat_id, r.trigger_description = $desc",
                old_id=old_state_id,
                new_id=new_state_id,
                beat_id=trigger_beat_id,
                desc=trigger_description,
                eid=self._experiment_id,
            )

            # 6. 原子替换 HAS_CURRENT_STATE 指针（删旧建新）
            tx.run(
                f"MATCH (c:Character {{name: $name{eid_filter}}})-[r:HAS_CURRENT_STATE]->() DELETE r",
                name=character_name,
                eid=self._experiment_id,
            )
            tx.run(
                f"MATCH (c:Character {{name: $name{eid_filter}}}) "
                f"MATCH (ns:NarrativeState {{id: $sid{eid_filter}}}) "
                "MERGE (c)-[:HAS_CURRENT_STATE]->(ns)",
                name=character_name,
                sid=new_state_id,
                eid=self._experiment_id,
            )

        with self.client.session(self.settings.neo4j_database) as session:
            session.execute_write(_tx_fn)

        _logger.info(
            "NarrativeState 快照已创建: %s (character=%s, scene=%s)",
            new_state_id, character_name, scene_id,
        )
        return new_state_id

    # ------------------------------------------------------------------
    # 向量索引与语义检索（Phase 3 GraphRAG）
    #
    # 依赖 Neo4j >= 5.11 的原生向量索引功能。
    # 需要先配置 Embedding Provider（见 vngen/llm/embeddings.py）。
    #
    # 调用链：
    #   store_embedding() → 将向量写入节点的 embedding 属性
    #   get_semantic_context() → 通过向量相似度检索相关节点
    #
    # 在 Orchestrator 中的使用位置：
    #   - Compressor 完成后调用 store_embedding() 存储摘要向量
    #   - Director/Actor 查询上下文时调用 get_semantic_context()
    # ------------------------------------------------------------------

    def ensure_vector_index(
        self,
        index_name: str,
        label: str,
        property_name: str = "embedding",
        dimension: int | None = None,
        similarity: str | None = None,
    ) -> None:
        """
        确保指定标签上存在向量索引（幂等操作）。

        如果索引已存在，则跳过创建。
        如果 Neo4j 版本不支持向量索引，会记录警告但不抛异常。

        Args:
            index_name: 索引名称（如 "scene_embedding_idx"）。
            label: 节点标签（如 "Scene"）。
            property_name: 存储向量的属性名。默认 "embedding"。
            dimension: 向量维度。默认从 Settings.embedding_dimension 获取。
            similarity: 相似度函数。默认从 Settings.embedding_similarity 获取。

        Raises:
            无异常抛出。创建失败时仅记录警告日志。
        """
        import logging
        _logger = logging.getLogger(__name__)

        _dim = dimension or self.settings.embedding_dimension
        _sim = similarity or self.settings.embedding_similarity

        # Neo4j 5.x 向量索引创建语法
        # CREATE VECTOR INDEX <name> IF NOT EXISTS
        # FOR (n:<Label>) ON (n.<property>)
        # OPTIONS {indexConfig: {`vector.dimensions`: <dim>, `vector.similarity_function`: '<sim>'}}
        query = (
            f"CREATE VECTOR INDEX {index_name} IF NOT EXISTS "
            f"FOR (n:{label}) ON (n.{property_name}) "
            "OPTIONS {indexConfig: {"
            f"`vector.dimensions`: {_dim}, "
            f"`vector.similarity_function`: '{_sim}'"
            "}}"
        )

        try:
            with self.client.session(self.settings.neo4j_database) as session:
                session.run(query)
            _logger.info(
                "向量索引已就绪: %s (label=%s, dim=%d, sim=%s)",
                index_name, label, _dim, _sim,
            )
        except Exception as exc:
            _logger.warning(
                "创建向量索引失败 (index=%s): %s。"
                "请确认 Neo4j 版本 >= 5.11 且支持向量索引。",
                index_name, exc,
            )

    def store_embedding(
        self,
        node_type: str,
        node_id: str,
        embedding: list[float],
        id_field: str = "id",
    ) -> None:
        """
        将向量写入指定节点的 embedding 属性。

        此方法不做 Schema 校验（embedding 不在 schema.yaml 中定义），
        直接写入 Neo4j。

        Args:
            node_type: 节点标签（如 "Scene"、"Chapter"）。
            node_id: 节点的主键值。
            embedding: float 列表形式的向量。
            id_field: 主键字段名。默认 "id"。

        Raises:
            ValueError: 节点不存在时抛出。
        """
        eid_filter = ", _experiment_id: $eid" if self._experiment_id else ""
        query = (
            f"MATCH (n:{node_type} {{{id_field}: $node_id{eid_filter}}}) "
            "SET n.embedding = $embedding "
            "RETURN n"
        )

        with self.client.session(self.settings.neo4j_database) as session:
            result = session.run(
                query,
                node_id=node_id,
                embedding=embedding,
                eid=self._experiment_id,
            ).single()

            if result is None:
                raise ValueError(
                    f"节点未找到: {node_type}({id_field}={node_id})，"
                    "无法存储 embedding。"
                )

    def get_semantic_context(
        self,
        query_embedding: list[float],
        label: str,
        index_name: str,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        通过向量相似度检索最相关的节点。

        使用 Neo4j 原生的 db.index.vector.queryNodes 过程进行检索。

        检索到的节点可以进一步通过图遍历获取结构化关系信息，
        这是 Neo4j 向量索引相比独立向量数据库的核心优势。

        Args:
            query_embedding: 查询向量。
            label: 要搜索的节点标签（如 "Scene"）。
            index_name: 向量索引名称。
            top_k: 返回的最大结果数。默认从 Settings.semantic_search_top_k 获取。

        Returns:
            按相似度降序排列的节点属性字典列表，
            每个字典额外包含 "_score" 键表示相似度分数。
            如果检索失败，返回空列表。

        使用示例::

            # 先向量化查询文本
            query_vec = embedding_provider.embed_text("主角发现隐藏的线索")

            # 语义检索最相关的 5 个 Scene
            scenes = engine.get_semantic_context(
                query_embedding=query_vec,
                label="Scene",
                index_name="scene_embedding_idx",
            )

            # 拿到相关 Scene 后，可以继续用图查询获取结构信息
            for scene in scenes:
                ctx = engine.query_context_for_llm(scene["id"])
        """
        import logging
        _logger = logging.getLogger(__name__)

        _top_k = top_k or self.settings.semantic_search_top_k

        # Neo4j 5.x 向量查询语法
        query = (
            f"CALL db.index.vector.queryNodes('{index_name}', $top_k, $query_embedding) "
            "YIELD node, score "
            "RETURN node, score "
            "ORDER BY score DESC"
        )

        try:
            with self.client.session(self.settings.neo4j_database) as session:
                records = session.run(
                    query,
                    top_k=_top_k,
                    query_embedding=query_embedding,
                ).data()

                results = []
                for record in records:
                    node_props = dict(record["node"])
                    # 不返回 embedding 本身（太大，浪费 Token）
                    node_props.pop("embedding", None)
                    node_props["_score"] = record["score"]
                    results.append(node_props)

                return results

        except Exception as exc:
            _logger.warning(
                "向量检索失败 (index=%s): %s。"
                "请确认向量索引已创建且包含数据。",
                index_name, exc,
            )
            return []

    # ------------------------------------------------------------------
    # 图谱 Schema 合规性校验
    # ------------------------------------------------------------------

    def validate_graph_against_schema(self) -> ValidationReport:
        """
        遍历当前图谱中的所有节点和关系，逐一校验是否符合 Schema。

        用于 EvalOps 模块计算 Compilation Rate 指标。

        检查内容：
            - 节点：标签是否在 Schema 中注册 + 属性是否符合 Pydantic 模型
            - 关系：类型是否在 Schema 中注册 + 端点标签是否匹配 + 属性校验

        Returns:
            ValidationReport: 包含校验通过/失败的统计和详细错误信息。
        """
        report = ValidationReport()

        with self.client.session(self.settings.neo4j_database) as session:
            # ---- 校验节点 ----
            eid_filter = " {_experiment_id: $eid}" if self._experiment_id else ""
            node_rows = session.run(
                f"MATCH (n{eid_filter}) RETURN labels(n) AS labels, properties(n) AS props",
                eid=self._experiment_id,
            )
            for row in node_rows:
                node_labels: list[str] = row["labels"]
                if not node_labels:
                    continue
                # Neo4j 节点可能有多个标签，取第一个作为类型
                node_type = node_labels[0]
                try:
                    self.registry.validate_node(node_type, row["props"])
                    report.valid_nodes += 1
                except Exception as exc:
                    report.node_errors.append({
                        "node_type": node_type,
                        "labels": node_labels,
                        "props": row["props"],
                        "error": str(exc),
                    })

            # ---- 校验关系 ----
            rel_rows = session.run(
                f"MATCH (a{eid_filter})-[r]->(b{eid_filter}) "
                "RETURN type(r) AS rel_type, properties(r) AS props, "
                "       labels(a) AS from_labels, labels(b) AS to_labels",
                eid=self._experiment_id,
            )
            for row in rel_rows:
                rel_type: str = row["rel_type"]
                from_labels: list[str] = row["from_labels"]
                to_labels: list[str] = row["to_labels"]
                try:
                    # 检查关系类型是否在 Schema 中注册
                    if rel_type not in self.registry.relation_models:
                        raise ValueError(
                            f"关系类型 '{rel_type}' 未在 Schema 中定义"
                        )

                    # 检查端点标签是否匹配 Schema 声明
                    expected_from, expected_to = self.registry.relation_endpoints(rel_type)
                    actual_from = from_labels[0] if from_labels else "UNKNOWN"
                    actual_to = to_labels[0] if to_labels else "UNKNOWN"
                    if actual_from != expected_from or actual_to != expected_to:
                        raise ValueError(
                            f"关系 {rel_type} 期望 {expected_from}->{expected_to}，"
                            f"实际 {actual_from}->{actual_to}"
                        )

                    # 校验关系属性
                    self.registry.validate_relation(rel_type, row["props"])
                    report.valid_relations += 1
                except Exception as exc:
                    report.relation_errors.append({
                        "rel_type": rel_type,
                        "from_labels": from_labels,
                        "to_labels": to_labels,
                        "props": row["props"],
                        "error": str(exc),
                    })

        return report
