"""
GraphEngine 单元测试。

使用 Mock Neo4j Session 验证：
    - 节点 CRUD 操作的 Cypher 构造和参数传递
    - Schema 校验的正确性（合法/非法输入）
    - 状态增量更新的合并逻辑
    - 空结果时的容错处理
    - init_graph 批量导入
    - upsert_edge 端点类型检查
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# 将项目根目录和 src 目录加入 sys.path
_project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "src"))

from vngen.graph.graph_engine import GraphEngine
from vngen.schema.graph_models import NodeRef
from tests.unit.conftest import MockSession


def _schema_path() -> Path:
    return Path(__file__).resolve().parents[2] / "src" / "vngen" / "config" / "schema.yaml"


# ---------------------------------------------------------------------------
# 节点操作测试
# ---------------------------------------------------------------------------

class TestUpsertNode:
    """upsert_node 相关测试。"""

    def test_validates_and_writes_character(self) -> None:
        """验证 Character 节点的 MERGE 语句和参数。"""
        engine = GraphEngine(schema_path=_schema_path())
        session = MockSession()
        engine.client.session = MagicMock(return_value=session)

        engine.upsert_node(
            "Character",
            {"name": "Alice", "affection_score": 3, "inventory": ["Key"]},
        )

        assert session.run.call_count == 1
        args, kwargs = session.run.call_args
        # Character 的主键是 name，不是 id
        assert "MERGE (n:Character {name: $pk_value})" in args[0]
        assert kwargs["pk_value"] == "Alice"

    def test_validates_and_writes_global(self) -> None:
        """验证 Global 节点的写入。"""
        engine = GraphEngine(schema_path=_schema_path())
        session = MockSession()
        engine.client.session = MagicMock(return_value=session)

        engine.upsert_node(
            "Global",
            {"id": "g1", "theme": "mystery", "goal": "find truth"},
        )

        args, kwargs = session.run.call_args
        assert "MERGE (n:Global {id: $pk_value})" in args[0]
        assert kwargs["pk_value"] == "g1"

    def test_rejects_invalid_node_type(self) -> None:
        """未在 Schema 中注册的节点类型应抛出 KeyError。"""
        engine = GraphEngine(schema_path=_schema_path())

        with pytest.raises(KeyError, match="未在 Schema 中定义"):
            engine.upsert_node("UnknownType", {"id": "x1"})

    def test_rejects_missing_required_field(self) -> None:
        """缺少必填字段应抛出 ValidationError。"""
        engine = GraphEngine(schema_path=_schema_path())

        with pytest.raises(Exception):  # Pydantic ValidationError
            engine.upsert_node("Global", {"id": "g1"})  # 缺少 theme 和 goal


# ---------------------------------------------------------------------------
# 边操作测试
# ---------------------------------------------------------------------------

class TestUpsertEdge:
    """upsert_edge 相关测试。"""

    def test_validates_and_writes_relation(self) -> None:
        """验证 HAS_CHAPTER 关系的 MERGE 语句。"""
        engine = GraphEngine(schema_path=_schema_path())
        session = MockSession()
        engine.client.session = MagicMock(return_value=session)

        from_ref = NodeRef(
            node_type="Global", primary_key_field="id", primary_key_value="g1"
        )
        to_ref = NodeRef(
            node_type="Chapter", primary_key_field="id", primary_key_value="c1"
        )

        engine.upsert_edge("HAS_CHAPTER", from_ref, to_ref)

        args, kwargs = session.run.call_args
        assert "MERGE (a)-[r:HAS_CHAPTER]->(b)" in args[0]

    def test_rejects_wrong_endpoint_types(self) -> None:
        """端点类型不匹配时应抛出 ValueError。"""
        engine = GraphEngine(schema_path=_schema_path())

        # HAS_CHAPTER 应该是 Global->Chapter，传入 Chapter->Scene 应报错
        from_ref = NodeRef(
            node_type="Chapter", primary_key_field="id", primary_key_value="c1"
        )
        to_ref = NodeRef(
            node_type="Scene", primary_key_field="id", primary_key_value="s1"
        )

        with pytest.raises(ValueError, match="端点类型"):
            engine.upsert_edge("HAS_CHAPTER", from_ref, to_ref)

    def test_validates_relation_required_fields(self) -> None:
        """关系如果定义了必填属性，缺少时应抛出 ValidationError。"""
        engine = GraphEngine(schema_path=_schema_path())

        from_ref = NodeRef(
            node_type="Beat", primary_key_field="id", primary_key_value="b1"
        )
        to_ref = NodeRef(
            node_type="Character", primary_key_field="name", primary_key_value="Alice"
        )

        # UPDATES_STATE 关系需要 key, op, value 属性，如果不传或少传必填属性，应报错
        with pytest.raises(Exception):
            engine.upsert_edge("UPDATES_STATE", from_ref, to_ref, properties={})


# ---------------------------------------------------------------------------
# 状态更新测试
# ---------------------------------------------------------------------------

class TestUpdateState:
    """update_state 相关测试。"""

    def test_merges_and_validates(self) -> None:
        """验证状态增量更新的读-合并-写流程。"""
        engine = GraphEngine(schema_path=_schema_path())
        session = MockSession()

        # 模拟第一次 run() 返回现有节点
        result_single = MagicMock()
        result_single.single.return_value = {
            "n": {"name": "Alice", "affection_score": 3, "inventory": ["Key"]}
        }
        session.run.side_effect = [result_single, None]
        engine.client.session = MagicMock(return_value=session)

        ref = NodeRef(
            node_type="Character",
            primary_key_field="name",
            primary_key_value="Alice",
        )
        engine.update_state(ref, {"affection_score": 5})

        # 应该执行了 2 次 run：1 次读 + 1 次写
        assert session.run.call_count == 2

    def test_raises_on_missing_node(self) -> None:
        """目标节点不存在时应抛出 ValueError。"""
        engine = GraphEngine(schema_path=_schema_path())
        session = MockSession()
        result_single = MagicMock()
        result_single.single.return_value = None
        session.run.return_value = result_single
        engine.client.session = MagicMock(return_value=session)

        ref = NodeRef(
            node_type="Character",
            primary_key_field="name",
            primary_key_value="Ghost",
        )

        with pytest.raises(ValueError, match="节点未找到"):
            engine.update_state(ref, {"affection_score": 99})


# ---------------------------------------------------------------------------
# 上下文查询测试
# ---------------------------------------------------------------------------

class TestQueryContext:
    """query_context_for_llm 相关测试。"""

    def test_returns_empty_when_not_found(self) -> None:
        """中心节点不存在时应返回空列表。"""
        engine = GraphEngine(schema_path=_schema_path())
        session = MockSession()
        result_single = MagicMock()
        result_single.single.return_value = None
        session.run.return_value = result_single
        engine.client.session = MagicMock(return_value=session)

        result = engine.query_context_for_llm("nonexistent")

        assert result.center_node_id == "nonexistent"
        assert result.nodes == []
        assert result.relations == []

    def test_uses_node_type_primary_key(self) -> None:
        """指定 node_type 时，应使用该类型的主键字段进行匹配。"""
        engine = GraphEngine(schema_path=_schema_path())
        session = MockSession()
        result_single = MagicMock()
        result_single.single.return_value = None
        session.run.return_value = result_single
        engine.client.session = MagicMock(return_value=session)

        engine.query_context_for_llm("Alice", node_type="Character")

        # 验证生成的 Cypher 使用了 Character 的主键 name（而非 id）
        args, _ = session.run.call_args
        assert "Character {name: $node_id}" in args[0]

    def test_hops_embedded_in_cypher(self) -> None:
        """hops 参数应通过 f-string 嵌入 Cypher（不是 $ 参数化）。"""
        engine = GraphEngine(schema_path=_schema_path())
        session = MockSession()
        result_single = MagicMock()
        result_single.single.return_value = None
        session.run.return_value = result_single
        engine.client.session = MagicMock(return_value=session)

        engine.query_context_for_llm("s1", hops=3)

        args, _ = session.run.call_args
        # hops=3 应该直接嵌入为 [*1..3]，而不是 [*1..$hops]
        assert "[*1..3]" in args[0]
        assert "$hops" not in args[0]


# ---------------------------------------------------------------------------
# init_graph 测试
# ---------------------------------------------------------------------------

class TestInitGraph:
    """init_graph 相关测试。"""

    def test_creates_nodes_and_relations(self) -> None:
        """批量导入时应先创建节点，再创建关系。"""
        engine = GraphEngine(schema_path=_schema_path())
        session = MockSession()
        engine.client.session = MagicMock(return_value=session)

        seed = {
            "nodes": [
                {"type": "Global", "properties": {"id": "g1", "theme": "t", "goal": "g"}},
                {"type": "Chapter", "properties": {"id": "c1", "summary": "s"}},
            ],
            "relations": [
                {
                    "type": "HAS_CHAPTER",
                    "from": {"node_type": "Global", "primary_key_field": "id", "primary_key_value": "g1"},
                    "to": {"node_type": "Chapter", "primary_key_field": "id", "primary_key_value": "c1"},
                    "properties": {},
                },
            ],
        }

        engine.init_graph(seed)

        # 2 个节点 + 1 个关系 = 3 次 session.run
        assert session.run.call_count == 3
