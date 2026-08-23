"""
图操作通用数据结构。

定义了在 GraphEngine 的各种操作中传递的结构化数据类型：
    - NodeRef: 节点引用（用于定位特定节点）
    - ContextQueryResult: LLM 上下文查询结果
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class NodeRef(BaseModel):
    """
    节点引用，用于在图谱操作中精确定位一个节点。

    例如，引用 Character 节点 "Alice"::

        ref = NodeRef(
            node_type="Character",
            primary_key_field="name",
            primary_key_value="Alice"
        )

    Attributes:
        node_type: 节点标签类型（如 "Global", "Character"）。
        primary_key_field: 主键字段名（如 "id", "name"）。
        primary_key_value: 主键字段值。
    """

    node_type: str = Field(description="节点标签类型")
    primary_key_field: str = Field(description="主键字段名")
    primary_key_value: str = Field(description="主键字段值")


class ContextQueryResult(BaseModel):
    """
    局部子图查询结果，供 LLM Prompt 使用。

    由 GraphEngine.query_context_for_llm() 返回，
    包含中心节点周围 N 跳范围内的所有节点和关系。

    Attributes:
        center_node_id: 查询中心节点的主键值。
        nodes: 周围节点列表，每个元素包含 labels 和 properties。
        relations: 关系列表，每个元素包含 type、start、end 和 properties。
    """

    center_node_id: str = Field(description="查询中心节点的主键值")
    nodes: list[dict[str, Any]] = Field(
        default_factory=list,
        description="周围节点列表",
    )
    relations: list[dict[str, Any]] = Field(
        default_factory=list,
        description="关系列表",
    )
