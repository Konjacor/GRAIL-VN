"""
动态 Schema 注册表 (Schema Registry)。

核心职责：
    从 schema.yaml 文件加载图谱的节点/边定义，
    并使用 Pydantic 的 create_model() 动态生成对应的校验模型。

这样做的好处：
    - 新增节点/边类型时只需修改 YAML 配置，无需改动 Python 代码
    - 所有写入图谱的数据都经过自动化的类型校验
    - 方便消融实验中动态调整 Schema

工作流程：
    1. 读取 schema.yaml
    2. 遍历 nodes 部分，为每种节点类型动态生成 Pydantic 模型
    3. 遍历 relations 部分，为每种关系类型动态生成 Pydantic 模型
    4. 对外提供 validate_node() / validate_relation() 校验接口
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, create_model

from vngen.schema.base import resolve_type

logger = logging.getLogger(__name__)

# 模块级缓存：避免多次实例化 GraphEngine 时重复解析同一 YAML 文件
_registry_cache: dict[str, "SchemaRegistry"] = {}


class SchemaRegistry:
    """
    从 YAML 配置加载图谱 Schema 并动态生成 Pydantic 校验模型。

    使用示例::

        registry = SchemaRegistry(Path("config/schema.yaml"))

        # 校验节点数据
        validated = registry.validate_node("Character", {"name": "Alice"})

        # 查询主键字段
        pk = registry.node_primary_key("Character")  # "name"

        # 查询关系端点
        from_type, to_type = registry.relation_endpoints("HAS_CHAPTER")

    Args:
        schema_path: schema.yaml 文件的路径。
    """

    def __init__(self, schema_path: Path) -> None:
        self.schema_path = schema_path.resolve()

        # 读取原始 YAML 配置
        self.raw_schema: dict[str, Any] = self._load_schema()

        # 为每种节点类型动态生成 Pydantic 模型
        self.node_models: dict[str, type[BaseModel]] = self._build_node_models()

        # 为每种关系类型动态生成 Pydantic 模型
        self.relation_models: dict[str, type[BaseModel]] = self._build_relation_models()

    @classmethod
    def get_default(cls) -> "SchemaRegistry":
        """
        获取默认 schema.yaml 对应的 SchemaRegistry 单例。

        首次调用时解析 YAML 并缓存，后续调用直接复用。
        适用于绝大多数场景（GraphEngine 默认用法）。
        """
        default_path = (Path(__file__).resolve().parent.parent / "config" / "schema.yaml")
        cache_key = str(default_path)
        if cache_key not in _registry_cache:
            logger.debug("初始化 SchemaRegistry: %s", default_path)
            _registry_cache[cache_key] = cls(default_path)
        return _registry_cache[cache_key]

    # ------------------------------------------------------------------
    # 内部方法：加载和构建
    # ------------------------------------------------------------------

    def _load_schema(self) -> dict[str, Any]:
        """从 YAML 文件加载原始 Schema 定义。"""
        with self.schema_path.open("r", encoding="utf-8") as file:
            return yaml.safe_load(file)

    def _build_model(
        self,
        model_name: str,
        properties: dict[str, dict[str, Any]],
    ) -> type[BaseModel]:
        """
        根据属性定义字典动态构建 Pydantic 模型。

        Args:
            model_name: 生成的模型类名（如 "CharacterNodeModel"）。
            properties: 属性定义字典，格式如：
                {"name": {"type": "str", "required": true}, ...}

        Returns:
            动态生成的 Pydantic 模型类。
        """
        fields: dict[str, tuple[Any, Any]] = {}

        for field_name, meta in properties.items():
            # 解析字符串类型为 Python 类型
            py_type = resolve_type(meta["type"])

            # 确定必填性和默认值
            required = meta.get("required", False)
            default = meta.get("default", ... if required else None)

            fields[field_name] = (py_type, Field(default=default))

        return create_model(model_name, **fields)  # type: ignore[arg-type]

    def _build_node_models(self) -> dict[str, type[BaseModel]]:
        """为 schema.yaml 中定义的每种节点类型构建 Pydantic 模型。"""
        models: dict[str, type[BaseModel]] = {}

        for node_type, node_def in self.raw_schema["nodes"].items():
            model_name = f"{node_type}NodeModel"
            models[node_type] = self._build_model(model_name, node_def["properties"])

        return models

    def _build_relation_models(self) -> dict[str, type[BaseModel]]:
        """为 schema.yaml 中定义的每种关系类型构建 Pydantic 模型。"""
        models: dict[str, type[BaseModel]] = {}

        for rel_type, rel_def in self.raw_schema["relations"].items():
            model_name = f"{rel_type}RelationModel"
            # 关系可能没有自定义属性（如 HAS_CHAPTER），此时 properties 为空 dict
            models[rel_type] = self._build_model(
                model_name, rel_def.get("properties", {})
            )

        return models

    # ------------------------------------------------------------------
    # 对外校验接口
    # ------------------------------------------------------------------

    def validate_node(self, node_type: str, properties: dict[str, Any]) -> BaseModel:
        """
        使用动态模型校验节点属性。

        Args:
            node_type: 节点类型标签（必须在 schema.yaml 中定义）。
            properties: 节点属性字典。

        Returns:
            校验通过的 Pydantic 模型实例。

        Raises:
            KeyError: node_type 未在 Schema 中注册。
            ValidationError: 属性校验失败。
        """
        if node_type not in self.node_models:
            raise KeyError(
                f"节点类型 '{node_type}' 未在 Schema 中定义。"
                f"可用类型: {list(self.node_models.keys())}"
            )
        model = self.node_models[node_type]
        return model.model_validate(properties)

    def validate_relation(
        self, rel_type: str, properties: dict[str, Any]
    ) -> BaseModel:
        """
        使用动态模型校验关系属性。

        Args:
            rel_type: 关系类型（必须在 schema.yaml 中定义）。
            properties: 关系属性字典。

        Returns:
            校验通过的 Pydantic 模型实例。

        Raises:
            KeyError: rel_type 未在 Schema 中注册。
            ValidationError: 属性校验失败。
        """
        if rel_type not in self.relation_models:
            raise KeyError(
                f"关系类型 '{rel_type}' 未在 Schema 中定义。"
                f"可用类型: {list(self.relation_models.keys())}"
            )
        model = self.relation_models[rel_type]
        return model.model_validate(properties)

    # ------------------------------------------------------------------
    # Schema 元数据查询
    # ------------------------------------------------------------------

    def node_primary_key(self, node_type: str) -> str:
        """
        获取指定节点类型的主键字段名。

        Args:
            node_type: 节点类型标签。

        Returns:
            主键字段名（如 "id" 或 "name"）。
        """
        return self.raw_schema["nodes"][node_type]["primary_key"]

    def relation_endpoints(self, rel_type: str) -> tuple[str, str]:
        """
        获取指定关系类型声明的起止节点类型。

        Args:
            rel_type: 关系类型。

        Returns:
            (from_node_type, to_node_type) 元组。
        """
        rel = self.raw_schema["relations"][rel_type]
        return rel["from"], rel["to"]

    def list_node_types(self) -> list[str]:
        """列出所有已注册的节点类型。"""
        return list(self.node_models.keys())

    def list_relation_types(self) -> list[str]:
        """列出所有已注册的关系类型。"""
        return list(self.relation_models.keys())
