"""
Schema 类型映射辅助模块。

将 schema.yaml 中的字符串类型名称（如 "str", "list[str]"）
映射为 Python 内置类型，供 SchemaRegistry 动态构建 Pydantic 模型使用。

扩展方式：
    如需支持新类型（如 dict[str, int]），在 TYPE_MAP 中添加对应条目即可。
"""

from __future__ import annotations

from typing import Any


# 字符串类型名 → Python 类型 的映射表
# schema.yaml 中的 "type" 字段值必须在此表中有定义
TYPE_MAP: dict[str, Any] = {
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "list[str]": list[str],
    "list[int]": list[int],
    "list[float]": list[float],
    "list[bool]": list[bool],
    "Any": Any,
}


def resolve_type(type_name: str) -> Any:
    """
    将字符串类型名解析为 Python 类型。

    Args:
        type_name: schema.yaml 中定义的类型名称字符串。

    Returns:
        对应的 Python 类型对象。

    Raises:
        ValueError: 类型名未在 TYPE_MAP 中注册。
    """
    if type_name not in TYPE_MAP:
        raise ValueError(
            f"不支持的 Schema 类型: '{type_name}'。"
            f"可用类型: {list(TYPE_MAP.keys())}"
        )
    return TYPE_MAP[type_name]
