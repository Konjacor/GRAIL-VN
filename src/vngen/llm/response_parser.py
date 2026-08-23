"""
LLM 输出结构化解析器。

负责将 LLM 返回的原始文本转换为经过校验的 Pydantic 模型实例。

处理管线：
    1. 原始字符串 → json_repair_tool 修复（处理不标准 JSON）
    2. 修复后的字典 → Pydantic.model_validate 校验
    3. 如果校验失败，支持自动重试（通过上层调用控制）

设计考量：
    - LLM 输出的 JSON 经常不标准（缺引号、多余逗号、markdown 包裹等），
      所以必须先经过 repair 才能安全解析。
    - 即使 repair 成功，也不能保证字段语义正确，Pydantic 校验兜底。
"""

from __future__ import annotations

import logging
from typing import TypeVar

from pydantic import BaseModel, ValidationError

# 从包内导入 json_repair_tool，避免依赖 PYTHONPATH/CWD
from vngen.utils.json_repair_tool import json_repair_tool

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def parse_llm_json_response(raw_text: str, response_model: type[T]) -> T:
    """
    修复 LLM 输出的 JSON 文本，并校验为目标 Pydantic 模型实例。

    Args:
        raw_text: LLM 返回的原始文本（可能包含 markdown 代码块、不标准引号等）。
        response_model: 期望的 Pydantic 模型类。

    Returns:
        校验通过的 Pydantic 模型实例。

    Raises:
        ValueError: JSON 修复失败（所有修复策略都无法解析）。
        ValidationError: JSON 解析成功但不符合 Pydantic 模型 Schema。
    """
    # 记录原始输入（截取前 200 字符，避免日志过长）
    logger.debug("LLM 原始输出（前 200 字符）: %s", raw_text[:200])

    try:
        # 第一步：修复不标准的 JSON
        repaired_obj = json_repair_tool.repair(raw_text)
        logger.debug("JSON 修复成功，结果类型: %s", type(repaired_obj).__name__)
    except ValueError as exc:
        logger.error("JSON 修复失败: %s", exc)
        raise

    try:
        # 第二步：Pydantic 模型校验
        result = response_model.model_validate(repaired_obj)
        logger.debug("Pydantic 校验通过: %s", response_model.__name__)
        return result
    except ValidationError as exc:
        logger.error(
            "Pydantic 校验失败 (目标模型: %s):\n%s\n修复后的数据: %s",
            response_model.__name__,
            exc,
            repaired_obj,
        )
        raise
