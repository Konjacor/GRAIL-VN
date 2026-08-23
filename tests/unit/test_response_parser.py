"""
LLM 响应解析器单元测试。

验证 JSON 修复 + Pydantic 校验的完整管线。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

_project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "src"))

from vngen.llm.response_parser import parse_llm_json_response


# ---------------------------------------------------------------------------
# 测试用 Pydantic 模型
# ---------------------------------------------------------------------------

class _DemoModel(BaseModel):
    name: str
    score: int


class _NestedModel(BaseModel):
    items: list[str]
    count: int


# ---------------------------------------------------------------------------
# 正常解析测试
# ---------------------------------------------------------------------------

class TestParseSuccess:
    """JSON 修复 + 校验成功的场景。"""

    def test_standard_json(self) -> None:
        """标准 JSON 直接解析。"""
        raw = '{"name": "Alice", "score": 7}'
        parsed = parse_llm_json_response(raw, _DemoModel)
        assert parsed.name == "Alice"
        assert parsed.score == 7

    def test_markdown_wrapped_json(self) -> None:
        """LLM 返回 ```json ... ``` 包裹的 JSON。"""
        raw = '```json\n{"name": "Alice", "score": 7}\n```'
        parsed = parse_llm_json_response(raw, _DemoModel)
        assert parsed.name == "Alice"
        assert parsed.score == 7

    def test_unquoted_keys(self) -> None:
        """键没有引号、值用单引号的宽松格式。"""
        raw = "{name: 'Bob', score: 3,}"
        parsed = parse_llm_json_response(raw, _DemoModel)
        assert parsed.name == "Bob"
        assert parsed.score == 3

    def test_extra_text_before_json(self) -> None:
        """LLM 在 JSON 前输出了额外文本。"""
        raw = '好的，以下是结果：\n{"name": "Charlie", "score": 10}'
        parsed = parse_llm_json_response(raw, _DemoModel)
        assert parsed.name == "Charlie"

    def test_nested_model(self) -> None:
        """嵌套列表的解析。"""
        raw = '{"items": ["a", "b", "c"], "count": 3}'
        parsed = parse_llm_json_response(raw, _NestedModel)
        assert parsed.items == ["a", "b", "c"]
        assert parsed.count == 3


# ---------------------------------------------------------------------------
# 异常处理测试
# ---------------------------------------------------------------------------

class TestParseFailure:
    """解析失败的场景。"""

    def test_completely_invalid_input(self) -> None:
        """完全无法解析的输入应抛出 ValueError。"""
        with pytest.raises((ValueError, Exception)):
            parse_llm_json_response("this is not json at all", _DemoModel)

    def test_valid_json_wrong_schema(self) -> None:
        """JSON 格式正确但不符合模型 Schema 应抛出 ValidationError。"""
        raw = '{"wrong_field": "value"}'
        with pytest.raises(Exception):  # Pydantic ValidationError
            parse_llm_json_response(raw, _DemoModel)
