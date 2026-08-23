"""
测试共享配置和 Fixtures。

提供所有单元测试通用的 mock 对象、路径常量和辅助函数。
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest


# ---------------------------------------------------------------------------
# 路径常量
# ---------------------------------------------------------------------------

def schema_path() -> Path:
    """返回 schema.yaml 的绝对路径。"""
    return Path(__file__).resolve().parents[2] / "src" / "vngen" / "config" / "schema.yaml"


# ---------------------------------------------------------------------------
# Neo4j Mock Session
# ---------------------------------------------------------------------------

class MockTransaction:
    """模拟的 Neo4j 托管事务，供 execute_write 使用。"""

    def __init__(self, run_mock: MagicMock) -> None:
        self.run = run_mock


class MockSession:
    """
    模拟的 Neo4j Session。

    替代真实的数据库连接，用于单元测试中验证
    GraphEngine 的 Cypher 查询构造和参数传递是否正确。
    """

    def __init__(self) -> None:
        self.run = MagicMock()

    def execute_write(self, fn):
        """调用事务函数，传入共享同一 run mock 的事务对象。"""
        return fn(MockTransaction(self.run))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return None


# ---------------------------------------------------------------------------
# Pytest Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_session() -> MockSession:
    """提供一个 Mock Neo4j Session。"""
    return MockSession()


@pytest.fixture
def test_schema_path() -> Path:
    """提供 schema.yaml 的测试路径。"""
    return schema_path()
