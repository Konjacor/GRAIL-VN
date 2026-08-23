"""
Neo4j 驱动封装层。

将 neo4j-driver 的连接生命周期管理抽象为简洁的 Client 接口，
避免上层代码直接操作底层 Driver 对象。
"""

from __future__ import annotations

from neo4j import GraphDatabase
from neo4j._sync.driver import Driver


class Neo4jClient:
    """
    Neo4j 驱动生命周期管理器。

    封装了 Driver 的创建和关闭，对外仅暴露 session 工厂方法。

    Args:
        uri: Neo4j 连接地址，如 "bolt://localhost:7687"。
        user: 数据库用户名。
        password: 数据库密码。
    """

    def __init__(self, uri: str, user: str, password: str) -> None:
        self._driver: Driver = GraphDatabase.driver(uri, auth=(user, password))

    def session(self, database: str):
        """
        创建一个绑定到指定数据库的会话。

        Args:
            database: Neo4j 数据库名称。

        Returns:
            neo4j.Session: 可用于执行 Cypher 查询的会话对象。
        """
        return self._driver.session(database=database)

    def close(self) -> None:
        """关闭底层驱动，释放连接池资源。"""
        self._driver.close()
