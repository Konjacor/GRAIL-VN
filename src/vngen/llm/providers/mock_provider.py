"""
Mock LLM Provider（本地测试用）。

在不调用真实 API 的情况下，返回预设的确定性响应。
用于单元测试和管线集成测试。

支持两种模式：
    1. 固定响应模式：始终返回同一个 JSON 字符串
    2. 响应队列模式：按调用顺序依次返回不同的响应（用于模拟多轮对话）
"""

from __future__ import annotations

import logging
from collections import deque

from vngen.llm.base import BaseLLMProvider, LLMRequest

logger = logging.getLogger(__name__)


class MockProvider(BaseLLMProvider):
    """
    确定性 Mock Provider，用于本地测试全管线。

    使用示例::

        # 固定响应模式
        mock = MockProvider(fixed_response='{"name": "Alice"}')

        # 响应队列模式（模拟编排循环中的多次 LLM 调用）
        mock = MockProvider(response_queue=[
            '{"global_id": "g1", ...}',   # 第 1 次调用返回
            '{"scenes": [...]}',           # 第 2 次调用返回
            '{"beats": [...]}',            # 第 3 次调用返回
        ])

    Args:
        fixed_response: 固定的响应字符串。每次调用都返回此值。
        response_queue: 响应队列列表。按调用顺序依次返回，
                        队列耗尽后回退到 fixed_response。
    """

    def __init__(
        self,
        fixed_response: str | None = None,
        response_queue: list[str] | None = None,
    ) -> None:
        # MockProvider 不需要重试
        super().__init__(retry_config=None)

        self.fixed_response = fixed_response or '{"status": "ok", "content": "mock"}'
        self._queue: deque[str] = deque(response_queue or [])
        self._call_count = 0

    def _call_api(self, request: LLMRequest) -> str:
        """
        返回预设的 Mock 响应。

        优先从响应队列取值，队列为空时回退 to fixed_response。

        Args:
            request: LLM 请求（在 Mock 模式下仅用于日志记录）。

        Returns:
            预设的 JSON 字符串。
        """
        print(f"[DEBUG MOCK] CALL: system_prompt={repr(request.system_prompt[:60])}, user_prompt={repr(request.user_prompt[:60])}")
        # 特殊处理 Casting 阶段，防止 ThreadPoolExecutor 并发竞态导致队列顺序错乱
        if "CastingOutput" in request.system_prompt or "casting" in request.system_prompt.lower():
            if "Alice" in request.user_prompt:
                from tests.fixtures.mini_graph_payloads import MOCK_CASTING_ALICE_RESPONSE
                print("[DEBUG MOCK] MATCHED Casting: Alice")
                return MOCK_CASTING_ALICE_RESPONSE
            elif "Bob" in request.user_prompt:
                from tests.fixtures.mini_graph_payloads import MOCK_CASTING_BOB_RESPONSE
                print("[DEBUG MOCK] MATCHED Casting: Bob")
                return MOCK_CASTING_BOB_RESPONSE
            else:
                print(f"[DEBUG MOCK] Casting prompt did not match name! user_prompt={repr(request.user_prompt)}")

        self._call_count += 1

        if self._queue:
            response = self._queue.popleft()
            print(f"[DEBUG MOCK] POPPED FROM QUEUE (count={self._call_count}): {repr(response[:100])}")
            logger.debug(
                "MockProvider 第 %d 次调用，从队列返回（剩余 %d 条）",
                self._call_count,
                len(self._queue),
            )
        else:
            response = self.fixed_response
            print(f"[DEBUG MOCK] RETURNED FIXED RESPONSE (count={self._call_count}): {repr(response[:100])}")
            logger.debug(
                "MockProvider 第 %d 次调用，返回固定响应",
                self._call_count,
            )

        return response

    @property
    def call_count(self) -> int:
        """已被调用的总次数。"""
        return self._call_count

    def reset(self, response_queue: list[str] | None = None) -> None:
        """
        重置 Mock 状态。

        Args:
            response_queue: 可选，设置新的响应队列。
        """
        self._call_count = 0
        self._queue = deque(response_queue or [])
