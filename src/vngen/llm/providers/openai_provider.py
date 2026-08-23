"""
OpenAI LLM Provider 占位实现。

后续迭代中将接入 OpenAI GPT-4 等模型。
接口结构与 DeepSeek Provider 基本一致（OpenAI SDK 原生支持）。
"""

from __future__ import annotations

from vngen.llm.base import BaseLLMProvider, LLMRequest


class OpenAIProvider(BaseLLMProvider):
    """OpenAI GPT Provider，当前为占位实现。"""

    def _call_api(self, request: LLMRequest) -> str:
        """尚未实现。调用时抛出 NotImplementedError。"""
        raise NotImplementedError(
            "OpenAIProvider 将在后续迭代中实现。"
            "当前请使用 DeepSeek 或 Mock Provider。"
        )
