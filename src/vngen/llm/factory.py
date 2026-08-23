"""
LLM Provider 工厂。

根据 settings.py 中的 LLM_PROVIDER 配置值，
实例化对应的 Provider 对象。

支持的 Provider：
    - deepseek: DeepSeek Chat API（默认）
    - mock: 本地确定性测试
    - openai: OpenAI GPT（占位）
    - gemini: Google Gemini
    - kimi: Moonshot AI (Kimi)
    - qwen: Alibaba Cloud Qwen (通义千问)
"""

from __future__ import annotations

import logging

from vngen.config.settings import get_settings
from vngen.llm.base import BaseLLMProvider
from vngen.llm.providers.deepseek_provider import DeepSeekProvider
from vngen.llm.providers.gemini_provider import GeminiProvider
from vngen.llm.providers.kimi_provider import KimiProvider
from vngen.llm.providers.mock_provider import MockProvider
from vngen.llm.providers.qwen_provider import QwenProvider
from vngen.llm.providers.openai_provider import OpenAIProvider

logger = logging.getLogger(__name__)

# Provider 名称到类的映射表，方便扩展新 Provider
_PROVIDER_MAP: dict[str, type[BaseLLMProvider]] = {
    "deepseek": DeepSeekProvider,
    "mock": MockProvider,
    "openai": OpenAIProvider,
    "gemini": GeminiProvider,
    "kimi": KimiProvider,
    "qwen": QwenProvider,
}


def build_provider(provider_name: str | None = None) -> BaseLLMProvider:
    """
    根据配置构建 LLM Provider 实例。

    Args:
        provider_name: 可选，覆盖 settings 中的 LLM_PROVIDER 配置。
                       支持 "deepseek", "mock", "openai", "gemini", "kimi", "qwen"。

    Returns:
        实例化后的 Provider 对象。

    Raises:
        ValueError: 不支持的 Provider 名称。
    """
    name = (provider_name or get_settings().llm_provider).lower()

    if name not in _PROVIDER_MAP:
        raise ValueError(
            f"不支持的 LLM Provider: '{name}'。"
            f"可选值: {list(_PROVIDER_MAP.keys())}"
        )

    logger.info("构建 LLM Provider: %s", name)
    return _PROVIDER_MAP[name]()
