"""
DeepSeek LLM Provider 实现。

通过 OpenAI 兼容接口调用 DeepSeek 模型。
DeepSeek API 完全兼容 OpenAI SDK，因此直接使用 openai 库即可。

配置方式：
    - DEEPSEEK_API_KEY: 必须，API 密钥（通过环境变量或 .env 文件）
    - DEEPSEEK_MODEL_NAME: 可选，模型名称（默认 deepseek-chat）
    - DEEPSEEK_TIMEOUT: 可选，请求超时秒数（默认 60）
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from vngen.llm.base import BaseLLMProvider, LLMRequest, RetryConfig

logger = logging.getLogger(__name__)


class DeepSeekProvider(BaseLLMProvider):
    """
    DeepSeek Chat API Provider。

    使用 OpenAI 兼容客户端，支持 JSON 输出模式、超时控制和自动重试。

    Args:
        api_key: API 密钥。未传时从 DEEPSEEK_API_KEY 环境变量读取。
        base_url: API 基础地址。默认 https://api.deepseek.com。
        model: 模型名称。未传时从 DEEPSEEK_MODEL_NAME 读取，默认 deepseek-chat。
        timeout: 请求超时秒数。未传时从 DEEPSEEK_TIMEOUT 读取，默认 60。
        retry_config: 重试策略配置。

    Raises:
        ValueError: 未提供 API 密钥。
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.deepseek.com",
        model: str | None = None,
        timeout: int | None = None,
        retry_config: RetryConfig | None = None,
    ) -> None:
        super().__init__(retry_config=retry_config)

        # 兜底加载项目根目录 .env，兼容直接运行脚本时未注入环境变量的场景
        project_root = Path(__file__).resolve().parents[4]
        load_dotenv(project_root / ".env", override=False)

        # 从参数或环境变量获取 API Key
        key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not key:
            raise ValueError(
                "DEEPSEEK_API_KEY 未设置。"
                "请在 .env 文件或环境变量中配置 DEEPSEEK_API_KEY。"
            )

        # 从参数或环境变量获取模型名称，提供合理的默认值
        self.model = model or os.getenv("DEEPSEEK_MODEL_NAME", "deepseek-chat")

        # 从参数或环境变量获取超时时间
        self.timeout = timeout or int(os.getenv("DEEPSEEK_TIMEOUT", "60"))

        # 初始化 OpenAI 兼容客户端
        self.client = OpenAI(
            api_key=key,
            base_url=base_url,
            timeout=self.timeout,
        )

        logger.info(
            "DeepSeekProvider 初始化完成: model=%s, timeout=%ds",
            self.model,
            self.timeout,
        )

    def _call_api(self, request: LLMRequest) -> str:
        """
        调用 DeepSeek Chat Completion API。

        当 request.response_json=True 时，启用 JSON 输出模式，
        引导模型严格输出 JSON 格式。

        Args:
            request: 统一的 LLM 请求负载。

        Returns:
            模型返回的原始文本内容。

        Raises:
            ValueError: 模型返回了空内容。
        """
        # 构建调用参数
        kwargs: dict = {
            "model": self.model,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
        }

        # 启用 JSON 输出模式（DeepSeek 兼容 OpenAI 的 response_format）
        if request.response_json:
            kwargs["response_format"] = {"type": "json_object"}

        # 传递随机种子（用于消融实验可复现性）
        if request.seed is not None:
            kwargs["seed"] = request.seed

        logger.debug(
            "调用 DeepSeek API: model=%s, temperature=%.2f, max_tokens=%d, json_mode=%s",
            self.model,
            request.temperature,
            request.max_tokens,
            request.response_json,
        )

        response = self.client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content

        if content is None:
            raise ValueError(
                "DeepSeek API 返回了空内容。"
                "可能是触发了安全过滤或 token 限制。"
            )

        logger.debug("DeepSeek 响应长度: %d 字符", len(content))
        return content
