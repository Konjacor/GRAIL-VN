"""
Kimi (Moonshot AI) LLM Provider 实现。

通过 OpenAI 兼容接口调用 Kimi 模型。
支持 JSON 输出模式和超时控制。非常适合处理长文本。

配置方式：
    - KIMI_API_KEY: 必须，API 密钥（通过环境变量或 .env 文件）
    - KIMI_MODEL_NAME: 可选，模型名称（默认 moonshot-v1-128k）
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from vngen.llm.base import BaseLLMProvider, LLMRequest, RetryConfig

logger = logging.getLogger(__name__)


class KimiProvider(BaseLLMProvider):
    """
    Moonshot AI (Kimi) Provider。

    使用 OpenAI 兼容客户端调用 Kimi，支持 JSON 输出模式。
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.moonshot.cn/v1",
        model: str | None = None,
        timeout: int | None = None,
        retry_config: RetryConfig | None = None,
    ) -> None:
        super().__init__(retry_config=retry_config)

        # 兜底加载项目根目录 .env
        project_root = Path(__file__).resolve().parents[4]
        load_dotenv(project_root / ".env", override=False)

        # 从参数或环境变量获取 API Key
        key = api_key or os.getenv("KIMI_API_KEY")
        if not key:
            raise ValueError(
                "KIMI_API_KEY 未设置。"
                "请在 .env 文件或环境变量中配置 KIMI_API_KEY。"
            )

        # 默认模型名称：Kimi 提供了 8k, 32k, 128k 等不同上下文长度的模型
        # 考虑到评测剧本较长，默认使用 128k
        self.model = model or os.getenv("KIMI_MODEL_NAME", "moonshot-v1-128k")
        self.timeout = timeout or 120  # Kimi 读长文本较慢，适当加长超时时间

        # 初始化 OpenAI 兼容客户端
        self.client = OpenAI(
            api_key=key,
            base_url=base_url,
            timeout=self.timeout,
        )

        logger.info(
            "KimiProvider 初始化完成: model=%s, timeout=%ds",
            self.model,
            self.timeout,
        )

    def _call_api(self, request: LLMRequest) -> str:
        """
        调用 Kimi Chat Completion API。
        """
        kwargs: dict = {
            "model": self.model,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
        }

        # Kimi 原生支持 response_format={"type": "json_object"}
        if request.response_json:
            kwargs["response_format"] = {"type": "json_object"}

        logger.debug(
            "调用 Kimi API: model=%s, temperature=%.2f, max_tokens=%d, json_mode=%s",
            self.model,
            request.temperature,
            request.max_tokens,
            request.response_json,
        )

        response = self.client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content

        if content is None:
            raise ValueError("Kimi API 返回了空内容。")

        logger.debug("Kimi 响应长度: %d 字符", len(content))
        return content
