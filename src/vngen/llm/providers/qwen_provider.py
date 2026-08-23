"""
Qwen (通义千问) LLM Provider 实现。

通过阿里云 DashScope 的 OpenAI 兼容接口调用 Qwen 模型。
支持 JSON 输出模式。

配置方式：
    - QWEN_API_KEY: 必须，API 密钥（通过环境变量或 .env 文件）
    - QWEN_MODEL_NAME: 可选，模型名称（默认 qwen-plus 或 qwen-long）
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from vngen.llm.base import BaseLLMProvider, LLMRequest, RetryConfig

logger = logging.getLogger(__name__)


class QwenProvider(BaseLLMProvider):
    """
    Qwen (通义千问) Provider。

    使用 OpenAI 兼容客户端调用阿里云 DashScope。
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        model: str | None = None,
        timeout: int | None = None,
        retry_config: RetryConfig | None = None,
    ) -> None:
        super().__init__(retry_config=retry_config)

        # 兜底加载项目根目录 .env
        project_root = Path(__file__).resolve().parents[4]
        load_dotenv(project_root / ".env", override=False)

        # 从参数或环境变量获取 API Key
        key = api_key or os.getenv("QWEN_API_KEY")
        if not key:
            raise ValueError(
                "QWEN_API_KEY 未设置。"
                "请在 .env 文件或环境变量中配置 QWEN_API_KEY。"
            )

        # 默认模型名称：此处适配用户提到的 qwen3.5-flash 或类似模型
        self.model = model or os.getenv("QWEN_MODEL_NAME", "qwen-long")
        # 将默认超时时间从 120 秒大幅延长至 1800 秒（30分钟），防止长文本翻译中断
        self.timeout = timeout or 1800

        # 初始化 OpenAI 兼容客户端
        self.client = OpenAI(
            api_key=key,
            base_url=base_url,
            timeout=self.timeout,
        )

        logger.info(
            "QwenProvider 初始化完成: model=%s, timeout=%ds",
            self.model,
            self.timeout,
        )

    def _call_api(self, request: LLMRequest) -> str:
        """
        调用 Qwen Chat Completion API。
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

        # Qwen 原生支持 response_format={"type": "json_object"}
        if request.response_json:
            kwargs["response_format"] = {"type": "json_object"}

        logger.debug(
            "调用 Qwen API: model=%s, temperature=%.2f, max_tokens=%d, json_mode=%s",
            self.model,
            request.temperature,
            request.max_tokens,
            request.response_json,
        )

        response = self.client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content

        if content is None:
            raise ValueError("Qwen API 返回了空内容。")

        logger.debug("Qwen 响应长度: %d 字符", len(content))
        return content
