"""
LLM Provider 抽象层。

定义了所有 LLM 后端都必须实现的统一接口，以及公共的请求/响应数据结构。

设计目标：
    - 一个接口切换所有后端（DeepSeek/OpenAI/Gemini/Mock）
    - 支持重试策略（网络抖动、限流等临时性故障）
    - 解耦 Agent 业务逻辑与底层 SDK 调用
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class LLMRequest:
    """
    统一的 LLM 调用请求负载。

    所有 Provider 都接收此数据结构作为输入，确保上层代码
    无需关心不同 SDK 的参数差异。

    Attributes:
        system_prompt: 系统角色提示词（定义 LLM 的行为准则）。
        user_prompt: 用户提示词（具体的任务描述和输入数据）。
        temperature: 生成温度，值越高输出越随机。默认 0.7。
        max_tokens: 最大输出 token 数。默认 4096。
        response_json: 是否要求模型以 JSON 格式输出。默认 True。
        seed: 随机种子，用于复现实验结果。None 表示不设置（随机）。
    """

    system_prompt: str
    user_prompt: str
    temperature: float = 0.7
    max_tokens: int = 4096
    response_json: bool = True
    seed: int | None = None


@dataclass
class RetryConfig:
    """
    重试策略配置。

    用于处理 LLM API 调用中的临时性故障（网络超时、限流 429 等）。

    Attributes:
        max_retries: 最大重试次数（不含首次调用）。
        base_delay: 基础等待时间（秒），每次重试指数递增。
        retryable_exceptions: 允许重试的异常类型元组。
    """

    max_retries: int = 2
    base_delay: float = 1.0
    retryable_exceptions: tuple[type[Exception], ...] = field(
        default_factory=lambda: (ConnectionError, TimeoutError, OSError)
    )


class BaseLLMProvider(ABC):
    """
    LLM Provider 抽象基类。

    所有具体的 Provider（DeepSeek、OpenAI 等）都必须继承此类
    并实现 `_call_api()` 方法。

    内置重试逻辑：`generate_text()` 会在遇到可重试异常时
    自动进行指数退避重试。
    """

    def __init__(self, retry_config: RetryConfig | None = None) -> None:
        self.retry_config = retry_config or RetryConfig()

    @abstractmethod
    def _call_api(self, request: LLMRequest) -> str:
        """
        调用底层 LLM API（由子类实现）。

        Args:
            request: 统一的请求负载。

        Returns:
            LLM 返回的原始文本。
        """
        raise NotImplementedError

    def generate_text(self, request: LLMRequest) -> str:
        """
        带重试逻辑的文本生成入口。

        在遇到 RetryConfig.retryable_exceptions 中定义的异常时，
        自动进行指数退避重试。

        Args:
            request: 统一的请求负载。

        Returns:
            LLM 返回的原始文本。

        Raises:
            最后一次重试仍然失败时，抛出原始异常。
        """
        last_exception: Exception | None = None

        for attempt in range(1 + self.retry_config.max_retries):
            try:
                result = self._call_api(request)
                if attempt > 0:
                    logger.info("LLM 调用在第 %d 次重试后成功", attempt)
                return result

            except self.retry_config.retryable_exceptions as exc:
                last_exception = exc
                if attempt < self.retry_config.max_retries:
                    # 指数退避：1s, 2s, 4s, ...
                    delay = self.retry_config.base_delay * (2 ** attempt)
                    logger.warning(
                        "LLM 调用失败（第 %d/%d 次），%0.1f 秒后重试: %s",
                        attempt + 1,
                        self.retry_config.max_retries + 1,
                        delay,
                        exc,
                    )
                    time.sleep(delay)
                else:
                    logger.error(
                        "LLM 调用在 %d 次尝试后仍然失败: %s",
                        self.retry_config.max_retries + 1,
                        exc,
                    )

        # 理论上不应到达这里，但以防万一
        raise last_exception  # type: ignore[misc]
