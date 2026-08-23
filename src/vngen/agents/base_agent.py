"""
Agent 基类。

所有子 Agent（Planner、Director、Actor 等）都继承此基类。
提供统一的 "LLM 调用 → JSON 修复 → Pydantic 校验" 管线。

设计要点：
    - Agent 只负责组装 Prompt 和定义输出模型，不直接操作 LLM SDK
    - Prompt 模板从外部 YAML 加载（通过 PromptTemplateLoader）
    - 生成的结构化数据通过 response_parser 管线保证类型安全
"""

from __future__ import annotations

import logging
import json
import threading
from abc import ABC
from typing import TypeVar

from pydantic import BaseModel

from pydantic import ValidationError

from vngen.config.settings import get_settings
from vngen.llm.base import BaseLLMProvider, LLMRequest
from vngen.llm.prompt_templates import PromptTemplateLoader
from vngen.llm.response_parser import parse_llm_json_response

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# 全局模板加载器单例（所有 Agent 共享同一份模板）
_default_template_loader: PromptTemplateLoader | None = None
_template_loader_lock = threading.Lock()


def get_template_loader() -> PromptTemplateLoader:
    """
    获取全局 Prompt 模板加载器单例（线程安全）。

    首次调用时加载 config/prompts.yaml，后续复用同一实例。
    使用双重检查锁防止并发场景（如 Casting ThreadPoolExecutor）下的重复初始化。
    """
    global _default_template_loader
    if _default_template_loader is None:
        with _template_loader_lock:
            if _default_template_loader is None:
                _default_template_loader = PromptTemplateLoader()
    return _default_template_loader


class BaseAgent(ABC):
    """
    所有子 Agent 的共享基类。

    职责：
        1. 持有 LLM Provider 引用
        2. 提供 generate_structured() 方法封装完整的调用管线
        3. 提供模板渲染辅助方法

    Args:
        provider: LLM Provider 实例。
        template_loader: 可选，自定义模板加载器。默认使用全局单例。
    """

    # 子类应覆盖此属性，对应 prompts.yaml 中的 Agent 名称
    agent_name: str = "base"

    def __init__(
        self,
        provider: BaseLLMProvider,
        template_loader: PromptTemplateLoader | None = None,
    ) -> None:
        self.provider = provider
        self.templates = template_loader or get_template_loader()

    def _render_system_prompt(self, variables: dict | None = None) -> str:
        """
        渲染当前 Agent 的 system prompt 模板。

        Args:
            variables: 模板变量字典。
        """
        return self.templates.render(self.agent_name, "system", variables or {})

    def _render_user_prompt(self, variables: dict) -> str:
        """
        渲染当前 Agent 的 user prompt 模板。

        Args:
            variables: 模板变量字典。
        """
        return self.templates.render(self.agent_name, "user", variables)

    def generate_structured(
        self,
        response_model: type[T],
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ) -> T:
        """
        完整的结构化生成管线（含格式错误自动重试）：

            LLM 调用 → JSON 修复 → Pydantic 校验
            ↑ 失败时将错误信息拼回 prompt 重试（最多 pcr_max_retries 次）

        Args:
            response_model: 期望的 Pydantic 输出模型类。
            system_prompt: 系统提示词。
            user_prompt: 用户提示词。
            temperature: 生成温度。
            max_tokens: 最大输出 token 数。

        Returns:
            校验通过的 Pydantic 模型实例。

        Raises:
            最后一次重试仍然失败时，抛出原始异常（ValueError 或 ValidationError）。
        """
        # 强制将 Pydantic Schema 注入 Prompt，防止模型漏掉字段（对 Gemini-Flash 尤其重要）
        schema_str = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        enhanced_system_prompt = system_prompt + f"\n\nYou MUST respond STRICTLY in JSON format matching the following JSON Schema:\n{schema_str}"

        settings = get_settings()
        max_retries = settings.pcr_max_retries
        current_user_prompt = user_prompt
        last_error: Exception | None = None

        for attempt in range(1 + max_retries):
            logger.info(
                "Agent [%s] 开始生成 %s（第 %d/%d 次）",
                self.agent_name, response_model.__name__, attempt + 1, 1 + max_retries,
            )
            try:
                raw = self.provider.generate_text(
                    LLMRequest(
                        system_prompt=enhanced_system_prompt,
                        user_prompt=current_user_prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        seed=settings.llm_seed,
                    )
                )
                result = parse_llm_json_response(raw, response_model)
                if attempt > 0:
                    logger.info("Agent [%s] 第 %d 次重试成功", self.agent_name, attempt)
                else:
                    logger.info("Agent [%s] 生成完成", self.agent_name)
                return result

            except (ValueError, ValidationError) as exc:
                last_error = exc
                logger.warning(
                    "Agent [%s] 第 %d/%d 次生成格式错误: %s",
                    self.agent_name, attempt + 1, 1 + max_retries, exc,
                )
                if attempt < max_retries:
                    current_user_prompt = (
                        user_prompt
                        + f"\n\n【上次输出有格式错误，请严格按照输出格式重新生成】\n错误信息：{exc}"
                    )
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Agent [%s] 第 %d/%d 次生成出现网络或未知异常: %s",
                    self.agent_name, attempt + 1, 1 + max_retries, exc,
                )
                # 对于网络异常，不需要修改 prompt，直接重试即可

        raise last_error  # type: ignore[misc]
