"""
Prompt 模板管理模块。

设计思想：
    - 所有 Agent 的 Prompt 都从外部 YAML 文件加载，而非硬编码在代码中。
    - 模板使用 Python str.format_map() 进行变量替换，简单可靠。
    - 每个 Agent 对应一组 system_prompt + user_prompt 模板。
    - 模板中可以包含 JSON Schema 示例，引导 LLM 输出正确格式。

使用方式::

    loader = PromptTemplateLoader()
    sys_prompt = loader.render("planner", "system", {})
    usr_prompt = loader.render("planner", "user", {"brief": "校园日常故事"})
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# 默认模板文件路径
_DEFAULT_TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "config" / "prompts.yaml"


class PromptTemplateLoader:
    """
    从 YAML 文件加载 Prompt 模板并渲染变量。

    YAML 文件结构示例::

        planner:
          system: "你是视觉小说规划者..."
          user: "需求：{brief}\\n请生成..."

    Args:
        template_path: 模板文件路径。默认使用包内 config/prompts.yaml。
    """

    def __init__(self, template_path: Path | None = None) -> None:
        self.template_path = template_path or _DEFAULT_TEMPLATE_PATH
        self._templates: dict[str, dict[str, str]] = self._load_templates()

    def _load_templates(self) -> dict[str, dict[str, str]]:
        """从 YAML 文件加载所有模板。"""
        if not self.template_path.exists():
            logger.warning(
                "Prompt 模板文件不存在: %s，将使用空模板", self.template_path
            )
            return {}

        with self.template_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        if not isinstance(raw, dict):
            raise ValueError(f"Prompt 模板文件格式错误，期望字典，实际: {type(raw)}")

        return raw

    def render(
        self,
        agent_name: str,
        prompt_type: str,
        variables: dict[str, Any] | None = None,
    ) -> str:
        """
        渲染指定 Agent 的指定类型 Prompt 模板。

        Args:
            agent_name: Agent 名称（如 "planner", "director"）。
            prompt_type: Prompt 类型（"system" 或 "user"）。
            variables: 模板变量字典，用于 str.format_map() 替换。

        Returns:
            渲染后的 Prompt 字符串。

        Raises:
            KeyError: 找不到指定的 Agent 或 Prompt 类型。
        """
        if agent_name not in self._templates:
            raise KeyError(
                f"未找到 Agent '{agent_name}' 的 Prompt 模板。"
                f"可用的 Agent: {list(self._templates.keys())}"
            )

        agent_templates = self._templates[agent_name]
        if prompt_type not in agent_templates:
            raise KeyError(
                f"Agent '{agent_name}' 没有 '{prompt_type}' 类型的模板。"
                f"可用类型: {list(agent_templates.keys())}"
            )

        template_str = agent_templates[prompt_type]
        variables = variables or {}

        try:
            return template_str.format_map(variables)
        except KeyError as exc:
            raise KeyError(
                f"模板渲染失败：变量 {exc} 未在 variables 中提供。"
                f"模板内容: {template_str[:100]}..."
            ) from exc

    def list_agents(self) -> list[str]:
        """列出所有已注册的 Agent 名称。"""
        return list(self._templates.keys())

    def list_prompt_types(self, agent_name: str) -> list[str]:
        """列出指定 Agent 的所有 Prompt 类型。"""
        return list(self._templates.get(agent_name, {}).keys())
