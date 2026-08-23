"""
旁白 Agent (Narrator Agent)。

职责：
    在 Scene/Chapter 边界生成四种旁白 Beat（全知视角），
    充当内容 Beat 之间的叙事缓冲区，同时可在 VN 中作旁白显示。

四种 beat_role:
    scene_start   — 场景开场旁白（属于当前 Scene 的第一个 Beat）
    scene_end     — 场景收尾旁白（属于当前 Scene 的最后一个 Beat）
    chapter_start — 章节开场旁白（属于新 Chapter 第一个 Scene 的第一个 Beat）
    chapter_end   — 章节收尾旁白（属于当前 Chapter 最后一个 Scene 的最后一个 Beat）

在编排循环中的位置：
    Scene 开始前  → scene_start
    Actor 完成后  → scene_end
    Chapter 完成后 → chapter_end
    下一 Chapter 开始前 → chapter_start

输出对应的图谱操作：
    - 创建 1 个 Beat 节点（speaker="旁白", beat_role=对应角色）
    - 创建 HAS_BEAT 关系（Scene → Beat）
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from vngen.agents.base_agent import BaseAgent
from vngen.config.settings import get_settings


# ---------------------------------------------------------------------------
# 输出模型
# ---------------------------------------------------------------------------

class NarratorBeat(BaseModel):
    """旁白 Agent 的单次输出：一个旁白 Beat 的文本内容。"""

    text: str = Field(description="旁白台词内容，全知视角，符合故事基调")


BeatRole = Literal["scene_start", "scene_end", "chapter_start", "chapter_end"]


# ---------------------------------------------------------------------------
# Agent 实现
# ---------------------------------------------------------------------------

class NarratorAgent(BaseAgent):
    """
    生成边界旁白 Beat 的叙事过渡 Agent。

    所有四种 beat_role 共用同一套 prompt 模板（narrator），
    通过 role_instruction 参数区分生成目的。

    使用示例::

        agent = NarratorAgent(provider=provider)

        # 场景开场旁白
        beat = agent.generate_beat(
            role="scene_start",
            worldview="现代日本校园……",
            tone="温馨日常",
            prior_context="上一场景结尾旁白：她转身离去……",
            upcoming_context="走廊的另一端，他正等待着……",
        )
        print(beat.text)
    """

    agent_name = "narrator"

    # role → 中文指令，注入 prompt 让 LLM 明确生成目的
    _ROLE_INSTRUCTIONS: dict[str, str] = {
        "scene_start": (
            "你正在生成【场景开场旁白】。\n"
            "这是新场景的第一个 Beat，需要自然地承接上一场景结尾，"
            "并为读者建立新场景的时间、地点和情绪基调。"
        ),
        "scene_end": (
            "你正在生成【场景收尾旁白】。\n"
            "这是当前场景的最后一个 Beat，需要为场景画上句点，"
            "可以留下悬念或情感余韵，引导读者期待下一场景。"
        ),
        "chapter_start": (
            "你正在生成【章节开场旁白】。\n"
            "这是新章节的第一个 Beat，需要明确标志新章节的开始，"
            "承接上一章节的结尾，并为本章奠定叙事基调。"
        ),
        "chapter_end": (
            "你正在生成【章节收尾旁白】。\n"
            "这是当前章节的最后一个 Beat，需要总结本章的核心情感走向，"
            "保留跨章节的悬念或伏笔，为下一章的到来埋下期待。"
        ),
    }

    def generate_beat(
        self,
        role: BeatRole,
        worldview: str,
        tone: str,
        prior_context: str = "",
        upcoming_context: str = "",
    ) -> NarratorBeat:
        """
        生成一个边界旁白 Beat。

        Args:
            role: beat 的边界角色，决定生成目的和叙事方向。
            worldview: 世界观背景，确保旁白风格与故事设定一致。
            tone: 叙事基调关键词（来自 Global.tone），如 "温馨日常"。
            prior_context: 旁白之前发生的内容（摘要或实际 beats 文本）。
            upcoming_context: 旁白之后即将发生的内容摘要。

        Returns:
            NarratorBeat: 包含旁白台词文本的输出。
        """
        settings = get_settings()
        max_chars = settings.narrator_beat_max_chars

        role_instruction = self._ROLE_INSTRUCTIONS[role]

        system_prompt = self.templates.render("narrator", "system", {})
        user_prompt = self.templates.render("narrator", "user", {
            "role_instruction": role_instruction,
            "worldview": worldview,
            "tone": tone,
            "prior_context": prior_context or "（无前序内容）",
            "upcoming_context": upcoming_context or "（无后续内容预览）",
            "max_chars": str(max_chars),
        })

        return self.generate_structured(
            NarratorBeat,
            system_prompt,
            user_prompt,
            temperature=settings.narrator_temperature,
            max_tokens=settings.narrator_max_tokens,
        )
