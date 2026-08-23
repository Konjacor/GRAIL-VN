"""
选角指导 Agent (Casting Agent)。

职责：
    根据 Planner 产出的角色简介（CharacterBrief）和世界观上下文，
    为每个角色生成详细的人设卡（Profile Card），并写入 Neo4j 图谱。

    人设卡设计借鉴了 CoDi 项目的 PROFILE_FORMAT_MAIN 模板，
    包含角色性格、缺陷、过往创伤、极端行为倾向等深度人设维度，
    确保下游 Actor Agent 能基于丰富的角色信息生成一致且有深度的对白。

在编排循环中的位置：
    Casting 位于 Planner 之后、Director 之前。
    Planner 产出角色简介列表后，Casting 并发地为每个角色生成人设卡。

输出对应的图谱操作：
    - 创建/更新 Character 节点（写入完整人设字段）
    - 创建 HAS_CHARACTER 关系（Global → Character）

设计说明：
    - Casting Agent 不走 PCR 管线（设定阶段无状态机约束）
    - 但会做基础的格式校验（通过 Pydantic 模型自动保证）
"""

from __future__ import annotations
import logging

from pydantic import BaseModel, Field

from vngen.agents.base_agent import BaseAgent

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 输出模型
# ---------------------------------------------------------------------------

class CastingOutput(BaseModel):
    """
    Casting Agent 的结构化输出 —— 单个角色的完整人设卡。

    字段设计借鉴 CoDi 的 PROFILE_FORMAT_MAIN，
    覆盖了角色的外在表现、内在动机和极端行为倾向。
    """

    name: str = Field(description="角色名称（必须与 CharacterBrief 中一致）")
    role: str = Field(
        description="角色定位：main / villain / side"
    )
    persona: str = Field(
        description="角色核心性格描述（2-3 句话概括其行为模式和价值观）"
    )
    backstory: str = Field(
        default="",
        description="背景故事（过往经历、创伤事件、成长环境等）",
    )
    strengths: str = Field(
        default="",
        description="角色的主要长处和能力",
    )
    flaws: str = Field(
        default="",
        description="角色的主要缺陷和弱点（应能引发冲突或错误决策）",
    )
    distinctive_behavior: str = Field(
        default="",
        description="区别于其他角色的独特行为方式或态度",
    )
    appearance_prompt: str = Field(
        default="",
        description="角色外观的英文文生图提示词（供 Artist Agent 使用）",
    )
    voice_prompt: str = Field(
        default="",
        description="角色语音风格描述（供 Musician Agent 使用）",
    )
    appearance_anchor: str = Field(
        default="",
        description=(
            "视觉锚点 prompt（英文，SD/ComfyUI 友好格式）。"
            "应包含：发色、眼色、脸型、体型、标志性特征、画风标签。"
            "供 Artist Agent 在生成差分时作为 reference base 使用，保证跨场景一致性。"
        ),
    )
    # appearance_anchor_image_url 不在此模型中——
    # 由 orchestrator._realize_casting() 调用 ImageProvider 生成后直接写入图谱，
    # LLM 不参与填充，避免 LLM 乱填 URL 或引入不一致值。
    voice_anchor: str = Field(
        default="",
        description=(
            "声线锚点描述（TTS/Suno 友好格式）。"
            "应包含：音色特征、语速、音调、情感基调、典型口癖/说话方式。"
            "供 Musician Agent 在生成配音 prompt 时作为基准使用，保证跨场景一致性。"
        ),
    )


# ---------------------------------------------------------------------------
# Agent 实现
# ---------------------------------------------------------------------------

class CastingAgent(BaseAgent):
    """
    为角色生成详细人设卡的选角指导 Agent。

    使用 prompts.yaml 中 "casting" 对应的模板。

    使用示例::

        agent = CastingAgent(provider=mock_provider)
        output = agent.run(
            character_name="Alice",
            character_role="main",
            character_intro="学生会长，性格认真但内心孤独",
            worldview="现代日本校园，有轻微超自然元素"
        )
        print(output.persona)
        print(output.appearance_prompt)
    """

    agent_name = "casting"

    def run(
        self,
        character_name: str,
        character_role: str,
        character_intro: str,
        worldview: str,
    ) -> CastingOutput:
        """
        为指定角色生成详细人设卡。

        Args:
            character_name: 角色名称。
            character_role: 角色定位（main / villain / side）。
            character_intro: 一句话角色简介。
            worldview: 世界观上下文（确保角色设定不偏离世界背景）。

        Returns:
            CastingOutput: 包含完整人设卡的结构化结果。
        """
        system_prompt = self._render_system_prompt()
        user_prompt = self._render_user_prompt({
            "character_name": character_name,
            "character_role": character_role,
            "character_intro": character_intro,
            "worldview": worldview,
        })

        return self.generate_structured(
            CastingOutput, system_prompt, user_prompt
        )

    def cast_npc(
        self,
        character_name: str,
        scene_summary: str,
        worldview: str,
    ) -> CastingOutput:
        """
        [JIT Dynamic Casting] 为在场景中动态生成的新角色（NPC）临时补充人设卡。

        Args:
            character_name: 新角色名称。
            scene_summary: 当前场景的叙事目标和氛围。
            worldview: 世界观上下文。

        Returns:
            CastingOutput: 包含 NPC 人设卡的结构化结果。
        """
        system_prompt = self.templates.render("casting_npc", "system", {})
        user_prompt = self.templates.render("casting_npc", "user", {
            "character_name": character_name,
            "scene_summary": scene_summary,
            "worldview": worldview,
        })

        return self.generate_structured(
            CastingOutput, system_prompt, user_prompt
        )

    def match_existing_npc(self, proposed_name: str, scene_goal: str, existing_names: list[str]) -> str | None:
        """
        [JIT Constraint] Check if a proposed new NPC can be replaced by an existing one.
        """
        from pydantic import BaseModel, Field

        class MatchOutput(BaseModel):
            matched_name: str = Field(description="The exact name of the existing character to reuse, or 'NONE' if no match.")
            reasoning: str = Field(description="Brief reasoning for the match or failure to match.")

        system_prompt = (
            "You are a strict narrative continuity enforcer for a visual novel.\n"
            "Your primary directive is: AGGRESSIVE CHARACTER REUSE.\n"
            "You must minimize the number of unique minor characters. If an existing minor character "
            "can logically perform the narrative function of the proposed new character, you MUST replace "
            "the new character with the existing one, even if their names, genders, or initial descriptions differ."
        )
        char_list = ", ".join(existing_names)
        user_prompt = (
            f"The director has proposed a NEW character named '{proposed_name}' to fulfill the scene goal: '{scene_goal}'.\n"
            f"We already have these existing minor characters: [{char_list}].\n\n"
            f"CRITICAL INSTRUCTION: Can ANY of the existing characters fulfill this scene goal instead of introducing '{proposed_name}'?\n"
            f"Think purely about narrative function. If '{proposed_name}' is just a generic student, guard, vendor, or bystander, "
            f"and you already have a student, guard, vendor, or bystander, YOU MUST REUSE THEM.\n"
            f"If YES, return the exact name of the existing character in `matched_name`.\n"
            f"If it is absolutely logically IMPOSSIBLE (e.g., the existing character is dead or in a different country), return 'NONE'."
        )

        try:
            result = self.generate_structured(MatchOutput, system_prompt, user_prompt)
            logger.info("[JIT Constraint Debug] Proposed: '%s', Existing: %s -> Matched: '%s', Reason: '%s'", proposed_name, existing_names, result.matched_name, result.reasoning)
            if result.matched_name != "NONE" and result.matched_name in existing_names:
                return result.matched_name
        except Exception as e:
            logger.error("[JIT Constraint Debug] Exception during match_existing_npc: %s", str(e))
        return None
