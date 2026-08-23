"""
艺术家 Agent (Artist Agent)。

职责：
    根据场景的视觉需求、世界观设定和角色外观描述，
    生成各类视觉资源的文生图提示词（Prompt），
    供下游 Stable Diffusion / DALL-E 等模型使用。

    世界观和角色外观信息会被注入 Prompt 的 [GRAPH CONTEXT] 区块，
    确保视觉风格在整部作品中保持一致。

生成的资源类型：
    - 背景图片（background）
    - 角色立绘（character sprite）
    - 表情差分（expression variants）
    - 物品/道具图片（props）
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from vngen.agents.base_agent import BaseAgent


# ---------------------------------------------------------------------------
# 输出模型
# ---------------------------------------------------------------------------

class ArtistOutput(BaseModel):
    """
    Artist Agent 的结构化输出。

    所有提示词使用英文以获得最佳文生图效果。
    scene_id 由 orchestrator 管理，不由 LLM 填充。
    """

    background_prompt: str = Field(description="背景图的英文生成提示词")
    character_sprite_prompts: dict[str, str] = Field(
        default_factory=dict,
        description="角色名 → 完整独立立绘 prompt（含人物外貌、服装、姿势、画风，SD/DALL-E 直接可用）",
    )
    expression_prompts: list[str] = Field(
        default_factory=list,
        description="表情差分的英文生成提示词列表",
    )
    prop_prompts: list[str] = Field(
        default_factory=list,
        description="物品/道具图片的英文生成提示词列表",
    )
    character_anchor_refs: dict[str, str] = Field(
        default_factory=dict,
        description="角色名 → 本场景基于视觉锚点扩展的差分 prompt（追加了情绪/动作/姿势修饰）",
    )


# ---------------------------------------------------------------------------
# Agent 实现
# ---------------------------------------------------------------------------

class ArtistAgent(BaseAgent):
    """
    生成视觉资源提示词的艺术家 Agent。

    使用 prompts.yaml 中 "artist" 对应的模板。
    """

    agent_name = "artist"

    def run(
        self,
        visual_brief: str,
        worldview: str = "",
        character_profiles: str = "",
        character_anchors: str = "",
    ) -> ArtistOutput:
        """
        根据视觉需求生成文生图提示词。

        Args:
            visual_brief: 场景视觉需求的描述文本。
            worldview: 世界观上下文（确保美术风格统一）。
            character_profiles: 角色外观描述 JSON（含 appearance_prompt）。

        Returns:
            ArtistOutput: 包含各类视觉资源提示词的结构化结果。
        """
        system_prompt = self._render_system_prompt()
        user_prompt = self._render_user_prompt({
            "visual_brief": visual_brief,
            "worldview": worldview,
            "character_profiles": character_profiles,
            "character_anchors": character_anchors,
        })

        return self.generate_structured(
            ArtistOutput, system_prompt, user_prompt
        )
