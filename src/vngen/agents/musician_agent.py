"""
乐师 Agent (Musician Agent)。

职责：
    根据场景的音频需求、世界观设定和角色语音描述，
    生成各类音频资源的文生音提示词（Prompt），
    供下游 Suno / Udio 等文生音模型使用。

    世界观和角色语音信息会被注入 Prompt 的 [GRAPH CONTEXT] 区块，
    确保音频风格在整部作品中保持一致。

生成的资源类型：
    - 背景音乐（BGM）
    - 角色配音风格描述（voice prompt）
    - 音效（SFX）
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from vngen.agents.base_agent import BaseAgent


# ---------------------------------------------------------------------------
# 输出模型
# ---------------------------------------------------------------------------

class MusicianOutput(BaseModel):
    """
    Musician Agent 的结构化输出。

    包含场景相关的所有音频资源提示词。
    scene_id 由 orchestrator 管理，不由 LLM 填充。
    """

    bgm_prompt: str = Field(description="背景音乐生成提示词")
    voice_prompt_map: dict[str, str] = Field(
        default_factory=dict,
        description="角色名 → 语音风格描述的映射",
    )
    sfx_prompts: list[str] = Field(
        default_factory=list,
        description="音效生成提示词列表",
    )
    character_voice_refs: dict[str, str] = Field(
        default_factory=dict,
        description="角色名 → 本场景基于声线锚点扩展的配音 prompt（追加了当前情绪/场景修饰）",
    )


# ---------------------------------------------------------------------------
# Agent 实现
# ---------------------------------------------------------------------------

class MusicianAgent(BaseAgent):
    """
    生成音频资源提示词的乐师 Agent。

    使用 prompts.yaml 中 "musician" 对应的模板。
    """

    agent_name = "musician"

    def run(
        self,
        audio_brief: str,
        worldview: str = "",
        character_profiles: str = "",
        character_anchors: str = "",
    ) -> MusicianOutput:
        """
        根据音频需求生成文生音提示词。

        Args:
            audio_brief: 场景音频需求的描述文本。
            worldview: 世界观上下文（确保音频风格统一）。
            character_profiles: 角色语音描述 JSON（含 voice_prompt）。

        Returns:
            MusicianOutput: 包含各类音频资源提示词的结构化结果。
        """
        system_prompt = self._render_system_prompt()
        user_prompt = self._render_user_prompt({
            "audio_brief": audio_brief,
            "worldview": worldview,
            "character_profiles": character_profiles,
            "character_anchors": character_anchors,
        })

        return self.generate_structured(
            MusicianOutput, system_prompt, user_prompt
        )
