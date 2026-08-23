"""
演员 Agent (Actor Agent)。

职责：
    根据场景摘要、角色状态、角色人设卡和约束条件，
    生成该场景中的多个 Beat（对话/动作）。
    遵循 plan-constrain-realize 范式：先规划，然后检查约束，然后生成内容。

    世界观上下文和角色人设卡会被注入 Prompt 的 [GRAPH CONTEXT] 区块，
    确保对白和动作符合角色性格设定和世界观规则。
    借鉴了 CoDi 的 Character Agent 设计：角色优先按自身性格行动，
    即使与导演指令有冲突，也应以角色动机为先。

在编排循环中的位置：
    Actor 接收 Director 输出的每个 Scene，为其创建 Beat 层级。

输出对应的图谱操作：
    - 创建 N 个 Beat 节点
    - 创建 HAS_BEAT 关系（Scene → Beat）
    - 创建 UPDATES_STATE 关系（Beat → Character），记录状态变更
"""

from __future__ import annotations

from typing import Literal, Any
from pydantic import BaseModel, Field

from vngen.agents.base_agent import BaseAgent
from vngen.config.settings import get_settings


# ---------------------------------------------------------------------------
# 输出模型
# ---------------------------------------------------------------------------

class StateUpdate(BaseModel):
    """Beat 触发的角色状态变更。"""

    character_name: str = Field(description="受影响的角色名")
    key: str = Field(description="状态键，如 affection_score, inventory")
    op: Literal["set", "add", "append", "remove"] = Field(
        description="操作类型：set=直接赋值, add=数值加减, append=列表追加, remove=列表删除"
    )
    value: Any = Field(description="操作值，支持字符串或数字等类型，如 '5', '+1', '-2', '钥匙'")


class BeatPlan(BaseModel):
    """单个 Beat（对话/动作单元）的数据。"""

    beat_id: str = Field(description="Beat 唯一 ID，如 b1_1_1")
    speaker: str = Field(description="说话者名称")
    text: str = Field(description="台词内容")
    action: str = Field(default="", description="动作描述")
    expression: str = Field(default="neutral", description="表情标签")
    state_updates: list[StateUpdate] = Field(
        default_factory=list,
        description="本 Beat 触发的状态变更列表（可为空）",
    )


class ActorOutput(BaseModel):
    """
    Actor Agent 的结构化输出。

    包含多个按顺序排列的 Beat（对话/动作）。
    """

    beats: list[BeatPlan] = Field(
        description="Beat 列表，按对话顺序排列",
        min_length=1,
    )


# ---------------------------------------------------------------------------
# 意图模型（Plan 阶段输出）
# ---------------------------------------------------------------------------

class StateTransitionIntent(BaseModel):
    """单个角色叙事状态迁移的意图（Plan 阶段输出，Constrain 阶段验证 from_value）。"""

    character_name: str = Field(description="发生状态变化的角色名")
    field: str = Field(
        description="要迁移的状态字段：emotional_state / relationship_stage / active_flags"
    )
    from_value: Any = Field(
        description="迁移前的状态值（必须与图谱中当前状态完全一致，Constrain 会验证）"
    )
    to_value: Any = Field(description="迁移后的状态值")
    reason: str = Field(description="触发此状态迁移的原因（1 句话）")


class BeatIntent(BaseModel):
    """单个 Beat 的意图大纲（Plan 阶段输出，不含具体台词）。"""

    beat_id: str = Field(description="Beat 唯一 ID，如 b1_1_1")
    speaker: str = Field(description="说话者名称")
    intent: str = Field(description="这句话/动作要达到的目的，如 '表白'、'掩盖秘密'")
    emotional_direction: str = Field(description="情绪走向，如 '从紧张到释然'")
    expected_state_changes: list[str] = Field(
        default_factory=list,
        description="预期的状态变化，如 ['affection_score+1', 'inventory-钥匙']",
    )
    state_transitions: list[StateTransitionIntent] = Field(
        default_factory=list,
        description="本 beat 触发的角色叙事状态迁移（仅有实质性叙事状态变化时填写，默认空）",
    )


class ActorIntent(BaseModel):
    """
    Actor Plan 阶段的结构化输出。

    包含各 beat 的意图大纲，通过 Constrain 校验后传给 Realize 展开为完整台词。
    """

    beats: list[BeatIntent] = Field(min_length=1)


# ---------------------------------------------------------------------------
# Agent 实现
# ---------------------------------------------------------------------------

class ActorAgent(BaseAgent):
    """
    生成 Beat 级对话和动作的演员 Agent。

    使用 prompts.yaml 中 "actor" 对应的模板。
    遵循 plan-constrain-realize 思想生成内容。

    使用示例::

        agent = ActorAgent(provider=mock_provider)
        output = agent.run(
            scene_summary="教室中，Alice 和 Bob 相遇",
            character_state='{"Alice": {"affection_score": 3}}',
            constraints="不能跳过关键事件",
            worldview="现代日本校园...",
            character_profiles='[{"name": "Alice", "persona": "..."}]',
        )
        for beat in output.beats:
            print(f"{beat.speaker}: {beat.text}")
    """

    agent_name = "actor"

    def _count_constraint(self, force_count: int | None = None) -> str:
        count = force_count if force_count is not None else get_settings().target_beat_count
        if count > 0:
            return f"必须严格生成 {count} 个 Beat"
        return "请根据场景需要，自由决定生成的 Beat 数量，但至少生成 1 个"

    def plan(
        self,
        scene_summary: str,
        character_state: str,
        constraints: str,
        worldview: str = "",
        character_profiles: str = "",
        recent_events: str = "",
        narrative_states: str = "",
        constraint_feedback: str = "",
        generated_history: str = "",
        progress_hint: str = "",
        force_beat_count: int | None = None,
    ) -> ActorIntent:
        """
        Plan 阶段：生成 Beat 意图大纲（轻量，只描述每个 beat 的目的和预期状态变化）。

        Args:
            scene_summary: 场景摘要文本。
            character_state: 参与角色的状态 JSON 字符串。
            constraints: 需要遵守的约束条件。
            worldview: 世界观上下文。
            character_profiles: 在场角色的人设卡 JSON 字符串。
            recent_events: 最近几个场景的剧情回顾文本。
            narrative_states: 各角色的当前叙事状态文本（由 build_narrative_states_text 生成）。
            constraint_feedback: 上一次 Constrain 阶段的反馈，PCR 重试时注入。
            generated_history: 已生成的 Beat 对话历史文本（迭代模式使用，批量模式为空）。
            progress_hint: 进度导航提示文本（迭代模式使用，批量模式为空）。
            force_beat_count: 若不为 None，则覆盖全局 target_beat_count，用于 iterative
                模式中强制每步只生成 1 个 Beat。

        Returns:
            ActorIntent: Beat 意图列表。
        """
        system_prompt = self.templates.render("actor_plan", "system", {})
        user_prompt = self.templates.render("actor_plan", "user", {
            "scene_summary": scene_summary,
            "character_state": character_state,
            "constraints": constraints,
            "worldview": worldview,
            "character_profiles": character_profiles,
            "recent_events": recent_events,
            "narrative_states": narrative_states,
            "count_constraint": self._count_constraint(force_count=force_beat_count),
            "constraint_feedback": constraint_feedback,
            "generated_history": generated_history,
            "progress_hint": progress_hint,
        })
        return self.generate_structured(ActorIntent, system_prompt, user_prompt)

    def realize(
        self,
        intent: ActorIntent,
        scene_summary: str,
        character_state: str,
        worldview: str = "",
        character_profiles: str = "",
        recent_events: str = "",
    ) -> ActorOutput:
        """
        Realize 阶段：将已通过约束检查的意图展开为完整台词和动作。

        Args:
            intent: Plan 阶段输出并已通过 Constrain 的意图。
            scene_summary: 场景摘要文本。
            character_state: 参与角色的状态 JSON 字符串。
            worldview: 世界观上下文。
            character_profiles: 在场角色的人设卡 JSON 字符串。
            recent_events: 最近几个场景的剧情回顾文本。

        Returns:
            ActorOutput: 完整的 Beat 列表（含台词、动作、表情、状态更新）。
        """
        system_prompt = self.templates.render("actor_realize", "system", {})
        user_prompt = self.templates.render("actor_realize", "user", {
            "scene_summary": scene_summary,
            "character_state": character_state,
            "worldview": worldview,
            "character_profiles": character_profiles,
            "recent_events": recent_events,
            "beat_intents": intent.model_dump_json(indent=2),
        })
        return self.generate_structured(ActorOutput, system_prompt, user_prompt)

    def run(
        self,
        scene_summary: str,
        character_state: str,
        constraints: str,
        worldview: str = "",
        character_profiles: str = "",
        recent_events: str = "",
        narrative_states: str = "",
        constraint_feedback: str = "",
    ) -> ActorOutput:
        """
        向后兼容 shim：依次调用 plan() 和 realize()。

        在 PCR 编排中不使用此方法（plan_fn 和 realize_fn 分别调用 plan()/realize()）。
        保留供测试和非 PCR 场景使用。
        """
        intent = self.plan(
            scene_summary, character_state, constraints,
            worldview=worldview, character_profiles=character_profiles,
            recent_events=recent_events, narrative_states=narrative_states,
            constraint_feedback=constraint_feedback,
        )
        return self.realize(
            intent, scene_summary, character_state,
            worldview=worldview, character_profiles=character_profiles,
            recent_events=recent_events,
        )
