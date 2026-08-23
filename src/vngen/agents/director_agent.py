"""
导演 Agent (Director Agent)。

职责：
    根据章节摘要、世界观设定和当前世界状态，为指定 Chapter 生成多个 Scene 节点，
    并定义场景之间的线性流转（NEXT）和条件分支（BRANCH）。

    世界观上下文会被注入 Prompt 的 [GRAPH CONTEXT] 区块，
    确保场景设计不偏离整体世界设定和叙事基调。

在编排循环中的位置：
    Director 接收 Planner 输出的每个 Chapter，为其创建 Scene 层级。

输出对应的图谱操作：
    - 创建 N 个 Scene 节点
    - 创建 HAS_SCENE 关系（Chapter → Scene）
    - 创建 NEXT / BRANCH 关系（Scene → Scene）
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Union
from pydantic import BaseModel, Field, model_validator

from vngen.agents.base_agent import BaseAgent
from vngen.config.settings import get_settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 输出模型
# ---------------------------------------------------------------------------

class ScenePlan(BaseModel):
    """单个场景的规划数据。"""

    scene_id: str = Field(description="场景唯一 ID，如 s1_1, s1_2")
    background: str = Field(description="场景背景描述")
    bgm: str = Field(description="背景音乐描述")
    event_summary: str = Field(description="本场景的事件摘要")
    is_ending: bool = Field(default=False, description="是否为结局场景（故事在此终结）")
    ending_type: str = Field(default="", description="结局类型，如 'happy'、'bad'、'neutral'")


class ConditionPredicate(BaseModel):
    """
    结构化分支条件谓词。

    与 SceneTransition.condition（自然语言）并存，供 VNGen 直接解析和评估。
    支持字段：affection_score / relationship_stage / emotional_state / active_flags / inventory
    支持运算符：>= / <= / == / != / contains / not_contains
    """

    character: str = Field(default="", description="评估哪个角色的状态（空字符串=主角）")
    field: str = Field(
        description="评估的状态字段：affection_score / relationship_stage / emotional_state / active_flags / inventory"
    )
    op: str = Field(description="比较运算符：>= / <= / == / != / contains / not_contains")
    value: Union[str, int] = Field(description="比较值。数值字段用 int，枚举/标记字段用 str")

    def evaluate(self, ns: dict, char: dict) -> bool:
        """
        根据当前 NarrativeState 和 Character 属性评估条件真值。

        Args:
            ns: get_current_narrative_state() 返回的字典
            char: Character 节点属性字典（含 affection_score / inventory）

        Returns:
            True 表示条件满足（应走此分支）
        """
        if self.field == "affection_score":
            current = char.get("affection_score", 0)
        elif self.field == "inventory":
            current = char.get("inventory") or []
        else:
            current = ns.get(self.field, "")

        v = self.value
        try:
            if self.op == ">=":  return int(current) >= int(v)
            if self.op == "<=":  return int(current) <= int(v)
        except (TypeError, ValueError):
            logger.warning(
                "ConditionPredicate: 字段 '%s' 数值比较失败 "
                "(current=%r, op=%s, value=%r)，条件视为不满足",
                self.field, current, self.op, v,
            )
            return False  # 非数值字段使用比较运算符视为不满足
        if self.op == "==":  return str(current) == str(v)
        if self.op == "!=":  return str(current) != str(v)
        # contains / not_contains：将列表元素统一转 str 再比较，防止类型不匹配
        lst = [str(x) for x in (current if isinstance(current, list) else [current])]
        if self.op == "contains":     return str(v) in lst
        if self.op == "not_contains": return str(v) not in lst
        return False


class SceneTransition(BaseModel):
    """场景之间的流转关系。"""

    from_scene_id: str = Field(description="起始场景 ID")
    to_scene_id: str = Field(description="目标场景 ID")
    type: str = Field(description="流转类型：NEXT 或 BRANCH")
    condition: Optional[str] = Field(
        default=None,
        description="BRANCH 类型的触发条件，自然语言描述（NEXT 类型为 null）",
    )
    condition_predicate: Optional[ConditionPredicate] = Field(
        default=None,
        description="结构化条件谓词（BRANCH 填写，NEXT 填 null）。与 condition 字段并存，供 VNGen 直接解析和评估。",
    )


class DirectorOutput(BaseModel):
    """
    Director Agent 的结构化输出。

    包含多个场景规划和场景之间的流转关系。
    """

    scenes: list[ScenePlan] = Field(
        description="场景列表，至少包含 2 个场景",
        min_length=1,
    )
    transitions: list[SceneTransition] = Field(
        default_factory=list,
        description="场景流转关系列表",
    )


# ---------------------------------------------------------------------------
# 意图模型（Plan 阶段输出）
# ---------------------------------------------------------------------------

class SceneIntent(BaseModel):
    """单个场景的意图大纲（Plan 阶段输出，不含具体视觉描述）。"""

    scene_id: str = Field(description="场景唯一 ID，如 s1_1, s1_2")
    location: str = Field(description="地点，如 '屋顶'、'教室走廊'")
    narrative_goal: str = Field(description="本场景要推进的叙事目标（1-2 句）")
    mood: str = Field(description="情绪基调，如 '紧张'、'温馨'")
    characters_present: list[str] = Field(description="本场景出场的角色名列表")
    is_ending: bool = Field(default=False, description="是否为结局场景（故事在此终结）")
    ending_type: str = Field(default="", description="结局类型，如 'happy'、'bad'、'neutral'")


class DirectorIntent(BaseModel):
    """
    Director Plan 阶段的结构化输出。

    包含各场景的意图大纲和场景流转关系。
    transitions 在 Plan 阶段生成，通过 Constrain 后直接复用到 Realize 输出。
    """

    scenes: list[SceneIntent] = Field(min_length=1)
    transitions: list[SceneTransition] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 迭代模式输出模型 (BFS 单步)
# ---------------------------------------------------------------------------

from typing import Literal

class OutgoingTransition(BaseModel):
    """单步生成时，从当前场景发出的流转边。"""
    from_scene_id: Optional[str] = Field(default=None, description="起始场景 ID（由 orchestrator 在运行时填充）")
    to_scene_id: str = Field(description="目标场景 ID（可为全新 ID 或已知 ID）")
    type: Literal["NEXT", "BRANCH"] = Field(description="流转类型：NEXT 或 BRANCH")
    condition: Optional[str] = Field(default=None, description="自然语言分支条件")
    condition_predicate: Optional[ConditionPredicate] = Field(default=None, description="结构化谓词")

class BranchSimulationResult(BaseModel):
    """
    [MCTS] 针对单个流转分支的“快进”推演结果。
    """
    branch_id: str = Field(description="对应 OutgoingTransition 的 to_scene_id")
    simulated_ending: str = Field(description="150字的快进推演结果")

class BranchSimulationBatch(BaseModel):
    """批量返回多个推演结果。"""
    simulations: list[BranchSimulationResult] = Field(description="推演结果列表")

    @model_validator(mode="before")
    @classmethod
    def _normalize_variants(cls, data: Any) -> Any:
        """兼容 LLM 常见变体：list / branch_simulations / branch+prediction。"""
        if isinstance(data, list):
            normalized = []
            for item in data:
                if isinstance(item, dict):
                    normalized.append({
                        "branch_id": item.get("branch_id") or item.get("branch") or "",
                        "simulated_ending": item.get("simulated_ending") or item.get("prediction") or item.get("simulation") or "",
                    })
            return {"simulations": normalized}

        if isinstance(data, dict):
            if "simulations" in data and isinstance(data["simulations"], list):
                source = data["simulations"]
            elif "branch_simulations" in data and isinstance(data["branch_simulations"], list):
                source = data["branch_simulations"]
            else:
                return data

            normalized = []
            for item in source:
                if isinstance(item, dict):
                    normalized.append({
                        "branch_id": item.get("branch_id") or item.get("branch") or "",
                        "simulated_ending": item.get("simulated_ending") or item.get("prediction") or item.get("simulation") or "",
                    })
            return {"simulations": normalized}

        return data

class DirectorStepIntent(BaseModel):
    """
    Director 单步迭代生成时的意图大纲。
    一次只规划当前所在的 1 个场景，以及从它发出的多条出边。
    """
    scene: SceneIntent = Field(description="当前所在场景的意图大纲")
    outgoing_transitions: list[OutgoingTransition] = Field(default_factory=list, description="从本场景发出的流转边")

class DirectorStepOutput(BaseModel):
    """
    Director 单步迭代生成经过 Realize 阶段展开后的结果。
    """
    scene: ScenePlan = Field(description="展开后的具体场景")
    outgoing_transitions: list[OutgoingTransition] = Field(default_factory=list, description="从本场景发出的流转边")


# ---------------------------------------------------------------------------
# Realize 中间模型（只含 scenes，transitions 从 intent 复用）
# ---------------------------------------------------------------------------

class _DirectorScenesOnly(BaseModel):
    """director_realize 模板的 LLM 输出模型（只含 scenes 部分）。"""

    scenes: list[ScenePlan] = Field(min_length=1)


# ---------------------------------------------------------------------------
# Agent 实现
# ---------------------------------------------------------------------------

class DirectorAgent(BaseAgent):
    """
    生成场景级叙事进展的导演 Agent。

    使用 prompts.yaml 中 "director" 对应的模板。

    使用示例::

        agent = DirectorAgent(provider=mock_provider)
        output = agent.run(
            chapter_summary="第一章：入学仪式",
            world_state='{"characters": [...]}',
            worldview="现代日本校园...",
        )
        print(output.scenes)
        print(output.transitions)
    """

    agent_name = "director"

    def _count_constraint(self) -> str:
        settings = get_settings()
        if settings.target_scene_count > 0:
            return f"必须严格生成 {settings.target_scene_count} 个场景（scenes）"
        return "请根据剧情发展需要，自由决定场景数量，但至少生成 2 个场景"

    def plan(
        self,
        chapter_summary: str,
        world_state: str,
        worldview: str = "",
        story_progress: str = "",
        constraint_feedback: str = "",
        generated_history: str = "",
        progress_hint: str = "",
    ) -> DirectorIntent:
        """
        Plan 阶段：生成场景意图大纲（轻量，只描述"要做什么"）。

        Args:
            chapter_summary: 章节摘要文本。
            world_state: 当前世界状态的 JSON 字符串。
            worldview: 世界观上下文。
            story_progress: 已完成章节的摘要文本。
            constraint_feedback: 上一次 Constrain 阶段的反馈，PCR 重试时注入。
            generated_history: 已生成的场景历史文本（迭代模式使用，批量模式为空）。
            progress_hint: 进度导航提示文本（迭代模式使用，批量模式为空）。

        Returns:
            DirectorIntent: 场景意图列表 + 流转关系。
        """
        system_prompt = self.templates.render("director_plan", "system", {})
        user_prompt = self.templates.render("director_plan", "user", {
            "chapter_summary": chapter_summary,
            "world_state": world_state,
            "worldview": worldview,
            "story_progress": story_progress,
            "count_constraint": self._count_constraint(),
            "constraint_feedback": constraint_feedback,
            "generated_history": generated_history,
            "progress_hint": progress_hint,
        })
        return self.generate_structured(DirectorIntent, system_prompt, user_prompt)

    def plan_iterative(
        self,
        curr_scene_id: str,
        arrival_path: str,
        world_state: str,
        worldview: str = "",
        story_progress: str = "",
        constraint_feedback: str = "",
        force_ending: bool = False,
        known_future_scenes: list[str] = None,
        generated_history: str = "",
        max_branches: int = 0,
    ) -> DirectorStepIntent:
        """
        单步迭代（BFS）模式下的 Plan 阶段。

        Args:
            curr_scene_id: 当前正在生成的场景 ID。
            arrival_path: 从上一个节点到达此处的路径描述（前情提要）。
            world_state: 当前世界状态的 JSON 字符串。
            worldview: 世界观上下文。
            story_progress: 已完成章节的摘要文本。
            constraint_feedback: 约束重试时的反馈信息。
            force_ending: 当当前路径已达到场景预算上限时为 True，强制收尾且无出边。
            known_future_scenes: 已存在于队列中的待生成场景 ID，供汇合连线参考。

        Returns:
            DirectorStepIntent: 包含当前单个 Scene 的意图和从此节点发出的流转边。
        """
        system_prompt = self.templates.render("director_plan_iterative", "system", {})
        branch_constraint = f"你最多只能产生 {max_branches} 个后续分支（outgoing_transitions）" if max_branches > 0 else "你可以根据剧情需要自由决定分支数量"
        user_prompt = self.templates.render("director_plan_iterative", "user", {
            "curr_scene_id": curr_scene_id,
            "arrival_path": arrival_path,
            "world_state": world_state,
            "worldview": worldview,
            "story_progress": story_progress,
            "constraint_feedback": constraint_feedback,
            "force_ending": force_ending,
            "known_future_scenes": ", ".join(known_future_scenes) if known_future_scenes else "无",
            "generated_history": generated_history if generated_history else "这是本章第一个场景，暂无历史。",
            "branch_constraint": branch_constraint,
        })
        return self.generate_structured(DirectorStepIntent, system_prompt, user_prompt)

    def simulate_branches(
        self,
        curr_scene_id: str,
        arrival_path: str,
        world_state: str,
        worldview: str,
        story_progress: str,
        branches: list[OutgoingTransition],
    ) -> list[BranchSimulationResult]:
        """
        [MCTS] 对多条分支路线进行“快进”模拟推演。
        """
        # 将 branches 转成自然语言列表
        branches_str = ""
        for i, b in enumerate(branches, 1):
            cond = b.condition if b.condition else "无条件"
            branches_str += f"{i}. 【去往 {b.to_scene_id}】 类型: {b.type}, 条件: {cond}\n"

        system_prompt = self.templates.render("director_simulate_branches", "system", {})
        user_prompt = self.templates.render("director_simulate_branches", "user", {
            "curr_scene_id": curr_scene_id,
            "arrival_path": arrival_path,
            "world_state": world_state,
            "worldview": worldview,
            "story_progress": story_progress,
            "branches": branches_str,
        })
        
        batch_result = self.generate_structured(BranchSimulationBatch, system_prompt, user_prompt)
        return batch_result.simulations

    def realize(
        self,
        intent: DirectorIntent,
        chapter_summary: str,
        world_state: str,
        worldview: str = "",
    ) -> DirectorOutput:
        """
        Realize 阶段：将已通过约束检查的意图展开为完整场景描述。

        transitions 直接从 intent 复用（已通过 Constrain 校验），
        LLM 只负责为每个场景填充 background/bgm/event_summary。

        Args:
            intent: Plan 阶段输出并已通过 Constrain 的意图。
            chapter_summary: 章节摘要文本。
            world_state: 当前世界状态的 JSON 字符串（角色、物品等）。
            worldview: 世界观上下文（注入 Prompt 的 GRAPH CONTEXT 区块）。
            story_progress: 章节进度参考摘要文本（通常不含当前章节，
                            用于把握叙事进度，避免重复或矛盾的剧情设计）。

        Returns:
            DirectorOutput: 完整场景列表 + 直接复用的流转关系。
        """
        system_prompt = self.templates.render("director_realize", "system", {})
        user_prompt = self.templates.render("director_realize", "user", {
            "chapter_summary": chapter_summary,
            "world_state": world_state,
            "worldview": worldview,
            "scene_intents": intent.model_dump_json(indent=2),
        })
        scenes_only = self.generate_structured(
            _DirectorScenesOnly, system_prompt, user_prompt
        )
        # 将 Plan 阶段已通过 Constrain 的 is_ending/ending_type 强制同步回 Realize 输出，
        # 防止 LLM 在 Realize 阶段自行改变结局判断
        _intent_by_id = {s.scene_id: s for s in intent.scenes}
        for scene in scenes_only.scenes:
            _intent_scene = _intent_by_id.get(scene.scene_id)
            if _intent_scene is not None:
                scene.is_ending = _intent_scene.is_ending
                scene.ending_type = _intent_scene.ending_type
            else:
                # LLM 幻觉了 intent 中不存在的 scene_id，强制清除结局标记
                scene.is_ending = False
                scene.ending_type = ""
        return DirectorOutput(
            scenes=scenes_only.scenes,
            transitions=intent.transitions,
        )

    def run(
        self,
        chapter_summary: str,
        world_state: str,
        worldview: str = "",
        story_progress: str = "",
        constraint_feedback: str = "",
    ) -> DirectorOutput:
        """
        向后兼容 shim：依次调用 plan() 和 realize()。

        在 PCR 编排中不使用此方法（plan_fn 和 realize_fn 分别调用 plan()/realize()）。
        保留供测试和非 PCR 场景使用。
        """
        intent = self.plan(
            chapter_summary, world_state,
            worldview=worldview, story_progress=story_progress,
            constraint_feedback=constraint_feedback,
        )
        return self.realize(intent, chapter_summary, world_state, worldview=worldview)
