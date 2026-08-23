"""
叙事一致性裁判 Agent (Judge Agent)。

职责：
    在 PCR Constrain 阶段的 Layer 2，对 Plan 阶段生成的意图大纲进行语义校验，
    判断其是否与世界观设定、core_rules 和角色当前状态保持一致。

    与其他 Agent 的区别：
        - 不生成叙事内容，只做是/非判断
        - 使用低温度（0.2）保证判断稳定性
        - 失败时由 Orchestrator 降级为纯结构校验，不影响主流程

在编排循环中的位置：
    由 Orchestrator._constrain_director 和 _constrain_actor 调用，
    作为 Layer 1（结构校验）通过后的补充语义检查层。
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from vngen.agents.base_agent import BaseAgent
from vngen.agents.actor_agent import ActorIntent
from vngen.agents.director_agent import DirectorIntent


# ---------------------------------------------------------------------------
# 输出模型
# ---------------------------------------------------------------------------

class JudgeResult(BaseModel):
    """
    JudgeAgent 的结构化输出。

    字段与 ConstraintResult 对齐，便于在 Orchestrator 中直接合并。
    """

    passed: bool = Field(description="语义约束是否通过")
    violations: list[str] = Field(
        default_factory=list,
        description="违规项列表，每项用一句话描述具体的叙事矛盾点",
    )
    suggestions: list[str] = Field(
        default_factory=list,
        description="对应违规项的修正建议，供 PCR 重试时注入 constraint_feedback",
    )

class BranchScore(BaseModel):
    """[MCTS] 针对单个推演结局的多维度打分结果。"""
    branch_id: str = Field(description="推演分支的 ID")
    consistency_score: int = Field(description="一致性得分 (0-100)，即是否符合人设和前序剧情")
    drama_score: int = Field(description="戏剧性得分 (0-100)，即剧情是否有张力、悬念、有趣")
    logic_score: int = Field(description="逻辑得分 (0-100)，即是否符合世界观 core_rules 和基本逻辑")
    reasoning: str = Field(description="综合评价与打分理由")

    @property
    def total_score(self) -> float:
        """计算加权总分（权重：逻辑 35%，一致性 35%，戏剧性 30%）。"""
        return (self.consistency_score * 0.35 + 
                self.logic_score * 0.35 + 
                self.drama_score * 0.30)

class BranchScoreBatch(BaseModel):
    """[MCTS] 批量打分结果。"""
    scores: list[BranchScore] = Field(description="各分支的打分列表")


# ---------------------------------------------------------------------------
# Agent 实现
# ---------------------------------------------------------------------------

class JudgeAgent(BaseAgent):
    """
    叙事一致性裁判 Agent。

    使用 prompts.yaml 中 "judge_director" 和 "judge_actor" 对应的模板。
    两个方法分别用于校验 DirectorIntent 和 ActorIntent。
    """

    agent_name = "judge"

    def judge_director_intent(
        self,
        intent: DirectorIntent,
        worldview: str,
        core_rules: str,
        character_summaries: str,
    ) -> JudgeResult:
        """
        校验导演意图大纲的叙事一致性。

        检查维度：
            - 场景地点和叙事目标是否符合世界观设定
            - 是否违反 core_rules
            - characters_present 中角色的当前状态是否允许出场
            - 相邻场景情绪基调过渡是否合理

        Args:
            intent: Plan 阶段生成的导演意图，已通过 Layer 1 结构校验。
            worldview: 世界观描述文本。
            core_rules: 世界核心规则文本。
            character_summaries: 精简的角色状态摘要（由 build_character_summaries_for_judge 生成）。

        Returns:
            JudgeResult: 包含 passed/violations/suggestions 的校验结果。
        """
        system_prompt = self.templates.render("judge_director", "system", {})
        user_prompt = self.templates.render("judge_director", "user", {
            "intent_json": intent.model_dump_json(indent=2),
            "worldview": worldview,
            "core_rules": core_rules,
            "character_summaries": character_summaries,
        })
        return self.generate_structured(
            JudgeResult, system_prompt, user_prompt,
            temperature=0.2,
            max_tokens=2048,
        )

    def judge_actor_intent(
        self,
        intent: ActorIntent,
        worldview: str,
        core_rules: str,
        character_summaries: str,
        scene_summary: str,
        recent_events: str,
    ) -> JudgeResult:
        """
        校验演员 Beat 意图大纲的叙事一致性。

        检查维度：
            - 每个 beat 的 intent 是否符合 speaker 的 persona 和 flaws
            - emotional_direction 是否与近期剧情事件合理衔接
            - 是否违反 core_rules
            - beat 序列整体是否推进了 scene_summary 描述的事件

        Args:
            intent: Plan 阶段生成的演员意图，已通过 Layer 1 结构校验。
            worldview: 世界观描述文本。
            core_rules: 世界核心规则文本。
            character_summaries: 精简的角色状态摘要。
            scene_summary: 当前场景的事件摘要。
            recent_events: 近期剧情回顾文本。

        Returns:
            JudgeResult: 包含 passed/violations/suggestions 的校验结果。
        """
        system_prompt = self.templates.render("judge_actor", "system", {})
        user_prompt = self.templates.render("judge_actor", "user", {
            "intent_json": intent.model_dump_json(indent=2),
            "worldview": worldview,
            "core_rules": core_rules,
            "character_summaries": character_summaries,
            "scene_summary": scene_summary,
            "recent_events": recent_events,
        })
        return self.generate_structured(
            JudgeResult, system_prompt, user_prompt,
            temperature=0.2,
            max_tokens=2048,
        )

    def evaluate_branches(
        self,
        worldview: str,
        core_rules: str,
        scene_summary: str,
        simulations_str: str,
    ) -> list[BranchScore]:
        """
        [MCTS] 对多条分支的快进推演进行评估打分。
        """
        system_prompt = self.templates.render("judge_score_branches", "system", {})
        user_prompt = self.templates.render("judge_score_branches", "user", {
            "worldview": worldview,
            "core_rules": core_rules,
            "scene_summary": scene_summary,
            "simulations": simulations_str,
        })
        
        batch_result = self.generate_structured(
            BranchScoreBatch, system_prompt, user_prompt,
            temperature=0.2,
        )
        return batch_result.scores
