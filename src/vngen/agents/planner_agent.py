"""
规划者 Agent (Planner Agent)。

职责：
    根据创作需求生成故事的顶层框架：
    一个 Global 节点（定义主题、目标和世界观设定）+ 多个 Chapter 节点（定义章节摘要）
    + 角色简介列表（供 Casting Agent 展开为详细人设卡）。

    支持两种规划模式（通过 plan_mode 参数切换）：
    - "four_act": 四幕剧结构（Setup → Reaction → Attack → Resolution）
    - "free": 自由分章结构（由 LLM 自行决定章节数量和结构）

在编排循环中的位置：
    Planner 是流程的第一步，其输出将被 Casting Agent 和 Director 使用。

输出对应的图谱操作：
    - 创建 1 个 Global 节点（含世界观字段）
    - 创建 N 个 Chapter 节点
    - 创建 N 条 HAS_CHAPTER 关系
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from vngen.agents.base_agent import BaseAgent
from vngen.config.settings import get_settings


# ---------------------------------------------------------------------------
# 输出模型（与 prompts.yaml 中的 JSON Schema 对应）
# ---------------------------------------------------------------------------

class CharacterBrief(BaseModel):
    """角色简介，供 Casting Agent 展开为详细人设卡。"""

    name: str = Field(description="角色名称")
    role: str = Field(
        description="角色定位：main（主角）、villain（反派）、side（配角）"
    )
    one_line_intro: str = Field(description="一句话角色简介")


class ChapterPlan(BaseModel):
    """单个章节的规划数据。"""

    chapter_id: str = Field(description="章节唯一 ID，如 c1, c2")
    summary: str = Field(description="章节摘要，概述主要事件和角色动态")


class PlannerOutput(BaseModel):
    """
    Planner Agent 的结构化输出。

    包含一个 Global 级别的故事元数据（含世界观设定）、
    多个 Chapter 规划、以及角色简介列表。
    """

    global_id: str = Field(description="全局唯一 ID，如 g1")
    theme: str = Field(description="故事主题")
    goal: str = Field(description="故事目标/核心冲突")

    # ---- 世界观扩展字段 ----
    worldview: str = Field(
        default="",
        description="世界观背景描述（时代、地理、社会结构等）",
    )
    core_rules: str = Field(
        default="",
        description="世界核心规则（魔法体系、科技水平、超自然法则等）",
    )
    tone: str = Field(
        default="",
        description="叙事基调（如：温馨日常、黑暗悬疑、热血战斗）",
    )

    # ---- 章节列表 ----
    chapters: list[ChapterPlan] = Field(
        description="章节列表，至少包含 2 个章节",
        min_length=1,
    )

    # ---- 角色简介列表（供 Casting Agent 展开）----
    character_briefs: list[CharacterBrief] = Field(
        default_factory=list,
        description="角色简介列表，每个角色包含名称、定位和一句话简介",
    )


# ---------------------------------------------------------------------------
# Agent 实现
# ---------------------------------------------------------------------------

class PlannerAgent(BaseAgent):
    """
    生成故事顶层脚手架的规划者 Agent。

    使用 prompts.yaml 中 "planner" 或 "planner_four_act" 对应的模板。

    支持两种规划模式：
        - "four_act": 四幕剧结构
        - "free": 自由分章结构（默认）

    使用示例::

        agent = PlannerAgent(provider=mock_provider)
        output = agent.run("一个关于校园日常的温馨故事", plan_mode="free")
        print(output.worldview)
        print(output.character_briefs)
        print(output.chapters)
    """

    agent_name = "planner"

    def run(self, brief: str, plan_mode: str = "free") -> PlannerOutput:
        """
        根据创作需求生成故事规划。

        Args:
            brief: 创作需求描述（如 "一个关于校园日常的温馨故事"）。
            plan_mode: 规划模式，"four_act" 使用四幕剧结构，
                       "free" 使用自由分章结构。

        Returns:
            PlannerOutput: 包含 Global 信息、Chapter 列表和角色简介的结构化结果。
        """
        # 根据规划模式选择不同的 Prompt 模板名
        template_name = "planner_four_act" if plan_mode == "four_act" else "planner"
        
        settings = get_settings()
        if plan_mode == "four_act":
            count_constraint = "必须严格生成 4 个章节，分别对应四幕剧的四个阶段"
        elif settings.target_chapter_count > 0:
            count_constraint = f"必须严格生成 {settings.target_chapter_count} 个章节"
        else:
            count_constraint = "请根据故事需要自由决定章节数量，但至少生成 2 个章节"

        system_prompt = self.templates.render(template_name, "system", {})
        user_prompt = self.templates.render(
            template_name, "user", {
                "brief": brief,
                "count_constraint": count_constraint,
            }
        )

        return self.generate_structured(
            PlannerOutput, system_prompt, user_prompt
        )
