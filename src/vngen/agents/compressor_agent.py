"""
压缩器 Agent (Compressor Agent)。

职责：
    在每个场景的 Beat 生成完毕后，将底层 Beat 内容
    提炼为结构化的场景摘要，写回 Scene 节点的 scene_summary 字段。
    当一个章节的所有场景处理完成后，将所有 Scene 摘要
    进一步压缩为章节级摘要，写回 Chapter 节点的 summary 字段。

    这是 GraphRAG Phase 2（向上压缩）的核心实现。

设计原则：
    - 目标导向压缩：只提取"核心剧情推进"、"角色关系变化"、"悬念/伏笔"
    - 状态与事件分离：客观数值变化（好感度、道具）不混入文本摘要
    - 不损失关键信息：压缩后的摘要应能让下游 Agent 完整还原剧情走向

在编排循环中的位置：
    Actor → **Compressor (Scene)** → Artist/Musician
    → 所有 Scene 完成 → **Compressor (Chapter)**
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from vngen.agents.base_agent import BaseAgent


# ---------------------------------------------------------------------------
# 输出模型
# ---------------------------------------------------------------------------

class SceneCompression(BaseModel):
    """场景级压缩输出：从 Beat 列表中提炼的结构化摘要。"""

    event_summary: str = Field(
        description="核心事件摘要（100字以内），只包含剧情推进和角色关系变化",
    )
    unresolved_threads: list[str] = Field(
        default_factory=list,
        description="本场景引入或未解决的悬念/伏笔列表",
    )


class ChapterCompression(BaseModel):
    """章节级压缩输出：从 Scene 摘要列表中提炼的结构化摘要。"""

    summary: str = Field(
        description="章节摘要（200字以内），概述核心事件链和角色弧线变化",
    )
    key_turning_points: list[str] = Field(
        default_factory=list,
        description="本章的关键转折点列表",
    )
    unresolved_threads: list[str] = Field(
        default_factory=list,
        description="跨章节的悬念/伏笔列表（需要后续章节解决）",
    )


# ---------------------------------------------------------------------------
# Agent 实现
# ---------------------------------------------------------------------------

class CompressorAgent(BaseAgent):
    """
    向上压缩 Agent：将底层内容提炼为高层摘要。

    支持两种压缩粒度：
        - 场景级：Beat → Scene scene_summary
        - 章节级：Scene summaries → Chapter summary

    使用 prompts.yaml 中 "compressor_scene" 和 "compressor_chapter"
    对应的模板。

    使用示例::

        agent = CompressorAgent(provider=mock_provider)

        # 场景级压缩
        scene_result = agent.compress_scene(
            beats_text="Alice: 你好...\\nBob: 我有东西给你...",
            scene_background="教室",
            worldview="现代日本校园...",
        )
        print(scene_result.event_summary)

        # 章节级压缩
        chapter_result = agent.compress_chapter(
            scene_summaries=["场景1：相遇...", "场景2：误会..."],
            chapter_theme="主角的日常",
            worldview="现代日本校园...",
        )
        print(chapter_result.summary)
    """

    agent_name = "compressor"

    def compress_scene(
        self,
        beats_text: str,
        scene_background: str = "",
        worldview: str = "",
    ) -> SceneCompression:
        """
        将场景内的 Beat 列表压缩为精炼的场景摘要。

        Args:
            beats_text: 场景内所有 Beat 的文本（格式化后的对话和动作）。
            scene_background: 场景背景描述。
            worldview: 世界观上下文。

        Returns:
            SceneCompression: 包含事件摘要和未解决悬念的结构化结果。
        """
        system_prompt = self.templates.render(
            "compressor_scene", "system", {}
        )
        user_prompt = self.templates.render(
            "compressor_scene", "user", {
                "beats_text": beats_text,
                "scene_background": scene_background,
                "worldview": worldview,
            }
        )

        return self.generate_structured(
            SceneCompression, system_prompt, user_prompt,
            temperature=0.3,  # 压缩任务偏低温度以保证准确性
            max_tokens=1024,
        )

    def compress_chapter(
        self,
        scene_summaries: list[str],
        chapter_theme: str = "",
        worldview: str = "",
    ) -> ChapterCompression:
        """
        将章节内的所有场景摘要压缩为精炼的章节摘要。

        Args:
            scene_summaries: 本章节所有场景的摘要列表（优先 scene_summary，降级到 event_summary）。
            chapter_theme: 章节主题/原始摘要。
            worldview: 世界观上下文。

        Returns:
            ChapterCompression: 包含章节摘要、转折点和悬念的结构化结果。
        """
        # 将场景摘要列表格式化为编号文本
        numbered = "\n".join(
            f"{i+1}. {s}" for i, s in enumerate(scene_summaries)
        )

        system_prompt = self.templates.render(
            "compressor_chapter", "system", {}
        )
        user_prompt = self.templates.render(
            "compressor_chapter", "user", {
                "scene_summaries": numbered,
                "chapter_theme": chapter_theme,
                "worldview": worldview,
            }
        )

        return self.generate_structured(
            ChapterCompression, system_prompt, user_prompt,
            temperature=0.3,
            max_tokens=2048,
        )
