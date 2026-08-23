"""
多智能体编排调度器 (Orchestrator)。

负责按照图谱层级结构，依次调度各个 Agent 完成故事生成：

    Planner → Casting → Director → Actor → (可选) Artist → (可选) Musician

每个阶段都通过 PCR 管线执行（Casting 除外，设定阶段不走 PCR），
确保生成内容符合图谱状态约束。

编排流程::

    1. Planner: 生成 Global（含世界观）+ Chapters + CharacterBriefs
    2. Casting: 为每个 CharacterBrief 生成详细人设卡 → 落库 Neo4j
    3. 对每个 Chapter:
       a. Director: 拉取世界观 → 生成 Scenes + Transitions
       b. 对每个 Scene:
          i.  Actor: 拉取世界观 + 角色人设 → 生成 Beats + State Updates
          ii. Artist: 拉取世界观 + 角色外观 → 生成视觉资源 Prompt（可选）
          iii.Musician: 拉取世界观 + 角色语音 → 生成音频资源 Prompt（可选）
    4. 所有生成结果回写 Neo4j 图谱
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from statistics import mean
from typing import Any
import re

from vngen.agents.actor_agent import ActorAgent, ActorIntent, ActorOutput
from vngen.agents.artist_agent import ArtistAgent, ArtistOutput
from vngen.agents.casting_agent import CastingAgent, CastingOutput
from vngen.agents.compressor_agent import CompressorAgent, SceneCompression, ChapterCompression
from vngen.agents.director_agent import DirectorAgent, DirectorIntent, DirectorOutput
from vngen.agents.judge_agent import JudgeAgent
from vngen.agents.musician_agent import MusicianAgent, MusicianOutput
from vngen.agents.narrator_agent import NarratorAgent, NarratorBeat
from vngen.agents.planner_agent import PlannerAgent, PlannerOutput
from vngen.graph.graph_engine import GraphEngine
from vngen.graph import context_builder as ctx_builder
from vngen.llm.base import BaseLLMProvider
from vngen.llm.embeddings import BaseEmbeddingProvider, get_embedding_provider
from vngen.media.image_provider import get_image_provider
from vngen.orchestration.generators import get_beat_generator, get_scene_generator
from vngen.orchestration.pcr import ConstraintResult, PCRResult, run_pcr
from vngen.schema.graph_models import NodeRef

logger = logging.getLogger(__name__)


from vngen.config.settings import get_settings


# 旁白/系统类说话者名称集合，不作为真实角色处理（不查锚点、不写快照）
_NARRATOR_NAMES: frozenset[str] = frozenset({"旁白", "narrator", "Narrator", "旁白者", "系统"})


# ---------------------------------------------------------------------------
# 编排结果
# ---------------------------------------------------------------------------

@dataclass
class OrchestrationResult:
    """完整编排流程的结果摘要。"""

    success: bool = True
    planner_output: PlannerOutput | None = None
    casting_outputs: list[CastingOutput] = field(default_factory=list)
    director_outputs: list[DirectorOutput] = field(default_factory=list)
    actor_outputs: list[ActorOutput] = field(default_factory=list)
    artist_outputs: list[ArtistOutput] = field(default_factory=list)
    musician_outputs: list[MusicianOutput] = field(default_factory=list)
    jit_triggered_scene_count: int = 0
    jit_created_character_count: int = 0
    jit_character_integration_count: int = 0
    jit_character_total_count: int = 0
    jit_reused_character_count: int = 0
    jit_one_scene_only_character_count: int = 0
    jit_new_character_scene_appearance_total: int = 0
    jit_avg_scenes_per_new_character: float = 0.0
    lookahead_decision_count: int = 0
    lookahead_candidate_count_total: int = 0
    lookahead_kept_branch_count_total: int = 0
    lookahead_pruned_branch_count_total: int = 0
    lookahead_selected_score_sum: float = 0.0
    lookahead_pruned_score_sum: float = 0.0
    lookahead_keep_prune_gap_sum: float = 0.0
    lookahead_top1_margin_sum: float = 0.0
    lookahead_positive_gap_count: int = 0
    errors: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Orchestrator 主体
# ---------------------------------------------------------------------------

class Orchestrator:
    """
    多智能体编排调度器。

    使用示例::

        engine = GraphEngine()
        provider = build_provider()
        orchestrator = Orchestrator(engine, provider)
        result = orchestrator.run("一个关于校园日常的温馨故事")
        engine.close()
    """

    def __init__(
        self,
        engine: GraphEngine,
        provider: BaseLLMProvider,
    ) -> None:
        self.engine = engine
        self.provider = provider
        self.settings = get_settings()

        # 初始化所有 Agent
        self.planner = PlannerAgent(provider=provider)
        self.casting = CastingAgent(provider=provider)
        self.director = DirectorAgent(provider=provider)
        self.actor = ActorAgent(provider=provider)
        self.compressor = CompressorAgent(provider=provider)
        self.judge = JudgeAgent(provider=provider)
        self.artist = ArtistAgent(provider=provider) if self.settings.enable_artist else None
        self.musician = MusicianAgent(provider=provider) if self.settings.enable_musician else None
        self.narrator = NarratorAgent(provider=provider) if self.settings.enable_narrator else None

        # Beat 生成策略（根据 GENERATION_MODE 热插拔）
        self.beat_generator = get_beat_generator(self.settings)

        # Scene 生成策略（支持 BFS 迭代探图和批量生成）
        self.scene_generator = get_scene_generator(self.settings)

        # Image Provider（Casting 阶段生成锚点参考图，只初始化一次）
        self._img_provider = get_image_provider(self.settings)

        # Embedding Provider（延迟初始化，仅在非 placeholder 时激活）
        # 向量功能是可选的：embedding_provider 为 None 时，
        # 编排流程正常执行但跳过向量存储和语义检索。
        self._embedder: BaseEmbeddingProvider | None = None

        # [JIT Boost] 全局计数器（用于实验观测）
        self._jit_total_new_characters = 0
        self._jit_triggered_scenes: set[str] = set()
        self._jit_created_characters: set[str] = set()
        # 创建场景 set（避免将创建场景本身计为复用）
        self._jit_creation_scenes: set[str] = set()
        # JIT 角色在创建场景之外出现的场景集合（JCIR 真实分子）
        self._jit_reuse_scenes: set[str] = set()
        self._jit_character_creation_scene: dict[str, str] = {}
        self._jit_character_scene_appearances: dict[str, set[str]] = {}
        self._jit_reused_characters: set[str] = set()
        self._lookahead_events: list[dict[str, Any]] = []
        # 旧计数器保留但不再使用（结构性失效：existing_names 逻辑导致永为 0）
        self._jit_reused_count: int = 0

    def _make_jit_character_name(self, chapter_id: str, index: int) -> str:
        """构造稳定且可复用的新角色名。"""
        suffix = re.sub(r"[^0-9A-Za-z一-鿿]+", "", chapter_id) or "chapter"
        return f"临时角色_{suffix}_{index}"

    def _maybe_boost_scene_characters(
        self,
        scene_characters: list[str],
        chapter_id: str,
        scene_seq: int,
        existing_names: set[str],
        chapter_jit_state: dict[str, int],
    ) -> list[str]:
        """
        根据章节级策略决定是否注入一个新角色名，以触发 JIT 选角。
        只在当前 scene 没有新角色时尝试注入，且遵守 min/max/cooldown。
        """
        if not self.settings.enable_jit_character_boost:
            return scene_characters

        min_new = max(0, self.settings.jit_min_new_char_per_chapter)
        max_new = max(min_new, self.settings.jit_max_new_char_per_chapter)
        cooldown = max(0, self.settings.jit_new_char_cooldown_scenes)

        jit_new_count = chapter_jit_state.get("jit_new_count", 0)
        last_injected_scene = chapter_jit_state.get("last_injected_scene", -10**9)

        if jit_new_count >= max_new:
            chapter_jit_state["skipped_max"] = chapter_jit_state.get("skipped_max", 0) + 1
            return scene_characters

        has_new_character = any((name.strip() and name.strip() not in existing_names) for name in scene_characters)
        if has_new_character:
            return scene_characters

        need_boost = jit_new_count < min_new
        if not need_boost:
            return scene_characters

        if scene_seq - last_injected_scene <= cooldown:
            chapter_jit_state["skipped_cooldown"] = chapter_jit_state.get("skipped_cooldown", 0) + 1
            return scene_characters

        candidate_index = jit_new_count + 1
        new_name = self._make_jit_character_name(chapter_id, candidate_index)
        while new_name in existing_names or new_name in scene_characters:
            candidate_index += 1
            new_name = self._make_jit_character_name(chapter_id, candidate_index)

        chapter_jit_state["jit_injected_count"] = chapter_jit_state.get("jit_injected_count", 0) + 1
        chapter_jit_state["last_injected_scene"] = scene_seq
        logger.info("[JIT Boost] 章节 %s 场景序号 %d 注入新角色 '%s'", chapter_id, scene_seq, new_name)
        return [*scene_characters, new_name]

    def _record_jit_character_appearance(self, char_name: str, scene_id: str) -> None:
        if char_name not in self._jit_created_characters:
            return
        self._jit_character_scene_appearances.setdefault(char_name, set()).add(scene_id)
        creation_scene = getattr(self, "_jit_character_creation_scene", {}).get(char_name)
        if creation_scene and scene_id != creation_scene:
            self._jit_reused_characters.add(char_name)

    def _record_lookahead_decision(
        self,
        *,
        scene_id: str,
        candidate_count: int,
        kept_count: int,
        sorted_scores: list[Any],
        top_branch_ids: list[str],
    ) -> None:
        if candidate_count <= 0:
            return
        kept_scores = [float(s.total_score) for s in sorted_scores if s.branch_id in top_branch_ids]
        pruned_scores = [float(s.total_score) for s in sorted_scores if s.branch_id not in top_branch_ids]
        kept_avg = mean(kept_scores) if kept_scores else 0.0
        pruned_avg = mean(pruned_scores) if pruned_scores else 0.0
        cutoff_margin = 0.0
        if kept_count > 0 and len(sorted_scores) > kept_count:
            cutoff_margin = float(sorted_scores[kept_count - 1].total_score - sorted_scores[kept_count].total_score)
        self._lookahead_events.append({
            "scene_id": scene_id,
            "candidate_count": int(candidate_count),
            "kept_count": int(kept_count),
            "pruned_count": max(0, int(candidate_count - kept_count)),
            "selected_score_total": float(sum(kept_scores)),
            "pruned_score_total": float(sum(pruned_scores)),
            "selected_score_avg": kept_avg,
            "pruned_score_avg": pruned_avg,
            "keep_prune_gap": kept_avg - pruned_avg,
            "top1_margin": cutoff_margin,
        })

    # ------------------------------------------------------------------
    # 上下文注入辅助方法
    #
    # 已迁移到 vngen.graph.context_builder 模块（纯函数）。
    # Orchestrator 只负责调用 GraphEngine 获取原始数据，
    # 然后委托 context_builder 格式化为 Prompt 文本。
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------

    def run(self, brief: str) -> OrchestrationResult:
        """执行完整的故事生成编排流程。"""
        result = OrchestrationResult()
        graph_reads_enabled = self.settings.enable_graph_reads
        text_memory_enabled = self.settings.enable_text_memory and not graph_reads_enabled
        text_memory: dict[str, list[str]] = {
            "story_progress": [],
            "recent_events": [],
            "scene_summaries": [],
        }

        # 尝试初始化 Embedding Provider（非 placeholder 时才激活）
        if self.settings.embedding_provider != "placeholder":
            try:
                self._embedder = get_embedding_provider()
                # 确保向量索引存在（幂等操作）
                self.engine.ensure_vector_index("scene_embedding_idx", "Scene")
                self.engine.ensure_vector_index("chapter_embedding_idx", "Chapter")
                logger.info("Embedding Provider 已激活: %s", self.settings.embedding_provider)
            except Exception as exc:
                logger.warning("Embedding Provider 初始化失败，向量功能不可用: %s", exc)
                self._embedder = None
        else:
            logger.info("Embedding Provider 为 placeholder，向量功能已跳过")

        # ==== 阶段 1：Planner ====
        logger.info("=" * 60)
        logger.info("阶段 1: Planner — 生成故事框架（含世界观）")
        logger.info("=" * 60)

        _plan_mode = self.settings.plan_mode

        if self.settings.enable_pgcr:
            pcr_plan = run_pcr(
                task_name="planner",
                plan_fn=lambda ctx: self.planner.run(brief, plan_mode=_plan_mode),
                constrain_fn=self._constrain_planner,
                realize_fn=lambda plan, ctx: self._realize_planner(plan),
                max_retries=self.settings.pcr_max_retries,
            )

            if not pcr_plan.success or pcr_plan.output is None:
                result.success = False
                result.errors.append(f"Planner PCR 失败: {pcr_plan.final_violations}")
                return result

            planner_output: PlannerOutput = pcr_plan.output
        else:
            planner_output = self._realize_planner(
                self.planner.run(brief, plan_mode=_plan_mode)
            )
        result.planner_output = planner_output
        _global_id = planner_output.global_id
        fallback_macro_ctx = {
            "global_props": {
                "worldview": planner_output.worldview,
                "core_rules": planner_output.core_rules,
                "tone": planner_output.tone,
                "theme": planner_output.theme,
            },
            "chapters": [
                {"id": ch.chapter_id, "summary": ch.summary}
                for ch in planner_output.chapters
            ],
        }

        # ==== 阶段 2：Casting — 为每个角色生成人设卡 ====
        logger.info("=" * 60)
        logger.info("阶段 2: Casting — 生成角色人设卡")
        logger.info("=" * 60)

        # 使用 Planner 产出的静态世界观作为无图读取模式下的上下文来源。
        macro_ctx = self.engine.get_macro_context(_global_id) if graph_reads_enabled else fallback_macro_ctx
        worldview_ctx = ctx_builder.build_worldview_text(macro_ctx)

        def _cast_one(cb, gid: str, wv: str) -> PCRResult:
            """单个角色的 Casting PCR（线程安全：每次调用独立 session）。"""
            if not self.settings.enable_pgcr:
                out = self.casting.run(
                    character_name=cb.name,
                    character_role=cb.role,
                    character_intro=cb.one_line_intro,
                    worldview=wv,
                )
                realized = self._realize_casting(out, gid)
                return PCRResult(success=True, output=realized)
            return run_pcr(
                task_name=f"casting_{cb.name}",
                plan_fn=lambda ctx, n=cb.name, r=cb.role, i=cb.one_line_intro, _wv=wv: (
                    self.casting.run(
                        character_name=n,
                        character_role=r,
                        character_intro=i,
                        worldview=_wv,
                    )
                ),
                constrain_fn=self._constrain_casting,
                realize_fn=lambda out, ctx, _gid=gid: self._realize_casting(out, _gid),
                context={"expected_name": cb.name, "expected_role": cb.role},
                max_retries=self.settings.pcr_max_retries,
            )

        # 并发执行各角色 Casting（角色间无依赖，IO 密集型，ThreadPoolExecutor 适用）
        logger.info("Casting: 并发生成 %d 个角色人设卡", len(planner_output.character_briefs))
        with ThreadPoolExecutor(max_workers=len(planner_output.character_briefs) or 1) as executor:
            future_to_cb = {
                executor.submit(_cast_one, cb, _global_id, worldview_ctx): cb
                for cb in planner_output.character_briefs
            }
            for future in as_completed(future_to_cb):
                cb = future_to_cb[future]
                pcr_cast = future.result()
                if not pcr_cast.success or pcr_cast.output is None:
                    result.errors.append(
                        f"Casting PCR 失败 (character={cb.name}): {pcr_cast.final_violations}"
                    )
                else:
                    result.casting_outputs.append(pcr_cast.output)
                    logger.info("Casting 完成: %s", cb.name)

        fallback_profiles = [
            {
                "name": out.name,
                "role": out.role,
                "persona": out.persona,
                "backstory": out.backstory,
                "strengths": out.strengths,
                "flaws": out.flaws,
                "distinctive_behavior": out.distinctive_behavior,
                "appearance_prompt": out.appearance_prompt,
                "voice_prompt": out.voice_prompt,
                "affection_score": 0,
                "inventory": [],
            }
            for out in result.casting_outputs
        ]

        # ==== 阶段 3：Director + Actor ====
        # [Narrator] 跨 chapter 传递的上下文变量
        _prev_chapter_end_beat_text: str = ""
        _prev_chapter_end_beat_id: str = ""
        _prev_chapter_last_content_beat_id: str = ""  # [Fallback] 上一章最后一个内容 beat ID
        _global_tone = ""

        for _ch_idx, chapter in enumerate(planner_output.chapters):
            logger.info("=" * 60)
            logger.info("阶段 3: Director — Chapter '%s'", chapter.chapter_id)
            logger.info("=" * 60)

            # 每章开始时刷新动态角色状态；无图读取模式下退化为 Casting 阶段产出的静态人设。
            if graph_reads_enabled:
                raw_profiles = self.engine.get_character_profiles(_global_id)
                macro_ctx = self.engine.get_macro_context(_global_id)
            else:
                raw_profiles = [dict(p) for p in fallback_profiles]
                macro_ctx = fallback_macro_ctx
            char_profiles_ctx = ctx_builder.build_character_profiles_json(raw_profiles)

            _actor_ctx = {
                "character_names": [p["name"] for p in raw_profiles],
            }

            worldview_ctx = ctx_builder.build_worldview_text(macro_ctx)
            _global_tone = macro_ctx.get("global_props", {}).get("tone", "")

            # [Phase 1 / Ablation] 章节进度参考注入（不含当前章节）
            if self.settings.enable_story_progress and graph_reads_enabled:
                # 传入 Planner 规划的原始章节顺序，避免图谱字典序（c10 < c2）导致截取位置错误
                _ordered_ch_ids = [ch.chapter_id for ch in planner_output.chapters]
                story_progress = ctx_builder.build_story_progress_text(
                    macro_ctx,
                    current_chapter_id=chapter.chapter_id,
                    ordered_chapter_ids=_ordered_ch_ids,
                )
            elif text_memory_enabled and text_memory["story_progress"]:
                story_progress = "\n\n".join(text_memory["story_progress"])
            else:
                story_progress = ""  # 消融：不注入故事进度

            # 构建 Director 的 world_state：只保留 Director 需要的字段
            # （过滤掉 appearance_prompt/voice_prompt/backstory 等 Director 无需使用的字段）
            world_state = ctx_builder.build_world_state_for_director(raw_profiles)

            _ch_summary = chapter.summary
            _ch_id = chapter.chapter_id
            _ws = world_state
            _wv = worldview_ctx
            _sp = story_progress

            # ==== Scene 生成（策略模式） ====
            scene_gen_result = self.scene_generator.generate_scenes(
                orchestrator=self,
                chapter_id=_ch_id,
                chapter_summary=_ch_summary,
                world_state=_ws,
                worldview=_wv,
                story_progress=_sp,
                global_id=_global_id,
            )

            if not scene_gen_result.success or scene_gen_result.director_output is None:
                result.errors.append(f"Director Scene 生成失败 (chapter={_ch_id})")
                continue

            director_output: DirectorOutput = scene_gen_result.director_output
            result.director_outputs.append(director_output)

            # [JIT Casting 状态同步]
            # Scene 生成（Realize）阶段可能触发了 JIT 动态选角，导致图谱中新增了角色。
            # 无图读取模式下不做运行时刷新，保持静态角色集。
            if graph_reads_enabled:
                raw_profiles = self.engine.get_character_profiles(_global_id)
                char_profiles_ctx = ctx_builder.build_character_profiles_json(raw_profiles)
                _actor_ctx["character_names"] = [p["name"] for p in raw_profiles]

            # ==== 阶段 4：Actor — 为每个 Scene 生成 Beats ====
            _latent_scene_ids: set[str] = set()  # 记录本章跳过的 latent 场景，供 Compressor(Chapter) 过滤
            _prev_scene_end_beat_text: str = ""   # [Narrator] 跨 scene 传递的 scene_end 旁白文本
            _prev_scene_end_beat_id: str = ""     # [Narrator] 跨 scene 传递的 scene_end beat ID（建 NEXT 用）
            _last_active_scene_id: str = ""        # [Narrator] 追踪本章最后一个 active scene
            _chapter_compressed_summary: str = ""  # [Narrator] 本章 Compressor 产出的精炼摘要
            _scene_opening_narrator_beat_id: str = ""   # [Narrator] 当前 scene 的开场旁白 beat ID（连接到首个内容 beat）
            _chapter_trailing_beat_id: str = ""          # [Narrator] 本章最后一个 beat ID（连接到 chapter_end）
            _first_active_scene_first_beat_id: str = ""  # [Fallback] 本章第一个 active scene 的首个内容 beat

            # [Narrator] chapter_start — 每章第一个 scene 之前生成（第一章作为故事开场旁白）
            if (self.narrator
                    and self.settings.enable_chapter_transition_beats
                    and director_output.scenes):
                _first_scene_for_ch_start = director_output.scenes[0]
                _cs_prior = (
                    f"【上一章结尾旁白】\n{_prev_chapter_end_beat_text}"
                    if _prev_chapter_end_beat_text
                    else ""
                )
                _cs_result = self._generate_narrator_beat(
                    role="chapter_start",
                    scene_id=_first_scene_for_ch_start.scene_id,
                    order=-2,
                    worldview=_wv,
                    tone=_global_tone,
                    prior_context=_cs_prior,
                    upcoming_context=chapter.summary,
                )
                if _cs_result:
                    _scene_opening_narrator_beat_id = _cs_result[1]
                    # 建立跨 chapter 的 NEXT_BEAT 边：chapter_end beat → chapter_start beat
                    if _prev_chapter_end_beat_id:
                        self.engine.upsert_edge(
                            rel_type="NEXT_BEAT",
                            from_node=NodeRef(node_type="Beat", primary_key_field="id",
                                              primary_key_value=_prev_chapter_end_beat_id),
                            to_node=NodeRef(node_type="Beat", primary_key_field="id",
                                            primary_key_value=_cs_result[1]),
                        )
                        logger.debug("已创建跨 chapter NEXT_BEAT: %s → %s",
                                     _prev_chapter_end_beat_id, _cs_result[1])

            for _scene_idx, scene in enumerate(director_output.scenes):
                logger.info("-" * 40)
                logger.info("阶段 4: Actor — Scene '%s'", scene.scene_id)

                # [Branch Eval] 评估当前场景是否为可达路径（优化D）
                _branch_active = True
                if graph_reads_enabled and self.settings.enable_branch_evaluation and self.settings.enable_narrative_state:
                    _incoming_branches = [
                        t for t in director_output.transitions
                        if t.to_scene_id == scene.scene_id and t.type == "BRANCH"
                    ]
                    if _incoming_branches:
                        _protagonist_name = next(
                            (p["name"] for p in raw_profiles if p.get("role") == "main"),
                            raw_profiles[0]["name"] if raw_profiles else "",
                        )
                        # 多条 incoming BRANCH 时取 OR 语义：任一满足即可达（菱形汇合结构）
                        _branch_active = False
                        for _ib in _incoming_branches:
                            _eval = self.engine.evaluate_branch_condition(
                                from_scene_id=_ib.from_scene_id,
                                global_id=_global_id,
                                protagonist_name=_protagonist_name,
                            )
                            if _eval.get(scene.scene_id, True):
                                _branch_active = True
                                break

                if not _branch_active:
                    self.engine.upsert_node("Scene", {
                        "id": scene.scene_id,
                        "branch_status": "latent",
                        "is_ending": False,
                        "ending_type": "",
                    })
                    _latent_scene_ids.add(scene.scene_id)
                    logger.info("Scene '%s' 为潜在分支路径（条件不满足），跳过 Actor 生成", scene.scene_id)
                    continue

                # [Phase 1 / Ablation] 时序追溯检索
                if graph_reads_enabled and self.settings.enable_temporal_context:
                    temporal_scenes = self.engine.get_temporal_context(
                        scene.scene_id,
                        lookback=self.settings.temporal_lookback,
                    )
                    recent_events = ctx_builder.build_recent_events_text(temporal_scenes)
                elif text_memory_enabled and text_memory["recent_events"]:
                    lookback = max(1, self.settings.temporal_lookback)
                    recent_events = "\n\n".join(text_memory["recent_events"][-lookback:])
                else:
                    recent_events = ""  # 消融：不注入近期剧情回顾

                # [备用] 局部子图查询，当前未使用，保留供后续扩展。
                # scene_ctx = self.engine.query_context_for_llm(scene.scene_id)

                # 从 Character 节点提取 affection_score 和 inventory，注入 actor prompt 的 {character_state} 区块。
                # 该区块对应 prompt 中的【角色当前状态】，供 Actor 约束 inventory 使用（state_updates）。
                # NarrativeState（emotional_state / relationship_stage / active_flags）由下方 {narrative_states} 区块单独注入。
                char_state = json.dumps(
                    [
                        {
                            "name": p["name"],
                            "affection_score": p.get("affection_score", 0),
                            "inventory": p.get("inventory") or [],
                        }
                        for p in raw_profiles
                    ],
                    ensure_ascii=False,
                )

                # [优化B] 注入 incoming condition，让 Actor 感知分支到达条件
                # 只有当该 scene 没有 NEXT 入边时才注入（有 NEXT 说明是无条件可达路径，不应注入条件）
                _has_next_incoming = any(
                    t for t in director_output.transitions
                    if t.to_scene_id == scene.scene_id and t.type == "NEXT"
                )
                _incoming_cond = (
                    None if _has_next_incoming
                    else next(
                        (t.condition for t in director_output.transitions
                         if t.to_scene_id == scene.scene_id and t.type == "BRANCH" and t.condition),
                        None,
                    )
                )
                if _incoming_cond:
                    _sc_summary = (
                        f"{scene.event_summary}\n\n"
                        f"【本场景到达条件】{_incoming_cond}\n"
                        f"（请确保角色的对话和情绪体现出满足此条件的状态）"
                    )
                else:
                    _sc_summary = scene.event_summary
                _sc_id = scene.scene_id
                _cs = char_state
                _cp = char_profiles_ctx
                _re = recent_events

                # [NSM] 获取各角色当前叙事状态，注入 actor_plan prompt
                if graph_reads_enabled and self.settings.enable_narrative_state:
                    _narrative_states = {
                        p["name"]: self.engine.get_current_narrative_state(
                            p["name"], _global_id
                        )
                        for p in raw_profiles
                    }
                    _ns_text = ctx_builder.build_narrative_states_text(_narrative_states)
                else:
                    _ns_text = ""

                # [Narrator] scene_start — 在 Actor 生成内容前插入（同 chapter 第一个 scene 不生成，由 chapter_start 覆盖）
                if (self.narrator
                        and self.settings.enable_scene_transition_beats
                        and _scene_idx > 0
                        and _prev_scene_end_beat_text):
                    _ss_result = self._generate_narrator_beat(
                        role="scene_start",
                        scene_id=scene.scene_id,
                        order=-1,
                        worldview=_wv,
                        tone=_global_tone,
                        prior_context=f"【上一场景结尾旁白】\n{_prev_scene_end_beat_text}",
                        upcoming_context=scene.event_summary,
                    )
                    if _ss_result:
                        _scene_opening_narrator_beat_id = _ss_result[1]
                        # 建立跨 scene 的 NEXT_BEAT 边：scene_end beat → scene_start beat
                        if _prev_scene_end_beat_id:
                            self.engine.upsert_edge(
                                rel_type="NEXT_BEAT",
                                from_node=NodeRef(node_type="Beat", primary_key_field="id",
                                                  primary_key_value=_prev_scene_end_beat_id),
                                to_node=NodeRef(node_type="Beat", primary_key_field="id",
                                                primary_key_value=_ss_result[1]),
                            )
                            logger.debug("已创建跨 scene NEXT_BEAT: %s → %s",
                                         _prev_scene_end_beat_id, _ss_result[1])

                # 用可变容器捕获最终通过约束的 ActorIntent（供 _write_narrative_snapshots 使用）
                _captured_intent: list[ActorIntent] = []

                # ==== Beat 生成（策略模式） ====
                _beat_result = self.beat_generator.generate(
                    orchestrator=self,
                    scene_id=_sc_id,
                    scene_summary=_sc_summary,
                    char_state=_cs,
                    worldview=_wv,
                    char_profiles=_cp,
                    recent_events=_re,
                    narrative_states=_ns_text,
                    actor_ctx=_actor_ctx,
                    global_id=_global_id,
                )

                if not _beat_result.success or _beat_result.actor_output is None:
                    result.errors.append(
                        f"Actor Beat 生成失败 (scene={scene.scene_id})"
                    )
                    continue

                if _beat_result.captured_intent:
                    _captured_intent.append(_beat_result.captured_intent)

                actor_output: ActorOutput = _beat_result.actor_output
                result.actor_outputs.append(actor_output)
                _last_active_scene_id = scene.scene_id  # [Narrator] 追踪本章最后 active scene

                _had_scene_opening_narrator = bool(_scene_opening_narrator_beat_id)

                # [Narrator] 开场旁白 → 第一个内容 beat 的 NEXT_BEAT 边
                if _had_scene_opening_narrator and actor_output.beats:
                    self.engine.upsert_edge(
                        rel_type="NEXT_BEAT",
                        from_node=NodeRef(node_type="Beat", primary_key_field="id",
                                          primary_key_value=_scene_opening_narrator_beat_id),
                        to_node=NodeRef(node_type="Beat", primary_key_field="id",
                                        primary_key_value=actor_output.beats[0].beat_id),
                    )
                    logger.debug("已创建开场旁白 NEXT_BEAT: %s → %s",
                                 _scene_opening_narrator_beat_id,
                                 actor_output.beats[0].beat_id)
                    _scene_opening_narrator_beat_id = ""  # 已消费，重置

                # [Fallback] 记录本章首个 active scene 的首个内容 beat（供跨 chapter 兜底）
                if actor_output.beats and not _first_active_scene_first_beat_id:
                    _first_active_scene_first_beat_id = actor_output.beats[0].beat_id

                # [Fallback] 若 scene_start 旁白缺失但上一场景存在 scene_end 旁白，则兜底直连内容 beat
                if actor_output.beats and _prev_scene_end_beat_id and not _had_scene_opening_narrator:
                    self.engine.upsert_edge(
                        rel_type="NEXT_BEAT",
                        from_node=NodeRef(node_type="Beat", primary_key_field="id",
                                          primary_key_value=_prev_scene_end_beat_id),
                        to_node=NodeRef(node_type="Beat", primary_key_field="id",
                                        primary_key_value=actor_output.beats[0].beat_id),
                    )
                    logger.debug("[Fallback] 已创建跨 scene NEXT_BEAT: %s → %s",
                                 _prev_scene_end_beat_id,
                                 actor_output.beats[0].beat_id)

                # [Narrator] 更新本章最后一个 beat ID（初始为最后一个内容 beat，后续可能被 scene_end 覆盖）
                if actor_output.beats:
                    _chapter_trailing_beat_id = actor_output.beats[-1].beat_id

                # beats_text 供 Compressor(Scene) 和 Artist/Musician 共用
                _beats_data = [b.model_dump() for b in actor_output.beats]
                _beats_text = ctx_builder.build_beats_text(_beats_data)
                # Compressor 完成后更新此变量，Artist/Musician 用精炼摘要；否则降级到 Director 意图
                _scene_summary: str = scene.event_summary

                # ==== [Phase 2 / Ablation] 阶段 4.5：Compressor (Scene) ====
                if self.settings.enable_compressor:
                    try:
                        scene_compression = self.compressor.compress_scene(
                            beats_text=_beats_text,
                            scene_background=scene.background,
                            worldview=_wv,
                        )

                        # 将压缩后的摘要写入 scene_summary（不覆盖 Director 的 event_summary）
                        _scene_summary = scene_compression.event_summary
                        self.engine.update_state(
                            NodeRef(
                                node_type="Scene",
                                primary_key_field="id",
                                primary_key_value=scene.scene_id,
                            ),
                            {"scene_summary": _scene_summary},
                        )
                        logger.info(
                            "Compressor(Scene) 完成: %s → '%s'",
                            scene.scene_id,
                            _scene_summary[:50] + "...",
                        )

                        # [Phase 3] 将压缩后的摘要向量化并存入 Neo4j
                        if self._embedder is not None:
                            try:
                                vec = self._embedder.embed_text(
                                    scene_compression.event_summary
                                )
                                self.engine.store_embedding(
                                    "Scene", scene.scene_id, vec,
                                )
                                logger.debug(
                                    "Scene embedding 已存储: %s", scene.scene_id,
                                )
                            except Exception as emb_exc:
                                logger.warning(
                                    "Scene embedding 存储失败 (%s): %s",
                                    scene.scene_id, emb_exc,
                                )

                    except Exception as exc:
                        logger.warning(
                            "Compressor(Scene) 失败 (scene=%s): %s",
                            scene.scene_id, exc,
                        )
                        result.errors.append(
                            f"Compressor(Scene) 失败 (scene={scene.scene_id}): {exc}"
                        )
                else:
                    logger.debug(
                        "Compressor(Scene) 已跳过 (消融模式): %s", scene.scene_id,
                    )

                if text_memory_enabled:
                    scene_memory = (
                        f"Scene {scene.scene_id} ({scene.background}): {_scene_summary}\n"
                        f"Key beats:\n{_beats_text}"
                    )
                    text_memory["recent_events"].append(scene_memory)
                    text_memory["scene_summaries"].append(
                        f"Scene {scene.scene_id}: {_scene_summary}"
                    )
                    logger.debug("TextMemory(Scene) 已追加: %s", scene.scene_id)

                # ==== [NSM] 写入叙事状态快照（在 Compressor 之后，affection_score 已最新）====
                if self.settings.enable_narrative_state and self.settings.enable_state_snapshot:
                    _actor_intent = _captured_intent[0] if _captured_intent else None
                    self._write_narrative_snapshots(_actor_intent, scene.scene_id)

                # 从实际 beats 推断出场角色（Artist / Musician 共用）
                # 过滤旁白等非真实角色名，避免对不存在锚点的虚拟说话者做无意义查询
                _chars_present = list({
                    b.speaker for b in actor_output.beats
                    if b.speaker and b.speaker not in _NARRATOR_NAMES
                })
                _chars_present_str = "、".join(_chars_present) if _chars_present else "（无角色出场，纯旁白场景）"

                # ==== 可选阶段：Artist ====
                if self.artist is None:
                    logger.debug("Artist 已跳过 (enable_artist=False): %s", scene.scene_id)
                else:
                    try:
                        _artist_anchors = (
                            ctx_builder.build_anchor_profiles_for_artist(
                                raw_profiles, _chars_present
                            )
                            if self.settings.enable_anchor else "（未启用锚点机制）"
                        )
                        _artist_profiles = ctx_builder.build_character_profiles_for_artist(
                            raw_profiles, _chars_present
                        )
                        artist_out = self.artist.run(
                            visual_brief=(
                                f"场景 '{scene.scene_id}': "
                                f"背景={scene.background}, "
                                f"出场角色={_chars_present_str}, "
                                f"规划意图={scene.event_summary}, "
                                f"实际摘要={_scene_summary}\n\n"
                                f"【本场景对话与动作】\n{_beats_text}"
                            ),
                            worldview=_wv,
                            character_profiles=_artist_profiles,
                            character_anchors=_artist_anchors,
                        )
                        self._realize_artist(artist_out, scene.scene_id)
                        result.artist_outputs.append(artist_out)
                        logger.info("Artist 生成完成 (scene=%s)", scene.scene_id)
                    except Exception as exc:
                        logger.warning("Artist 生成失败 (scene=%s)", scene.scene_id, exc_info=True)
                        result.errors.append(f"Artist 生成失败 (scene={scene.scene_id}): {exc}")

                # ==== 可选阶段：Musician ====
                if self.musician is None:
                    logger.debug("Musician 已跳过 (enable_musician=False): %s", scene.scene_id)
                else:
                    try:
                        _musician_anchors = (
                            ctx_builder.build_anchor_profiles_for_musician(
                                raw_profiles, _chars_present
                            )
                            if self.settings.enable_anchor else "（未启用锚点机制）"
                        )
                        _musician_profiles = ctx_builder.build_character_profiles_for_musician(
                            raw_profiles, _chars_present
                        )
                        musician_out = self.musician.run(
                            audio_brief=(
                                f"场景 '{scene.scene_id}': "
                                f"BGM 风格={scene.bgm or '（未指定，请根据场景氛围自行判断）'}, "
                                f"出场角色={_chars_present_str}, "
                                f"规划意图={scene.event_summary}, "
                                f"实际摘要={_scene_summary}\n\n"
                                f"【本场景对话与动作】\n{_beats_text}"
                            ),
                            worldview=_wv,
                            character_profiles=_musician_profiles,
                            character_anchors=_musician_anchors,
                        )
                        self._realize_musician(musician_out, scene.scene_id)
                        result.musician_outputs.append(musician_out)
                        logger.info("Musician 生成完成 (scene=%s)", scene.scene_id)
                    except Exception as exc:
                        logger.warning("Musician 生成失败 (scene=%s)", scene.scene_id, exc_info=True)
                        result.errors.append(f"Musician 生成失败 (scene={scene.scene_id}): {exc}")

                # [Narrator] scene_end — Actor 和 Compressor 完成后插入
                if (self.narrator
                        and self.settings.enable_scene_transition_beats):
                    _tail_beats = actor_output.beats[-3:]  # 最后 3 个 beat 作为上下文
                    _tail_text = ctx_builder.build_beats_text(
                        [b.model_dump() for b in _tail_beats]
                    )
                    _se_result = self._generate_narrator_beat(
                        role="scene_end",
                        scene_id=scene.scene_id,
                        order=len(actor_output.beats),
                        worldview=_wv,
                        tone=_global_tone,
                        prior_context=_tail_text,
                    )
                    if _se_result:
                        _prev_scene_end_beat_text = _se_result[0].text
                        _prev_scene_end_beat_id = _se_result[1]
                        # 最后一个内容 beat → scene_end 旁白的 NEXT_BEAT 边
                        if actor_output.beats:
                            self.engine.upsert_edge(
                                rel_type="NEXT_BEAT",
                                from_node=NodeRef(node_type="Beat", primary_key_field="id",
                                                  primary_key_value=actor_output.beats[-1].beat_id),
                                to_node=NodeRef(node_type="Beat", primary_key_field="id",
                                                primary_key_value=_se_result[1]),
                            )
                            logger.debug("已创建内容→scene_end NEXT_BEAT: %s → %s",
                                         actor_output.beats[-1].beat_id,
                                         _se_result[1])
                        _chapter_trailing_beat_id = _se_result[1]  # scene_end 覆盖为本章 trailing

                # [Ending Scene] 标记当前场景为结束，但不直接 break 循环，以便处理平行的分支。
                if scene.is_ending:
                    logger.info(
                        "Scene '%s' 是结局场景 (ending_type='%s')，将作为此路径的终点。",
                        scene.scene_id, scene.ending_type,
                    )
                    # # 将后续未处理场景标记为 latent，避免 metrics 误报孤立/空场景
                    # for _remaining in director_output.scenes[_scene_idx + 1:]:
                    #     self.engine.upsert_node("Scene", {
                    #         "id": _remaining.scene_id,
                    #         "branch_status": "latent",
                    #         "is_ending": False,
                    #         "ending_type": "",
                    #     })
                    #     _latent_scene_ids.add(_remaining.scene_id)
                    # break
                # 原本这里的 break 会导致平行的分支被错误跳过并标记为 latent。
                # 现在的逻辑是：每个 Scene 独立判断 _branch_active，循环会继续处理所有 active 的场景。

            # ==== [Phase 2 / Ablation] 阶段 5：Compressor (Chapter) ====
            if self.settings.enable_compressor:
                try:
                    # 从图谱批量获取已压缩的 Scene 摘要（scene_summary 优先，降级到 event_summary）
                    # 只包含 active 场景（排除 latent，它们无 beats，只有 Director 意图摘要）
                    scene_ids_ordered = [
                        sc.scene_id for sc in director_output.scenes
                        if sc.scene_id not in _latent_scene_ids
                    ]
                    all_summaries = self.engine.get_scene_summaries_for_chapter(scene_ids_ordered)
                    scene_summaries = [s for s in all_summaries if s]

                    if scene_summaries:
                        ch_compression = self.compressor.compress_chapter(
                            scene_summaries=scene_summaries,
                            chapter_theme=chapter.summary,
                            worldview=_wv,
                        )

                        # 将压缩后的摘要（含悬念）写回 Neo4j Chapter 节点
                        # 悬念/伏笔追加到 summary 末尾，使 build_story_progress_text
                        # 自动将其传递给下一章 Director，无需额外字段
                        full_summary = ch_compression.summary
                        if ch_compression.unresolved_threads:
                            threads_str = "；".join(ch_compression.unresolved_threads)
                            full_summary += f"\n【未解决悬念】{threads_str}"
                        _chapter_compressed_summary = full_summary  # [Narrator] 供 chapter_end 使用
                        self.engine.update_state(
                            NodeRef(
                                node_type="Chapter",
                                primary_key_field="id",
                                primary_key_value=chapter.chapter_id,
                            ),
                            {"summary": full_summary},
                        )
                        logger.info(
                            "Compressor(Chapter) 完成: %s → '%s'",
                            chapter.chapter_id,
                            full_summary[:50] + "...",
                        )

                        # [Phase 3] 将压缩后的章节摘要向量化并存入 Neo4j
                        if self._embedder is not None:
                            try:
                                vec = self._embedder.embed_text(
                                    ch_compression.summary
                                )
                                self.engine.store_embedding(
                                    "Chapter", chapter.chapter_id, vec,
                                )
                                logger.debug(
                                    "Chapter embedding 已存储: %s", chapter.chapter_id,
                                )
                            except Exception as emb_exc:
                                logger.warning(
                                    "Chapter embedding 存储失败 (%s): %s",
                                    chapter.chapter_id, emb_exc,
                                )

                except Exception as exc:
                    logger.warning(
                        "Compressor(Chapter) 失败 (chapter=%s): %s",
                        chapter.chapter_id, exc,
                    )
                    result.errors.append(
                        f"Compressor(Chapter) 失败 (chapter={chapter.chapter_id}): {exc}"
                    )
            else:
                logger.debug(
                    "Compressor(Chapter) 已跳过 (消融模式): %s", chapter.chapter_id,
                )

            if text_memory_enabled:
                active_scene_summaries = [
                    f"Scene {sc.scene_id}: {sc.event_summary}"
                    for sc in director_output.scenes
                    if sc.scene_id not in _latent_scene_ids
                ]
                chapter_memory_body = _chapter_compressed_summary or "\n".join(active_scene_summaries)
                if chapter_memory_body:
                    text_memory["story_progress"].append(
                        f"Chapter {chapter.chapter_id}: {chapter_memory_body}"
                    )
                    logger.debug("TextMemory(Chapter) 已追加: %s", chapter.chapter_id)

            # [Narrator] chapter_end — Compressor(Chapter) 完成后插入
            if (self.narrator
                    and self.settings.enable_chapter_transition_beats
                    and _last_active_scene_id):
                # 优先使用 Compressor 产出的精炼摘要，降级到 Planner 原始摘要
                _ch_summary_for_narrator = _chapter_compressed_summary or chapter.summary
                _ce_result = self._generate_narrator_beat(
                    role="chapter_end",
                    scene_id=_last_active_scene_id,
                    order=9999,
                    worldview=_wv,
                    tone=_global_tone,
                    prior_context=_ch_summary_for_narrator,
                )
                if _ce_result:
                    _prev_chapter_end_beat_text = _ce_result[0].text
                    _prev_chapter_end_beat_id = _ce_result[1]
                    # 本章 trailing beat → chapter_end 旁白的 NEXT_BEAT 边
                    if _chapter_trailing_beat_id:
                        self.engine.upsert_edge(
                            rel_type="NEXT_BEAT",
                            from_node=NodeRef(node_type="Beat", primary_key_field="id",
                                              primary_key_value=_chapter_trailing_beat_id),
                            to_node=NodeRef(node_type="Beat", primary_key_field="id",
                                            primary_key_value=_ce_result[1]),
                        )
                        logger.debug("已创建 trailing→chapter_end NEXT_BEAT: %s → %s",
                                     _chapter_trailing_beat_id, _ce_result[1])

            if _chapter_trailing_beat_id:
                _prev_chapter_last_content_beat_id = _chapter_trailing_beat_id

            # [Fallback] 若本章 chapter_start 旁白生成失败，补跨 chapter 内容 beat 直连
            if _prev_chapter_last_content_beat_id and _first_active_scene_first_beat_id and not _prev_chapter_end_beat_id:
                self.engine.upsert_edge(
                    rel_type="NEXT_BEAT",
                    from_node=NodeRef(node_type="Beat", primary_key_field="id",
                                      primary_key_value=_prev_chapter_last_content_beat_id),
                    to_node=NodeRef(node_type="Beat", primary_key_field="id",
                                    primary_key_value=_first_active_scene_first_beat_id),
                )
                logger.debug("[Fallback] 已创建跨 chapter NEXT_BEAT: %s → %s",
                             _prev_chapter_last_content_beat_id,
                             _first_active_scene_first_beat_id)

        result.jit_triggered_scene_count = len(self._jit_triggered_scenes)
        result.jit_created_character_count = len(self._jit_created_characters)
        result.jit_character_total_count = len(self._jit_triggered_scenes) + len(self._jit_reuse_scenes)
        # JCIR 分子：JIT 角色在其创建场景之外出现的场景数（真实复用度量）
        result.jit_character_integration_count = len(self._jit_reuse_scenes)
        result.jit_reused_character_count = len(self._jit_reused_characters)
        result.jit_one_scene_only_character_count = sum(
            1
            for scenes in self._jit_character_scene_appearances.values()
            if len(scenes) == 1
        )
        result.jit_new_character_scene_appearance_total = sum(
            len(scenes) for scenes in self._jit_character_scene_appearances.values()
        )
        result.jit_avg_scenes_per_new_character = (
            result.jit_new_character_scene_appearance_total / result.jit_created_character_count
            if result.jit_created_character_count > 0 else 0.0
        )
        result.lookahead_decision_count = len(self._lookahead_events)
        result.lookahead_candidate_count_total = sum(event["candidate_count"] for event in self._lookahead_events)
        result.lookahead_kept_branch_count_total = sum(event["kept_count"] for event in self._lookahead_events)
        result.lookahead_pruned_branch_count_total = sum(event["pruned_count"] for event in self._lookahead_events)
        result.lookahead_selected_score_sum = sum(event["selected_score_total"] for event in self._lookahead_events)
        result.lookahead_pruned_score_sum = sum(event["pruned_score_total"] for event in self._lookahead_events)
        result.lookahead_keep_prune_gap_sum = sum(event["keep_prune_gap"] for event in self._lookahead_events)
        result.lookahead_top1_margin_sum = sum(event["top1_margin"] for event in self._lookahead_events)
        result.lookahead_positive_gap_count = sum(
            1 for event in self._lookahead_events if event["keep_prune_gap"] > 0
        )
        logger.info(
            "[JIT Stats][global] total_jit_new_characters=%d, triggered_scenes=%d, "
            "reuse_scenes=%d, created=%d, total_proposals=%d",
            self._jit_total_new_characters,
            result.jit_triggered_scene_count,
            len(self._jit_reuse_scenes),
            len(self._jit_created_characters),
            result.jit_character_total_count,
        )

        # 区分硬失败（编排流程崩溃）和软失败（PCR 超限但内容仍生成）
        hard_errors = [e for e in result.errors if not e.startswith("Actor Beat 生成失败")]
        if hard_errors:
            result.success = False
            logger.warning("编排完成，但有 %d 个硬错误", len(hard_errors))
        elif result.errors:
            # 软失败：PCR 部分场景超限，内容整体仍可用
            result.success = True
            logger.warning("编排完成，有 %d 个 PCR 软失败（内容仍可用）", len(result.errors))
        else:
            result.success = True
            logger.info("编排完成，所有阶段成功")

        return result

    # ------------------------------------------------------------------
    # Constrain 回调
    # ------------------------------------------------------------------

    def _constrain_planner(self, plan: PlannerOutput, ctx: dict[str, Any]) -> ConstraintResult:
        """Planner 输出约束检查。"""
        violations = []
        suggestions = []

        if not plan.worldview or len(plan.worldview) < 20:
            violations.append("worldview 描述过短（至少 20 字），需详细描述世界背景")
            suggestions.append("worldview 应描述时代、地理、社会结构和氛围，不少于 20 字")

        target_ch = self.settings.target_chapter_count
        if target_ch > 0 and len(plan.chapters) != target_ch:
            violations.append(
                f"章节数量不符：期望 {target_ch} 个，实际 {len(plan.chapters)} 个"
            )
            suggestions.append(f"请严格生成 {target_ch} 个 chapter")

        chapter_ids = [ch.chapter_id for ch in plan.chapters]
        if len(chapter_ids) != len(set(chapter_ids)):
            violations.append("chapter_id 存在重复，每个章节必须有唯一 ID")
            suggestions.append("检查并修正重复的 chapter_id")

        has_main = any(cb.role == "main" for cb in plan.character_briefs)
        if not has_main:
            violations.append("character_briefs 中没有 role='main' 的角色，至少需要一个主角")
            suggestions.append("为其中一个角色设置 role='main'")

        for ch in plan.chapters:
            if not ch.summary:
                violations.append(f"chapter '{ch.chapter_id}' 的 summary 不能为空")

        return ConstraintResult(
            passed=len(violations) == 0,
            violations=violations,
            suggestions=suggestions,
        )

    def _constrain_casting(self, plan: CastingOutput, ctx: dict[str, Any]) -> ConstraintResult:
        """Casting 输出结构约束检查。"""
        violations = []
        suggestions = []

        expected_name = ctx.get("expected_name", "")
        expected_role = ctx.get("expected_role", "")

        if expected_name and plan.name != expected_name:
            violations.append(
                f"角色名称不符：期望 '{expected_name}'，实际 '{plan.name}'"
            )
            suggestions.append(f"name 字段必须与 CharacterBrief 中的名称完全一致，应为 '{expected_name}'")

        valid_roles = {"main", "villain", "side"}
        if plan.role not in valid_roles:
            violations.append(
                f"role 值不合法：'{plan.role}'，合法值为 {valid_roles}"
            )
            suggestions.append(f"role 必须是 {', '.join(sorted(valid_roles))} 之一")

        if expected_role and plan.role != expected_role:
            violations.append(
                f"role 与 CharacterBrief 不符：期望 '{expected_role}'，实际 '{plan.role}'"
            )
            suggestions.append(f"role 应与 Planner 规划保持一致，设为 '{expected_role}'")

        if len(plan.persona) < 10:
            violations.append("persona 描述过短（至少 10 字），需描述角色的核心性格")
            suggestions.append("persona 应用 2-3 句话概括角色的行为模式和价值观")

        return ConstraintResult(
            passed=len(violations) == 0,
            violations=violations,
            suggestions=suggestions,
        )

    def _constrain_director(self, plan: DirectorIntent, ctx: dict[str, Any]) -> ConstraintResult:
        """Director Plan 阶段约束检查（接收 DirectorIntent）。"""
        violations = []
        suggestions = []
        metrics = {
            "constraint_layer": "l1",
        }

        scene_ids = [s.scene_id for s in plan.scenes]
        scene_id_set = set(scene_ids)

        if len(scene_ids) != len(scene_id_set):
            violations.append("scene_id 存在重复，每个场景必须有唯一 ID")
            suggestions.append("检查并修正重复的 scene_id")

        target_sc = self.settings.target_scene_count
        if target_sc > 0 and len(plan.scenes) != target_sc:
            violations.append(
                f"场景数量不符：期望 {target_sc} 个，实际 {len(plan.scenes)} 个"
            )
            suggestions.append(f"请严格生成 {target_sc} 个 scene")

        for t in plan.transitions:
            if t.from_scene_id not in scene_id_set:
                violations.append(
                    f"transition 引用了不存在的 from_scene_id: {t.from_scene_id}"
                )
                suggestions.append(
                    f"from_scene_id '{t.from_scene_id}' 不在当前 scenes 中，请使用已定义的 scene_id"
                )
            if t.to_scene_id not in scene_id_set:
                violations.append(
                    f"transition 引用了不存在的 to_scene_id: {t.to_scene_id}"
                )
                suggestions.append(
                    f"to_scene_id '{t.to_scene_id}' 不在当前 scenes 中，请使用已定义的 scene_id"
                )
            if t.type == "BRANCH" and not t.condition:
                violations.append(
                    f"BRANCH transition ({t.from_scene_id}→{t.to_scene_id}) 缺少 condition"
                )
                suggestions.append("BRANCH 类型必须填写 condition（如 '好感度>=5'）")

        # ---- Layer 1c：condition_predicate 语义合法性校验（包含轻量自愈）----
        _VALID_PRED_FIELDS = {"affection_score", "relationship_stage", "emotional_state", "active_flags", "inventory"}
        _VALID_OPS         = {">=", "<=", "==", "!=", "contains", "not_contains"}
        _VALID_REL_STAGES  = {"陌生人", "普通朋友", "亲密", "恋人", "敌对"}
        _VALID_EMOTIONS    = {"平静", "动摇", "崩溃", "欢欣", "愤怒", "恐惧"}
        _OP_NORMALIZE = {">": ">=", "<": "<="}
        _EMOTION_NORMALIZE = {
            "calm": "平静",
            "curious": "动摇",
            "alert": "动摇",
            "determined": "动摇",
            "happy": "欢欣",
            "angry": "愤怒",
            "fear": "恐惧",
            "afraid": "恐惧",
            "panic": "崩溃",
        }

        _global_id_for_pred = ctx.get("global_id")
        _pred_existing_names: set[str] = set()
        if _global_id_for_pred:
            _pred_profiles = self.engine.get_character_profiles(_global_id_for_pred)
            _pred_existing_names = {p["name"] for p in _pred_profiles}

        for t in plan.transitions:
            if t.type == "BRANCH" and not t.condition_predicate:
                # condition_predicate 缺失：给出改进建议（不强制失败，降低重试率）
                suggestions.append(
                    f"BRANCH ({t.from_scene_id}→{t.to_scene_id}) 建议填写 condition_predicate（结构化谓词），"
                    f"否则 VNGen 无法在运行时评估分支条件"
                )
            elif t.type == "BRANCH" and t.condition_predicate:
                pred = t.condition_predicate

                raw_op = pred.op
                pred.op = _OP_NORMALIZE.get(pred.op, pred.op)
                if raw_op != pred.op:
                    suggestions.append(
                        f"BRANCH ({t.from_scene_id}→{t.to_scene_id}) 运算符 '{raw_op}' 已自动修正为 '{pred.op}'"
                    )

                if pred.field == "emotional_state" and pred.op == "==":
                    raw_val = str(pred.value)
                    norm_val = _EMOTION_NORMALIZE.get(raw_val.lower(), raw_val)
                    if norm_val != raw_val:
                        pred.value = norm_val
                        suggestions.append(
                            f"BRANCH ({t.from_scene_id}→{t.to_scene_id}) emotional_state '{raw_val}' 已自动归一为 '{norm_val}'"
                        )

                if pred.field not in _VALID_PRED_FIELDS:
                    violations.append(
                        f"BRANCH ({t.from_scene_id}→{t.to_scene_id}) condition_predicate.field '{pred.field}' 不合法"
                    )
                    suggestions.append(f"可用 field：{', '.join(sorted(_VALID_PRED_FIELDS))}")
                    logger.info(
                        "[PGCR_CASE][L1] task=director context=invalid_predicate_field from_scene=%s to_scene=%s field=%s op=%s value=%s valid_fields=%s",
                        t.from_scene_id,
                        t.to_scene_id,
                        pred.field,
                        pred.op,
                        pred.value,
                        sorted(_VALID_PRED_FIELDS),
                    )
                if pred.op not in _VALID_OPS:
                    violations.append(
                        f"BRANCH ({t.from_scene_id}→{t.to_scene_id}) condition_predicate.op '{pred.op}' 不合法"
                    )
                    suggestions.append(f"可用 op：{', '.join(sorted(_VALID_OPS))}")
                    logger.info(
                        "[PGCR_CASE][L1] task=director context=invalid_predicate_op from_scene=%s to_scene=%s field=%s op=%s value=%s valid_ops=%s",
                        t.from_scene_id,
                        t.to_scene_id,
                        pred.field,
                        pred.op,
                        pred.value,
                        sorted(_VALID_OPS),
                    )
                if pred.field == "relationship_stage" and pred.op == "==" and str(pred.value) not in _VALID_REL_STAGES:
                    violations.append(
                        f"BRANCH ({t.from_scene_id}→{t.to_scene_id}) relationship_stage 值 '{pred.value}' 不合法"
                    )
                    suggestions.append(f"可用值：{', '.join(_VALID_REL_STAGES)}")
                if pred.field == "emotional_state" and pred.op == "==" and str(pred.value) not in _VALID_EMOTIONS:
                    violations.append(
                        f"BRANCH ({t.from_scene_id}→{t.to_scene_id}) emotional_state 值 '{pred.value}' 不合法"
                    )
                    suggestions.append(f"可用值：{', '.join(_VALID_EMOTIONS)}")
                if pred.character and _pred_existing_names and pred.character not in _pred_existing_names:
                    violations.append(
                        f"BRANCH ({t.from_scene_id}→{t.to_scene_id}) condition_predicate.character '{pred.character}' 不存在"
                    )
                    logger.info(
                        "[PGCR_CASE][L1] task=director context=unknown_predicate_character from_scene=%s to_scene=%s character=%s known_characters=%s",
                        t.from_scene_id,
                        t.to_scene_id,
                        pred.character,
                        sorted(_pred_existing_names),
                    )

        # ---- Layer 1d：结局场景出边校验 ----
        for scene in plan.scenes:
            if scene.is_ending:
                outgoing_next = [
                    t for t in plan.transitions
                    if t.from_scene_id == scene.scene_id and t.type == "NEXT"
                ]
                if outgoing_next:
                    violations.append(
                        f"结局场景 '{scene.scene_id}' (is_ending=true) 不应有 NEXT 出边"
                    )
                    suggestions.append(
                        f"结局场景是故事终点，应删除从 '{scene.scene_id}' 出发的 NEXT transition"
                    )

        if len(plan.scenes) > 1 and not plan.scenes[0].is_ending:
            first_id = scene_ids[0]
            has_outgoing = any(t.from_scene_id == first_id for t in plan.transitions)
            if not has_outgoing:
                violations.append(
                    f"第一个场景 '{first_id}' 没有出发的 transition，无法流转到后续场景"
                )
                suggestions.append(f"为场景 '{first_id}' 添加至少一条 NEXT 或 BRANCH transition")

        # 查图：characters_present 里的角色必须在图数据库中存在
        global_id = ctx.get("global_id")
        profiles: list[dict] = []
        if global_id:
            profiles = self.engine.get_character_profiles(global_id)
            existing_names = {p["name"] for p in profiles}
            for scene in plan.scenes:
                corrected_names = []
                for name in scene.characters_present:
                    if name in existing_names:
                        corrected_names.append(name)
                    else:
                        # [名字简写自愈] 避免仅仅因为名字简写（如"黑暗魔王"）就触发 JIT 选角创建重复角色
                        matched = [n for n in existing_names if name in n or n in name]
                        if len(matched) == 1:
                            logger.debug("[Director 名字自愈] 角色简写 '%s' 已自动修正为全名 '%s'", name, matched[0])
                            corrected_names.append(matched[0])
                        else:
                            logger.info("[Constrain] 发现新角色 '%s'，将在 Realize 阶段触发 JIT 动态选角", name)
                            corrected_names.append(name)
                scene.characters_present = corrected_names

        # ---- Layer 2：语义一致性校验（仅 Layer 1 无违规且开启 Judge 时触发）----
        if not violations and global_id and self.settings.enable_constrain_judge:
            metrics["constraint_layer"] = "l2"
            try:
                macro_ctx = self.engine.get_macro_context(global_id)
                gprops = macro_ctx.get("global_props", {})
                judge_result = self.judge.judge_director_intent(
                    intent=plan,
                    worldview=gprops.get("worldview", ""),
                    core_rules=gprops.get("core_rules", ""),
                    character_summaries=ctx_builder.build_character_summaries_for_judge(profiles),
                )
                violations.extend(judge_result.violations)
                suggestions.extend(judge_result.suggestions)
                if not judge_result.passed:
                    logger.warning(
                        "[JudgeAgent] director 语义校验未通过（%d 项）",
                        len(judge_result.violations),
                    )
                    logger.info(
                        "[PGCR_CASE][L2] task=director context=semantic_judge_fail violations=%s suggestions=%s",
                        judge_result.violations,
                        judge_result.suggestions,
                    )
            except Exception as exc:
                logger.warning(
                    "[JudgeAgent] director 语义校验已跳过（异常），仅结构校验生效: %s", exc
                )

        return ConstraintResult(
            passed=len(violations) == 0,
            violations=violations,
            suggestions=suggestions,
            metrics=metrics,
        )

    def _constrain_director_step(self, step_intent: Any, ctx: dict[str, Any]) -> ConstraintResult:
        """单步迭代模式下的 Director 约束校验。"""
        from vngen.agents.director_agent import DirectorStepIntent
        plan: DirectorStepIntent = step_intent
        violations = []
        suggestions = []
        metrics = {
            "constraint_layer": "l1",
        }

        force_ending = ctx.get("force_ending", False)

        if force_ending:
            if not plan.scene.is_ending:
                violations.append("已达到生成上限，必须将场景的 is_ending 设为 true")
                suggestions.append("将 is_ending 改为 true，并给出恰当的 ending_type")
            if plan.outgoing_transitions:
                violations.append("已达到生成上限，不允许产生任何 outgoing_transitions")
                suggestions.append("将 outgoing_transitions 设为空列表 []")
        else:
            # 校验 predicates（包含轻量自愈，减少无效重试）
            _VALID_PRED_FIELDS = {"affection_score", "relationship_stage", "emotional_state", "active_flags", "inventory"}
            _VALID_OPS         = {">=", "<=", "==", "!=", "contains", "not_contains"}
            _VALID_REL_STAGES  = {"陌生人", "普通朋友", "亲密", "恋人", "敌对"}
            _VALID_EMOTIONS    = {"平静", "动摇", "崩溃", "欢欣", "愤怒", "恐惧"}
            _OP_NORMALIZE = {">": ">=", "<": "<="}
            _EMOTION_NORMALIZE = {
                "calm": "平静",
                "curious": "动摇",
                "alert": "动摇",
                "determined": "动摇",
                "happy": "欢欣",
                "angry": "愤怒",
                "fear": "恐惧",
                "afraid": "恐惧",
                "panic": "崩溃",
            }

            for t in plan.outgoing_transitions:
                if t.type == "BRANCH" and not t.condition_predicate:
                    suggestions.append(f"BRANCH (→{t.to_scene_id}) 建议填写 condition_predicate")
                elif t.type == "BRANCH" and t.condition_predicate:
                    pred = t.condition_predicate
                    raw_op = pred.op
                    pred.op = _OP_NORMALIZE.get(pred.op, pred.op)
                    if raw_op != pred.op:
                        suggestions.append(f"BRANCH (→{t.to_scene_id}) 运算符 '{raw_op}' 已自动修正为 '{pred.op}'")

                    if pred.field == "emotional_state" and pred.op == "==":
                        raw_val = str(pred.value)
                        norm_val = _EMOTION_NORMALIZE.get(raw_val.lower(), raw_val)
                        if norm_val != raw_val:
                            pred.value = norm_val
                            suggestions.append(f"BRANCH (→{t.to_scene_id}) emotional_state '{raw_val}' 已自动归一为 '{norm_val}'")

                    if pred.field not in _VALID_PRED_FIELDS:
                        violations.append(f"BRANCH condition_predicate.field '{pred.field}' 不合法")
                    if pred.op not in _VALID_OPS:
                        violations.append(f"BRANCH condition_predicate.op '{pred.op}' 不合法")
                    if pred.field == "relationship_stage" and pred.op == "==" and str(pred.value) not in _VALID_REL_STAGES:
                        violations.append(f"relationship_stage 值 '{pred.value}' 不合法")
                    if pred.field == "emotional_state" and pred.op == "==" and str(pred.value) not in _VALID_EMOTIONS:
                        violations.append(f"emotional_state 值 '{pred.value}' 不合法")

        # 查图：检测是否有新角色
        global_id = ctx.get("global_id")
        if global_id:
            profiles = self.engine.get_character_profiles(global_id)
            existing_names = {p["name"] for p in profiles}
            corrected_names = []
            for name in plan.scene.characters_present:
                if name in existing_names:
                    corrected_names.append(name)
                else:
                    # [名字简写自愈] 避免仅仅因为名字简写（如"黑暗魔王"）就触发 JIT 选角创建重复角色
                    matched = [n for n in existing_names if name in n or n in name]
                    if len(matched) == 1:
                        logger.debug("[Director 名字自愈] 角色简写 '%s' 已自动修正为全名 '%s'", name, matched[0])
                        corrected_names.append(matched[0])
                    else:
                        logger.info("[Constrain] 发现新角色 '%s'，将在 Realize 阶段触发 JIT 动态选角", name)
                        corrected_names.append(name)
            plan.scene.characters_present = corrected_names

        return ConstraintResult(
            passed=len(violations) == 0,
            violations=violations,
            suggestions=suggestions,
            metrics=metrics,
        )

    def _constrain_actor(self, plan: ActorIntent, ctx: dict[str, Any]) -> ConstraintResult:
        """Actor Plan 阶段约束检查（接收 ActorIntent）。"""
        violations = []
        suggestions = []
        metrics = {
            "constraint_layer": "l1b" if self.settings.enable_constrain_state_path else "l1",
            "state_transition_checks": 0,
            "state_transition_matches": 0,
            "state_transition_mismatches": 0,
        }

        character_names: list[str] = ctx.get("character_names", [])

        beat_ids = [b.beat_id for b in plan.beats]
        if len(beat_ids) != len(set(beat_ids)):
            violations.append("beat_id 存在重复，每个 beat 必须有唯一 ID")
            suggestions.append("检查并修正重复的 beat_id")

        target_bt = self.settings.target_beat_count
        if ctx.get("iterative_step"):
            # 迭代模式：每步严格只能有 1 个 beat 意图，违规触发 PCR 重试
            if len(plan.beats) != 1:
                violations.append(
                    f"迭代模式每步必须生成 1 个 beat 意图，实际生成了 {len(plan.beats)} 个"
                )
                suggestions.append("请只生成 1 个 beat 意图（不要一次性生成多个）")
        elif target_bt > 0 and len(plan.beats) != target_bt:
            # 批量模式：beat 数量必须等于 target_beat_count
            violations.append(
                f"Beat 数量不符：期望 {target_bt} 个，实际 {len(plan.beats)} 个"
            )
            suggestions.append(f"请严格生成 {target_bt} 个 beat")

        for b in plan.beats:
            if character_names and b.speaker not in character_names:
                # [名字简写自愈] 如果大模型简写了名字，且能唯一匹配到一个全名，自动纠正
                matched = [name for name in character_names if b.speaker in name or name in b.speaker]
                if len(matched) == 1:
                    logger.debug("[Actor 名字自愈] 角色名 '%s' 已自动修正为 '%s'", b.speaker, matched[0])
                    b.speaker = matched[0]
                else:
                    violations.append(
                        f"beat '{b.beat_id}' 的 speaker '{b.speaker}' 不在角色人设卡中"
                    )
                    suggestions.append(
                        f"speaker 必须是以下之一：{', '.join(character_names)}"
                    )

        global_id = ctx.get("global_id")
        act_profiles: list[dict] = []

        # ---- Layer 1a：字段级校验（inventory remove 合法性）----
        if (global_id
                and self.settings.enable_narrative_state
                and self.settings.enable_constrain_field):
            act_profiles = self.engine.get_character_profiles(global_id)
            live_inventory = {
                p["name"]: list(p.get("inventory") or []) for p in act_profiles
            }
            for b in plan.beats:
                for change in b.expected_state_changes:
                    if change.startswith("inventory-"):
                        item = change[len("inventory-"):]
                        inv = live_inventory.get(b.speaker, [])
                        if item not in inv:
                            violations.append(
                                f"beat '{b.beat_id}' 的 speaker '{b.speaker}' "
                                f"试图移除 '{item}'，但当前 inventory 为 {inv}"
                            )
                            suggestions.append(
                                f"角色 '{b.speaker}' 当前 inventory: {inv}，只能移除已有物品"
                            )
                        else:
                            inv.remove(item)
                    elif change.startswith("inventory+"):
                        item = change[len("inventory+"):]
                        inv = live_inventory.setdefault(b.speaker, [])
                        inv.append(item)
        elif global_id and not act_profiles:
            # 即使 Layer 1a 关闭，也要加载 profiles 供后续 Layer 2 使用
            act_profiles = self.engine.get_character_profiles(global_id)

        # ---- Layer 1b：路径级状态迁移校验 ----
        if (global_id
                and self.settings.enable_narrative_state
                and self.settings.enable_constrain_state_path):
            # 预先批量获取所有涉及角色的当前 NarrativeState，避免循环内逐条查询 Neo4j
            _ns_chars = {
                t.character_name
                for b in plan.beats
                for t in b.state_transitions
            }
            _ns_cache: dict[str, dict] = {
                name: self.engine.get_current_narrative_state(name, global_id)
                for name in _ns_chars
            }
            for b in plan.beats:
                for t in b.state_transitions:
                    metrics["state_transition_checks"] += 1
                    current_ns = _ns_cache.setdefault(t.character_name, {})
                    if t.field == "active_flags":
                        try:
                            def _parse_list(val):
                                if isinstance(val, list): return val
                                if not val or str(val).strip() == "": return []
                                try:
                                    res = json.loads(str(val))
                                    return res if isinstance(res, list) else []
                                except Exception:
                                    return []
                                
                            _from_list = _parse_list(t.from_value)
                            expected_flags = set(_from_list)
                            actual_flags = set(current_ns.get("active_flags") or [])
                            
                            if expected_flags != actual_flags:
                                metrics["state_transition_mismatches"] += 1
                                # [状态幻觉自愈]：与其阻断并消耗重试次数，不如静默修正前置状态，
                                # 让后续的 Realize 阶段能拿着正确的前置状态去推导增量
                                logger.debug("[Actor 状态修正] 角色 '%s' active_flags 前置状态错误，已自动修正", t.character_name)
                                t.from_value = list(actual_flags)
                            else:
                                metrics["state_transition_matches"] += 1
                            
                            _to_list = _parse_list(t.to_value)
                            current_ns["active_flags"] = _to_list
                        except Exception as e:
                            logger.debug("[Actor 状态修正] active_flags 解析失败跳过: %s", e)
                            pass
                    else:
                        actual_val = current_ns.get(t.field, "")
                        if str(actual_val) != str(t.from_value):
                            metrics["state_transition_mismatches"] += 1
                            # [状态幻觉自愈]：静默修正非集合类的标量状态
                            original_from = t.from_value
                            original_to = t.to_value
                            logger.debug("[Actor 状态修正] 角色 '%s' 的 %s 前置状态错误，自动从 '%s' 修正为 '%s'",
                                         t.character_name, t.field, t.from_value, actual_val)

                            # 如果是数值型状态（如好感度），需要同步修正 to_value 以保持增量(delta)不变
                            try:
                                _from_num = float(t.from_value) if str(t.from_value).strip() else 0.0
                                _to_num = float(t.to_value) if str(t.to_value).strip() else 0.0
                                _actual_num = float(actual_val) if str(actual_val).strip() else 0.0
                                delta = _to_num - _from_num

                                if _from_num.is_integer() and _to_num.is_integer() and _actual_num.is_integer():
                                    t.to_value = str(int(_actual_num + delta))
                                else:
                                    t.to_value = str(_actual_num + delta)
                                logger.debug("  => 维持数值增量(%s)，将 to_value 同步修正为 '%s'", delta, t.to_value)
                            except ValueError:
                                pass # 非数值类型（如 emotional_state），保持原目标状态即可
                            logger.info(
                                "[PGCR_CASE][L1B] task=actor context=state_path_mismatch character=%s field=%s graph_current=%s planned_from=%s planned_to=%s corrected_from=%s corrected_to=%s scene_summary=%s",
                                t.character_name,
                                t.field,
                                actual_val,
                                original_from,
                                original_to,
                                actual_val,
                                t.to_value,
                                ctx.get("scene_summary", ""),
                            )

                            t.from_value = str(actual_val)
                        else:
                            metrics["state_transition_matches"] += 1
                        current_ns[t.field] = t.to_value

        # ---- Layer 2：语义一致性校验（仅 Layer 1 无违规时触发）----
        if (not violations
                and global_id
                and self.settings.enable_constrain_judge):
            # 不覆盖 constraint_layer（l1/l1b），改为追加 judge 标记，
            # 避免 L1b 样本全被归入 L2 导致 PCR trace 统计失真。
            metrics["judge_applied"] = True
            metrics["constraint_layer_effective"] = "l2"  # 最高生效层（用于可选分析）

            try:
                macro_ctx = self.engine.get_macro_context(global_id)
                gprops = macro_ctx.get("global_props", {})
                judge_result = self.judge.judge_actor_intent(
                    intent=plan,
                    worldview=gprops.get("worldview", ""),
                    core_rules=gprops.get("core_rules", ""),
                    character_summaries=ctx_builder.build_character_summaries_for_judge(act_profiles),
                    scene_summary=ctx.get("scene_summary", ""),
                    recent_events=ctx.get("recent_events", ""),
                )
                violations.extend(judge_result.violations)
                suggestions.extend(judge_result.suggestions)
                if not judge_result.passed:
                    logger.warning(
                        "[JudgeAgent] actor 语义校验未通过（%d 项）",
                        len(judge_result.violations),
                    )
                    logger.info(
                        "[PGCR_CASE][L2] task=actor context=semantic_judge_fail scene_summary=%s violations=%s suggestions=%s",
                        ctx.get("scene_summary", ""),
                        judge_result.violations,
                        judge_result.suggestions,
                    )
            except Exception as exc:
                logger.warning(
                    "[JudgeAgent] actor 语义校验已跳过（异常），仅结构校验生效: %s", exc
                )

        return ConstraintResult(
            passed=len(violations) == 0,
            violations=violations,
            suggestions=suggestions,
            metrics=metrics,
        )

    # ------------------------------------------------------------------
    # Realize 回调
    # ------------------------------------------------------------------

    def _realize_planner(self, plan: PlannerOutput) -> PlannerOutput:
        """将 Planner 输出写入图谱（含世界观字段）。"""
        self.engine.upsert_node("Global", {
            "id": plan.global_id,
            "theme": plan.theme,
            "goal": plan.goal,
            "worldview": plan.worldview,
            "core_rules": plan.core_rules,
            "tone": plan.tone,
        })
        logger.info("已创建 Global 节点: %s（含世界观）", plan.global_id)

        last_ch_id = None
        for ch in plan.chapters:
            self.engine.upsert_node("Chapter", {
                "id": ch.chapter_id,
                "summary": ch.summary,
            })
            self.engine.upsert_edge(
                rel_type="HAS_CHAPTER",
                from_node=NodeRef(node_type="Global", primary_key_field="id", primary_key_value=plan.global_id),
                to_node=NodeRef(node_type="Chapter", primary_key_field="id", primary_key_value=ch.chapter_id),
            )
            logger.info("已创建 Chapter 节点: %s", ch.chapter_id)
            
            if last_ch_id:
                self.engine.upsert_edge(
                    rel_type="NEXT_CHAPTER",
                    from_node=NodeRef(node_type="Chapter", primary_key_field="id", primary_key_value=last_ch_id),
                    to_node=NodeRef(node_type="Chapter", primary_key_field="id", primary_key_value=ch.chapter_id),
                )
                logger.info("已创建 NEXT_CHAPTER 关系: %s → %s", last_ch_id, ch.chapter_id)
            last_ch_id = ch.chapter_id

        return plan

    def _realize_casting(self, casting: CastingOutput, global_id: str) -> CastingOutput:
        """将 Casting 输出写入图谱：创建 Character 节点 + HAS_CHARACTER 关系。

        如果 enable_anchor=True 且 appearance_anchor 非空，
        则通过 image_api_provider 生成锚点参考图（mock 模式返回占位 URL），
        并将 URL 写入 Character 节点的 appearance_anchor_image_url 字段。
        """
        # 生成锚点参考图 URL（仅当锚点文本存在时）
        image_url = ""
        if self.settings.enable_anchor and casting.appearance_anchor:
            try:
                image_url = self._img_provider.generate(
                    prompt=casting.appearance_anchor,
                    name=casting.name,
                )
                logger.info(
                    "已生成锚点参考图 URL: %s → %s", casting.name, image_url
                )
            except Exception as exc:
                logger.warning("锚点图生成失败 (%s): %s，使用空 URL", casting.name, exc)

        casting.name = casting.name.strip()
        self.engine.upsert_node("Character", {
            "name": casting.name,
            "role": casting.role,
            "persona": casting.persona,
            "backstory": casting.backstory,
            "strengths": casting.strengths,
            "flaws": casting.flaws,
            "distinctive_behavior": casting.distinctive_behavior,
            "appearance_prompt": casting.appearance_prompt,
            "voice_prompt": casting.voice_prompt,
            "appearance_anchor": casting.appearance_anchor,
            "appearance_anchor_image_url": image_url,
            "voice_anchor": casting.voice_anchor,
            "affection_score": 0,
            "inventory": [],
        })
        self.engine.upsert_edge(
            rel_type="HAS_CHARACTER",
            from_node=NodeRef(node_type="Global", primary_key_field="id", primary_key_value=global_id),
            to_node=NodeRef(node_type="Character", primary_key_field="name", primary_key_value=casting.name),
        )
        logger.info("已创建 Character 节点: %s (role=%s)", casting.name, casting.role)
        return casting

    def _realize_director_intent(
        self,
        intent: DirectorIntent,
        chapter_id: str,
        chapter_summary: str,
        world_state: str,
        worldview: str,
        global_id: str,
        chapter_scene_count: int | None = None,
        existing_names: set[str] | None = None,
    ) -> DirectorOutput:
        """Realize 阶段：调用 director.realize() 展开意图，再写入图谱（含 APPEARS_IN）。"""
        plan = self.director.realize(intent, chapter_summary, world_state, worldview=worldview)
        self._realize_director(plan, chapter_id)

        # 准备 JIT 选角；无图读取模式下复用上游传入的静态角色集合。
        existing_names = {name.strip() for name in (existing_names or set()) if name and name.strip()}
        if not existing_names and self.settings.enable_graph_reads:
            profiles = self.engine.get_character_profiles(global_id)
            existing_names = {p["name"].strip() for p in profiles}

        chapter_jit_state = {
            "jit_new_count": 0,
            "jit_injected_count": 0,
            "skipped_cooldown": 0,
            "skipped_max": 0,
            "last_injected_scene": -10**9,
        }

        # 建立 APPEARS_IN 关系（Character → Scene），来源于 Plan 阶段的 characters_present
        intent_by_id = {s.scene_id: s for s in intent.scenes}
        chapter_total_scenes = chapter_scene_count or len(plan.scenes)
        for scene_idx, scene in enumerate(plan.scenes, start=1):
            scene_intent = intent_by_id.get(scene.scene_id)
            if scene_intent is None:
                continue

            boosted_characters = self._maybe_boost_scene_characters(
                scene_characters=scene_intent.characters_present,
                chapter_id=chapter_id,
                scene_seq=scene_idx,
                existing_names=existing_names,
                chapter_jit_state=chapter_jit_state,
            )
            scene_intent.characters_present = boosted_characters

            final_characters = []
            for char_name in scene_intent.characters_present:
                char_name = char_name.strip()
                if not char_name:
                    continue
                if char_name not in existing_names:
                    # [JIT Constraint] Attempt to reuse an existing JIT character
                    matched = None
                    if self.settings.enable_jit_casting and self._jit_created_characters:
                        matched = self.casting.match_existing_npc(char_name, scene_intent.narrative_goal, list(self._jit_created_characters))
                    
                    if matched:
                        logger.info("[JIT Constraint] Replaced new character '%s' with existing JIT character '%s'", char_name, matched)
                        char_name = matched
                        self._jit_reused_count += 1
                    else:
                        if self.settings.enable_jit_casting:
                            self._jit_triggered_scenes.add(scene.scene_id)
                            logger.info("[JIT Casting] 为新角色 '%s' 动态生成人设", char_name)
                            npc_casting = self.casting.cast_npc(char_name, scene_intent.narrative_goal, worldview)
                            npc_casting.name = char_name
                            self._realize_casting(npc_casting, global_id)
                            existing_names.add(char_name)
                            self._jit_created_characters.add(char_name)
                            chapter_jit_state["jit_new_count"] += 1
                            self._jit_total_new_characters += 1
                            # 记录本章新增的 JIT 角色名，供后续 Director 步骤提示复用
                            chapter_jit_names: list[str] = chapter_jit_state.setdefault("jit_char_names", [])
                            if char_name not in chapter_jit_names:
                                chapter_jit_names.append(char_name)
                            self._jit_character_creation_scene[char_name] = scene.scene_id
                            # 记录创建场景，避免将创建场景本身计为复用
                            self._jit_creation_scenes.add(scene.scene_id)
                        else:
                            logger.info("[JIT Disabled] 跳过未知角色 '%s' 的动态选角", char_name)
                            continue

                if char_name not in final_characters:
                    final_characters.append(char_name)
                    # [JCIR] 若该角色是 JIT 创建的、且当前场景不是其创建场景，记为复用
                    if (
                        char_name in self._jit_created_characters
                        and scene.scene_id not in self._jit_creation_scenes
                    ):
                        self._jit_reuse_scenes.add(scene.scene_id)
                    
                self.engine.upsert_edge(
                    rel_type="APPEARS_IN",
                    from_node=NodeRef(node_type="Character", primary_key_field="name", primary_key_value=char_name),
                    to_node=NodeRef(node_type="Scene", primary_key_field="id", primary_key_value=scene.scene_id),
                )
                self._record_jit_character_appearance(char_name, scene.scene_id)
                logger.debug("已创建 APPEARS_IN: %s → %s", char_name, scene.scene_id)
            scene_intent.characters_present = final_characters

        logger.info(
            "[JIT Stats][chapter=%s] scenes=%d, jit_new_char_count=%d, jit_injected_count=%d, skipped_cooldown=%d, skipped_max=%d",
            chapter_id,
            chapter_total_scenes,
            chapter_jit_state["jit_new_count"],
            chapter_jit_state["jit_injected_count"],
            chapter_jit_state["skipped_cooldown"],
            chapter_jit_state["skipped_max"],
        )

        return plan

    def _realize_director(self, plan: DirectorOutput, chapter_id: str) -> DirectorOutput:
        """将 Director 输出写入图谱。"""
        for scene in plan.scenes:
            self.engine.upsert_node("Scene", {
                "id": scene.scene_id,
                "background": scene.background,
                "bgm": scene.bgm,
                "event_summary": scene.event_summary,
                "branch_status": "active",  # 显式重置，确保每次 Director realize 时状态干净
                "is_ending":   scene.is_ending,
                "ending_type": scene.ending_type,
            })
            self.engine.upsert_edge(
                rel_type="HAS_SCENE",
                from_node=NodeRef(node_type="Chapter", primary_key_field="id", primary_key_value=chapter_id),
                to_node=NodeRef(node_type="Scene", primary_key_field="id", primary_key_value=scene.scene_id),
            )
            logger.info("已创建 Scene 节点: %s", scene.scene_id)

        for t in plan.transitions:
            if t.type == "NEXT":
                self.engine.upsert_edge(
                    rel_type="NEXT",
                    from_node=NodeRef(node_type="Scene", primary_key_field="id", primary_key_value=t.from_scene_id),
                    to_node=NodeRef(node_type="Scene", primary_key_field="id", primary_key_value=t.to_scene_id),
                )
            elif t.type == "BRANCH":
                pred = t.condition_predicate
                self.engine.upsert_edge(
                    rel_type="BRANCH",
                    from_node=NodeRef(node_type="Scene", primary_key_field="id", primary_key_value=t.from_scene_id),
                    to_node=NodeRef(node_type="Scene", primary_key_field="id", primary_key_value=t.to_scene_id),
                    properties={
                        "condition":           t.condition or "",
                        "condition_field":     pred.field         if pred else "",
                        "condition_op":        pred.op            if pred else "",
                        "condition_value":     str(pred.value)    if pred else "",
                        "condition_character": pred.character     if pred else "",
                    },
                )
            logger.info("已创建 %s 关系: %s → %s", t.type, t.from_scene_id, t.to_scene_id)

        return plan

    def _realize_director_step(
        self,
        step_intent: Any,
        chapter_summary: str,
        world_state: str,
        worldview: str,
        global_id: str,
        chapter_id: str = "",
        scene_seq: int = 0,
        chapter_jit_state: dict[str, int] | None = None,
        existing_names: set[str] | None = None,
    ) -> Any:
        """
        单步模式的 Realize 阶段：将 DirectorStepIntent 展开为 ScenePlan 并返回 DirectorStepOutput。
        此方法负责写入 APPEARS_IN 边，而 Scene 节点和流转关系由外层循环完成后批量写入。
        """
        from vngen.agents.director_agent import DirectorStepIntent, DirectorStepOutput, DirectorIntent
        intent: DirectorStepIntent = step_intent
        
        # 伪造成 DirectorIntent 喂给 realize
        fake_intent = DirectorIntent(scenes=[intent.scene], transitions=[])
        plan = self.director.realize(fake_intent, chapter_summary, world_state, worldview=worldview)
        
        realized_scene = plan.scenes[0]

        # 准备 JIT 选角；无图读取模式下复用上游传入的静态角色集合。
        existing_names = {name.strip() for name in (existing_names or set()) if name and name.strip()}
        if not existing_names and self.settings.enable_graph_reads:
            profiles = self.engine.get_character_profiles(global_id)
            existing_names = {p["name"].strip() for p in profiles}

        jit_state = chapter_jit_state if chapter_jit_state is not None else {
            "jit_new_count": 0,
            "jit_injected_count": 0,
            "skipped_cooldown": 0,
            "skipped_max": 0,
            "last_injected_scene": -10**9,
        }

        boosted_characters = self._maybe_boost_scene_characters(
            scene_characters=intent.scene.characters_present,
            chapter_id=chapter_id or "chapter",
            scene_seq=scene_seq,
            existing_names=existing_names,
            chapter_jit_state=jit_state,
        )
        intent.scene.characters_present = boosted_characters

        # 建立 APPEARS_IN 关系（Character → Scene）
        final_characters = []
        for char_name in intent.scene.characters_present:
            char_name = char_name.strip()
            if not char_name:
                continue
            if char_name not in existing_names:
                # [JIT Constraint] Attempt to reuse an existing JIT character
                matched = None
                if self.settings.enable_jit_casting and self._jit_created_characters:
                    matched = self.casting.match_existing_npc(char_name, intent.scene.narrative_goal, list(self._jit_created_characters))
                
                if matched:
                    logger.info("[JIT Constraint] Replaced new character '%s' with existing JIT character '%s'", char_name, matched)
                    char_name = matched
                    self._jit_reused_count += 1
                else:
                    if self.settings.enable_jit_casting:
                        self._jit_triggered_scenes.add(realized_scene.scene_id)
                        logger.info("[JIT Casting] 为新角色 '%s' 动态生成人设", char_name)
                        npc_casting = self.casting.cast_npc(char_name, intent.scene.narrative_goal, worldview)
                        npc_casting.name = char_name
                        self._realize_casting(npc_casting, global_id)
                        existing_names.add(char_name)
                        self._jit_created_characters.add(char_name)
                        jit_state["jit_new_count"] = jit_state.get("jit_new_count", 0) + 1
                        self._jit_total_new_characters += 1
                        # 记录本章新增的 JIT 角色名，供后续 Director 步骤提示复用
                        chapter_jit_names: list[str] = jit_state.setdefault("jit_char_names", [])
                        if char_name not in chapter_jit_names:
                            chapter_jit_names.append(char_name)
                        self._jit_character_creation_scene[char_name] = realized_scene.scene_id
                        # 记录创建场景，避免将创建场景本身计为复用
                        self._jit_creation_scenes.add(realized_scene.scene_id)
                    else:
                        logger.info("[JIT Disabled] 跳过未知角色 '%s' 的动态选角", char_name)
                        continue

            if char_name not in final_characters:
                final_characters.append(char_name)
                # [JCIR] 若该角色是 JIT 创建的、且当前场景不是其创建场景，记为复用
                if (
                    char_name in self._jit_created_characters
                    and realized_scene.scene_id not in self._jit_creation_scenes
                ):
                    self._jit_reuse_scenes.add(realized_scene.scene_id)

            self.engine.upsert_edge(
                rel_type="APPEARS_IN",
                from_node=NodeRef(node_type="Character", primary_key_field="name", primary_key_value=char_name),
                to_node=NodeRef(node_type="Scene", primary_key_field="id", primary_key_value=realized_scene.scene_id),
            )
            self._record_jit_character_appearance(char_name, realized_scene.scene_id)
            logger.debug("已创建单步 APPEARS_IN: %s → %s", char_name, realized_scene.scene_id)
            
        intent.scene.characters_present = final_characters
            
        # 返回 DirectorStepOutput
        return DirectorStepOutput(scene=realized_scene, outgoing_transitions=intent.outgoing_transitions)

    def _realize_actor_intent(
        self,
        intent: ActorIntent,
        scene_id: str,
        scene_summary: str,
        character_state: str,
        worldview: str,
        character_profiles: str,
        recent_events: str,
    ) -> ActorOutput:
        """Realize 阶段：调用 actor.realize() 展开意图，再写入图谱。"""
        plan = self.actor.realize(
            intent,
            scene_summary,
            character_state,
            worldview=worldview,
            character_profiles=character_profiles,
            recent_events=recent_events,
        )
        return self._realize_actor(plan, scene_id)

    def _realize_actor(self, plan: ActorOutput, scene_id: str) -> ActorOutput:
        """将 Actor 输出写入图谱。"""
        last_beat_id = None
        for order, beat in enumerate(plan.beats):
            self.engine.upsert_node("Beat", {
                "id": beat.beat_id,
                "speaker": beat.speaker,
                "text": beat.text,
                "action": beat.action,
                "expression": beat.expression,
                "order": order,
                "beat_role": "content",
            })
            self.engine.upsert_edge(
                rel_type="HAS_BEAT",
                from_node=NodeRef(node_type="Scene", primary_key_field="id", primary_key_value=scene_id),
                to_node=NodeRef(node_type="Beat", primary_key_field="id", primary_key_value=beat.beat_id),
            )
            logger.info("已创建 Beat 节点: %s (order=%d)", beat.beat_id, order)
            
            if last_beat_id:
                self.engine.upsert_edge(
                    rel_type="NEXT_BEAT",
                    from_node=NodeRef(node_type="Beat", primary_key_field="id", primary_key_value=last_beat_id),
                    to_node=NodeRef(node_type="Beat", primary_key_field="id", primary_key_value=beat.beat_id),
                )
                logger.debug("已创建 NEXT_BEAT 关系: %s → %s", last_beat_id, beat.beat_id)
            last_beat_id = beat.beat_id

            for su in beat.state_updates:
                self.engine.upsert_edge(
                    rel_type="UPDATES_STATE",
                    from_node=NodeRef(node_type="Beat", primary_key_field="id", primary_key_value=beat.beat_id),
                    to_node=NodeRef(node_type="Character", primary_key_field="name", primary_key_value=su.character_name),
                    properties={"key": su.key, "op": su.op, "value": str(su.value)},
                )
                logger.info(
                    "已创建 UPDATES_STATE: Beat '%s' → Character '%s' (%s %s %s)",
                    beat.beat_id, su.character_name, su.key, su.op, su.value,
                )
                try:
                    update_result = self.engine.apply_state_update(
                        character_name=su.character_name,
                        key=su.key,
                        op=su.op,
                        value=str(su.value),
                    )
                    if update_result.get("status") == "applied":
                        logger.info(
                            "状态已应用: Character '%s' %s %s %s",
                            su.character_name, su.key, su.op, su.value,
                        )
                    else:
                        logger.info(
                            "状态已跳过: Character '%s' %s %s %s (reason=%s)",
                            su.character_name, su.key, su.op, su.value,
                            update_result.get("reason", "unknown"),
                        )
                except Exception as su_exc:
                    logger.warning(
                        "状态更新失败 (character=%s, key=%s, op=%s, value=%s): %s",
                        su.character_name, su.key, su.op, su.value, su_exc,
                    )

        return plan

    def _realize_artist(self, output: ArtistOutput, scene_id: str) -> None:
        """将 Artist 输出写入 AssetBundle 节点（Scene -[HAS_ASSET_BUNDLE]-> AssetBundle）。"""
        self.engine.upsert_asset_bundle(scene_id=scene_id, artist_output=output.model_dump())

    def _realize_musician(self, output: MusicianOutput, scene_id: str) -> None:
        """将 Musician 输出写入 AssetBundle 节点（幂等合并，与 Artist 共用同一节点）。"""
        self.engine.upsert_asset_bundle(scene_id=scene_id, musician_output=output.model_dump())

    def _generate_narrator_beat(
        self,
        role: str,
        scene_id: str,
        order: int,
        worldview: str,
        tone: str,
        prior_context: str = "",
        upcoming_context: str = "",
    ) -> tuple[NarratorBeat, str] | None:
        """
        调用 NarratorAgent 生成一个旁白 Beat 并写入图谱。

        Args:
            role: beat_role 值（scene_start/scene_end/chapter_start/chapter_end）。
            scene_id: 该旁白 Beat 归属的 Scene 节点 ID。
            order: 在该 Scene 中的排列顺序。
            worldview: 世界观上下文。
            tone: 叙事基调。
            prior_context: 前序内容文本。
            upcoming_context: 后续内容预览文本。

        Returns:
            (NarratorBeat, beat_id) 元组，供调用方保存文本和 ID 做跨边界传递。
            失败时返回 None。
        """
        if self.narrator is None:
            return None
        try:
            narrator_beat = self.narrator.generate_beat(
                role=role,
                worldview=worldview,
                tone=tone,
                prior_context=prior_context,
                upcoming_context=upcoming_context,
            )
            beat_id = f"nb_{role}_{scene_id}"
            self.engine.upsert_node("Beat", {
                "id": beat_id,
                "speaker": "旁白",
                "text": narrator_beat.text,
                "action": "",
                "expression": "neutral",
                "order": order,
                "beat_role": role,
            })
            self.engine.upsert_edge(
                rel_type="HAS_BEAT",
                from_node=NodeRef(
                    node_type="Scene",
                    primary_key_field="id",
                    primary_key_value=scene_id,
                ),
                to_node=NodeRef(
                    node_type="Beat",
                    primary_key_field="id",
                    primary_key_value=beat_id,
                ),
            )
            logger.info("已生成旁白 Beat: %s (%s)", beat_id, role)
            return narrator_beat, beat_id
        except Exception as exc:
            logger.warning(
                "旁白 Beat 生成失败 (role=%s, scene=%s): %s",
                role, scene_id, exc,
            )
            return None

    def _write_narrative_snapshots(
        self, actor_intent: "ActorIntent | None", scene_id: str
    ) -> None:
        """
        场景结束后，聚合本场景所有 beat 的 state_transitions，
        为每个涉及的角色创建 NarrativeState 快照节点。

        接收 ActorIntent（Plan 阶段输出），因为 state_transitions（叙事状态迁移意图）
        存在于 BeatIntent 上；BeatPlan（Realize 阶段输出）只有 state_updates（inventory 更新）。

        逻辑：
        - 遍历所有 beat 的 state_transitions，按角色聚合
        - 每个角色取本场景最后一次迁移的 to_value 作为最终状态
        - active_flags 变化累积（add/remove 来自 to_value 与 from_value 的差集）
        - 调用 engine.create_narrative_state_snapshot() 原子写入
        """
        if actor_intent is None:
            logger.warning("[NSM] actor_intent 为 None，跳过叙事状态快照写入 (scene=%s)", scene_id)
            return

        # 按角色聚合 state_patches
        char_patches: dict[str, dict[str, Any]] = {}
        char_last_beat: dict[str, str] = {}
        char_last_reason: dict[str, str] = {}

        for beat in actor_intent.beats:
            for t in beat.state_transitions:
                name = t.character_name
                if name not in char_patches:
                    char_patches[name] = {"add_flags": [], "remove_flags": []}

                if t.field == "active_flags":
                    try:
                        def _parse_flags(value: Any) -> list[Any]:
                            if isinstance(value, list):
                                return value
                            if not value or str(value).strip() == "":
                                return []
                            parsed = json.loads(str(value))
                            return parsed if isinstance(parsed, list) else []

                        to_flags = _parse_flags(t.to_value)
                        from_flags = _parse_flags(t.from_value)
                        added = [f for f in to_flags if f not in from_flags]
                        removed = [f for f in from_flags if f not in to_flags]
                        char_patches[name]["add_flags"].extend(added)
                        char_patches[name]["remove_flags"].extend(removed)
                    except Exception:
                        pass
                else:
                    char_patches[name][t.field] = t.to_value

                char_last_beat[name] = beat.beat_id
                char_last_reason[name] = t.reason

        for char_name, patch in char_patches.items():
            try:
                self.engine.create_narrative_state_snapshot(
                    character_name=char_name,
                    scene_id=scene_id,
                    state_patch=patch,
                    trigger_beat_id=char_last_beat[char_name],
                    trigger_description=char_last_reason.get(char_name, ""),
                )
            except Exception as exc:
                logger.warning(
                    "[NSM] 角色 '%s' 状态快照写入失败 (scene=%s): %s",
                    char_name, scene_id, exc,
                )
