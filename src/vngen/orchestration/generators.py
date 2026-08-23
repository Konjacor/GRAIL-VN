"""
Beat 生成策略模块 (Generation Strategies)。

实现 Bulk（批量）和 Iterative（迭代）两种 Beat 生成策略，
供 Orchestrator 通过 GENERATION_MODE 配置热插拔。

设计思想：
    - 策略模式 (Strategy Pattern)：将生成逻辑从 Orchestrator 中解耦。
    - BulkBeatGenerator：一次 LLM 调用生成整个 Scene 的所有 Beat（Prompt 软约束）。
    - IterativeBeatGenerator：循环调用 LLM 逐个生成 Beat（硬约束数量）。
    - 降级机制：迭代模式在 target_beat_count=0 时自动降级为批量模式。

使用方式::

    from vngen.orchestration.generators import get_beat_generator

    generator = get_beat_generator("iterative", settings)
    actor_output, captured_intent = generator.generate(
        orchestrator=self,
        scene_id=scene.scene_id,
        scene_summary=_sc_summary,
        char_state=_cs,
        worldview=_wv,
        char_profiles=_cp,
        recent_events=_re,
        narrative_states=_ns_text,
        actor_ctx=_actor_ctx,
        global_id=_global_id,
    )
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vngen.agents.actor_agent import ActorIntent, ActorOutput, BeatPlan
from vngen.agents.director_agent import DirectorOutput, ScenePlan, SceneTransition, DirectorStepIntent, DirectorStepOutput
from vngen.graph import context_builder as ctx_builder
from vngen.orchestration.pcr import run_pcr

if TYPE_CHECKING:
    from vngen.config.settings import Settings
    from vngen.orchestration.orchestrator import Orchestrator

logger = logging.getLogger(__name__)


def _existing_names_from_world_state(world_state: str) -> set[str]:
    try:
        profiles = json.loads(world_state)
    except Exception:
        return set()
    if not isinstance(profiles, list):
        return set()
    return {
        p["name"].strip()
        for p in profiles
        if isinstance(p, dict) and p.get("name") and str(p["name"]).strip()
    }


def _actor_plan_kwargs(
    scene_summary: str,
    char_state: str,
    worldview: str,
    char_profiles: str,
    recent_events: str,
    narrative_states: str,
    constraint_feedback: Any = "",
    generated_history: str = "",
    progress_hint: str = "",
    force_beat_count: int | None = None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "worldview": worldview,
        "character_profiles": char_profiles,
        "recent_events": recent_events,
        "constraint_feedback": constraint_feedback,
    }
    if narrative_states:
        kwargs["narrative_states"] = narrative_states
    if generated_history:
        kwargs["generated_history"] = generated_history
    if progress_hint:
        kwargs["progress_hint"] = progress_hint
    if force_beat_count is not None:
        kwargs["force_beat_count"] = force_beat_count
    return kwargs


# ---------------------------------------------------------------------------
# 输出容器
# ---------------------------------------------------------------------------

@dataclass
class BeatGenerationResult:
    """Beat 生成策略的统一返回值。

    Attributes:
        actor_output: 最终的 ActorOutput（包含所有 Beat）。
        captured_intent: 最后一轮通过约束的 ActorIntent（供 NSM 快照等后续消费）。
        success: 是否成功生成。
    """

    actor_output: ActorOutput | None = None
    captured_intent: ActorIntent | None = None
    success: bool = False


# ---------------------------------------------------------------------------
# 抽象基类
# ---------------------------------------------------------------------------

class BaseBeatGenerator(ABC):
    """Beat 生成策略的抽象基类。"""

    @abstractmethod
    def generate(
        self,
        orchestrator: Orchestrator,
        scene_id: str,
        scene_summary: str,
        char_state: str,
        worldview: str,
        char_profiles: str,
        recent_events: str,
        narrative_states: str,
        actor_ctx: dict[str, Any],
        global_id: str,
    ) -> BeatGenerationResult:
        """生成一个 Scene 下的所有 Beat。

        Args:
            orchestrator: 编排器实例（持有 actor、engine、settings 等引用）。
            scene_id: 当前场景 ID。
            scene_summary: 场景摘要（可能含分支到达条件注入）。
            char_state: 角色当前状态 JSON 字符串。
            worldview: 世界观上下文。
            char_profiles: 在场角色人设卡 JSON 字符串。
            recent_events: 最近几个场景的剧情回顾文本。
            narrative_states: 各角色当前叙事状态文本。
            actor_ctx: PCR 上下文字典（含 character_names 等）。
            global_id: 全局 ID（供约束检查使用）。

        Returns:
            BeatGenerationResult: 包含 ActorOutput 和 ActorIntent。
        """
        ...


# ---------------------------------------------------------------------------
# 批量生成策略（现有行为的封装）
# ---------------------------------------------------------------------------

class BulkBeatGenerator(BaseBeatGenerator):
    """
    批量 Beat 生成：一次 PCR 调用生成整个 Scene 的所有 Beat。

    与原 orchestrator.py 中内联的 Actor PCR 逻辑完全等价。
    """

    def generate(
        self,
        orchestrator: Orchestrator,
        scene_id: str,
        scene_summary: str,
        char_state: str,
        worldview: str,
        char_profiles: str,
        recent_events: str,
        narrative_states: str,
        actor_ctx: dict[str, Any],
        global_id: str,
    ) -> BeatGenerationResult:
        captured_intent: list[ActorIntent] = []

        def _realize(intent: ActorIntent) -> ActorOutput:
            captured_intent.clear()
            captured_intent.append(intent)
            return orchestrator._realize_actor_intent(
                intent,
                scene_id,
                scene_summary,
                char_state,
                worldview,
                char_profiles,
                recent_events,
            )

        if not orchestrator.settings.enable_pgcr:
            intent = orchestrator.actor.plan(
                scene_summary,
                char_state,
                "遵循角色设定和状态约束",
                **_actor_plan_kwargs(
                    scene_summary,
                    char_state,
                    worldview,
                    char_profiles,
                    recent_events,
                    narrative_states,
                ),
            )
            return BeatGenerationResult(
                success=True,
                actor_output=_realize(intent),
                captured_intent=captured_intent[0] if captured_intent else None,
            )

        pcr_act = run_pcr(
            task_name=f"actor_{scene_id}",
            plan_fn=lambda ctx, es=scene_summary, cs=char_state, wv=worldview,
                          cp=char_profiles, re=recent_events, ns=narrative_states:
                orchestrator.actor.plan(
                    es, cs, "遵循角色设定和状态约束",
                    **_actor_plan_kwargs(
                        es,
                        cs,
                        wv,
                        cp,
                        re,
                        ns,
                        constraint_feedback=ctx.get("constraint_feedback", ""),
                    ),
                ),
            constrain_fn=orchestrator._constrain_actor,
            realize_fn=lambda intent, ctx: _realize(intent),
            context={
                "global_id": global_id,
                "scene_summary": scene_summary,
                "recent_events": recent_events,
                **actor_ctx,
            },
            max_retries=orchestrator.settings.pcr_max_retries,
        )

        if not pcr_act.success or pcr_act.output is None:
            return BeatGenerationResult(
                success=False,
                actor_output=None,
                captured_intent=captured_intent[0] if captured_intent else None,
            )

        return BeatGenerationResult(
            success=True,
            actor_output=pcr_act.output,
            captured_intent=captured_intent[0] if captured_intent else None,
        )


# ---------------------------------------------------------------------------
# 迭代生成策略（硬约束循环）
# ---------------------------------------------------------------------------

class IterativeBeatGenerator(BaseBeatGenerator):
    """
    迭代 Beat 生成：循环 target_count 次，每次 PCR 调用仅生成 1 个 Beat。

    通过以下机制保持叙事连贯性：
    1. 进度导航 (progress_hint)：告知 LLM 当前进度和阶段。
    2. 历史上下文 (generated_history)：将已生成的 Beat 作为对话历史注入。
    3. 单步 Constrain：每个 Beat 独立通过约束检查。
    """

    def __init__(self, target_count: int) -> None:
        self.target_count = target_count

    def _build_progress_hint(self, step: int, total: int) -> str:
        """生成进度导航提示文本。"""
        if total == 1:
            return "这是唯一的一个 Beat，请完整呈现整个场景的核心事件。"

        # 使用比例来判断阶段，而不是硬编码步骤号
        ratio = step / (total - 1) if total > 1 else 0.0

        if step == 0:
            return (
                f"进度 1/{total}。这是本场景的第一个 Beat，"
                f"请做好开场铺垫，自然引入场景和角色。"
            )
        elif step == total - 1:
            return (
                f"进度 {step + 1}/{total}。这是本场景的最后一个 Beat，"
                f"请为场景收尾，留下余韵或悬念。"
            )
        elif ratio < 0.4:
            return (
                f"进度 {step + 1}/{total}。当前处于场景前段，"
                f"请继续铺垫和发展角色互动。"
            )
        elif ratio < 0.7:
            return (
                f"进度 {step + 1}/{total}。当前处于场景中段（高潮阶段），"
                f"请推进核心冲突或事件。"
            )
        else:
            return (
                f"进度 {step + 1}/{total}。当前处于场景后段，"
                f"请开始收束情节，为结尾做准备。"
            )

    def _build_history_text(self, accumulated_beats: list[BeatPlan]) -> str:
        """将已生成的 Beat 格式化为历史上下文文本。"""
        if not accumulated_beats:
            return ""
        beat_dicts = [b.model_dump() for b in accumulated_beats]
        return ctx_builder.build_beats_text(beat_dicts)

    def generate(
        self,
        orchestrator: Orchestrator,
        scene_id: str,
        scene_summary: str,
        char_state: str,
        worldview: str,
        char_profiles: str,
        recent_events: str,
        narrative_states: str,
        actor_ctx: dict[str, Any],
        global_id: str,
    ) -> BeatGenerationResult:
        accumulated_beats: list[BeatPlan] = []
        last_intent: ActorIntent | None = None
        # 使用可变容器跨步骤共享计数，确保每个 beat_id 全局唯一
        beat_id_counter = [0]

        for step in range(self.target_count):
            progress_hint = self._build_progress_hint(step, self.target_count)
            history_text = self._build_history_text(accumulated_beats)

            logger.info(
                "[IterativeBeat] 场景 '%s' — 生成 Beat %d/%d",
                scene_id, step + 1, self.target_count,
            )

            # 单步 PCR：plan 要求只生成 1 个 beat
            captured_intent: list[ActorIntent] = []

            def _iter_realize(intent, ctx,
                               _orch=orchestrator, _sid=scene_id,
                               _es=scene_summary, _cs=char_state, _wv=worldview,
                               _cp=char_profiles, _re=recent_events,
                               _cap=captured_intent, _cnt=beat_id_counter):
                """
                拆解 _realize_actor_intent：在 actor.realize() 和 _realize_actor()
                之间插入 beat_id 预命名，防止跨步骤 ID 碰撞导致 Neo4j upsert 合并节点。
                """
                # 1. realize LLM 将意图展开为完整台词
                actor_output = _orch.actor.realize(
                    intent, _es, _cs,
                    worldview=_wv,
                    character_profiles=_cp,
                    recent_events=_re,
                )
                # 2. 预命名 beat_id：使用跨步骤共享计数器确保唯一性
                for beat in actor_output.beats:
                    _cnt[0] += 1
                    beat.beat_id = f"b_{_sid}_{_cnt[0]}"
                # 安全截断：迭代模式每步只允许 1 个 beat，防止 Realize LLM 多生成
                _realized_count = len(actor_output.beats)
                if _realized_count > 1:
                    logger.warning(
                        "[IterativeBeat] Realize 生成了 %d 个 beats，仅保留第 1 个 (scene=%s)",
                        _realized_count, _sid,
                    )
                    actor_output.beats = actor_output.beats[:1]
                    # 回退计数器：命名了 _realized_count 个，只保留 1 个
                    _cnt[0] -= (_realized_count - 1)


                # 3. 将已命名的 beats 写入图谱
                result = _orch._realize_actor(actor_output, _sid)
                # 4. 保存 intent 供外层消费（history_text 构建）
                _cap.clear()
                _cap.append(intent)
                return result

            if not orchestrator.settings.enable_pgcr:
                intent = orchestrator.actor.plan(
                    scene_summary,
                    char_state,
                    "遵循角色设定和状态约束",
                    **_actor_plan_kwargs(
                        scene_summary,
                        char_state,
                        worldview,
                        char_profiles,
                        recent_events,
                        narrative_states,
                        generated_history=history_text,
                        progress_hint=progress_hint,
                        force_beat_count=1,
                    ),
                )
                step_output: ActorOutput = _iter_realize(intent, {})
            else:
                pcr_act = run_pcr(
                    task_name=f"actor_iter_{scene_id}_{step}",
                    plan_fn=lambda ctx, es=scene_summary, cs=char_state, wv=worldview,
                                  cp=char_profiles, re=recent_events, ns=narrative_states,
                                  gh=history_text, ph=progress_hint:
                        orchestrator.actor.plan(
                            es, cs, "遵循角色设定和状态约束",
                            **_actor_plan_kwargs(
                                es,
                                cs,
                                wv,
                                cp,
                                re,
                                ns,
                                constraint_feedback=ctx.get("constraint_feedback", ""),
                                generated_history=gh,
                                progress_hint=ph,
                                force_beat_count=1,
                            ),
                        ),
                    constrain_fn=orchestrator._constrain_actor,
                    realize_fn=_iter_realize,
                    context={
                        "global_id": global_id,
                        "scene_summary": scene_summary,
                        "recent_events": recent_events,
                        "iterative_step": True,
                        **actor_ctx,
                    },
                    max_retries=orchestrator.settings.pcr_max_retries,
                )

                if not pcr_act.success or pcr_act.output is None:
                    logger.warning(
                        "[IterativeBeat] Beat %d/%d 生成失败 (scene=%s)，跳过",
                        step + 1, self.target_count, scene_id,
                    )
                    continue

                step_output = pcr_act.output
            if captured_intent:
                last_intent = captured_intent[0]

            # beat_id 已在 _iter_realize 中预命名并写入图谱，直接累积
            accumulated_beats.extend(step_output.beats)

        if not accumulated_beats:
            return BeatGenerationResult(success=False)

        # 将所有迭代步骤的 beat 合并为一个 ActorOutput
        merged_output = ActorOutput(beats=accumulated_beats)
        return BeatGenerationResult(
            success=True,
            actor_output=merged_output,
            captured_intent=last_intent,
        )


# ---------------------------------------------------------------------------
# 工厂函数
# ---------------------------------------------------------------------------

def get_beat_generator(settings: Settings) -> BaseBeatGenerator:
    """根据 Settings 创建合适的 Beat 生成器。

    降级逻辑：
        - generation_mode="bulk"  → BulkBeatGenerator（一次调用生成所有 beats）
        - generation_mode="iterative" 或 "mcts" 且 target_beat_count > 0
                                  → IterativeBeatGenerator
          （MCTS 在 Scene 层面做蒙特卡洛探索，Beat 层面同样使用逐步迭代策略，
            确保 mcts_full 与 iterative_full 的 beat 生成方式一致，消除消融混杂。）
        - generation_mode="iterative" 或 "mcts" 且 target_beat_count = 0
                                  → 降级为 BulkBeatGenerator

    Args:
        settings: 全局设置对象。

    Returns:
        BaseBeatGenerator 的具体实例。
    """
    if settings.generation_mode in ("iterative", "mcts"):
        target = settings.target_beat_count
        if target > 0:
            logger.info(
                "[GeneratorFactory] 使用 IterativeBeatGenerator "
                "(mode=%s, target_beat_count=%d)", settings.generation_mode, target,
            )
            return IterativeBeatGenerator(target_count=target)
        else:
            logger.warning(
                "[GeneratorFactory] GENERATION_MODE=%s 但 "
                "TARGET_BEAT_COUNT=0，自动降级为 BulkBeatGenerator",
                settings.generation_mode,
            )
            return BulkBeatGenerator()

    logger.info("[GeneratorFactory] 使用 BulkBeatGenerator (mode=%s)", settings.generation_mode)
    return BulkBeatGenerator()


# ===========================================================================
# SCENE GENERATORS
# ===========================================================================

@dataclass
class SceneGenerationResult:
    """Scene 生成策略的统一返回值。"""
    director_output: DirectorOutput | None = None
    success: bool = False

class BaseSceneGenerator(ABC):
    @abstractmethod
    def generate_scenes(
        self,
        orchestrator: Orchestrator,
        chapter_id: str,
        chapter_summary: str,
        world_state: str,
        worldview: str,
        story_progress: str,
        global_id: str,
    ) -> SceneGenerationResult:
        """生成一个 Chapter 下的所有 Scene。"""
        ...

class BulkSceneGenerator(BaseSceneGenerator):
    """批量生成：一次调用生成整章的所有 Scene 和完整流转拓扑。"""
    def generate_scenes(
        self,
        orchestrator: Orchestrator,
        chapter_id: str,
        chapter_summary: str,
        world_state: str,
        worldview: str,
        story_progress: str,
        global_id: str,
    ) -> SceneGenerationResult:
        def _realize(intent: Any) -> DirectorOutput:
            existing_names = _existing_names_from_world_state(world_state)
            return orchestrator._realize_director_intent(
                intent,
                chapter_id,
                chapter_summary,
                world_state,
                worldview,
                global_id,
                chapter_scene_count=len(intent.scenes),
                existing_names=existing_names,
            )

        if not orchestrator.settings.enable_pgcr:
            intent = orchestrator.director.plan(
                chapter_summary,
                world_state,
                worldview=worldview,
                story_progress=story_progress,
            )
            return SceneGenerationResult(success=True, director_output=_realize(intent))

        pcr_dir = run_pcr(
            task_name=f"director_{chapter_id}",
            plan_fn=lambda ctx, s=chapter_summary, w=world_state, wv=worldview, sp=story_progress: orchestrator.director.plan(
                s, w, worldview=wv, story_progress=sp,
                constraint_feedback=ctx.get("constraint_feedback", ""),
            ),
            constrain_fn=orchestrator._constrain_director,
            realize_fn=lambda intent, ctx: _realize(intent),
            context={"global_id": global_id},
            max_retries=orchestrator.settings.pcr_max_retries,
        )

        if not pcr_dir.success or pcr_dir.output is None:
            return SceneGenerationResult(success=False)

        return SceneGenerationResult(success=True, director_output=pcr_dir.output)

class IterativeSceneGenerator(BaseSceneGenerator):
    """迭代生成 (BFS)：逐个探索节点，动态构建故事树。"""
    def __init__(self, target_scene_count: int) -> None:
        self.target_count = target_scene_count

    def generate_scenes(
        self,
        orchestrator: Orchestrator,
        chapter_id: str,
        chapter_summary: str,
        world_state: str,
        worldview: str,
        story_progress: str,
        global_id: str,
    ) -> SceneGenerationResult:

        initial_budget = self.target_count if self.target_count > 0 else 10**9
        pending_queue = [{
            "scene_id": f"s_{chapter_id}_1",
            "arrival_path": "这是本章节的第一个起始场景",
            "remaining_budget": initial_budget,
        }]
        generated_scenes = []
        all_transitions = []
        scene_counter = 1
        failed_scene_ids: set[str] = set()
        chapter_jit_state = {
            "jit_new_count": 0,
            "jit_injected_count": 0,
            "skipped_cooldown": 0,
            "skipped_max": 0,
            "last_injected_scene": -10**9,
        }

        while pending_queue:
            curr_node = pending_queue.pop(0)
            curr_scene_id = curr_node["scene_id"]
            arrival_path = curr_node["arrival_path"]
            remaining_budget = curr_node.get("remaining_budget", 10**9)

            # 路径级预算与全局硬上限：当前节点会消耗 1
            is_global_limit = False
            global_cap = getattr(orchestrator.settings, "max_scenes_per_chapter_hard", 0)
            if global_cap > 0:
                # 已经生成的 + 当前正在处理的(1) + 队列中等待生成的（因为已经被出边决定了，必须被处理）
                total_guaranteed = len(generated_scenes) + 1 + len(pending_queue)
                if total_guaranteed >= global_cap:
                    is_global_limit = True

            is_limit_reached = (remaining_budget <= 1) or is_global_limit

            # 从队列中提取已知的未来节点，提供给 LLM 进行汇合
            known_future_scenes = [q["scene_id"] for q in pending_queue]

            logger.info(
                "[IterativeScene] 章节 '%s' — 生成 Scene '%s' (已生成 %d, path_budget=%s)",
                chapter_id, curr_scene_id, len(generated_scenes),
                ("INF" if remaining_budget >= 10**8 else remaining_budget),
            )

            # 组装已生成的场景历史
            generated_history_str = ""
            for i, s in enumerate(generated_scenes, 1):
                generated_history_str += f"{i}. [{s.scene_id} - {s.background}] {s.event_summary}\n"
            # [JIT 复用提示] 若本章已动态创建角色，提示 Director 在后续场景中考虑其自然复用
            _jit_names_in_chapter: list[str] = chapter_jit_state.get("jit_char_names", [])
            if _jit_names_in_chapter:
                generated_history_str += (
                    f"\n【本章已动态引入的新角色（可在后续场景中合理复用）】\n"
                    + "\n".join(f"- {n}" for n in _jit_names_in_chapter)
                    + "\n"
                )

            def _plan_step(constraint_feedback: Any = "") -> DirectorStepIntent:
                return orchestrator.director.plan_iterative(
                    curr_scene_id=curr_scene_id,
                    arrival_path=arrival_path,
                    world_state=world_state,
                    worldview=worldview,
                    story_progress=story_progress,
                    constraint_feedback=constraint_feedback,
                    force_ending=is_limit_reached,
                    known_future_scenes=known_future_scenes,
                    generated_history=generated_history_str,
                    max_branches=orchestrator.settings.max_branches_per_scene,
                )

            def _realize_step(step_intent: DirectorStepIntent) -> DirectorStepOutput:
                existing_names = _existing_names_from_world_state(world_state)
                return orchestrator._realize_director_step(
                    step_intent,
                    chapter_summary,
                    world_state,
                    worldview,
                    global_id,
                    chapter_id=chapter_id,
                    scene_seq=scene_counter,
                    chapter_jit_state=chapter_jit_state,
                    existing_names=existing_names,
                )

            if not orchestrator.settings.enable_pgcr:
                step_output = _realize_step(_plan_step())
            else:
                pcr_step = run_pcr(
                    task_name=f"director_iter_{curr_scene_id}",
                    plan_fn=lambda ctx: _plan_step(ctx.get("constraint_feedback", "")),
                    constrain_fn=orchestrator._constrain_director_step,
                    realize_fn=lambda step_intent, ctx: _realize_step(step_intent),
                    context={"global_id": global_id, "force_ending": is_limit_reached},
                    max_retries=orchestrator.settings.pcr_max_retries,
                )

                if not pcr_step.success or pcr_step.output is None:
                    logger.warning("[IterativeScene] Scene %s 生成失败", curr_scene_id)
                    failed_scene_ids.add(curr_scene_id)
                    # 即使失败也应该尝试继续生成队列中的其他场景，保证图的连通性
                    continue

                step_output = pcr_step.output
            
            # 为了防止 LLM 忘记分配传入的 scene_id
            step_output.scene.scene_id = curr_scene_id
            generated_scenes.append(step_output.scene)

            # [JIT Casting 状态同步]
            # no-graph 组禁止 generation-time graph read，后续 step 继续沿用静态 world_state。
            if orchestrator.settings.enable_graph_reads:
                raw_profiles = orchestrator.engine.get_character_profiles(global_id)
                world_state = ctx_builder.build_world_state_for_director(raw_profiles)

            for out_t in step_output.outgoing_transitions:
                # 添加流转
                all_transitions.append(SceneTransition(
                    from_scene_id=curr_scene_id,
                    to_scene_id=out_t.to_scene_id,
                    type=out_t.type,
                    condition=out_t.condition,
                    condition_predicate=out_t.condition_predicate,
                ))

                # 判断新节点是否需要入队
                existing_ids = {s.scene_id for s in generated_scenes}
                queued_ids = {q["scene_id"] for q in pending_queue}

                if out_t.to_scene_id not in existing_ids and out_t.to_scene_id not in queued_ids:
                    # 分配一个新的唯一到达描述，并继承路径预算（当前节点已消耗 1）
                    pending_queue.append({
                        "scene_id": out_t.to_scene_id,
                        "arrival_path": f"从 `{curr_scene_id}` 通过 `{out_t.type}` 分支到达。条件: {out_t.condition or '无'}",
                        "remaining_budget": max(0, remaining_budget - 1),
                    })

            scene_counter += 1

        if not generated_scenes:
            return SceneGenerationResult(success=False)

        logger.info(
            "[JIT Stats][chapter=%s][iterative] scenes=%d, jit_new_char_count=%d, jit_injected_count=%d, skipped_cooldown=%d, skipped_max=%d",
            chapter_id,
            len(generated_scenes),
            chapter_jit_state.get("jit_new_count", 0),
            chapter_jit_state.get("jit_injected_count", 0),
            chapter_jit_state.get("skipped_cooldown", 0),
            chapter_jit_state.get("skipped_max", 0),
        )

        existing_scene_ids = {s.scene_id for s in generated_scenes}
        valid_transitions = [
            t for t in all_transitions
            if t.from_scene_id in existing_scene_ids
            and t.to_scene_id in existing_scene_ids
            and t.from_scene_id not in failed_scene_ids
            and t.to_scene_id not in failed_scene_ids
        ]
        unique_transitions: list[SceneTransition] = []
        seen_transition_keys: set[tuple[str, str, str, str, str, str, str]] = set()
        for t in valid_transitions:
            pred = t.condition_predicate
            key = (
                t.from_scene_id,
                t.to_scene_id,
                t.type,
                t.condition or "",
                pred.field if pred else "",
                pred.op if pred else "",
                str(pred.value) if pred else "",
            )
            if key in seen_transition_keys:
                continue
            seen_transition_keys.add(key)
            unique_transitions.append(t)

        final_output = DirectorOutput(scenes=generated_scenes, transitions=unique_transitions)
        orchestrator._realize_director(final_output, chapter_id)

        return SceneGenerationResult(success=True, director_output=final_output)


class MCTSSceneGenerator(BaseSceneGenerator):
    """
    [MCTS] 树状蒙特卡洛生成：带质量剪枝的动态探索。
    当 LLM 提出多个分支时，通过快进推演和打分，只保留 Top-K 高潜力的分支。
    """
    def __init__(self, target_scene_count: int, top_k: int) -> None:
        self.target_count = target_scene_count
        self.top_k = top_k

    def generate_scenes(
        self,
        orchestrator: Orchestrator,
        chapter_id: str,
        chapter_summary: str,
        world_state: str,
        worldview: str,
        story_progress: str,
        global_id: str,
    ) -> SceneGenerationResult:

        initial_budget = self.target_count if self.target_count > 0 else 10**9
        pending_queue = [{
            "scene_id": f"s_{chapter_id}_1",
            "arrival_path": "这是本章节的第一个起始场景",
            "remaining_budget": initial_budget,
        }]
        generated_scenes = []
        all_transitions = []
        scene_counter = 1
        failed_scene_ids: set[str] = set()
        chapter_jit_state = {
            "jit_new_count": 0,
            "jit_injected_count": 0,
            "skipped_cooldown": 0,
            "skipped_max": 0,
            "last_injected_scene": -10**9,
        }

        while pending_queue:
            curr_node = pending_queue.pop(0)
            curr_scene_id = curr_node["scene_id"]
            arrival_path = curr_node["arrival_path"]
            remaining_budget = curr_node.get("remaining_budget", 10**9)

            # 路径级预算与全局硬上限：当前节点会消耗 1
            is_global_limit = False
            global_cap = getattr(orchestrator.settings, "max_scenes_per_chapter_hard", 0)
            if global_cap > 0:
                # 已经生成的 + 当前正在处理的(1) + 队列中等待生成的（因为已经被出边决定了，必须被处理）
                total_guaranteed = len(generated_scenes) + 1 + len(pending_queue)
                if total_guaranteed >= global_cap:
                    is_global_limit = True

            is_limit_reached = (remaining_budget <= 1) or is_global_limit
            known_future_scenes = [q["scene_id"] for q in pending_queue]

            logger.info(
                "[MCTSScene] 章节 '%s' — 生成 Scene '%s' (已生成 %d, path_budget=%s)",
                chapter_id, curr_scene_id, len(generated_scenes),
                ("INF" if remaining_budget >= 10**8 else remaining_budget),
            )

            generated_history_str = ""
            for i, s in enumerate(generated_scenes, 1):
                generated_history_str += f"{i}. [{s.scene_id} - {s.background}] {s.event_summary}\n"
            # [JIT 复用提示] 若本章已动态创建角色，提示 Director 在后续场景中考虑其自然复用
            _jit_names_in_chapter: list[str] = chapter_jit_state.get("jit_char_names", [])
            if _jit_names_in_chapter:
                generated_history_str += (
                    f"\n【本章已动态引入的新角色（可在后续场景中合理复用）】\n"
                    + "\n".join(f"- {n}" for n in _jit_names_in_chapter)
                    + "\n"
                )

            def _mcts_plan_step(ctx, sid, ap, w, wv, sp, limit, known, gh):
                # 1. 生成初稿
                step_intent = orchestrator.director.plan_iterative(
                    curr_scene_id=sid,
                    arrival_path=ap,
                    world_state=w,
                    worldview=wv,
                    story_progress=sp,
                    constraint_feedback=ctx.get("constraint_feedback", ""),
                    force_ending=limit,
                    known_future_scenes=known,
                    generated_history=gh,
                    max_branches=orchestrator.settings.max_branches_per_scene,
                )
                
                # 2. 如果不需要剪枝，直接返回
                branches = step_intent.outgoing_transitions
                if len(branches) <= self.top_k or limit:
                    return step_intent
                    
                logger.info("[MCTS] 触发快进推演，候选分支数: %d，保留 Top-%d", len(branches), self.top_k)
                
                # 3. 快进模拟推演
                simulations = orchestrator.director.simulate_branches(
                    curr_scene_id=sid,
                    arrival_path=ap,
                    world_state=w,
                    worldview=wv,
                    story_progress=sp,
                    branches=branches,
                )
                
                simulations_str = ""
                for sim in simulations:
                    simulations_str += f"【分支: {sim.branch_id}】\n{sim.simulated_ending}\n\n"
                    
                # 4. 裁判打分
                # 从 orchestrator 获取真正的 core_rules
                macro_ctx = orchestrator.engine.get_macro_context(global_id)
                actual_core_rules = macro_ctx.get("global_props", {}).get("core_rules", "遵循基本逻辑和世界观设定")
                
                scores = orchestrator.judge.evaluate_branches(
                    worldview=wv,
                    core_rules=actual_core_rules,
                    scene_summary=step_intent.scene.narrative_goal,
                    simulations_str=simulations_str,
                )
                
                # 5. 排序与截断 (使用 total_score)
                sorted_scores = sorted(scores, key=lambda x: x.total_score, reverse=True)
                top_branch_ids = [s.branch_id for s in sorted_scores[:self.top_k]]
                
                logger.info("[MCTS] 剪枝决策完成 (Top-%d):", self.top_k)
                for s in sorted_scores:
                    status = "✅ [KEEP]" if s.branch_id in top_branch_ids else "❌ [PRUNE]"
                    logger.info(
                        "  %s 分支: %s | 总分: %.1f (一致性:%d 戏剧性:%d 逻辑:%d) | 理由: %s",
                        status, s.branch_id, s.total_score,
                        s.consistency_score, s.drama_score, s.logic_score,
                        s.reasoning
                    )
                orchestrator._record_lookahead_decision(
                    scene_id=sid,
                    candidate_count=len(branches),
                    kept_count=len(top_branch_ids),
                    sorted_scores=sorted_scores,
                    top_branch_ids=top_branch_ids,
                )

                # 覆盖原来的出边
                step_intent.outgoing_transitions = [b for b in branches if b.to_scene_id in top_branch_ids]
                return step_intent

            pcr_step = run_pcr(
                task_name=f"director_mcts_{curr_scene_id}",
                plan_fn=lambda ctx, sid=curr_scene_id, ap=arrival_path, w=world_state, wv=worldview, sp=story_progress, limit=is_limit_reached, known=known_future_scenes, gh=generated_history_str:
                    _mcts_plan_step(ctx, sid, ap, w, wv, sp, limit, known, gh),
                constrain_fn=orchestrator._constrain_director_step,
                realize_fn=lambda step_intent, ctx, s=chapter_summary, w=world_state, wv=worldview, gid=global_id, cs=scene_counter, js=chapter_jit_state:
                    orchestrator._realize_director_step(
                        step_intent,
                        s,
                        w,
                        wv,
                        gid,
                        chapter_id=chapter_id,
                        scene_seq=cs,
                        chapter_jit_state=js,
                        existing_names=_existing_names_from_world_state(w),
                    ),
                context={"global_id": global_id, "force_ending": is_limit_reached},
                max_retries=orchestrator.settings.pcr_max_retries,
            )

            if not pcr_step.success or pcr_step.output is None:
                logger.error("[MCTSScene] 场景 '%s' PCR 生成失败", curr_scene_id)
                failed_scene_ids.add(curr_scene_id)
                continue

            from vngen.agents.director_agent import DirectorStepOutput
            step_output: DirectorStepOutput = pcr_step.output
            
            generated_scenes.append(step_output.scene)
            
            # [JIT Casting 状态同步]
            # no-graph 组禁止 generation-time graph read，后续 step/rollout 继续沿用静态 world_state。
            if orchestrator.settings.enable_graph_reads:
                raw_profiles = orchestrator.engine.get_character_profiles(global_id)
                world_state = ctx_builder.build_world_state_for_director(raw_profiles)
            
            for t in step_output.outgoing_transitions:
                all_transitions.append(SceneTransition(
                    from_scene_id=curr_scene_id,
                    to_scene_id=t.to_scene_id,
                    type=t.type,
                    condition=t.condition,
                    condition_predicate=t.condition_predicate,
                ))
                if t.to_scene_id not in [q["scene_id"] for q in pending_queue] and t.to_scene_id not in [s.scene_id for s in generated_scenes]:
                    cond_str = t.condition if t.condition else "自然过渡"
                    arr_path = f"从 {curr_scene_id} 流转过来，流转类型为 {t.type}，触发条件：{cond_str}。"
                    pending_queue.append({
                        "scene_id": t.to_scene_id,
                        "arrival_path": arr_path,
                        "remaining_budget": max(0, remaining_budget - 1),
                    })

            scene_counter += 1

        if not generated_scenes:
            return SceneGenerationResult(success=False)

        logger.info(
            "[JIT Stats][chapter=%s][mcts] scenes=%d, jit_new_char_count=%d, jit_injected_count=%d, skipped_cooldown=%d, skipped_max=%d",
            chapter_id,
            len(generated_scenes),
            chapter_jit_state.get("jit_new_count", 0),
            chapter_jit_state.get("jit_injected_count", 0),
            chapter_jit_state.get("skipped_cooldown", 0),
            chapter_jit_state.get("skipped_max", 0),
        )

        existing_scene_ids = {s.scene_id for s in generated_scenes}
        valid_transitions = [
            t for t in all_transitions
            if t.from_scene_id in existing_scene_ids
            and t.to_scene_id in existing_scene_ids
            and t.from_scene_id not in failed_scene_ids
            and t.to_scene_id not in failed_scene_ids
        ]
        unique_transitions: list[SceneTransition] = []
        seen_transition_keys: set[tuple[str, str, str, str, str, str, str]] = set()
        for t in valid_transitions:
            pred = t.condition_predicate
            key = (
                t.from_scene_id,
                t.to_scene_id,
                t.type,
                t.condition or "",
                pred.field if pred else "",
                pred.op if pred else "",
                str(pred.value) if pred else "",
            )
            if key in seen_transition_keys:
                continue
            seen_transition_keys.add(key)
            unique_transitions.append(t)

        # [MCTS 后处理] 孤立场景清理：
        # MCTS 剪枝可能导致部分场景生成后无入边（父场景的出边被上层剪枝丢弃）。
        # 过滤掉非起始场景中、在 unique_transitions 里没有任何入边的场景。
        _start_scene_id = generated_scenes[0].scene_id if generated_scenes else None
        _scene_ids_with_incoming: set[str] = {t.to_scene_id for t in unique_transitions}
        _orphan_ids: set[str] = {
            s.scene_id for s in generated_scenes
            if s.scene_id != _start_scene_id
            and s.scene_id not in _scene_ids_with_incoming
        }
        if _orphan_ids:
            logger.warning(
                "[MCTSScene] 检测到 %d 个孤立场景（无入边），已从最终输出中移除: %s",
                len(_orphan_ids), _orphan_ids,
            )
            generated_scenes = [s for s in generated_scenes if s.scene_id not in _orphan_ids]
            unique_transitions = [t for t in unique_transitions if t.to_scene_id not in _orphan_ids]

        final_output = DirectorOutput(scenes=generated_scenes, transitions=unique_transitions)
        orchestrator._realize_director(final_output, chapter_id)

        return SceneGenerationResult(success=True, director_output=final_output)



# ---------------------------------------------------------------------------
# 工厂方法
# ---------------------------------------------------------------------------

def get_scene_generator(settings: Settings) -> BaseSceneGenerator:
    if settings.generation_mode == "iterative":
        target = settings.target_scene_count
        if target > 0:
            logger.info("[GeneratorFactory] 使用 IterativeSceneGenerator (BFS 模式, 每条路径场景预算=%d)", target)
            return IterativeSceneGenerator(target_scene_count=target)
        else:
            logger.warning("[GeneratorFactory] TARGET_SCENE_COUNT=0，Director 降级为 Bulk 模式以防死循环")
            
    elif settings.generation_mode == "mcts":
        target = settings.target_scene_count
        if target > 0:
            logger.info("[GeneratorFactory] 使用 MCTSSceneGenerator (树状蒙特卡洛剪枝模式, 每条路径场景预算=%d)", target)
            return MCTSSceneGenerator(target_scene_count=target, top_k=settings.mcts_top_k)
        else:
            logger.warning("[GeneratorFactory] TARGET_SCENE_COUNT=0，Director 降级为 Bulk 模式以防死循环")
    
    logger.info("[GeneratorFactory] 使用 BulkSceneGenerator")
    return BulkSceneGenerator()
