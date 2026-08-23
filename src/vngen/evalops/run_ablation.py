"""
消融实验批量运行器 (run_ablation.py)。

用于 AIIDE 2026 论文的消融实验，自动化执行多组配置对比。

功能：
    1. 从 JSON 文件加载 Brief 列表
    2. 按消融配置矩阵，依次切换环境变量并运行实验
    3. 将每个 (消融组, Brief) 视为独立任务，提交到全局 ProcessPoolExecutor 调度
    4. 每次运行后收集所有指标（CR, LBR, BCC, STVR, CPR 等）
    5. 支持断点续跑（自动跳过已完成的实验）
    6. 最终输出 CSV + JSON 汇总报告 + 可选 DataFrame

并发模型：
    - 所有 `(ablation_group, brief)` 任务进入同一个全局进程池，由 worker 自由抢占。
    - 不再按 Brief 设置同步屏障，从而避免慢消融组拖慢同 Brief 的快组。
    - 进程隔离保证了 os.environ 环境变量的修改绝对安全，互不干扰。
    - 每组实验拥有独立的 `_experiment_id` 隔离数据，无锁并发写入同一 Neo4j。
    - 实验结束后按 `_experiment_id` 自动清理。

使用方式::

    # 运行全部消融组 × 全部 Brief（默认 8 并发）
    python -m vngen.evalops.run_ablation

    # 只运行指定的消融组
    python -m vngen.evalops.run_ablation --groups baseline mcts_full

    # 指定 Brief 文件
    python -m vngen.evalops.run_ablation --briefs path/to/briefs.json

    # 只运行前 5 个 Brief（快速测试）
    python -m vngen.evalops.run_ablation --limit 5

    # 指定并发数
    python -m vngen.evalops.run_ablation --workers 4
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from vngen.graph.graph_engine import GraphEngine

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 消融实验配置矩阵
# ---------------------------------------------------------------------------

COMMON_EXPERIMENT_ENV: dict[str, str] = {
    # 论文实验默认只评估文本叙事生成，关闭非核心资源生成以减少混杂变量。
    "ENABLE_ARTIST": "false",
    "ENABLE_MUSICIAN": "false",
    "ENABLE_ANCHOR": "false",
    "ENABLE_NARRATOR": "false",
    # 固定支持 seed 参数的 Provider；不支持 seed 的 Provider 会忽略该参数。
    "LLM_SEED": "42",
}

ABLATION_CONFIGS: dict[str, dict[str, str]] = {
    "baseline": {
        "GENERATION_MODE": "bulk",
        "ENABLE_NARRATIVE_STATE": "false",
        "ENABLE_CONSTRAIN_FIELD": "false",
        "ENABLE_CONSTRAIN_STATE_PATH": "false",
        "ENABLE_CONSTRAIN_JUDGE": "false",
        "ENABLE_TEMPORAL_CONTEXT": "false",
        "ENABLE_STORY_PROGRESS": "false",
        "ENABLE_COMPRESSOR": "false",
        "ENABLE_JIT_CASTING": "false",
        "TARGET_SCENE_COUNT": "0",
        "TARGET_BEAT_COUNT": "0",
        "MAX_SCENES_PER_CHAPTER_HARD": "0",
    },
    "iterative_baseline": {
        "GENERATION_MODE": "iterative",
        "ENABLE_NARRATIVE_STATE": "false",
        "ENABLE_CONSTRAIN_FIELD": "false",
        "ENABLE_CONSTRAIN_STATE_PATH": "false",
        "ENABLE_CONSTRAIN_JUDGE": "false",
        "ENABLE_TEMPORAL_CONTEXT": "false",
        "ENABLE_STORY_PROGRESS": "false",
        "ENABLE_COMPRESSOR": "false",
        "ENABLE_JIT_CASTING": "false",
        "TARGET_SCENE_COUNT": "4",
        "TARGET_BEAT_COUNT": "5",
        "MAX_SCENES_PER_CHAPTER_HARD": "7",
    },
    "no_graph_bulk": {
        "GENERATION_MODE": "bulk",
        "ENABLE_PGCR": "false",
        "ENABLE_GRAPH_READS": "false",
        "ENABLE_NARRATIVE_STATE": "false",
        "ENABLE_CONSTRAIN_FIELD": "false",
        "ENABLE_CONSTRAIN_STATE_PATH": "false",
        "ENABLE_CONSTRAIN_JUDGE": "false",
        "ENABLE_TEMPORAL_CONTEXT": "false",
        "ENABLE_STORY_PROGRESS": "false",
        "ENABLE_COMPRESSOR": "false",
        "ENABLE_JIT_CASTING": "false",
        "ENABLE_JIT_CHARACTER_BOOST": "false",
        "TARGET_SCENE_COUNT": "0",
        "TARGET_BEAT_COUNT": "0",
        "MAX_SCENES_PER_CHAPTER_HARD": "0",
    },
    "graph_only_bulk": {
        "GENERATION_MODE": "bulk",
        "ENABLE_PGCR": "false",
        "ENABLE_GRAPH_READS": "true",
        "ENABLE_NARRATIVE_STATE": "false",
        "ENABLE_CONSTRAIN_FIELD": "false",
        "ENABLE_CONSTRAIN_STATE_PATH": "false",
        "ENABLE_CONSTRAIN_JUDGE": "false",
        "ENABLE_TEMPORAL_CONTEXT": "false",
        "ENABLE_STORY_PROGRESS": "false",
        "ENABLE_COMPRESSOR": "false",
        "ENABLE_JIT_CASTING": "false",
        "ENABLE_JIT_CHARACTER_BOOST": "false",
        "TARGET_SCENE_COUNT": "0",
        "TARGET_BEAT_COUNT": "0",
        "MAX_SCENES_PER_CHAPTER_HARD": "0",
    },
    "graph_only_iterative": {
        "GENERATION_MODE": "iterative",
        "ENABLE_PGCR": "false",
        "ENABLE_GRAPH_READS": "true",
        "ENABLE_NARRATIVE_STATE": "false",
        "ENABLE_CONSTRAIN_FIELD": "false",
        "ENABLE_CONSTRAIN_STATE_PATH": "false",
        "ENABLE_CONSTRAIN_JUDGE": "false",
        "ENABLE_TEMPORAL_CONTEXT": "false",
        "ENABLE_STORY_PROGRESS": "false",
        "ENABLE_COMPRESSOR": "false",
        "ENABLE_JIT_CASTING": "false",
        "ENABLE_JIT_CHARACTER_BOOST": "false",
        "TARGET_SCENE_COUNT": "4",
        "TARGET_BEAT_COUNT": "5",
        "MAX_SCENES_PER_CHAPTER_HARD": "7",
    },
    "no_graph_iterative": {
        # 与 graph_only_iterative 保持同一 iterative 预算，
        # 仅关闭 generation-time graph reads 与 PGCR，
        # 用于更干净地拆分 graph substrate 与 generation mode 的影响。
        "GENERATION_MODE": "iterative",
        "ENABLE_PGCR": "false",
        "ENABLE_GRAPH_READS": "false",
        "ENABLE_TEXT_MEMORY": "false",
        "ENABLE_NARRATIVE_STATE": "false",
        "ENABLE_CONSTRAIN_FIELD": "false",
        "ENABLE_CONSTRAIN_STATE_PATH": "false",
        "ENABLE_CONSTRAIN_JUDGE": "false",
        "ENABLE_TEMPORAL_CONTEXT": "false",
        "ENABLE_STORY_PROGRESS": "false",
        "ENABLE_COMPRESSOR": "false",
        "ENABLE_JIT_CASTING": "false",
        "ENABLE_JIT_CHARACTER_BOOST": "false",
        "TARGET_SCENE_COUNT": "4",
        "TARGET_BEAT_COUNT": "5",
        "MAX_SCENES_PER_CHAPTER_HARD": "7",
    },
    "text_memory_iterative": {
        # Controlled baseline: 关闭图读取，改用纯文本 rolling memory。
        "GENERATION_MODE": "iterative",
        "ENABLE_PGCR": "false",
        "ENABLE_GRAPH_READS": "false",
        "ENABLE_TEXT_MEMORY": "true",
        "ENABLE_NARRATIVE_STATE": "false",
        "ENABLE_CONSTRAIN_FIELD": "false",
        "ENABLE_CONSTRAIN_STATE_PATH": "false",
        "ENABLE_CONSTRAIN_JUDGE": "false",
        "ENABLE_TEMPORAL_CONTEXT": "false",
        "ENABLE_STORY_PROGRESS": "false",
        "ENABLE_COMPRESSOR": "false",
        "ENABLE_JIT_CASTING": "false",
        "ENABLE_JIT_CHARACTER_BOOST": "false",
        "TARGET_SCENE_COUNT": "4",
        "TARGET_BEAT_COUNT": "5",
        "MAX_SCENES_PER_CHAPTER_HARD": "7",
    },
    "pcr_only": {
        # 旧版 +PGCR(L1)：在 bulk 模式下启用结构约束 PCR。
        # 保留该组是为了兼容既有结果文件；但它与 pcr_nsm 的对比同时混入了
        # bulk -> iterative 的生成范式切换，因此不适合作为“纯 NSM 增益”证据。
        "GENERATION_MODE": "bulk",
        "ENABLE_NARRATIVE_STATE": "false",
        "ENABLE_CONSTRAIN_FIELD": "true",
        "ENABLE_CONSTRAIN_STATE_PATH": "false",
        "ENABLE_CONSTRAIN_JUDGE": "false",
        "ENABLE_TEMPORAL_CONTEXT": "false",
        "ENABLE_STORY_PROGRESS": "false",
        "ENABLE_COMPRESSOR": "false",
        "ENABLE_JIT_CASTING": "false",
        "TARGET_SCENE_COUNT": "4",
        "TARGET_BEAT_COUNT": "5",
        "MAX_SCENES_PER_CHAPTER_HARD": "0",
    },
    "pcr_only_iterative": {
        # 新版 +PGCR(L1)：保持 iterative 生成范式，只启用 Layer-1 结构约束，
        # 用于与 pcr_nsm / pcr_nsm_judge 形成更干净的分层对比。
        "GENERATION_MODE": "iterative",
        "ENABLE_PGCR": "true",
        "ENABLE_GRAPH_READS": "true",
        "ENABLE_NARRATIVE_STATE": "false",
        "ENABLE_CONSTRAIN_FIELD": "true",
        "ENABLE_CONSTRAIN_STATE_PATH": "false",
        "ENABLE_CONSTRAIN_JUDGE": "false",
        "ENABLE_TEMPORAL_CONTEXT": "false",
        "ENABLE_STORY_PROGRESS": "false",
        "ENABLE_COMPRESSOR": "false",
        "ENABLE_JIT_CASTING": "false",
        "ENABLE_JIT_CHARACTER_BOOST": "false",
        "TARGET_SCENE_COUNT": "4",
        "TARGET_BEAT_COUNT": "5",
        "MAX_SCENES_PER_CHAPTER_HARD": "7",
    },
    "pcr_nsm": {
        "GENERATION_MODE": "iterative",
        "ENABLE_NARRATIVE_STATE": "true",
        "ENABLE_CONSTRAIN_FIELD": "true",
        "ENABLE_CONSTRAIN_STATE_PATH": "true",
        "ENABLE_CONSTRAIN_JUDGE": "false",
        "ENABLE_TEMPORAL_CONTEXT": "false",
        "ENABLE_STORY_PROGRESS": "false",
        "ENABLE_COMPRESSOR": "false",
        "ENABLE_JIT_CASTING": "false",
        "TARGET_SCENE_COUNT": "4",
        "TARGET_BEAT_COUNT": "5",
        "MAX_SCENES_PER_CHAPTER_HARD": "7",
    },
    "pcr_nsm_judge": {
        "GENERATION_MODE": "iterative",
        "ENABLE_NARRATIVE_STATE": "true",
        "ENABLE_CONSTRAIN_FIELD": "true",
        "ENABLE_CONSTRAIN_STATE_PATH": "true",
        "ENABLE_CONSTRAIN_JUDGE": "true",
        "ENABLE_TEMPORAL_CONTEXT": "false",
        "ENABLE_STORY_PROGRESS": "false",
        "ENABLE_COMPRESSOR": "false",
        "ENABLE_JIT_CASTING": "false",
        "TARGET_SCENE_COUNT": "4",
        "TARGET_BEAT_COUNT": "5",
        "MAX_SCENES_PER_CHAPTER_HARD": "7",
    },
    "iterative_full": {
        "GENERATION_MODE": "iterative",
        "ENABLE_NARRATIVE_STATE": "true",
        "ENABLE_CONSTRAIN_FIELD": "true",
        "ENABLE_CONSTRAIN_STATE_PATH": "true",
        "ENABLE_CONSTRAIN_JUDGE": "true",
        "ENABLE_TEMPORAL_CONTEXT": "true",
        "ENABLE_STORY_PROGRESS": "true",
        "ENABLE_COMPRESSOR": "true",
        "ENABLE_JIT_CASTING": "true",
        "TARGET_SCENE_COUNT": "4",
        "TARGET_BEAT_COUNT": "5",
        "MAX_SCENES_PER_CHAPTER_HARD": "7",
    },
    "mcts_full": {
        "GENERATION_MODE": "mcts",
        "ENABLE_NARRATIVE_STATE": "true",
        "ENABLE_CONSTRAIN_FIELD": "true",
        "ENABLE_CONSTRAIN_STATE_PATH": "true",
        "ENABLE_CONSTRAIN_JUDGE": "true",
        "ENABLE_TEMPORAL_CONTEXT": "true",
        "ENABLE_STORY_PROGRESS": "true",
        "ENABLE_COMPRESSOR": "true",
        "ENABLE_JIT_CASTING": "true",
        "TARGET_SCENE_COUNT": "4",
        "TARGET_BEAT_COUNT": "5",
        "MAX_SCENES_PER_CHAPTER_HARD": "7",
        "MCTS_TOP_K": "2",
    },
    "mcts_full_no_jit": {
        "GENERATION_MODE": "mcts",
        "ENABLE_NARRATIVE_STATE": "true",
        "ENABLE_CONSTRAIN_FIELD": "true",
        "ENABLE_CONSTRAIN_STATE_PATH": "true",
        "ENABLE_CONSTRAIN_JUDGE": "true",
        "ENABLE_TEMPORAL_CONTEXT": "true",
        "ENABLE_STORY_PROGRESS": "true",
        "ENABLE_COMPRESSOR": "true",
        "ENABLE_JIT_CASTING": "false",
        "TARGET_SCENE_COUNT": "4",
        "TARGET_BEAT_COUNT": "5",
        "MAX_SCENES_PER_CHAPTER_HARD": "7",
        "MCTS_TOP_K": "2",
    },
}


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------

@dataclass
class BriefItem:
    """从 JSON 加载的单个 Brief 数据。"""
    id: str
    category: str
    complexity: str
    brief: str
    goals: list[str] = field(default_factory=list)
    # Per-brief parameter overrides: when set, supersede the ablation config's
    # TARGET_SCENE_COUNT / TARGET_BEAT_COUNT so different complexity tiers
    # generate appropriately sized stories (S→3/4, M→4/5, C→5/5).
    scene_count: int | None = None
    beat_count: int | None = None
    max_scenes_hard: int | None = None


@dataclass
class AblationRunResult:
    """单次消融实验运行的结果。"""
    experiment_id: str = ""
    ablation_group: str = ""
    brief_id: str = ""
    brief_category: str = ""
    brief_complexity: str = ""
    brief_text: str = ""
    duration_seconds: float = 0.0
    orchestration_success: bool = False
    orchestration_errors: list[str] = field(default_factory=list)
    # EvalResult 字段
    compilation_passed: bool = False
    schema_node_errors: int = 0
    schema_relation_errors: int = 0
    logic_bug_count: int = 0
    total_check_points: int = 0
    total_beats: int = 0
    total_scenes: int = 0
    total_chapters: int = 0
    bcc_rate: float = 0.0
    has_path_start_to_end: int = 0
    reachable_scene_count_from_start: int = 0
    unreachable_scene_count: int = 0
    scene_reachability_rate: float = 0.0
    intra_chapter_reachability_rate: float = 0.0
    intra_chapter_reachable_scene_count: int = 0
    intra_chapter_unreachable_scene_count: int = 0
    stvr: float = 0.0
    state_transition_checks: int = 0
    state_transition_matches: int = 0
    state_transition_mismatches: int = 0
    cpr_at_1: float = 0.0
    pcr_task_count: int = 0
    pcr_first_pass_count: int = 0
    cpr_l1_at_1: float = 0.0
    pcr_l1_task_count: int = 0
    pcr_l1_first_pass_count: int = 0
    cpr_l1b_at_1: float = 0.0
    pcr_l1b_task_count: int = 0
    pcr_l1b_first_pass_count: int = 0
    cpr_l2_at_1: float = 0.0
    pcr_l2_task_count: int = 0
    pcr_l2_first_pass_count: int = 0
    final_pass_rate: float = 0.0
    pcr_final_pass_count: int = 0
    repair_success_rate: float = 0.0
    pcr_first_fail_task_count: int = 0
    pcr_repair_success_count: int = 0
    avg_attempts_per_task: float = 0.0
    avg_retries_per_task: float = 0.0
    retried_task_rate: float = 0.0
    pcr_retry_count_total: int = 0
    pcr_retried_task_count: int = 0
    pcr_constraint_attempts: int = 0
    pcr_constraint_passes: int = 0
    retry_format_task_count: int = 0
    retry_semantic_task_count: int = 0
    retry_mixed_task_count: int = 0
    pcr_l1_violation_event_count: int = 0
    pcr_l1b_violation_event_count: int = 0
    pcr_l2_violation_event_count: int = 0
    pcr_violation_event_count_total: int = 0
    compiled_script_path: str = ""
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

    def to_dict(self) -> dict[str, Any]:
        def _na(val: Any, denom: int) -> Any:
            return val if denom > 0 else f"{val} (N/A)"

        return {
            "experiment_id": self.experiment_id,
            "ablation_group": self.ablation_group,
            "brief_id": self.brief_id,
            "brief_category": self.brief_category,
            "brief_complexity": self.brief_complexity,
            "duration_seconds": round(self.duration_seconds, 2),
            "orchestration_success": self.orchestration_success,
            "compilation_passed": self.compilation_passed,
            "schema_node_errors": self.schema_node_errors,
            "schema_relation_errors": self.schema_relation_errors,
            "logic_bug_count": self.logic_bug_count,
            "total_check_points": self.total_check_points,
            "total_beats": self.total_beats,
            "total_scenes": self.total_scenes,
            "total_chapters": self.total_chapters,
            "bcc_rate": round(self.bcc_rate, 4),
            "has_path_start_to_end": self.has_path_start_to_end,
            "reachable_scene_count_from_start": self.reachable_scene_count_from_start,
            "unreachable_scene_count": self.unreachable_scene_count,
            "scene_reachability_rate": round(self.scene_reachability_rate, 4),
            "intra_chapter_reachability_rate": round(self.intra_chapter_reachability_rate, 4),
            "intra_chapter_reachable_scene_count": self.intra_chapter_reachable_scene_count,
            "intra_chapter_unreachable_scene_count": self.intra_chapter_unreachable_scene_count,
            "stvr": _na(round(self.stvr, 4), self.state_transition_checks),
            "state_transition_checks": self.state_transition_checks,
            "state_transition_matches": self.state_transition_matches,
            "state_transition_mismatches": self.state_transition_mismatches,
            "cpr_at_1": _na(round(self.cpr_at_1, 4), self.pcr_task_count),
            "pcr_task_count": self.pcr_task_count,
            "pcr_first_pass_count": self.pcr_first_pass_count,
            "final_pass_rate": _na(round(self.final_pass_rate, 4), self.pcr_task_count),
            "pcr_final_pass_count": self.pcr_final_pass_count,
            "repair_success_rate": _na(round(self.repair_success_rate, 4), self.pcr_first_fail_task_count),
            "pcr_first_fail_task_count": self.pcr_first_fail_task_count,
            "pcr_repair_success_count": self.pcr_repair_success_count,
            "avg_attempts_per_task": _na(round(self.avg_attempts_per_task, 4), self.pcr_task_count),
            "avg_retries_per_task": _na(round(self.avg_retries_per_task, 4), self.pcr_task_count),
            "retried_task_rate": _na(round(self.retried_task_rate, 4), self.pcr_task_count),
            "pcr_retry_count_total": self.pcr_retry_count_total,
            "pcr_retried_task_count": self.pcr_retried_task_count,
            "cpr_l1_at_1": _na(round(self.cpr_l1_at_1, 4), self.pcr_l1_task_count),
            "pcr_l1_task_count": self.pcr_l1_task_count,
            "pcr_l1_first_pass_count": self.pcr_l1_first_pass_count,
            "cpr_l1b_at_1": _na(round(self.cpr_l1b_at_1, 4), self.pcr_l1b_task_count),
            "pcr_l1b_task_count": self.pcr_l1b_task_count,
            "pcr_l1b_first_pass_count": self.pcr_l1b_first_pass_count,
            "cpr_l2_at_1": _na(round(self.cpr_l2_at_1, 4), self.pcr_l2_task_count),
            "pcr_l2_task_count": self.pcr_l2_task_count,
            "pcr_l2_first_pass_count": self.pcr_l2_first_pass_count,
            "pcr_constraint_attempts": self.pcr_constraint_attempts,
            "pcr_constraint_passes": self.pcr_constraint_passes,
            "retry_format_task_count": self.retry_format_task_count,
            "retry_semantic_task_count": self.retry_semantic_task_count,
            "retry_mixed_task_count": self.retry_mixed_task_count,
            "pcr_l1_violation_event_count": self.pcr_l1_violation_event_count,
            "pcr_l1b_violation_event_count": self.pcr_l1b_violation_event_count,
            "pcr_l2_violation_event_count": self.pcr_l2_violation_event_count,
            "pcr_violation_event_count_total": self.pcr_violation_event_count_total,
            "jit_triggered_scene_count": self.jit_triggered_scene_count,
            "jit_created_character_count": self.jit_created_character_count,
            "jit_character_integration_count": self.jit_character_integration_count,
            "jit_character_total_count": self.jit_character_total_count,
            "jit_reused_character_count": self.jit_reused_character_count,
            "jit_one_scene_only_character_count": self.jit_one_scene_only_character_count,
            "jit_new_character_scene_appearance_total": self.jit_new_character_scene_appearance_total,
            "jit_avg_scenes_per_new_character": _na(round(self.jit_avg_scenes_per_new_character, 4), self.jit_created_character_count),
            "lookahead_decision_count": self.lookahead_decision_count,
            "lookahead_candidate_count_total": self.lookahead_candidate_count_total,
            "lookahead_kept_branch_count_total": self.lookahead_kept_branch_count_total,
            "lookahead_pruned_branch_count_total": self.lookahead_pruned_branch_count_total,
            "lookahead_selected_score_sum": round(self.lookahead_selected_score_sum, 4),
            "lookahead_pruned_score_sum": round(self.lookahead_pruned_score_sum, 4),
            "lookahead_keep_prune_gap_sum": round(self.lookahead_keep_prune_gap_sum, 4),
            "lookahead_top1_margin_sum": round(self.lookahead_top1_margin_sum, 4),
            "lookahead_positive_gap_count": self.lookahead_positive_gap_count,
            "jit_trigger_rate": _na(round(self.jit_triggered_scene_count / self.total_scenes, 4) if self.total_scenes > 0 else 0, self.total_scenes),
            "jit_character_integration_rate": _na(round(self.jit_character_integration_count / self.jit_character_total_count, 4) if self.jit_character_total_count > 0 else 0, self.jit_character_total_count),
            "jit_reused_character_rate": _na(round(self.jit_reused_character_count / self.jit_created_character_count, 4) if self.jit_created_character_count > 0 else 0, self.jit_created_character_count),
            "jit_one_scene_only_character_rate": _na(round(self.jit_one_scene_only_character_count / self.jit_created_character_count, 4) if self.jit_created_character_count > 0 else 0, self.jit_created_character_count),
            "lookahead_avg_candidates_per_decision": _na(round(self.lookahead_candidate_count_total / self.lookahead_decision_count, 4) if self.lookahead_decision_count > 0 else 0, self.lookahead_decision_count),
            "lookahead_avg_kept_per_decision": _na(round(self.lookahead_kept_branch_count_total / self.lookahead_decision_count, 4) if self.lookahead_decision_count > 0 else 0, self.lookahead_decision_count),
            "lookahead_avg_pruned_per_decision": _na(round(self.lookahead_pruned_branch_count_total / self.lookahead_decision_count, 4) if self.lookahead_decision_count > 0 else 0, self.lookahead_decision_count),
            "lookahead_avg_selected_score": _na(round(self.lookahead_selected_score_sum / self.lookahead_kept_branch_count_total, 4) if self.lookahead_kept_branch_count_total > 0 else 0, self.lookahead_kept_branch_count_total),
            "lookahead_avg_pruned_score": _na(round(self.lookahead_pruned_score_sum / self.lookahead_pruned_branch_count_total, 4) if self.lookahead_pruned_branch_count_total > 0 else 0, self.lookahead_pruned_branch_count_total),
            "lookahead_keep_prune_gap_avg": _na(round(self.lookahead_keep_prune_gap_sum / self.lookahead_decision_count, 4) if self.lookahead_decision_count > 0 else 0, self.lookahead_decision_count),
            "lookahead_top1_margin_avg": _na(round(self.lookahead_top1_margin_sum / self.lookahead_decision_count, 4) if self.lookahead_decision_count > 0 else 0, self.lookahead_decision_count),
            "lookahead_utility_rate": _na(round(self.lookahead_positive_gap_count / self.lookahead_decision_count, 4) if self.lookahead_decision_count > 0 else 0, self.lookahead_decision_count),
        }


# ---------------------------------------------------------------------------
# 核心逻辑
# ---------------------------------------------------------------------------

def load_briefs(path: str | Path) -> list[BriefItem]:
    """从 JSON 文件加载 Brief 列表。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Brief 文件不存在: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return [BriefItem(**item) for item in raw]


def _apply_env_overrides(overrides: dict[str, str]) -> dict[str, str | None]:
    """
    将消融配置覆盖到环境变量中，返回原始值以供还原。
    """
    original: dict[str, str | None] = {}
    for key, value in overrides.items():
        original[key] = os.environ.get(key)
        os.environ[key] = value
    return original


def _restore_env(original: dict[str, str | None]) -> None:
    """还原环境变量到修改前的状态。"""
    for key, value in original.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _export_graph_snapshot(engine: "GraphEngine", global_id: str, output_path: Path) -> None:
    """导出指定 experiment_id 子图的完整快照到本地 JSON。
    
    注意：快照按 _experiment_id 隔离整个子图，而非仅捞 global_id 所在节点，
    因为 Chapter/Scene/Beat 等子节点不含 global_id 属性。
    """
    if not engine._experiment_id:
        # 安全防卫：无隔离 ID 时拒绝执行，避免意外 dump 全库
        logger.warning("_export_graph_snapshot: engine 未设置 _experiment_id，跳过快照导出")
        return

    with engine.client.session(engine.settings.neo4j_database) as session:
        # 捞取本次实验所有节点（所有带 _experiment_id 属性的节点都是本次产生的）
        node_records = list(session.run(
            """
            MATCH (n {_experiment_id: $eid})
            RETURN elementId(n) AS element_id, labels(n) AS labels, properties(n) AS properties
            """,
            eid=engine._experiment_id,
        ))

        # 捞取节点之间的关系：两端节点都必须属于本实验
        # 注意：关系本身没有 _experiment_id 属性，靠节点过滤已足够
        rel_records = list(session.run(
            """
            MATCH (a {_experiment_id: $eid})-[r]->(b {_experiment_id: $eid})
            RETURN elementId(r) AS element_id,
                   type(r) AS rel_type,
                   elementId(a) AS start_element_id,
                   elementId(b) AS end_element_id,
                   properties(r) AS properties
            """,
            eid=engine._experiment_id,
        ))

        snapshot = {
            "global_id": global_id,
            "exported_at": datetime.now().isoformat(timespec="seconds"),
            "nodes": [
                {
                    "element_id": rec["element_id"],
                    "labels": rec["labels"],
                    "properties": rec["properties"],
                }
                for rec in node_records
            ],
            "relationships": [
                {
                    "element_id": rec["element_id"],
                    "type": rec["rel_type"],
                    "start_element_id": rec["start_element_id"],
                    "end_element_id": rec["end_element_id"],
                    "properties": rec["properties"],
                }
                for rec in rel_records
            ],
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=2)

    logger.info(
        "图快照已导出: %s (nodes=%d, rels=%d)",
        output_path,
        len(snapshot["nodes"]),
        len(snapshot["relationships"]),
    )


# CSV 增量写入锁
_csv_lock = threading.Lock()


def _execute_single_ablation_run(
    brief_item: BriefItem,
    ablation_group: str,
    experiment_id: str,
    output_dir: Path,
) -> AblationRunResult:
    """
    执行单次消融实验。

    并发安全保证：
        - GraphEngine(experiment_id) 提供底层查询/写入隔离，无锁并发
        - collect_pcr_trace 使用 ContextVar，天然线程隔离
        - 实验结束后自动清理，保持 Neo4j 干净
        - 文件输出路径含 {group}/{experiment_id}，不冲突
    """
    from vngen.config.settings import get_settings
    from vngen.compiler.script_compiler import ScriptCompiler
    from vngen.evalops.metrics import evaluate_single, summarize_pcr_trace
    from vngen.graph.graph_engine import GraphEngine
    from vngen.llm.factory import build_provider
    from vngen.orchestration.pcr import collect_pcr_trace
    from vngen.orchestration.orchestrator import Orchestrator, OrchestrationResult

    result = AblationRunResult(
        experiment_id=experiment_id,
        ablation_group=ablation_group,
        brief_id=brief_item.id,
        brief_category=brief_item.category,
        brief_complexity=brief_item.complexity,
        brief_text=brief_item.brief[:100],
    )

    # 构建本次实验的完整环境变量覆盖（组级别 + Brief 级别）
    overrides = {**COMMON_EXPERIMENT_ENV, **ABLATION_CONFIGS[ablation_group]}
    if brief_item.scene_count is not None:
        overrides["TARGET_SCENE_COUNT"] = str(brief_item.scene_count)
        if overrides.get("GENERATION_MODE") in ("iterative", "mcts"):
            overrides["MAX_SCENES_PER_CHAPTER_HARD"] = str(brief_item.scene_count * 2 - 1)
        else:
            overrides["MAX_SCENES_PER_CHAPTER_HARD"] = "0"
    if brief_item.max_scenes_hard is not None:
        overrides["MAX_SCENES_PER_CHAPTER_HARD"] = str(brief_item.max_scenes_hard)
    if brief_item.beat_count is not None:
        overrides["TARGET_BEAT_COUNT"] = str(brief_item.beat_count)

    start_time = time.time()
    engine = None
    original_env: dict[str, str | None] = {}

    try:
        # 0. 在 worker 进程中确保基础环境变量已加载（Windows spawn 隔离）
        from dotenv import load_dotenv
        project_root = Path(__file__).resolve().parents[3]
        load_dotenv(project_root / ".env", override=False)

        # 0.1 隔离进程日志：每个实验单独一个日志文件，避免跨进程写文件冲突
        log_dir = output_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        worker_log_path = log_dir / f"{experiment_id}.log"
        
        # 清除可能遗留的 handler 并重新配置
        root_logger = logging.getLogger()
        for handler in list(root_logger.handlers):
            root_logger.removeHandler(handler)
            handler.close()
        
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(processName)s] [%(name)s] %(levelname)s: %(message)s",
            handlers=[
                logging.FileHandler(worker_log_path, encoding="utf-8"),
                logging.StreamHandler(),
            ],
            force=True, # 强行覆盖之前的配置
        )
        logger.info("[%s] 开始执行消融实验 (单独进程)", experiment_id)

        # 1. 设置环境变量 + 刷新 Settings
        original_env = _apply_env_overrides(overrides)
        get_settings.cache_clear()

        # 2. 创建组件（传入 experiment_id 启用数据隔离）
        engine = GraphEngine(experiment_id=experiment_id)
        provider = build_provider()

        # 2.5 启动前先执行一次清理，防止上一次非正常退出（如强制杀进程）留下脏数据
        engine.cleanup_experiment()

        # 3. 运行 Orchestrator + 收集 PCR trace
        orchestrator = Orchestrator(engine, provider)
        with collect_pcr_trace() as pcr_events:
            orch_result: OrchestrationResult = orchestrator.run(brief_item.brief)
        pcr_summary = summarize_pcr_trace(pcr_events)
        result.stvr = pcr_summary.stvr
        result.state_transition_checks = pcr_summary.state_transition_checks
        result.state_transition_matches = pcr_summary.state_transition_matches
        result.state_transition_mismatches = pcr_summary.state_transition_mismatches
        result.cpr_at_1 = pcr_summary.cpr_at_1
        result.pcr_task_count = pcr_summary.pcr_task_count
        result.pcr_first_pass_count = pcr_summary.pcr_first_pass_count
        result.cpr_l1_at_1 = pcr_summary.cpr_l1_at_1
        result.pcr_l1_task_count = pcr_summary.pcr_l1_task_count
        result.pcr_l1_first_pass_count = pcr_summary.pcr_l1_first_pass_count
        result.cpr_l1b_at_1 = pcr_summary.cpr_l1b_at_1
        result.pcr_l1b_task_count = pcr_summary.pcr_l1b_task_count
        result.pcr_l1b_first_pass_count = pcr_summary.pcr_l1b_first_pass_count
        result.cpr_l2_at_1 = pcr_summary.cpr_l2_at_1
        result.pcr_l2_task_count = pcr_summary.pcr_l2_task_count
        result.pcr_l2_first_pass_count = pcr_summary.pcr_l2_first_pass_count
        result.final_pass_rate = pcr_summary.final_pass_rate
        result.pcr_final_pass_count = pcr_summary.pcr_final_pass_count
        result.repair_success_rate = pcr_summary.repair_success_rate
        result.pcr_first_fail_task_count = pcr_summary.pcr_first_fail_task_count
        result.pcr_repair_success_count = pcr_summary.pcr_repair_success_count
        result.avg_attempts_per_task = pcr_summary.avg_attempts_per_task
        result.avg_retries_per_task = pcr_summary.avg_retries_per_task
        result.retried_task_rate = pcr_summary.retried_task_rate
        result.pcr_retry_count_total = pcr_summary.pcr_retry_count_total
        result.pcr_retried_task_count = pcr_summary.pcr_retried_task_count
        result.pcr_constraint_attempts = pcr_summary.pcr_constraint_attempts
        result.pcr_constraint_passes = pcr_summary.pcr_constraint_passes
        result.retry_format_task_count = pcr_summary.retry_format_task_count
        result.retry_semantic_task_count = pcr_summary.retry_semantic_task_count
        result.retry_mixed_task_count = pcr_summary.retry_mixed_task_count
        result.pcr_l1_violation_event_count = pcr_summary.pcr_l1_violation_event_count
        result.pcr_l1b_violation_event_count = pcr_summary.pcr_l1b_violation_event_count
        result.pcr_l2_violation_event_count = pcr_summary.pcr_l2_violation_event_count
        result.pcr_violation_event_count_total = pcr_summary.pcr_violation_event_count_total
        result.orchestration_success = orch_result.success
        result.orchestration_errors = orch_result.errors
        result.jit_triggered_scene_count = orch_result.jit_triggered_scene_count
        result.jit_created_character_count = orch_result.jit_created_character_count
        result.jit_character_integration_count = orch_result.jit_character_integration_count
        result.jit_character_total_count = orch_result.jit_character_total_count
        result.jit_reused_character_count = orch_result.jit_reused_character_count
        result.jit_one_scene_only_character_count = orch_result.jit_one_scene_only_character_count
        result.jit_new_character_scene_appearance_total = orch_result.jit_new_character_scene_appearance_total
        result.jit_avg_scenes_per_new_character = orch_result.jit_avg_scenes_per_new_character
        result.lookahead_decision_count = orch_result.lookahead_decision_count
        result.lookahead_candidate_count_total = orch_result.lookahead_candidate_count_total
        result.lookahead_kept_branch_count_total = orch_result.lookahead_kept_branch_count_total
        result.lookahead_pruned_branch_count_total = orch_result.lookahead_pruned_branch_count_total
        result.lookahead_selected_score_sum = orch_result.lookahead_selected_score_sum
        result.lookahead_pruned_score_sum = orch_result.lookahead_pruned_score_sum
        result.lookahead_keep_prune_gap_sum = orch_result.lookahead_keep_prune_gap_sum
        result.lookahead_top1_margin_sum = orch_result.lookahead_top1_margin_sum
        result.lookahead_positive_gap_count = orch_result.lookahead_positive_gap_count

        # 4. 编译 + 评估
        if orch_result.planner_output:
            _global_id = orch_result.planner_output.global_id
            compiler = ScriptCompiler(engine)
            script = compiler.compile(_global_id)

            # 保存脚本
            scripts_dir = output_dir / "scripts" / ablation_group
            scripts_dir.mkdir(parents=True, exist_ok=True)
            script_path = scripts_dir / f"{experiment_id}.json"
            ScriptCompiler.save(script, str(script_path))
            result.compiled_script_path = str(script_path)

            graph_dump_path = output_dir / "graph_snapshots" / ablation_group / f"{experiment_id}.json"
            _export_graph_snapshot(engine, _global_id, graph_dump_path)

            # 评估
            eval_r = evaluate_single(engine, script, experiment_id, global_id=_global_id)
            result.compilation_passed = eval_r.compilation_passed
            result.schema_node_errors = eval_r.schema_node_errors
            result.schema_relation_errors = eval_r.schema_relation_errors
            result.logic_bug_count = eval_r.logic_bug_count
            result.total_check_points = eval_r.total_check_points
            result.total_beats = eval_r.total_beats
            result.total_scenes = eval_r.total_scenes
            result.total_chapters = eval_r.total_chapters
            result.bcc_rate = eval_r.bcc_rate
            result.has_path_start_to_end = eval_r.has_path_start_to_end
            result.reachable_scene_count_from_start = eval_r.reachable_scene_count_from_start
            result.unreachable_scene_count = eval_r.unreachable_scene_count
            result.scene_reachability_rate = eval_r.scene_reachability_rate
            result.intra_chapter_reachability_rate = eval_r.intra_chapter_reachability_rate
            result.intra_chapter_reachable_scene_count = eval_r.intra_chapter_reachable_scene_count
            result.intra_chapter_unreachable_scene_count = eval_r.intra_chapter_unreachable_scene_count

    except Exception as exc:
        logger.error("实验 '%s' 执行异常: %s", experiment_id, exc, exc_info=True)
        result.orchestration_errors.append(str(exc))

    finally:
        if engine:
            engine.cleanup_experiment()
            engine.close()
        _restore_env(original_env)
        get_settings.cache_clear()

    result.duration_seconds = time.time() - start_time
    return result


def _load_all_results_from_csv(csv_path: Path) -> dict[str, AblationRunResult]:
    """从 CSV 中加载所有已完成的实验结果，用于断点续跑和最终汇总。"""
    import dataclasses
    import ast
    
    completed: dict[str, AblationRunResult] = {}
    if not csv_path.exists():
        return completed
        
    try:
        with csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                # 只加载编排成功的实验
                if row.get("orchestration_success") not in ("True", "true", "1"):
                    continue
                    
                kwargs = {}
                for field in dataclasses.fields(AblationRunResult):
                    if field.name in row:
                        val = row[field.name]
                        typ = field.type
                        if typ in ("int", int):
                            kwargs[field.name] = int(val) if val else 0
                        elif typ in ("float", float):
                            if isinstance(val, str) and "(N/A)" in val:
                                val = val.split(" ")[0]
                            kwargs[field.name] = float(val) if val else 0.0
                        elif typ in ("bool", bool):
                            kwargs[field.name] = str(val).lower() in ("true", "1", "yes")
                        elif typ == "list[str]":
                            try:
                                kwargs[field.name] = ast.literal_eval(val) if val and val.startswith("[") else []
                            except:
                                kwargs[field.name] = []
                        else:
                            kwargs[field.name] = val
                completed[row["experiment_id"]] = AblationRunResult(**kwargs)
    except Exception as exc:
        logger.warning("读取已完成实验 CSV 失败: %s", exc)
        
    return completed


def _upsert_csv_row(result: AblationRunResult, path: Path) -> None:
    """线程安全地追加或更新一行 CSV 数据（按 experiment_id 去重）。
    
    规则：
    - 已有成功行（orchestration_success=True）不会被失败行覆盖。
    - 失败行可以被新的成功行覆盖（正常重跑覆盖历史失败）。
    """
    row = result.to_dict()
    with _csv_lock:
        rows = []
        if path.exists() and path.stat().st_size > 0:
            with path.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames or list(row.keys())
                for r in reader:
                    if r.get("experiment_id") == result.experiment_id:
                        # 已有同 id 行：若已有行是成功的而新行是失败的，则保留旧行跳过写入
                        existing_success = str(r.get("orchestration_success", "")).lower() in ("true", "1")
                        new_success = bool(result.orchestration_success)
                        if existing_success and not new_success:
                            logger.warning(
                                "[CSV] 跳过写入 '%s'：已有成功行，不允许被失败行覆盖",
                                result.experiment_id,
                            )
                            return  # 保留现有数据，直接退出
                        # 否则（新行成功，或旧行也失败）：丢弃旧行，用新行替换
                    else:
                        rows.append(r)
        else:
            fieldnames = list(row.keys())
            
        rows.append(row)
        
        all_keys = set(fieldnames) | set(row.keys())
        new_fieldnames = []
        for k in fieldnames:
            if k in all_keys:
                new_fieldnames.append(k)
                all_keys.remove(k)
        new_fieldnames.extend(sorted(all_keys))

        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=new_fieldnames)
            writer.writeheader()
            writer.writerows(rows)



def run_ablation_experiments(
    briefs: list[BriefItem],
    groups: list[str] | None = None,
    output_dir: str = str(Path(__file__).parent / "experiment_results" / "ablation"),
    max_workers: int = 8,
    summary_scope: str = "all",
) -> list[AblationRunResult]:
    """
    执行消融实验的主入口。

    并发模型：
        - 所有 `(ablation_group, brief)` 任务统一提交到全局 ProcessPoolExecutor
        - 不按 Brief 分批等待，避免同一 Brief 内慢组形成木桶效应
        - 环境变量在子进程初始化时加载（避免单例锁竞争）
        - Neo4j 数据通过 _experiment_id 天然物理隔离
        - 支持断点续跑（自动跳过已成功完成的实验）

    Args:
        briefs: Brief 列表。
        groups: 要运行的消融组名列表。None 表示运行所有组。
        output_dir: 结果输出目录。
        max_workers: 全局任务池的最大并发 worker 数。
        summary_scope: 汇总表范围，"all" 使用 CSV 中所有已完成结果，
            "current" 仅使用本次命令指定的 groups × briefs。

    Returns:
        所有实验结果列表。
    """
    if summary_scope not in {"all", "current"}:
        raise ValueError("summary_scope 必须是 'all' 或 'current'")

    if groups is None:
        groups = list(ABLATION_CONFIGS.keys())

    # 验证组名合法性
    for g in groups:
        if g not in ABLATION_CONFIGS:
            raise ValueError(f"未知的消融组: '{g}'. 可选: {list(ABLATION_CONFIGS.keys())}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    csv_path = out_path / "ablation_results.csv"

    # 断点续跑：加载已成功完成的实验 ID
    completed_results_map = _load_all_results_from_csv(csv_path)
    completed_ids = set(completed_results_map.keys())
    if completed_ids:
        logger.info("断点续跑：已发现 %d 个已完成的实验，将自动跳过", len(completed_ids))

    total_runs = len(groups) * len(briefs)
    logger.info("=" * 70)
    logger.info("AIIDE 2026 消融实验（并发模式，max_workers=%d）", max_workers)
    logger.info("消融组: %s", groups)
    logger.info("Brief 数量: %d", len(briefs))
    logger.info("总运行次数: %d（含已完成 %d）", total_runs, len(completed_ids))
    logger.info("=" * 70)
    logger.info("调度策略: 全局任务池（按 group × brief 粒度分发）")

    # all_results 预先填充已完成的断点数据
    all_results: list[AblationRunResult] = list(completed_results_map.values())

    pending_jobs: list[tuple[BriefItem, str, str]] = []
    brief_progress: dict[str, dict[str, int]] = {
        brief.id: {"pending": 0, "completed": 0}
        for brief in briefs
    }
    brief_lookup = {brief.id: brief for brief in briefs}

    for brief in briefs:
        for group in groups:
            experiment_id = f"{group}_{brief.id}"
            if experiment_id in completed_ids:
                logger.info("跳过已完成: %s", experiment_id)
                continue
            pending_jobs.append((brief, group, experiment_id))
            brief_progress[brief.id]["pending"] += 1

    for brief in briefs:
        meta = brief_progress[brief.id]
        if meta["pending"] == 0:
            logger.info("Brief '%s' 所有消融组已完成，跳过", brief.id)
        else:
            logger.info(
                "Brief '%s': %d 个消融组待执行",
                brief.id, meta["pending"],
            )

    logger.info(
        "全局任务池启动：待执行任务 %d 个，worker=%d",
        len(pending_jobs),
        min(max_workers, len(pending_jobs)) if pending_jobs else 0,
    )

    try:
        if pending_jobs:
            with ProcessPoolExecutor(
                max_workers=min(max_workers, len(pending_jobs)),
            ) as executor:
                future_to_meta = {
                    executor.submit(
                        _execute_single_ablation_run,
                        brief_item=brief_item,
                        ablation_group=group,
                        experiment_id=exp_id,
                        output_dir=out_path,
                    ): (brief_item.id, group, exp_id)
                    for brief_item, group, exp_id in pending_jobs
                }

                completed_job_count = 0
                total_pending = len(pending_jobs)

                for future in as_completed(future_to_meta):
                    brief_id, group_name, exp_id = future_to_meta[future]
                    brief_item = brief_lookup[brief_id]
                    try:
                        result = future.result()
                    except Exception as exc:
                        logger.error("实验 '%s' 子进程异常: %s", exp_id, exc, exc_info=True)
                        result = AblationRunResult(
                            experiment_id=exp_id,
                            ablation_group=group_name,
                            brief_id=brief_id,
                            brief_category=brief_item.category,
                            brief_complexity=brief_item.complexity,
                            orchestration_errors=[str(exc)],
                        )

                    all_results.append(result)

                    # 打印指标 + Upsert 增量写 CSV（线程安全去重）
                    _log_experiment_result(result)
                    _upsert_csv_row(result, csv_path)

                    completed_job_count += 1
                    brief_progress[brief_id]["completed"] += 1
                    logger.info(
                        "全局进度: %d/%d 完成 | Brief '%s': %d/%d 完成",
                        completed_job_count,
                        total_pending,
                        brief_id,
                        brief_progress[brief_id]["completed"],
                        brief_progress[brief_id]["pending"],
                    )

    except KeyboardInterrupt:
        logger.warning("\n⚠️ 实验被手动中断 (KeyboardInterrupt)！将保存当前已完成的局部数据...")
        raise
    except Exception as e:
        logger.error("\n❌ 实验主循环异常: %s", e, exc_info=True)
        raise
    finally:
        if summary_scope == "current":
            # 旧行为：只保留本次要求的 briefs 和 groups，用于局部调试表。
            scope_ids = {f"{g}_{b.id}" for g in groups for b in briefs}
            summary_results = [r for r in all_results if r.experiment_id in scope_ids]
            summary_groups = list(groups)
            scope_label = "current"
        else:
            # 论文表默认行为：基于 CSV 中所有已完成结果 + 本次新增结果做全量汇总。
            # 这样重跑某个 group/brief 后，ablation_paper_tables.md 不会丢掉其他历史组。
            deduped_results = {r.experiment_id: r for r in all_results}
            summary_results = list(deduped_results.values())
            summary_groups = [
                group for group in ABLATION_CONFIGS
                if any(r.ablation_group == group for r in summary_results)
            ]
            scope_label = "all"

        # 导出汇总 JSON / 论文表格 Markdown
        summary_payload = _export_ablation_summary(summary_results, summary_groups, out_path / "ablation_summary.json")
        _export_paper_ready_markdown(summary_payload, summary_groups, out_path / "ablation_paper_tables.md")

        success_count = sum(1 for r in summary_results if r.orchestration_success)
        logger.info("\n" + "=" * 70)
        logger.info(
            "消融实验结束！要求执行: %d 次，summary_scope=%s，汇总包含: %d 条记录（其中成功: %d 条）",
            total_runs, scope_label, len(summary_results), success_count
        )
        logger.info("结果目录: %s", out_path.absolute())
        logger.info("=" * 70)

    return summary_results


# ---------------------------------------------------------------------------
# 导出
# ---------------------------------------------------------------------------

def _log_experiment_result(result: AblationRunResult) -> None:
    """
    单次实验结束后，将完整指标以可读格式打印到 logger（同时落入 log 文件）。
    """
    sep = "─" * 68
    ok = "✅" if result.compilation_passed else "❌"
    orch_ok = "✅" if result.orchestration_success else "❌"

    # JIT / LBP 派生指标
    jit_trigger_rate = (
        result.jit_triggered_scene_count / result.total_scenes
        if result.total_scenes > 0 else 0.0
    )
    jit_integration_rate = (
        result.jit_character_integration_count / result.jit_character_total_count
        if result.jit_character_total_count > 0 else 0.0
    )
    jit_reused_character_rate = (
        result.jit_reused_character_count / result.jit_created_character_count
        if result.jit_created_character_count > 0 else 0.0
    )
    jit_one_scene_only_rate = (
        result.jit_one_scene_only_character_count / result.jit_created_character_count
        if result.jit_created_character_count > 0 else 0.0
    )
    lookahead_avg_candidates = (
        result.lookahead_candidate_count_total / result.lookahead_decision_count
        if result.lookahead_decision_count > 0 else 0.0
    )
    lookahead_gap_avg = (
        result.lookahead_keep_prune_gap_sum / result.lookahead_decision_count
        if result.lookahead_decision_count > 0 else 0.0
    )
    lookahead_margin_avg = (
        result.lookahead_top1_margin_sum / result.lookahead_decision_count
        if result.lookahead_decision_count > 0 else 0.0
    )
    lookahead_utility_rate = (
        result.lookahead_positive_gap_count / result.lookahead_decision_count
        if result.lookahead_decision_count > 0 else 0.0
    )

    lines = [
        f"\n{'━' * 68}",
        f"[实验结果] {result.experiment_id}",
        f"  brief:   {result.brief_id}  ({result.brief_category} / {result.brief_complexity})",
        f"  耗时:    {result.duration_seconds:.1f}s    编排: {orch_ok}",
        sep,
        f"  ── 结构指标 ──",
        f"  章节: {result.total_chapters}   场景: {result.total_scenes}   台词: {result.total_beats}",
        f"  编译: {ok}  Logic Bugs: {result.logic_bug_count} / {result.total_check_points} 检查点",
        f"  BCC:  {result.bcc_rate:.4f}",
        f"  PRR:  {result.scene_reachability_rate:.4f}  "
        f"(可达 {result.reachable_scene_count_from_start} / 不可达 {result.unreachable_scene_count})  "
        f"has_path: {'✅' if result.has_path_start_to_end else '❌'}",
        f"  ICRR: {result.intra_chapter_reachability_rate:.4f}  "
        f"(章内可达 {result.intra_chapter_reachable_scene_count} / 不可达 {result.intra_chapter_unreachable_scene_count})",
        sep,
        f"  ── NSM / STVR 指标 ──",
        f"  STVR: {result.stvr:.4f}  "
        f"状态检查: {result.state_transition_checks}  "
        f"匹配: {result.state_transition_matches}  "
        f"不匹配: {result.state_transition_mismatches}",
        sep,
        f"  ── PGCR 指标 ──",
        f"  CPR@1:        {result.cpr_at_1:.4f}  ({result.pcr_first_pass_count}/{result.pcr_task_count})",
        f"  CPR@1_L1:     {result.cpr_l1_at_1:.4f}  ({result.pcr_l1_first_pass_count}/{result.pcr_l1_task_count})",
        f"  CPR@1_L1b:    {result.cpr_l1b_at_1:.4f}  ({result.pcr_l1b_first_pass_count}/{result.pcr_l1b_task_count})",
        f"  CPR@1_L2:     {result.cpr_l2_at_1:.4f}  ({result.pcr_l2_first_pass_count}/{result.pcr_l2_task_count})",
        f"  Final Pass:   {result.final_pass_rate:.4f}  ({result.pcr_final_pass_count}/{result.pcr_task_count})",
        f"  Repair SR:    {result.repair_success_rate:.4f}  ({result.pcr_repair_success_count}/{result.pcr_first_fail_task_count})",
        f"  Avg Attempts: {result.avg_attempts_per_task:.4f}   Avg Retries: {result.avg_retries_per_task:.4f}   Retried Task Rate: {result.retried_task_rate:.4f}",
        f"  约束尝试: {result.pcr_constraint_attempts}  通过: {result.pcr_constraint_passes}  重试任务: {result.pcr_retried_task_count}  重试总数: {result.pcr_retry_count_total}",
        f"  违规分布: L1={result.pcr_l1_violation_event_count}  L1b={result.pcr_l1b_violation_event_count}  L2={result.pcr_l2_violation_event_count}  Total={result.pcr_violation_event_count_total}",
        sep,
        f"  ── JIT 指标 ──",
        f"  JTR:   {jit_trigger_rate:.4f}  ({result.jit_triggered_scene_count}/{result.total_scenes} 触发场景)",
        f"  JCIR:  {jit_integration_rate:.4f}  ({result.jit_character_integration_count}/{result.jit_character_total_count} 整合角色)",
        f"  Reuse Character Rate: {jit_reused_character_rate:.4f}  One-Scene-Only Rate: {jit_one_scene_only_rate:.4f}",
        f"  新角色: {result.jit_created_character_count}  复用角色: {result.jit_reused_character_count}  单场角色: {result.jit_one_scene_only_character_count}  AvgScenes/NewChar: {result.jit_avg_scenes_per_new_character:.4f}",
        sep,
        f"  ── LBP 指标 ──",
        f"  Lookahead Decisions: {result.lookahead_decision_count}  Avg Candidates: {lookahead_avg_candidates:.4f}",
        f"  Utility Rate: {lookahead_utility_rate:.4f}  Keep-Prune Gap Avg: {lookahead_gap_avg:.4f}  Cutoff Margin Avg: {lookahead_margin_avg:.4f}",
        f"{'━' * 68}",
    ]
    for line in lines:
        logger.info(line)


def _export_ablation_csv(results: list[AblationRunResult], path: Path) -> None:
    """导出消融实验结果为 CSV（全量覆盖写）。"""
    if not results:
        return
    rows = [r.to_dict() for r in results]
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("CSV 已导出: %s (%d 行)", path, len(rows))


def _export_ablation_summary(
    results: list[AblationRunResult],
    groups: list[str],
    path: Path,
) -> dict[str, Any]:
    """导出消融实验汇总为 JSON，并生成可直接填论文的表格数据。"""
    summary: dict[str, Any] = {
        "total_experiments": len(results),
        "ablation_groups": groups,
        "common_experiment_env": COMMON_EXPERIMENT_ENV,
        "ablation_configs": {group: ABLATION_CONFIGS[group] for group in groups},
        "per_group": {},
        "per_complexity": {},
        "paper_ready_tables": {},
    }

    def _na(val: Any, denom: int) -> Any:
        return val if denom > 0 else None

    def _aggregate(rows: list[AblationRunResult]) -> dict[str, Any]:
        if not rows:
            return {"run_count": 0}
        n = len(rows)
        compiled = sum(1 for r in rows if r.compilation_passed)
        total_bugs = sum(r.logic_bug_count for r in rows)
        total_checks = sum(r.total_check_points for r in rows)
        total_bcc = sum(r.bcc_rate for r in rows)
        total_state_checks = sum(r.state_transition_checks for r in rows)
        total_state_matches = sum(r.state_transition_matches for r in rows)
        total_state_mismatches = sum(r.state_transition_mismatches for r in rows)
        total_pcr_tasks = sum(r.pcr_task_count for r in rows)
        total_pcr_first_pass = sum(r.pcr_first_pass_count for r in rows)
        total_pcr_final_pass = sum(r.pcr_final_pass_count for r in rows)
        total_pcr_first_fail = sum(r.pcr_first_fail_task_count for r in rows)
        total_pcr_repair_success = sum(r.pcr_repair_success_count for r in rows)
        total_pcr_l1_tasks = sum(r.pcr_l1_task_count for r in rows)
        total_pcr_l1_first_pass = sum(r.pcr_l1_first_pass_count for r in rows)
        total_pcr_l1b_tasks = sum(r.pcr_l1b_task_count for r in rows)
        total_pcr_l1b_first_pass = sum(r.pcr_l1b_first_pass_count for r in rows)
        total_pcr_l2_tasks = sum(r.pcr_l2_task_count for r in rows)
        total_pcr_l2_first_pass = sum(r.pcr_l2_first_pass_count for r in rows)
        total_pcr_attempts = sum(r.pcr_constraint_attempts for r in rows)
        total_pcr_passes = sum(r.pcr_constraint_passes for r in rows)
        total_pcr_retry_count = sum(r.pcr_retry_count_total for r in rows)
        total_pcr_retried_task_count = sum(r.pcr_retried_task_count for r in rows)
        total_retry_format = sum(r.retry_format_task_count for r in rows)
        total_retry_semantic = sum(r.retry_semantic_task_count for r in rows)
        total_retry_mixed = sum(r.retry_mixed_task_count for r in rows)
        total_l1_violation_events = sum(r.pcr_l1_violation_event_count for r in rows)
        total_l1b_violation_events = sum(r.pcr_l1b_violation_event_count for r in rows)
        total_l2_violation_events = sum(r.pcr_l2_violation_event_count for r in rows)
        total_violation_events = sum(r.pcr_violation_event_count_total for r in rows)
        total_jit_triggered_scene_count = sum(r.jit_triggered_scene_count for r in rows)
        total_jit_created_character_count = sum(r.jit_created_character_count for r in rows)
        total_jit_character_integration_count = sum(r.jit_character_integration_count for r in rows)
        total_jit_character_total_count = sum(r.jit_character_total_count for r in rows)
        total_jit_reused_character_count = sum(r.jit_reused_character_count for r in rows)
        total_jit_one_scene_only_character_count = sum(r.jit_one_scene_only_character_count for r in rows)
        total_jit_new_character_scene_appearance_total = sum(r.jit_new_character_scene_appearance_total for r in rows)
        total_lookahead_decisions = sum(r.lookahead_decision_count for r in rows)
        total_lookahead_candidates = sum(r.lookahead_candidate_count_total for r in rows)
        total_lookahead_kept = sum(r.lookahead_kept_branch_count_total for r in rows)
        total_lookahead_pruned = sum(r.lookahead_pruned_branch_count_total for r in rows)
        total_lookahead_selected_score = sum(r.lookahead_selected_score_sum for r in rows)
        total_lookahead_pruned_score = sum(r.lookahead_pruned_score_sum for r in rows)
        total_lookahead_gap = sum(r.lookahead_keep_prune_gap_sum for r in rows)
        total_lookahead_margin = sum(r.lookahead_top1_margin_sum for r in rows)
        total_lookahead_positive_gap_count = sum(r.lookahead_positive_gap_count for r in rows)
        total_has_path_start_to_end = sum(r.has_path_start_to_end for r in rows)
        total_reachable_scene_count = sum(r.reachable_scene_count_from_start for r in rows)
        total_unreachable_scene_count = sum(r.unreachable_scene_count for r in rows)
        total_ic_reachable = sum(r.intra_chapter_reachable_scene_count for r in rows)
        total_ic_unreachable = sum(r.intra_chapter_unreachable_scene_count for r in rows)
        total_scene_count = sum(r.total_scenes for r in rows)
        avg_duration = sum(r.duration_seconds for r in rows) / n

        return {
            "run_count": n,
            "compilation_rate": round(compiled / n, 4) if n > 0 else 0,
            "avg_logic_bug_rate": round(total_bugs / total_checks, 4) if total_checks > 0 else 0,
            "avg_bcc_rate": round(total_bcc / n, 4) if n > 0 else 0,
            "has_path_start_to_end_rate": round(total_has_path_start_to_end / n, 4) if n > 0 else 0,
            "reachable_scene_count_from_start": total_reachable_scene_count,
            "unreachable_scene_count": total_unreachable_scene_count,
            "scene_reachability_rate": round(total_reachable_scene_count / total_scene_count, 4) if total_scene_count > 0 else 0,
            "intra_chapter_reachable_scene_count": total_ic_reachable,
            "intra_chapter_unreachable_scene_count": total_ic_unreachable,
            "intra_chapter_reachability_rate": round(total_ic_reachable / total_scene_count, 4) if total_scene_count > 0 else 0,
            "avg_intra_chapter_reachability_rate": round(sum(r.intra_chapter_reachability_rate for r in rows) / n, 4) if n > 0 else 0,
            "jit_trigger_rate": round(total_jit_triggered_scene_count / total_scene_count, 4) if total_scene_count > 0 else 0,
            "jit_character_integration_rate": _na(round(total_jit_character_integration_count / total_jit_character_total_count, 4) if total_jit_character_total_count > 0 else 0, total_jit_character_total_count),
            "jit_reused_character_rate": _na(round(total_jit_reused_character_count / total_jit_created_character_count, 4) if total_jit_created_character_count > 0 else 0, total_jit_created_character_count),
            "jit_one_scene_only_character_rate": _na(round(total_jit_one_scene_only_character_count / total_jit_created_character_count, 4) if total_jit_created_character_count > 0 else 0, total_jit_created_character_count),
            "jit_triggered_scene_count": total_jit_triggered_scene_count,
            "jit_created_character_count": total_jit_created_character_count,
            "jit_character_integration_count": total_jit_character_integration_count,
            "jit_character_total_count": total_jit_character_total_count,
            "jit_reused_character_count": total_jit_reused_character_count,
            "jit_one_scene_only_character_count": total_jit_one_scene_only_character_count,
            "jit_new_character_scene_appearance_total": total_jit_new_character_scene_appearance_total,
            "jit_avg_scenes_per_new_character": _na(round(total_jit_new_character_scene_appearance_total / total_jit_created_character_count, 4) if total_jit_created_character_count > 0 else 0, total_jit_created_character_count),
            "stvr": _na(round(total_state_matches / total_state_checks, 4) if total_state_checks > 0 else 0, total_state_checks),
            "state_transition_checks": total_state_checks,
            "state_transition_matches": total_state_matches,
            "state_transition_mismatches": total_state_mismatches,
            "cpr_at_1": _na(round(total_pcr_first_pass / total_pcr_tasks, 4) if total_pcr_tasks > 0 else 0, total_pcr_tasks),
            "final_pass_rate": _na(round(total_pcr_final_pass / total_pcr_tasks, 4) if total_pcr_tasks > 0 else 0, total_pcr_tasks),
            "repair_success_rate": _na(round(total_pcr_repair_success / total_pcr_first_fail, 4) if total_pcr_first_fail > 0 else 0, total_pcr_first_fail),
            "avg_attempts_per_task": _na(round(total_pcr_attempts / total_pcr_tasks, 4) if total_pcr_tasks > 0 else 0, total_pcr_tasks),
            "avg_retries_per_task": _na(round(total_pcr_retry_count / total_pcr_tasks, 4) if total_pcr_tasks > 0 else 0, total_pcr_tasks),
            "retried_task_rate": _na(round(total_pcr_retried_task_count / total_pcr_tasks, 4) if total_pcr_tasks > 0 else 0, total_pcr_tasks),
            "pcr_task_count": total_pcr_tasks,
            "pcr_first_pass_count": total_pcr_first_pass,
            "pcr_final_pass_count": total_pcr_final_pass,
            "pcr_first_fail_task_count": total_pcr_first_fail,
            "pcr_repair_success_count": total_pcr_repair_success,
            "cpr_l1_at_1": _na(round(total_pcr_l1_first_pass / total_pcr_l1_tasks, 4) if total_pcr_l1_tasks > 0 else 0, total_pcr_l1_tasks),
            "pcr_l1_task_count": total_pcr_l1_tasks,
            "pcr_l1_first_pass_count": total_pcr_l1_first_pass,
            "cpr_l1b_at_1": _na(round(total_pcr_l1b_first_pass / total_pcr_l1b_tasks, 4) if total_pcr_l1b_tasks > 0 else 0, total_pcr_l1b_tasks),
            "pcr_l1b_task_count": total_pcr_l1b_tasks,
            "pcr_l1b_first_pass_count": total_pcr_l1b_first_pass,
            "cpr_l2_at_1": _na(round(total_pcr_l2_first_pass / total_pcr_l2_tasks, 4) if total_pcr_l2_tasks > 0 else 0, total_pcr_l2_tasks),
            "pcr_l2_task_count": total_pcr_l2_tasks,
            "pcr_l2_first_pass_count": total_pcr_l2_first_pass,
            "pcr_constraint_attempts": total_pcr_attempts,
            "pcr_constraint_passes": total_pcr_passes,
            "pcr_retry_count_total": total_pcr_retry_count,
            "pcr_retried_task_count": total_pcr_retried_task_count,
            "retry_format_task_count": total_retry_format,
            "retry_semantic_task_count": total_retry_semantic,
            "retry_mixed_task_count": total_retry_mixed,
            "pcr_l1_violation_event_count": total_l1_violation_events,
            "pcr_l1b_violation_event_count": total_l1b_violation_events,
            "pcr_l2_violation_event_count": total_l2_violation_events,
            "pcr_violation_event_count_total": total_violation_events,
            "lookahead_decision_count": total_lookahead_decisions,
            "lookahead_candidate_count_total": total_lookahead_candidates,
            "lookahead_kept_branch_count_total": total_lookahead_kept,
            "lookahead_pruned_branch_count_total": total_lookahead_pruned,
            "lookahead_avg_candidates_per_decision": _na(round(total_lookahead_candidates / total_lookahead_decisions, 4) if total_lookahead_decisions > 0 else 0, total_lookahead_decisions),
            "lookahead_avg_kept_per_decision": _na(round(total_lookahead_kept / total_lookahead_decisions, 4) if total_lookahead_decisions > 0 else 0, total_lookahead_decisions),
            "lookahead_avg_pruned_per_decision": _na(round(total_lookahead_pruned / total_lookahead_decisions, 4) if total_lookahead_decisions > 0 else 0, total_lookahead_decisions),
            "lookahead_avg_selected_score": _na(round(total_lookahead_selected_score / total_lookahead_kept, 4) if total_lookahead_kept > 0 else 0, total_lookahead_kept),
            "lookahead_avg_pruned_score": _na(round(total_lookahead_pruned_score / total_lookahead_pruned, 4) if total_lookahead_pruned > 0 else 0, total_lookahead_pruned),
            "lookahead_keep_prune_gap_avg": _na(round(total_lookahead_gap / total_lookahead_decisions, 4) if total_lookahead_decisions > 0 else 0, total_lookahead_decisions),
            "lookahead_top1_margin_avg": _na(round(total_lookahead_margin / total_lookahead_decisions, 4) if total_lookahead_decisions > 0 else 0, total_lookahead_decisions),
            "lookahead_utility_rate": _na(round(total_lookahead_positive_gap_count / total_lookahead_decisions, 4) if total_lookahead_decisions > 0 else 0, total_lookahead_decisions),
            "avg_duration_seconds": round(avg_duration, 2),
            "avg_total_scenes": round(sum(r.total_scenes for r in rows) / n, 1),
            "avg_total_beats": round(sum(r.total_beats for r in rows) / n, 1),
        }

    for group in groups:
        group_results = [r for r in results if r.ablation_group == group and r.orchestration_success]
        summary["per_group"][group] = _aggregate(group_results)

    for complexity in ("S", "M", "C"):
        complexity_results = [r for r in results if r.brief_complexity == complexity and r.orchestration_success]
        summary["per_complexity"][complexity] = _aggregate(complexity_results)

    summary["paper_ready_tables"]["per_group"] = {
        group: summary["per_group"][group]
        for group in groups
    }
    summary["paper_ready_tables"]["per_complexity"] = {
        complexity: summary["per_complexity"][complexity]
        for complexity in ("S", "M", "C")
    }

    with path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info("汇总已导出: %s", path)
    return summary


def _export_paper_ready_markdown(
    payload: dict[str, Any],
    groups: list[str],
    path: Path,
) -> None:

    def _fmt_num(value: Any) -> str:
        if value is None:
            return "N/A"
        return f"{float(value):.4f}"

    lines: list[str] = [
        "# Ablation Paper-Ready Tables",
        "",
        "## Per Group",
        "",
        "| Group | Runs | LBR | BCC | STVR | CPR@1 | Final Pass | Repair SR | Avg Attempts | Avg Retries | Retried Task Rate | L1 Viol | L1b Viol | L2 Viol | JTR | JCIR | Reuse Char Rate | One-Scene-Only | AvgScenes/NewChar | Lookahead Utility | Keep-Prune Gap | Cutoff Margin |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in groups:
        row = payload.get("per_group", {}).get(group, {})
        if not row or row.get("run_count", 0) == 0:
            continue
        lines.append(
            f"| {group} | {row['run_count']} | {_fmt_num(row.get('avg_logic_bug_rate'))} | {_fmt_num(row.get('avg_bcc_rate'))} | {_fmt_num(row.get('stvr'))} | {_fmt_num(row.get('cpr_at_1'))} | {_fmt_num(row.get('final_pass_rate'))} | {_fmt_num(row.get('repair_success_rate'))} | {_fmt_num(row.get('avg_attempts_per_task'))} | {_fmt_num(row.get('avg_retries_per_task'))} | {_fmt_num(row.get('retried_task_rate'))} | {row.get('pcr_l1_violation_event_count', 0)} | {row.get('pcr_l1b_violation_event_count', 0)} | {row.get('pcr_l2_violation_event_count', 0)} | {_fmt_num(row.get('jit_trigger_rate'))} | {_fmt_num(row.get('jit_character_integration_rate'))} | {_fmt_num(row.get('jit_reused_character_rate'))} | {_fmt_num(row.get('jit_one_scene_only_character_rate'))} | {_fmt_num(row.get('jit_avg_scenes_per_new_character'))} | {_fmt_num(row.get('lookahead_utility_rate'))} | {_fmt_num(row.get('lookahead_keep_prune_gap_avg'))} | {_fmt_num(row.get('lookahead_top1_margin_avg'))} |"
        )

    lines.extend([
        "",
        "## Per Complexity",
        "",
        "| Complexity | Runs | LBR | BCC | STVR | CPR@1 | Final Pass | Repair SR | JTR | JCIR | Reuse Char Rate | One-Scene-Only | Lookahead Utility | Keep-Prune Gap | Cutoff Margin |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for complexity in ("S", "M", "C"):
        row = payload.get("per_complexity", {}).get(complexity, {})
        if not row or row.get("run_count", 0) == 0:
            continue
        lines.append(
            f"| {complexity} | {row['run_count']} | {_fmt_num(row.get('avg_logic_bug_rate'))} | {_fmt_num(row.get('avg_bcc_rate'))} | {_fmt_num(row.get('stvr'))} | {_fmt_num(row.get('cpr_at_1'))} | {_fmt_num(row.get('final_pass_rate'))} | {_fmt_num(row.get('repair_success_rate'))} | {_fmt_num(row.get('jit_trigger_rate'))} | {_fmt_num(row.get('jit_character_integration_rate'))} | {_fmt_num(row.get('jit_reused_character_rate'))} | {_fmt_num(row.get('jit_one_scene_only_character_rate'))} | {_fmt_num(row.get('lookahead_utility_rate'))} | {_fmt_num(row.get('lookahead_keep_prune_gap_avg'))} | {_fmt_num(row.get('lookahead_top1_margin_avg'))} |"
        )

    with path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    logger.info("论文表格 Markdown 已导出: %s", path)


def results_to_dataframe(results: list[AblationRunResult]):
    """将消融实验结果转为 pandas DataFrame。"""
    import pandas as pd
    return pd.DataFrame([r.to_dict() for r in results])


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # 入口处加载 .env
    project_root = Path(__file__).resolve().parents[3]
    load_dotenv(project_root / ".env", override=False)

    parser = argparse.ArgumentParser(description="AIIDE 2026 消融实验运行器")
    parser.add_argument(
        "--briefs",
        type=str,
        default=str(Path(__file__).parent / "briefs" / "all_briefs.json"),
        help="Brief JSON 文件路径",
    )
    parser.add_argument(
        "--groups",
        nargs="*",
        default=["text_memory_iterative"], # None是全选 ["no_graph_bulk", "text_memory_iterative", "graph_only_bulk", "graph_only_iterative", "pcr_only_iterative", "pcr_nsm", "pcr_nsm_judge", "iterative_full", "mcts_full_no_jit", "mcts_full"]
        help="要运行的消融组（默认 graph_only_iterative；传空则按命令行显式指定）。可选: " + ", ".join(ABLATION_CONFIGS.keys()),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="限制使用的 Brief 数量（0=全部）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).parent / "experiment_results" / "ablation"),
        help="结果输出目录",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=20,
        help="全局任务池的最大并发 worker 数（默认 20）",
    )
    parser.add_argument(
        "--summary-scope",
        choices=("all", "current"),
        default="all",
        help="汇总表范围：all=CSV 全量已完成结果；current=仅本次 groups × briefs（默认 all）",
    )

    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "run_ablation.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(threadName)s] [%(name)s] %(levelname)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
    )

    # 加载 Brief
    brief_items = load_briefs(args.briefs)
    if args.limit > 0:
        brief_items = brief_items[:args.limit]
        logger.info("已限制 Brief 数量为 %d", len(brief_items))

    logger.info("加载了 %d 个 Brief", len(brief_items))

    try:
        all_run_results = run_ablation_experiments(
            briefs=brief_items,
            groups=args.groups,
            output_dir=args.output,
            max_workers=args.workers,
            summary_scope=args.summary_scope,
        )

        # 尝试输出 DataFrame
        try:
            df = results_to_dataframe(all_run_results)
            print("\n消融实验结果:")
            print(df.to_string(index=False))
        except ImportError:
            logger.info("pandas 未安装，跳过 DataFrame 输出")

    except KeyboardInterrupt:
        logger.warning("已由内部处理中断逻辑并落盘，程序退出。")
        sys.exit(1)
    except Exception as e:
        logger.error("实验运行异常: %s", e, exc_info=True)
        sys.exit(1)
