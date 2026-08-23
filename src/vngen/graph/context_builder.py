"""
上下文构建器 (Context Builder)。

纯函数模块，负责将 GraphEngine 返回的原始数据转化为
LLM Prompt 可直接使用的上下文字符串。

设计原则：
    - 无状态、无副作用——所有函数只做数据格式化
    - 与 GraphEngine 解耦——接收 dict/list 而非 Neo4j 原生对象
    - 与 Agent 解耦——返回纯字符串，不关心具体 Agent 的 Prompt 结构

使用示例::

    from vngen.graph.context_builder import (
        build_worldview_text,
        build_character_profiles_json,
        build_story_progress_text,
        build_recent_events_text,
    )

    macro = engine.get_macro_context("g1")
    worldview = build_worldview_text(macro)
    progress = build_story_progress_text(macro, current_chapter_id="c2")
"""

from __future__ import annotations

import json
from typing import Any


def build_worldview_text(macro_context: dict[str, Any]) -> str:
    """
    从宏观上下文中提取世界观信息，格式化为 LLM 可读的文本。

    Args:
        macro_context: GraphEngine.get_macro_context() 的返回值。

    Returns:
        格式化的世界观文本。如果输入为空，返回空字符串。
    """
    if not macro_context:
        return ""

    props = macro_context.get("global_props", {})
    parts = []

    if props.get("worldview"):
        parts.append(f"世界观：{props['worldview']}")
    if props.get("core_rules"):
        parts.append(f"核心规则：{props['core_rules']}")
    if props.get("tone"):
        parts.append(f"叙事基调：{props['tone']}")
    if props.get("theme"):
        parts.append(f"主题：{props['theme']}")

    return "\n".join(parts)


def build_character_profiles_json(
    profiles: list[dict[str, Any]],
) -> str:
    """
    将角色人设卡列表格式化为 JSON 字符串。

    只保留对 Agent 有用的字段，过滤掉空值以减少 Token 浪费。

    Args:
        profiles: GraphEngine.get_character_profiles() 的返回值。

    Returns:
        格式化的 JSON 字符串。如果输入为空，返回 "[]"。
    """
    if not profiles:
        return "[]"

    # 按需保留的字段列表（排除内部管理字段）
    keep_fields = [
        "name", "role", "persona", "backstory",
        "strengths", "flaws", "distinctive_behavior",
        "appearance_prompt", "voice_prompt",
        "affection_score", "inventory",
    ]

    cleaned = []
    for p in profiles:
        entry = {k: p[k] for k in keep_fields if k in p and p[k] is not None}
        if entry:
            cleaned.append(entry)

    return json.dumps(cleaned, ensure_ascii=False, indent=2)


def build_story_progress_text(
    macro_context: dict[str, Any],
    current_chapter_id: str = "",
    ordered_chapter_ids: list[str] | None = None,
) -> str:
    """
    从宏观上下文中提取章节进度参考摘要，构建故事进度文本。

    用于 Director Agent 规划新章节时了解全局章节走向，
    避免重复或矛盾的叙事。

    当前实现会排除正在规划的章节本身，
    其余章节摘要都会作为进度参考注入。

    Args:
        macro_context: GraphEngine.get_macro_context() 的返回值。
        current_chapter_id: 当前正在规划的章节 ID（将被排除）。
        ordered_chapter_ids: 章节 ID 的正确顺序列表（由 Planner 输出决定）。
            传入后按此顺序截取，避免依赖图谱字典序排序（c10 < c2 的问题）。
            不传则降级为图谱返回顺序（仅适用于章节数 < 10 的场景）。

    Returns:
        格式化的故事进度文本。如果没有可用章节，返回 "（暂无章节进度参考）"。
    """
    if not macro_context:
        return "（暂无章节进度参考）"
    chapters = macro_context.get("chapters", [])
    ch_by_id = {ch.get("id", ""): ch for ch in chapters}

    # 确定章节的正确顺序：优先用调用方传入的有序列表，否则用图谱返回顺序
    if ordered_chapter_ids:
        ordered = [ch_by_id[cid] for cid in ordered_chapter_ids if cid in ch_by_id]
    else:
        ordered = chapters  # get_macro_context 已按 id 字符串排序（可能有字典序问题）

    # 只保留当前章节之前的章节
    if current_chapter_id:
        current_idx = next(
            (i for i, ch in enumerate(ordered) if ch.get("id") == current_chapter_id),
            None,
        )
        past_chapters = ordered[:current_idx] if current_idx is not None else []
    else:
        past_chapters = ordered

    if not past_chapters:
        return "（暂无章节进度参考）"
    lines = ["以下是章节进度参考摘要（不含当前章节）："]
    for ch in past_chapters:
        ch_id = ch.get("id", "?")
        ch_summary = ch.get("summary", "（无摘要）")
        lines.append(f"- {ch_id}: {ch_summary}")

    return "\n".join(lines)


def build_recent_events_text(
    temporal_scenes: list[dict[str, Any]],
) -> str:
    """
    将时序追溯检索到的近期场景格式化为 LLM 可读的文本。

    用于 Actor Agent 了解近期发生的事件，保持对话连贯性。
    只包含 Scene 级摘要，不包含具体 Beat 台词。

    Args:
        temporal_scenes: GraphEngine.get_temporal_context() 的返回值。

    Returns:
        格式化的近期事件文本。如果没有前序场景，返回 "（这是故事的第一个场景）"。
    """
    if not temporal_scenes:
        return "（这是故事的第一个场景）"

    lines = ["以下是最近发生的场景（按时间正序）："]
    for scene in temporal_scenes:
        sid = scene.get("id", "?")
        bg = scene.get("background", "")
        # 优先用 Compressor 精炼的 scene_summary，降级到 Director 的 event_summary
        summary = scene.get("scene_summary") or scene.get("event_summary", "（无摘要）")
        line = f"- {sid}"
        if bg:
            line += f" [{bg}]"
        line += f": {summary}"
        lines.append(line)

    return "\n".join(lines)


def build_beats_text(beats: list[dict[str, Any]]) -> str:
    """
    将 Beat 列表格式化为 Compressor Agent 可读的对话文本。

    每个 Beat 格式化为 "[speaker] (expression): text [action]"，
    便于 Compressor 快速理解场景内容并提炼摘要。

    Args:
        beats: Beat 字典列表，每个包含 speaker/text/action/expression。

    Returns:
        格式化的对话文本。如果输入为空，返回 "（无对话内容）"。
    """
    if not beats:
        return "（无对话内容）"

    lines = []
    for b in beats:
        speaker = b.get("speaker", "???")
        text = b.get("text", "")
        action = b.get("action", "")
        expression = b.get("expression", "")

        line = f"[{speaker}]"
        if expression and expression != "neutral":
            line += f" ({expression})"
        line += f": {text}"
        if action:
            line += f" *{action}*"
        lines.append(line)

    return "\n".join(lines)


def build_character_summaries_for_judge(
    profiles: list[dict[str, Any]],
) -> str:
    """
    构建精简的角色状态摘要，供 JudgeAgent 语义推理使用。

    只保留与语义推理直接相关的字段（persona/flaws/affection_score/inventory），
    排除 backstory/appearance_prompt/voice_prompt 等对裁判无用的字段，
    减少 Token 消耗并提高裁判焦点。

    Args:
        profiles: GraphEngine.get_character_profiles() 的返回值。

    Returns:
        格式化的角色摘要文本，每个角色约 3-4 行。如果无角色返回提示字符串。
    """
    if not profiles:
        return "（尚无角色）"

    lines = []
    for p in profiles:
        name = p.get("name", "?")
        role = p.get("role", "")
        persona = p.get("persona", "")
        flaws = p.get("flaws", "")
        affection = p.get("affection_score", 0)
        inventory = p.get("inventory") or []

        entry = f"【{name}】({role})"
        if persona:
            entry += f"\n  性格：{persona}"
        if flaws:
            entry += f"\n  缺陷：{flaws}"
        entry += f"\n  当前状态：好感度={affection}，持有={'、'.join(inventory) if inventory else '无'}"
        lines.append(entry)

    return "\n\n".join(lines)


def build_narrative_states_text(
    narrative_states: dict[str, dict[str, Any]],
) -> str:
    """
    将各角色的当前叙事状态格式化为 LLM 可读的文本。

    供 actor_plan prompt 注入，让 LLM 在 Plan 阶段能正确填写
    state_transitions.from_value（该值必须与图谱中的当前状态完全一致）。

    Args:
        narrative_states: { character_name: NarrativeState 属性字典 } 的映射。

    Returns:
        格式化文本。如果为空，返回 "（无叙事状态记录）"。
    """
    if not narrative_states:
        return "（无叙事状态记录）"

    lines = []
    for name, state in narrative_states.items():
        emotional = state.get("emotional_state", "平静")
        relationship = state.get("relationship_stage", "陌生人")
        flags = state.get("active_flags") or []
        flags_str = "、".join(flags) if flags else "无"
        lines.append(
            f"【{name}】情绪={emotional}，关系阶段={relationship}，剧情标记=[{flags_str}]"
        )

    return "\n".join(lines)


def build_world_state_for_director(
    profiles: list[dict[str, Any]],
) -> str:
    """
    为 Director Agent 构建精简的 world_state JSON 字符串。

    Director 的职责是规划 Scene 结构（背景/BGM/出场角色/剧情走向），
    只需要角色的核心性格、好感度和持有物——不需要外观描述、声线描述、
    完整背景故事等供 Actor/Artist/Musician 使用的字段。

    字段白名单：name, role, persona, flaws, affection_score, inventory。
    相比 raw_profiles（约 8-10 个字段），可减少约 50% 的 token。

    Args:
        profiles: GraphEngine.get_character_profiles() 的返回值。

    Returns:
        过滤后的 JSON 字符串。如果输入为空，返回 "[]"。
    """
    if not profiles:
        return "[]"

    keep = {"name", "role", "persona", "flaws", "affection_score", "inventory"}
    filtered = [
        {k: v for k, v in p.items() if k in keep and v is not None}
        for p in profiles
    ]
    return json.dumps(filtered, ensure_ascii=False)


def build_character_profiles_for_artist(
    profiles: list[dict[str, Any]],
    characters_present: list[str] | None = None,
) -> str:
    """
    为 Artist Agent 构建精简的角色外观 JSON。

    只保留 name / appearance_prompt / distinctive_behavior。
    appearance_anchor 由 build_anchor_profiles_for_artist() 单独注入 {character_anchors} 区块，
    不在此处重复，避免 LLM 收到两份格式不一致的锚点信息。
    过滤逻辑：
      - 若 characters_present 指定，只保留本场景出场角色
      - 同时要求 appearance_prompt 不为空（无外观描述的角色不注入）

    Args:
        profiles: GraphEngine.get_character_profiles() 的返回值。
        characters_present: 本场景出场的角色名列表（可选，None 则不过滤）。
    """
    if not profiles:
        return "[]"

    if characters_present:
        present_set = set(characters_present)
        profiles = [p for p in profiles if p.get("name") in present_set]

    keep = {"name", "appearance_prompt", "distinctive_behavior"}
    filtered = [
        {k: v for k, v in p.items() if k in keep and v is not None and v != ""}
        for p in profiles
        if p.get("appearance_prompt")
    ]
    return json.dumps(filtered, ensure_ascii=False)


def build_character_profiles_for_musician(
    profiles: list[dict[str, Any]],
    characters_present: list[str] | None = None,
) -> str:
    """
    为 Musician Agent 构建精简的角色声线 JSON。

    只保留 name / voice_prompt / persona。
    voice_anchor 由 build_anchor_profiles_for_musician() 单独注入 {character_anchors} 区块，
    不在此处重复，避免 LLM 收到两份格式不一致的锚点信息。
    过滤逻辑：
      - 若 characters_present 指定，只保留本场景出场角色
      - 同时要求 voice_prompt 不为空（无声线描述的角色不注入）

    Args:
        profiles: GraphEngine.get_character_profiles() 的返回值。
        characters_present: 本场景出场的角色名列表（可选，None 则不过滤）。
    """
    if not profiles:
        return "[]"

    if characters_present:
        present_set = set(characters_present)
        profiles = [p for p in profiles if p.get("name") in present_set]

    keep = {"name", "voice_prompt", "persona"}
    filtered = [
        {k: v for k, v in p.items() if k in keep and v is not None and v != ""}
        for p in profiles
        if p.get("voice_prompt")
    ]
    return json.dumps(filtered, ensure_ascii=False)


def build_anchor_profiles_for_artist(
    profiles: list[dict[str, Any]],
    characters_present: list[str] | None = None,
) -> str:
    """
    为 Artist Agent 构建视觉锚点文本。

    只保留 name + appearance_anchor + appearance_anchor_image_url，过滤无锚点角色。
    可选按 characters_present 过滤（只返回本场景出场角色），
    避免把不在场的角色锚点也传给 LLM。

    输出格式（每个角色两行）：
        【角色名】<appearance_anchor 文本>
        [REF_IMAGE: <url>]   ← 仅当 image_url 非空时出现

    image_url 可用于 SD/ComfyUI 中 IP-Adapter 的参考图输入，
    mock 模式下为 "mock://anchor/{name}.png" 占位字符串。

    Args:
        profiles: GraphEngine.get_character_profiles() 的返回值。
        characters_present: 本场景出场的角色名列表（可选）。

    Returns:
        格式化文本。如果没有任何有效锚点，返回 "（无视觉锚点记录）"。
    """
    filtered = profiles
    if characters_present:
        present_set = set(characters_present)
        filtered = [p for p in profiles if p.get("name") in present_set]

    lines = []
    for p in filtered:
        anchor = p.get("appearance_anchor", "")
        if not anchor:
            continue
        lines.append(f"【{p['name']}】{anchor}")
        image_url = p.get("appearance_anchor_image_url", "")
        if image_url:
            lines.append(f"  [REF_IMAGE: {image_url}]")
    return "\n".join(lines) if lines else "（无视觉锚点记录）"


def build_anchor_profiles_for_musician(
    profiles: list[dict[str, Any]],
    characters_present: list[str] | None = None,
) -> str:
    """
    为 Musician Agent 构建声线锚点文本。

    只保留 name + voice_anchor，过滤无锚点角色。
    可选按 characters_present 过滤（只返回本场景出场角色）。

    Args:
        profiles: GraphEngine.get_character_profiles() 的返回值。
        characters_present: 本场景出场的角色名列表（可选）。

    Returns:
        格式化文本，每行 "【角色名】声线锚点"。
        如果没有任何有效锚点，返回 "（无声线锚点记录）"。
    """
    filtered = profiles
    if characters_present:
        present_set = set(characters_present)
        filtered = [p for p in profiles if p.get("name") in present_set]

    lines = []
    for p in filtered:
        anchor = p.get("voice_anchor", "")
        if anchor:
            lines.append(f"【{p['name']}】{anchor}")
    return "\n".join(lines) if lines else "（无声线锚点记录）"


def build_semantic_context_text(
    semantic_results: list[dict[str, Any]],
    label: str = "Scene",
) -> str:
    """
    将语义检索结果格式化为 LLM 可读的参考文本。

    用于向 Agent 提供与当前任务语义相关的历史场景/章节信息，
    帮助 LLM 回收伏笔、保持叙事一致性。

    Args:
        semantic_results: GraphEngine.get_semantic_context() 的返回值。
        label: 节点标签，用于格式化标题。

    Returns:
        格式化的语义关联上下文文本。
        如果没有检索结果，返回空字符串（不注入 Prompt）。
    """
    if not semantic_results:
        return ""

    lines = [f"以下是与当前内容语义相关的 {label} 参考（按相关度排序）："]
    for i, node in enumerate(semantic_results, 1):
        node_id = node.get("id", "?")
        score = node.get("_score", 0)
        summary = node.get("scene_summary") or node.get("event_summary") or node.get("summary", "（无摘要）")

        line = f"{i}. [{node_id}] (相关度: {score:.2f}): {summary}"
        lines.append(line)

    return "\n".join(lines)
