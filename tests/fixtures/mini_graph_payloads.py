"""
测试用微型图谱数据。

提供预定义的种子数据、节点属性和 Mock LLM 响应，
用于单元测试中快速构建测试场景。
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# init_graph() 种子数据
# ---------------------------------------------------------------------------

MINI_SEED_DATA = {
    "nodes": [
        {
            "type": "Global",
            "properties": {
                "id": "g1",
                "theme": "校园日常",
                "goal": "寻找真相",
                "worldview": "现代日本校园，樱花盛开的春天，学生们过着普通的高中生活",
                "core_rules": "没有超自然元素，一切基于现实逻辑",
                "tone": "温馨日常、轻度悬疑",
            },
        },
        {
            "type": "Chapter",
            "properties": {"id": "c1", "summary": "第一章：入学仪式"},
        },
        {
            "type": "Chapter",
            "properties": {"id": "c2", "summary": "第二章：社团活动"},
        },
        {
            "type": "Scene",
            "properties": {
                "id": "s1_1",
                "background": "教室",
                "bgm": "轻快校园曲",
                "event_summary": "主角与女主角相遇",
            },
        },
        {
            "type": "Beat",
            "properties": {
                "id": "b1_1_1",
                "speaker": "Alice",
                "text": "你好，我是 Alice",
                "action": "微笑着挥手",
                "expression": "smile",
            },
        },
        {
            "type": "Character",
            "properties": {
                "name": "Alice",
                "role": "main",
                "persona": "认真负责的学生会长，总是把别人的需求放在自己前面",
                "backstory": "小学时最好的朋友转学离开，从此变得害怕与人建立深层关系",
                "strengths": "组织能力强，善于倾听，学业优秀",
                "flaws": "过度承担责任，不善于表达自己的真实感受",
                "appearance_prompt": "anime girl, long brown hair, school uniform, gentle eyes, student council badge",
                "voice_prompt": "温柔沉稳的女声，语速适中，偶尔会突然变得严肃",
                "affection_score": 0,
                "inventory": [],
            },
        },
        {
            "type": "Character",
            "properties": {
                "name": "Bob",
                "role": "side",
                "persona": "随性的文学社社长，看似漫不经心但观察力惊人",
                "backstory": "家庭关系紧张，用幽默和漫不经心掩饰内心的不安",
                "strengths": "文采出众，善于观察细节，幽默感强",
                "flaws": "逃避严肃话题，不愿正视自己的问题",
                "appearance_prompt": "anime boy, messy black hair, school uniform loosely worn, reading a book",
                "voice_prompt": "略带慵懒的男声，语速偏慢，喜欢在句尾加上俏皮的语气词",
                "affection_score": 0,
                "inventory": ["笔记本"],
            },
        },
    ],
    "relations": [
        {
            "type": "HAS_CHAPTER",
            "from": {"node_type": "Global", "primary_key_field": "id", "primary_key_value": "g1"},
            "to": {"node_type": "Chapter", "primary_key_field": "id", "primary_key_value": "c1"},
            "properties": {},
        },
        {
            "type": "HAS_CHAPTER",
            "from": {"node_type": "Global", "primary_key_field": "id", "primary_key_value": "g1"},
            "to": {"node_type": "Chapter", "primary_key_field": "id", "primary_key_value": "c2"},
            "properties": {},
        },
        {
            "type": "HAS_CHARACTER",
            "from": {"node_type": "Global", "primary_key_field": "id", "primary_key_value": "g1"},
            "to": {"node_type": "Character", "primary_key_field": "name", "primary_key_value": "Alice"},
            "properties": {},
        },
        {
            "type": "HAS_CHARACTER",
            "from": {"node_type": "Global", "primary_key_field": "id", "primary_key_value": "g1"},
            "to": {"node_type": "Character", "primary_key_field": "name", "primary_key_value": "Bob"},
            "properties": {},
        },
        {
            "type": "HAS_SCENE",
            "from": {"node_type": "Chapter", "primary_key_field": "id", "primary_key_value": "c1"},
            "to": {"node_type": "Scene", "primary_key_field": "id", "primary_key_value": "s1_1"},
            "properties": {},
        },
        {
            "type": "HAS_BEAT",
            "from": {"node_type": "Scene", "primary_key_field": "id", "primary_key_value": "s1_1"},
            "to": {"node_type": "Beat", "primary_key_field": "id", "primary_key_value": "b1_1_1"},
            "properties": {},
        },
    ],
}


# ---------------------------------------------------------------------------
# Mock LLM 响应 JSON（用于 Agent 测试）
# ---------------------------------------------------------------------------

MOCK_PLANNER_RESPONSE = (
    '{"global_id": "g1", "theme": "mystery", "goal": "find truth", '
    '"worldview": "Modern Japanese high school campus in spring", '
    '"core_rules": "No supernatural elements, realistic logic only", '
    '"tone": "warm daily life, light mystery", '
    '"chapters": ['
    '{"chapter_id": "c1", "summary": "opening chapter"}, '
    '{"chapter_id": "c2", "summary": "rising action"}'
    '], '
    '"character_briefs": ['
    '{"name": "Alice", "role": "main", "one_line_intro": "Responsible student council president who hides her loneliness"}, '
    '{"name": "Bob", "role": "side", "one_line_intro": "Laid-back literary club president with keen observation skills"}'
    ']}'
)

MOCK_CASTING_ALICE_RESPONSE = (
    '{"name": "Alice", "role": "main", '
    '"persona": "Responsible student council president who always puts others first, hiding her own loneliness behind a mask of competence", '
    '"backstory": "Her best friend transferred away in elementary school, leaving her afraid of deep connections", '
    '"strengths": "Strong organizational skills, excellent listener, top academic performer", '
    '"flaws": "Takes on too much responsibility, unable to express her true feelings", '
    '"distinctive_behavior": "Always adjusts her student council badge when nervous, speaks in carefully measured sentences", '
    '"appearance_prompt": "anime girl, long brown hair with side braid, school uniform, gentle amber eyes, student council badge on lapel, soft lighting", '
    '"voice_prompt": "Gentle and calm female voice, moderate pace, occasionally becomes stern and formal"}'
)

MOCK_CASTING_BOB_RESPONSE = (
    '{"name": "Bob", "role": "side", '
    '"persona": "Laid-back literary club president with keen observation skills", '
    '"backstory": "Prefers reading over socializing, but secretly cares about his friends", '
    '"strengths": "Sharp logic, calm under pressure", '
    '"flaws": "Indifferent, lacks motivation", '
    '"distinctive_behavior": "Always sighs before speaking, reads a book in class", '
    '"appearance_prompt": "anime boy, messy dark hair, glasses, school uniform", '
    '"voice_prompt": "Calm and slightly lazy male voice"}'
)

MOCK_DIRECTOR_PLAN_RESPONSE = (
    '{"scenes": ['
    '{"scene_id": "s1_1", "location": "classroom", "narrative_goal": "first encounter", '
    '"mood": "calm", "characters_present": ["Alice", "Bob"]}, '
    '{"scene_id": "s1_2", "location": "corridor", "narrative_goal": "mysterious note", '
    '"mood": "tense", "characters_present": ["Alice", "Bob"]}'
    '], "transitions": ['
    '{"from_scene_id": "s1_1", "to_scene_id": "s1_2", "type": "NEXT", "condition": null}'
    ']}'
)

MOCK_DIRECTOR_REALIZE_RESPONSE = (
    '{"scenes": ['
    '{"scene_id": "s1_1", "background": "classroom", "bgm": "calm", '
    '"event_summary": "first encounter"}, '
    '{"scene_id": "s1_2", "background": "corridor", "bgm": "tense", '
    '"event_summary": "mysterious note"}'
    ']}'
)

MOCK_ACTOR_PLAN_RESPONSE = (
    '{"beats": ['
    '{"beat_id": "b1_1_1", "speaker": "Alice", "intent": "greet Bob", "emotional_direction": "friendly", "expected_state_changes": ["affection_score+1"]}, '
    '{"beat_id": "b1_1_2", "speaker": "Bob", "intent": "reply to Alice", "emotional_direction": "calm", "expected_state_changes": []}'
    ']}'
)

MOCK_ACTOR_REALIZE_RESPONSE = (
    '{"beats": ['
    '{"beat_id": "b1_1_1", "speaker": "Alice", "text": "你好", '
    '"action": "挥手", "expression": "smile", "state_updates": ['
    '{"character_name": "Alice", "key": "affection_score", "op": "add", "value": "+1"}'
    ']}, '
    '{"beat_id": "b1_1_2", "speaker": "Bob", "text": "你也好", '
    '"action": "点头", "expression": "neutral", "state_updates": []}'
    ']}'
)

MOCK_ACTOR_RESPONSE = MOCK_ACTOR_REALIZE_RESPONSE

MOCK_ARTIST_RESPONSE = (
    '{"scene_id": "s1", "background_prompt": "sunny anime classroom, '
    'morning light, sakura trees outside window", '
    '"character_sprite_prompts": {"Alice": "anime girl, school uniform, brown hair, smile"}, '
    '"expression_prompts": ["anime girl face, happy expression, blush"], '
    '"prop_prompts": ["school notebook, pen, detailed"]}'
)

MOCK_MUSICIAN_RESPONSE = (
    '{"scene_id": "s1", "bgm_prompt": "soft piano, school life theme, '
    'warm and gentle, 90bpm", '
    '"voice_prompt_map": {"Alice": "young female, warm tone, gentle"}, '
    '"sfx_prompts": ["classroom door sliding open", "footsteps on tile floor"]}'
)
