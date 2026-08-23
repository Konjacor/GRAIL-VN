"""
项目全局配置 (Settings)。

从环境变量和 .env 文件加载运行时配置。
使用 pydantic-settings 实现自动化的类型校验和默认值管理。

配置优先级（高 → 低）：
    1. 系统环境变量
    2. .env 文件
    3. 代码中的默认值
"""

import functools
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    VNGen 运行时配置。

    所有配置项都可通过环境变量或 .env 文件设置。

    Attributes:
        neo4j_uri: Neo4j 连接地址。
        neo4j_user: Neo4j 用户名。
        neo4j_password: Neo4j 密码。
        neo4j_database: Neo4j 数据库名称。
        llm_provider: LLM 后端名称（deepseek/mock/openai/gemini）。
    """

    # ---- Neo4j 连接参数 ----
    neo4j_uri: str = Field(
        default="bolt://localhost:7687",
        alias="NEO4J_URI",
        description="Neo4j 数据库连接地址",
    )
    neo4j_user: str = Field(
        default="neo4j",
        alias="NEO4J_USER",
        description="Neo4j 用户名",
    )
    neo4j_password: str = Field(
        default="neo4j",
        alias="NEO4J_PASSWORD",
        description="Neo4j 密码",
    )
    neo4j_database: str = Field(
        default="neo4j",
        alias="NEO4J_DATABASE",
        description="Neo4j 数据库名称",
    )

    # ---- LLM Provider 配置 ----
    llm_provider: str = Field(
        default="deepseek",
        alias="LLM_PROVIDER",
        description="LLM 后端名称：deepseek / mock / openai / gemini",
    )
    gemini_api_key: str | None = Field(default=None, description="Gemini API 密钥")
    gemini_model_name: str = Field(default="gemini-2.5-pro", description="Gemini 模型名称")

    kimi_api_key: str | None = Field(default=None, description="Kimi (Moonshot) API 密钥")
    kimi_model_name: str = Field(default="moonshot-v1-128k", description="Kimi 模型名称")

    qwen_api_key: str | None = Field(default=None, description="Qwen API 密钥")
    qwen_model_name: str = Field(default="qwen-long", description="Qwen 模型名称")

    # ---- 编排器运行配置 ----
    plan_mode: str = Field(
        default="free",
        alias="PLAN_MODE",
        description="规划模式，'four_act' 使用四幕剧结构，'free' 使用自由分章",
    )
    generation_mode: str = Field(
        default="bulk",
        alias="GENERATION_MODE",
        description=(
            "内容生成模式：'bulk'（批量，一次 LLM 调用生成所有元素，使用 Prompt 软约束）"
            " / 'iterative'（迭代，循环调用 LLM 逐个生成，硬约束数量）"
            " / 'mcts'（树状蒙特卡洛，带质量剪枝的分支生成）。"
        ),
    )
    iterative_default_beat_count: int = Field(
        default=5,
        alias="ITERATIVE_DEFAULT_BEAT_COUNT",
        description=(
            "[Iterative] 迭代模式下 TARGET_BEAT_COUNT=0 时的降级阈值。"
            "仅用于决定是否降级为 bulk 模式，不作为实际生成数量"
        ),
    )
    mcts_top_k: int = Field(
        default=2,
        alias="MCTS_TOP_K",
        description="[MCTS] 每次分支生成保留的 Top-K 高质量分支数量",
    )
    enable_artist: bool = Field(
        default=True,
        alias="ENABLE_ARTIST",
        description="是否启用 Artist Agent 生成视觉资源提示词",
    )
    enable_musician: bool = Field(
        default=True,
        alias="ENABLE_MUSICIAN",
        description="是否启用 Musician Agent 生成音频资源提示词",
    )
    enable_anchor: bool = Field(
        default=True,
        alias="ENABLE_ANCHOR",
        description=(
            "是否在 Casting 阶段生成角色视觉/声线锚点（appearance_anchor/voice_anchor）。"
            "关闭后 Artist/Musician 退化为无锚点模式，仍可运行但跨场景一致性无保证"
        ),
    )

    # ---- 图片生成 API 配置 ----
    image_api_provider: str = Field(
        default="mock",
        alias="IMAGE_API_PROVIDER",
        description=(
            "图片生成 API 后端：mock（返回占位 URL）/ stable_diffusion / dall_e / comfyui。"
            "设为 mock 时不调用真实 API，appearance_anchor_image_url 存储占位字符串"
        ),
    )
    image_api_key: str = Field(
        default="",
        alias="IMAGE_API_KEY",
        description="图片生成 API 密钥（stable_diffusion/dall_e/comfyui 等真实 provider 需要）",
    )
    image_api_endpoint: str = Field(
        default="",
        alias="IMAGE_API_ENDPOINT",
        description="图片生成 API Endpoint（自托管 SD/ComfyUI 需要，如 http://localhost:7860）",
    )

    # ---- 音频生成 API 配置 ----
    audio_api_provider: str = Field(
        default="mock",
        alias="AUDIO_API_PROVIDER",
        description=(
            "音频生成 API 后端：mock（返回占位 URL）/ suno / udio / elevenlabs。"
            "设为 mock 时不调用真实 API，voice_anchor_audio_url 存储占位字符串"
        ),
    )
    audio_api_key: str = Field(
        default="",
        alias="AUDIO_API_KEY",
        description="音频生成 API 密钥（suno/udio/elevenlabs 等真实 provider 需要）",
    )

    pcr_max_retries: int = Field(
        default=2,
        alias="PCR_MAX_RETRIES",
        description="PCR 管线中 Constrain 失败时的最大重试次数",
    )
    enable_pgcr: bool = Field(
        default=True,
        alias="ENABLE_PGCR",
        description="是否启用 Plan-Constrain-Realize 管线。关闭后保留 plan+realize，但跳过 Constrain 与重试",
    )
    enable_graph_reads: bool = Field(
        default=True,
        alias="ENABLE_GRAPH_READS",
        description="是否允许 generation-time 的图谱读取。关闭后仅保留 post-generation 写图、编译与评测链路",
    )
    enable_text_memory: bool = Field(
        default=False,
        alias="ENABLE_TEXT_MEMORY",
        description="是否在关闭图读取时启用纯文本 rolling memory 作为生成上下文",
    )

    # ---- 节点生成数量配置 ----
    # 0 表示让 LLM 自由发挥，大于 0 表示向 LLM 施加严格的数量约束
    target_chapter_count: int = Field(
        default=0,
        alias="TARGET_CHAPTER_COUNT",
        description="期望生成的章节数（四幕剧模式下此配置无效，强制为4）",
    )
    target_scene_count: int = Field(
        default=0,
        alias="TARGET_SCENE_COUNT",
        description=(
            "场景数量约束。bulk 模式下表示每章目标场景数；"
            "iterative/mcts 模式下表示每条分支路径的最大场景数（0为自由发挥）"
        ),
    )
    max_scenes_per_chapter_hard: int = Field(
        default=0,
        alias="MAX_SCENES_PER_CHAPTER_HARD",
        description="每章允许生成的最大场景总数硬上限（0为不限制）。主要用于控制 Iterative/MCTS 模式下分支过度膨胀",
    )
    target_beat_count: int = Field(
        default=0,
        alias="TARGET_BEAT_COUNT",
        description="每个场景期望生成的Beat数（0为自由发挥）",
    )
    max_branches_per_scene: int = Field(
        default=2,
        alias="MAX_BRANCHES_PER_SCENE",
        description="每个场景允许产生的最大分支数（用于控制 MCTS 剪枝测试）",
    )
    enable_jit_casting: bool = Field(
        default=True,
        alias="ENABLE_JIT_CASTING",
        description="是否允许 Director 遇到未知角色时触发 JIT Casting 自动创建角色",
    )
    enable_jit_character_boost: bool = Field(
        default=True,
        alias="ENABLE_JIT_CHARACTER_BOOST",
        description="是否启用 JIT 角色触发增强策略（按章节注入少量新角色以提高动态选角触发率）",
    )
    jit_min_new_char_per_chapter: int = Field(
        default=1,
        alias="JIT_MIN_NEW_CHAR_PER_CHAPTER",
        description="每章期望至少引入的新角色数量（仅用于 JIT 增强注入策略）",
    )
    jit_max_new_char_per_chapter: int = Field(
        default=2,
        alias="JIT_MAX_NEW_CHAR_PER_CHAPTER",
        description="每章通过 JIT 增强策略最多注入的新角色数量上限",
    )
    jit_new_char_cooldown_scenes: int = Field(
        default=2,
        alias="JIT_NEW_CHAR_COOLDOWN_SCENES",
        description="JIT 增强注入的场景冷却间隔（场景数）",
    )

    # ---- 消融实验开关 (Ablation Toggles) ----
    # 以下开关用于控制各 Phase 特性的启用/禁用。
    # 关闭某个开关后，对应的功能会被跳过，但不影响其他模块运行。
    # 典型消融实验组合：
    #   全开（默认）: ENABLE_TEMPORAL_CONTEXT=true, ENABLE_STORY_PROGRESS=true,
    #                  ENABLE_COMPRESSOR=true, EMBEDDING_PROVIDER=<real>
    #   去掉 Phase 1: ENABLE_TEMPORAL_CONTEXT=false, ENABLE_STORY_PROGRESS=false
    #   去掉 Phase 2: ENABLE_COMPRESSOR=false
    #   去掉 Phase 3: EMBEDDING_PROVIDER=placeholder
    enable_temporal_context: bool = Field(
        default=True,
        alias="ENABLE_TEMPORAL_CONTEXT",
        description=(
            "[Phase 1] 是否启用时序追溯检索。"
            "关闭后 Actor 不会收到 recent_events 上下文"
        ),
    )
    enable_story_progress: bool = Field(
        default=True,
        alias="ENABLE_STORY_PROGRESS",
        description=(
            "[Phase 1] 是否启用故事进度注入。"
            "关闭后 Director 不会收到已完成章节的摘要"
        ),
    )
    enable_compressor: bool = Field(
        default=True,
        alias="ENABLE_COMPRESSOR",
        description=(
            "[Phase 2] 是否启用压缩器 Agent。"
            "关闭后 Scene/Chapter 摘要保持 Director 的原始输出，"
            "不经过 Compressor 精炼，也不会存储 embedding"
        ),
    )

    # ---- 叙事状态机开关（消融实验用）----
    # 典型消融实验组合：
    #   Baseline（无 NSM）:       ENABLE_NARRATIVE_STATE=false
    #   仅字段级:                 ENABLE_NARRATIVE_STATE=true, STATE_PATH=false, JUDGE=false
    #   +路径级:                  ENABLE_NARRATIVE_STATE=true, JUDGE=false
    #   +语义 Judge:              ENABLE_NARRATIVE_STATE=true, STATE_PATH=false
    #   完整系统（默认）:          全 true
    enable_narrative_state: bool = Field(
        default=True,
        alias="ENABLE_NARRATIVE_STATE",
        description=(
            "[NSM 总开关] 是否启用叙事状态机。"
            "关闭后跳过所有 NarrativeState 相关逻辑，系统退化到原始行为"
        ),
    )
    enable_constrain_field: bool = Field(
        default=True,
        alias="ENABLE_CONSTRAIN_FIELD",
        description=(
            "[NSM / Layer 1a] 是否启用字段级 Constrain 校验。"
            "包括 inventory remove 合法性等字段值检查"
        ),
    )
    enable_constrain_state_path: bool = Field(
        default=True,
        alias="ENABLE_CONSTRAIN_STATE_PATH",
        description=(
            "[NSM / Layer 1b] 是否启用状态迁移路径校验。"
            "验证 BeatIntent.state_transitions 的 from_value 是否与图上当前状态一致"
        ),
    )
    enable_constrain_judge: bool = Field(
        default=True,
        alias="ENABLE_CONSTRAIN_JUDGE",
        description=(
            "[NSM / Layer 2] 是否启用 JudgeAgent 语义一致性校验。"
            "仅 Layer 1 全部通过后触发"
        ),
    )
    enable_state_snapshot: bool = Field(
        default=True,
        alias="ENABLE_STATE_SNAPSHOT",
        description=(
            "[NSM] 是否在场景结束后写入 NarrativeState 快照节点。"
            "关闭后路径校验不可用（无节点可查）"
        ),
    )
    enable_branch_evaluation: bool = Field(
        default=False,
        alias="ENABLE_BRANCH_EVALUATION",
        description=(
            "[Branch] 是否在 Actor 阶段根据当前 NarrativeState 评估 BRANCH 条件，"
            "对不可达分支只写 branch_status=latent 而跳过完整 beat 生成。"
            "需要 enable_narrative_state=True 且 Director 已生成 condition_predicate（优化C）。"
        ),
    )

    # ---- Narrator Agent 配置 ----
    enable_narrator: bool = Field(
        default=True,
        alias="ENABLE_NARRATOR",
        description=(
            "[Narrator] 是否启用旁白 Agent 在 Scene/Chapter 边界生成过渡旁白 Beat。"
            "关闭后不插入任何边界旁白，等同于原始行为"
        ),
    )
    enable_scene_transition_beats: bool = Field(
        default=True,
        alias="ENABLE_SCENE_TRANSITION_BEATS",
        description=(
            "[Narrator] 是否生成 Scene 级别的旁白 Beat（scene_start / scene_end）。"
            "ENABLE_NARRATOR=false 时此开关无效"
        ),
    )
    enable_chapter_transition_beats: bool = Field(
        default=True,
        alias="ENABLE_CHAPTER_TRANSITION_BEATS",
        description=(
            "[Narrator] 是否生成 Chapter 级别的旁白 Beat（chapter_start / chapter_end）。"
            "ENABLE_NARRATOR=false 时此开关无效"
        ),
    )
    narrator_beat_max_chars: int = Field(
        default=80,
        alias="NARRATOR_BEAT_MAX_CHARS",
        description=(
            "[Narrator] 旁白 Beat 文本的最大字符数。"
            "控制旁白长度，避免过长旁白影响 VN 节奏"
        ),
    )
    narrator_temperature: float = Field(
        default=0.8,
        alias="NARRATOR_TEMPERATURE",
        description=(
            "[Narrator] 旁白生成温度（0.0-1.0）。"
            "较高值增强创意性，较低值提升稳定性"
        ),
    )
    narrator_max_tokens: int = Field(
        default=512,
        alias="NARRATOR_MAX_TOKENS",
        description="[Narrator] 旁白生成的最大输出 token 数",
    )

    # ---- 图谱检索配置 ----
    temporal_lookback: int = Field(
        default=3,
        alias="TEMPORAL_LOOKBACK",
        description="时序追溯检索的回溯场景数（沿 NEXT|BRANCH 关系逆向回溯 N 个场景）",
    )

    # ---- Embedding 与向量检索配置 ----
    # TODO: 接入真实 Embedding 模型时，将 embedding_provider 改为对应的名称
    embedding_provider: str = Field(
        default="placeholder",
        alias="EMBEDDING_PROVIDER",
        description=(
            "Embedding 模型后端名称。'placeholder' 为占位（向量功能不可用），"
            "接入后可选 'openai' / 'sentence_transformers' 等"
        ),
    )
    embedding_dimension: int = Field(
        default=1536,
        alias="EMBEDDING_DIMENSION",
        description=(
            "Embedding 向量维度。需与所选模型匹配，例如：\n"
            "  - OpenAI text-embedding-3-small: 1536\n"
            "  - BAAI/bge-m3: 1024\n"
            "  - all-MiniLM-L6-v2: 384"
        ),
    )
    embedding_similarity: str = Field(
        default="cosine",
        alias="EMBEDDING_SIMILARITY",
        description="Neo4j 向量索引的相似度函数，可选 'cosine' / 'euclidean'",
    )
    semantic_search_top_k: int = Field(
        default=5,
        alias="SEMANTIC_SEARCH_TOP_K",
        description="语义相似度检索返回的最大节点数",
    )

    # ---- 可复现性配置 ----
    llm_seed: Optional[int] = Field(
        default=None,
        alias="LLM_SEED",
        description=(
            "LLM 调用的随机种子。设置后（如 LLM_SEED=42）可在支持 seed 参数的 "
            "Provider（DeepSeek/OpenAI）中复现相同输出，用于消融实验对照。"
            "不设置（默认）则每次调用结果随机。"
        ),
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # 忽略 .env 中未定义的多余变量
    )


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    获取全局配置单例。

    结果被缓存，避免每次调用重新解析环境变量。
    测试时如需使用不同配置，可调用 get_settings.cache_clear() 清除缓存。

    Returns:
        Settings: 经过校验的配置对象。
    """
    return Settings()
