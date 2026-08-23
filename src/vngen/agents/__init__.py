"""
智能体模块 (Agent Module)。

包含所有子 Agent 的实现及其输出模型。
"""

from vngen.agents.actor_agent import ActorAgent, ActorOutput, BeatPlan, StateUpdate
from vngen.agents.artist_agent import ArtistAgent, ArtistOutput
from vngen.agents.casting_agent import CastingAgent, CastingOutput
from vngen.agents.compressor_agent import (
    CompressorAgent,
    ChapterCompression,
    SceneCompression,
)
from vngen.agents.director_agent import (
    DirectorAgent,
    DirectorOutput,
    ScenePlan,
    SceneTransition,
)
from vngen.agents.judge_agent import JudgeAgent, JudgeResult
from vngen.agents.musician_agent import MusicianAgent, MusicianOutput
from vngen.agents.planner_agent import (
    CharacterBrief,
    ChapterPlan,
    PlannerAgent,
    PlannerOutput,
)

__all__ = [
    "PlannerAgent",
    "PlannerOutput",
    "ChapterPlan",
    "CharacterBrief",
    "CastingAgent",
    "CastingOutput",
    "CompressorAgent",
    "SceneCompression",
    "ChapterCompression",
    "DirectorAgent",
    "DirectorOutput",
    "ScenePlan",
    "SceneTransition",
    "ActorAgent",
    "ActorOutput",
    "BeatPlan",
    "StateUpdate",
    "ArtistAgent",
    "ArtistOutput",
    "MusicianAgent",
    "MusicianOutput",
    "JudgeAgent",
    "JudgeResult",
]
