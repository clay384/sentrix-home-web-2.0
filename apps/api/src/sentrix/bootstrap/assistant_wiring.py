"""问答回合与检索的装配根。

HTTP 路由与进程内回合执行器共用同一份接线；执行器不能反向依赖 api 层。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from sentrix.application.assistant.memory_adapter import MemoryToolAdapter
from sentrix.application.assistant.run_turn import RunTurn
from sentrix.bootstrap.memory_wiring import build_memory_engine
from sentrix.domain.assistant.ports import ReasoningChatModel
from sentrix.domain.assistant.profile import CLOUD_PROFILE, DEFAULT_PROFILE, REASONING_PROFILE, TurnProfile

if TYPE_CHECKING:
    from sentrix.bootstrap.container import Container


def _limit(agent: Mapping[str, Any], key: str, default: int | None) -> int | None:
    if key not in agent:
        return default
    value = agent[key]
    return None if value is None else int(value)


def _turn_profile(container: Container) -> TurnProfile:
    if container.model_profile is None:
        return replace(
            DEFAULT_PROFILE,
            wall_time_s=container.settings.agent_wall_time_s,
            max_steps=container.settings.agent_max_steps,
            max_tool_calls=container.settings.agent_max_tool_calls,
            strict_model_step_budget=container.settings.vlm_exact_output_budget,
        )
    agent = dict(container.model_profile.agent)
    return replace(
        CLOUD_PROFILE,
        max_steps=_limit(agent, "max_steps", CLOUD_PROFILE.max_steps),
        max_tool_calls=_limit(agent, "max_tool_calls", CLOUD_PROFILE.max_tool_calls),
        max_search_calls=_limit(agent, "max_search_calls", CLOUD_PROFILE.max_search_calls),
        max_page_calls=_limit(agent, "max_page_calls", CLOUD_PROFILE.max_page_calls),
        max_inspections=_limit(agent, "max_inspections", CLOUD_PROFILE.max_inspections),
        wall_time_s=float(agent.get("wall_time_s", CLOUD_PROFILE.wall_time_s)),
        history_candidate_messages=int(
            agent.get("history_candidate_messages", CLOUD_PROFILE.history_candidate_messages)
        ),
        history_char_budget=int(agent.get("history_char_budget", CLOUD_PROFILE.history_char_budget)),
        judge_transcript_messages=int(
            agent.get("judge_transcript_messages", CLOUD_PROFILE.judge_transcript_messages)
        ),
        judge_message_chars=int(agent.get("judge_message_chars", CLOUD_PROFILE.judge_message_chars)),
        claim_max_facts=int(agent.get("claim_max_facts", CLOUD_PROFILE.claim_max_facts)),
        claim_value_limit=int(agent.get("claim_value_limit", CLOUD_PROFILE.claim_value_limit)),
        compaction_mode=str(agent.get("compaction_mode", CLOUD_PROFILE.compaction_mode)),
        compaction_preview_rewrite=bool(
            agent.get("compaction_preview_rewrite", CLOUD_PROFILE.compaction_preview_rewrite)
        ),
        compaction_protect_latest_preview=bool(
            agent.get(
                "compaction_protect_latest_preview",
                CLOUD_PROFILE.compaction_protect_latest_preview,
            )
        ),
        compaction_max_preview_level=int(
            agent.get("compaction_max_preview_level", CLOUD_PROFILE.compaction_max_preview_level)
        ),
    )


def build_run_turn(container: Container, *, reasoning: bool = False) -> RunTurn:
    profile = _turn_profile(container)
    model = container.chat_model
    if reasoning:
        if isinstance(model, ReasoningChatModel):
            model = model.for_reasoning()
        profile = replace(
            profile,
            name=REASONING_PROFILE.name,
            max_steps=container.settings.reasoning_max_model_calls,
            max_model_calls=container.settings.reasoning_max_model_calls,
            max_tool_calls=container.settings.reasoning_max_tool_calls,
            max_search_calls=container.settings.reasoning_max_search_calls,
            max_other_tool_calls=container.settings.reasoning_max_other_tool_calls,
            max_page_calls=REASONING_PROFILE.max_page_calls,
            max_inspections=REASONING_PROFILE.max_inspections,
            wall_time_s=max(profile.wall_time_s, REASONING_PROFILE.wall_time_s),
        )
    memory, assets = build_memory_engine(container)
    toolbox = MemoryToolAdapter(memory, assets)
    return RunTurn(
        model=model,
        operation_control=container.operation_control,
        conversations=container.conversation_repository,
        turns=container.turn_repository,
        toolbox=toolbox,
        has_source_text=memory.has_source_text,
        profile=profile,
        use_all_tools=reasoning,
    )
