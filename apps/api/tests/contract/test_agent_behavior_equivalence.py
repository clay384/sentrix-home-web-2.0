"""工具面的单一契约：旧名字不再出现，核心工具始终可用。

本文件不声称逐行等价迁移（拆分仍是后续工作）；它固定这次改造真正改变的结构：
一套工具表、事件与资产同一入口、读取不要求额外取证轮。
"""

from __future__ import annotations

from sentrix.domain.assistant.tools import (
    RETRIEVAL_TOOLS,
    TOOL_SPECS,
    TOOLS_BY_NAME,
    openai_tools,
)


def test_single_tool_surface() -> None:
    names = {spec.name for spec in TOOL_SPECS}
    assert names == {
        "search_memories",
        "read_memory",
        "get_person_profile",
        "query_memory_facts",
        "inspect_asset",
        "final_answer",
    }
    for legacy in ("get_result_page", "read_source_text", "query_photo_people", "inspect_photo", "read_photo_text"):
        assert legacy not in TOOLS_BY_NAME


def test_core_tools_are_always_offered() -> None:
    rendered = {item["function"]["name"] for item in openai_tools()}
    assert {"search_memories", "read_memory", "final_answer"} <= rendered
    assert RETRIEVAL_TOOLS == {"search_memories", "read_memory"}


def test_planner_first_search_uses_same_tool_name() -> None:
    # 首搜与 Agent 补查共用同一执行器与 trace；名字漂移会让 origin 记账失效。
    assert "search_memories" in TOOL_SPECS[0].name
