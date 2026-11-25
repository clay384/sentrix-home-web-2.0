"""六类工具契约与收敛策略。

规则来自实测：小模型会反复改 query 重搜、同一张图死磕、同样的错误重试到没预算。
1.0 把它们散在主循环的计数器里；2.0 收进一个决定。
"""

from __future__ import annotations

from sentrix.domain.assistant.evidence_ledger import EvidenceType
from sentrix.domain.assistant.models import ToolCall
from sentrix.domain.assistant.profile import DEFAULT_PROFILE, REASONING_PROFILE
from sentrix.domain.assistant.task_state import ToolCallRecord
from sentrix.domain.assistant.tool_policy import ToolAction, ToolPolicy
from sentrix.domain.assistant.tools import TOOL_SPECS, TOOLS_BY_NAME, openai_tools


def call(name: str, **arguments: object) -> ToolCall:
    import json

    return ToolCall(call_id=f"call_{name}", name=name, arguments_json=json.dumps(arguments))


def test_the_tool_list_is_exactly_what_ships():
    assert [spec.name for spec in TOOL_SPECS] == [
        "search_memories",
        "read_memory",
        "get_person_profile",
        "query_memory_facts",
        "inspect_asset",
        "final_answer",
    ]


def test_every_tool_declares_the_evidence_it_satisfies():
    assert EvidenceType.PHOTO_SET in TOOLS_BY_NAME["search_memories"].satisfies
    assert TOOLS_BY_NAME["final_answer"].satisfies == (EvidenceType.DELIVERED_PHOTO,)
    assert TOOLS_BY_NAME["get_person_profile"].satisfies == (EvidenceType.PERSON_PROFILE,)
    assert TOOLS_BY_NAME["inspect_asset"].satisfies == (
        EvidenceType.VISUAL_OBSERVATION,
        EvidenceType.VISIBLE_TEXT,
    )


def test_parameters_are_real_json_schema():
    for spec in TOOL_SPECS:
        assert spec.parameters["type"] == "object"
        assert spec.parameters["additionalProperties"] is False
        assert set(spec.parameters["required"]) == set(spec.required)
        for name in spec.required:
            assert name in spec.parameters["properties"]


def test_openai_tools_wraps_each_spec_as_a_function():
    tools = openai_tools()
    assert len(tools) == len(TOOL_SPECS)
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "search_memories"
    assert tools[0]["function"]["parameters"] == dict(TOOLS_BY_NAME["search_memories"].parameters)


def test_a_valid_call_is_executed_with_parsed_arguments(make_state):
    decision = ToolPolicy().decide(call("search_memories", query="海边"), make_state())
    assert decision.action is ToolAction.EXECUTE
    assert decision.arguments == {"query": "海边"}


def test_reasoning_allows_evidence_work_beyond_normal_call_limits(make_state):
    state = make_state(profile=REASONING_PROFILE)
    state.record(ToolCallRecord(call_id="c1", tool="search_memories", signature="s1", status="ok"))
    decision = ToolPolicy().decide(call("search_memories", query="next"), state)
    assert decision.action is ToolAction.EXECUTE


def test_search_call_limit_uses_the_real_tool(make_state):
    state = make_state()
    for index in range(DEFAULT_PROFILE.max_search_calls or 0):
        state.record(
            ToolCallRecord(call_id=f"c{index}", tool="search_memories", signature=f"s{index}", status="ok")
        )
    decision = ToolPolicy().decide(call("search_memories", query="again"), state)
    assert decision.action is ToolAction.DENY
    assert decision.code == "search_call_limit"


def test_unknown_legacy_tools_are_rejected(make_state):
    decision = ToolPolicy().decide(call("get_result_page", page=2), make_state())
    assert decision.action is ToolAction.DENY
    assert decision.code == "unknown_tool"


def test_inspection_budget_counts_real_inspections(make_state):
    state = make_state()
    policy = ToolPolicy()
    for index in range(DEFAULT_PROFILE.max_inspections or 0):
        allowed = policy.decide(call("inspect_asset", question="这是什么", handle=f"photo_{index}"), state)
        assert allowed.action is not ToolAction.DENY
        state.record(
            ToolCallRecord(call_id=f"c{index}", tool="inspect_asset", signature=f"s{index}", status="ok")
        )
    denied = policy.decide(call("inspect_asset", question="这是什么", handle="photo_9"), state)
    assert denied.action is ToolAction.DENY
    assert denied.code == "inspection_budget_exhausted"


def test_repeated_failures_stop_the_same_tool(make_state):
    state = make_state()
    for index in range(6):
        state.record(
            ToolCallRecord(call_id=f"c{index}", tool="inspect_asset", signature=f"s{index}", status="denied")
        )
    decision = ToolPolicy().decide(call("inspect_asset", question="这是什么"), state)
    assert decision.code == "repeated_failure"


def test_the_delivery_field_is_exposed_with_a_real_cap():
    schema = TOOLS_BY_NAME["final_answer"].as_openai_tool()["function"]["parameters"]
    # 旧脚本/历史数据可以不带交付字段；新提示词要求显式填 []。
    assert "selected_object_handles" in schema["properties"]
    assert schema["properties"]["selected_object_handles"]["maxItems"] == 20


def test_an_empty_delivery_list_is_not_a_missing_argument(make_state):
    decision = ToolPolicy().decide(
        call("final_answer", answer="没有找到能确认的照片。", selected_object_handles=[]),
        make_state(),
    )
    assert decision.action is not ToolAction.DENY
    absent = ToolPolicy().decide(call("final_answer", answer="没有找到能确认的照片。"), make_state())
    assert absent.action is not ToolAction.DENY
