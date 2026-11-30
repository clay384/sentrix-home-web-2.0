"""一次回合的完整行为：真 SQLite、脚本化的模型、打桩的工具。

模型与工具的形状是真的（原生 tool_calls、两份投影的 ToolOutcome），只有「模型说什么」
是脚本化的——那正是被测对象之外的东西。
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from sentrix.application.assistant.manage_conversations import ManageConversations
from sentrix.application.assistant.run_turn import (
    STALLED_NUDGE,
    RunTurn,
    TurnAlreadyClaimedError,
    TurnNotFoundError,
    TurnRequest,
)
from sentrix.application.assistant.tools import ToolOutcome
from sentrix.domain.assistant.evidence_ledger import EvidenceRequirement
from sentrix.domain.assistant.models import (
    Attachment,
    ChatMessage,
    ChatRole,
    ModelReply,
    ProgressEvent,
    TerminationReason,
    ToolCall,
    TurnStatus,
)
from sentrix.domain.assistant.ports import ModelServiceError, PromptTooLongError
from sentrix.domain.assistant.profile import DEFAULT_PROFILE
from sentrix.domain.assistant.tools import FINAL_ANSWER_TOOL, TOOL_SPECS, ToolSpec
from sentrix.infrastructure.persistence.repositories.conversations import (
    SqliteConversationRepository,
)
from sentrix.infrastructure.persistence.repositories.turns import SqliteTurnRepository

QUESTION = "给我看看在海边的照片"


# ---- 假件 -------------------------------------------------------------------


class ScriptedModel:
    """按剧本回话的模型。剧本用完还继续要，就返回最后一条。

    规划（``tools`` 为空）走 ``planner_reply``，**不消耗剧本**——剧本描述的是工具循环那
    一段。要单独考察规划时用 ``planner=`` 显式给（值或异常）。
    """

    def __init__(
        self,
        replies: Sequence[ModelReply | Exception],
        *,
        planner: object = None,
        judge: object = None,
        claim: object = None,
    ) -> None:
        self._replies = list(replies)
        self._planner = planner_reply("photo_set", "delivered_photo") if planner is None else planner
        self._judge = judge_reply() if judge is None else judge
        self._claim = claim
        self.calls: list[Sequence[ChatMessage]] = []
        self.planner_calls: list[Sequence[ChatMessage]] = []
        self.judge_calls: list[Sequence[ChatMessage]] = []
        self.claim_calls: list[Sequence[ChatMessage]] = []
        # 主循环每一次拿到的那份工具名单（JIT 剪枝之后每次都可能不同）。
        self.tool_sets: list[list[str]] = []

    def complete(self, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> ModelReply:
        # **按 system 提示词分流，不按 ``tools`` 空不空。** 原先用 ``if not tools:``
        # 认「这是规划 / L2 评审」，而 JIT 剪枝之后工具循环**也可能合法地拿到空元组**
        # （额度用尽时 ``select_tools`` 返回空集，见 §3.4 的 C/B′）——那时这条假件会把
        # 主循环当成评审，测出来的东西与跑的东西不是一回事。
        system = messages[0].content if messages else ""
        if CLAIM_MARKER in system:
            self.claim_calls.append(list(messages))
            if isinstance(self._claim, Exception):
                raise self._claim
            if isinstance(self._claim, PlannerScript):
                return ModelReply(content=self._claim.next(), finish_reason="stop")
            if self._claim is None:
                return ModelReply(content='{"verdict":"ambiguous"}', finish_reason="stop")
            return self._claim  # type: ignore[return-value]
        if JUDGE_MARKER in system:
            self.judge_calls.append(list(messages))
            if isinstance(self._judge, Exception):
                raise self._judge
            if isinstance(self._judge, PlannerScript):
                return ModelReply(content=self._judge.next(), finish_reason="stop")
            return self._judge  # type: ignore[return-value]
        if PLANNER_MARKER in system:
            self.planner_calls.append(list(messages))
            if isinstance(self._planner, Exception):
                raise self._planner
            if isinstance(self._planner, PlannerScript):
                return ModelReply(content=self._planner.next(), finish_reason="stop")
            return self._planner  # type: ignore[return-value]

        self.calls.append(list(messages))
        self.tool_sets.append([spec.name for spec in tools])
        assert {spec.name for spec in tools} <= {spec.name for spec in TOOL_SPECS}
        # 唯一工具表：每份描述都是完整说明，不再有 brief 剪枝分叉。
        reply = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


class StubToolbox:
    def __init__(self, outcomes: Mapping[str, ToolOutcome] | None = None) -> None:
        self._outcomes = dict(outcomes or {})
        self.calls: list[tuple[str, Mapping[str, object]]] = []

    def execute(
        self,
        name: str,
        arguments: Mapping[str, object],
        *,
        scope_id: str,
        now: datetime,
        question: str = "",
        graph_enabled: bool = True,
        requirements: Sequence[EvidenceRequirement] = (),
    ) -> ToolOutcome:
        # ``question`` 是 `inspect_asset` 要的（1.0 ``tools.py:2162-2165`` 拿它找裁剪目标）,
        # 与 ``__init__`` 那三件一样：**凡是 ``RunTurn`` 会传给真实 toolbox 的形参，
        # 假件都得收**——少一个就在运行时 TypeError，而它会被吞成 ``model_error``，
        # 看起来像模型的问题。
        self.calls.append((name, dict(arguments)))
        return self._stubbed(name)

    def deliver(
        self,
        result_set_id: str,
        handles: Sequence[str],
        *,
        scope_id: str,
        fallback_result_set_ids: Sequence[str] = (),
    ) -> ToolOutcome:
        # **交付走的是 ``deliver`` 而不是 ``execute``**——它是终止动作 ``final_answer``
        # 上的一个字段，不是一次工具调用。假件必须收这个形参，理由与 ``execute`` 那段
        # 相同：少一个就是运行时 ``TypeError``，而它会被吞成 ``model_error``，
        # 看起来像模型的问题。
        self.calls.append((FINAL_ANSWER_TOOL, {"result_set_id": result_set_id, "handles": list(handles)}))
        return self._stubbed(FINAL_ANSWER_TOOL)

    def _stubbed(self, name: str) -> ToolOutcome:
        outcome = self._outcomes.get(name)
        if outcome is None:
            return ToolOutcome(
                observation={"failure_reason": "not_stubbed"},
                model_visible={"error": "not_stubbed"},
                failure_reason="not_stubbed",
            )
        return outcome


def final(content: str) -> ModelReply:
    return ModelReply(content=content, finish_reason="stop")


def tool_call(name: str, call_id: str, **arguments: object) -> ModelReply:
    return ModelReply(
        content="",
        finish_reason="tool_calls",
        tool_calls=(ToolCall(call_id=call_id, name=name, arguments_json=json.dumps(arguments)),),
    )


def final_call(answer: str, *handles: str, call_id: str = "c_final") -> ModelReply:
    """终止动作：**交付是它上面的一个字段**（1.0 ``runtime.py:309`` 的 ``final`` 动作）。

    与 ``final()``（正文收尾）是两回事：正文里没有那个字段，交付必然为空。
    """
    return tool_call(
        FINAL_ANSWER_TOOL,
        call_id,
        answer=answer,
        selected_image_handles=list(handles),
    )


JUDGE_MARKER = "事实一致性评审"
PLANNER_MARKER = "你正在规划家庭记忆任务"
CLAIM_MARKER = "事实一致性检查器"


def judge_reply(*problems: tuple[str, str], faithful: bool | None = None) -> ModelReply:
    """L2 评审的裁决。不给问题就是「忠实」。"""
    verdict = {
        "faithful": faithful if faithful is not None else not problems,
        "problems": [{"type": kind, "detail": detail} for kind, detail in problems],
        "reason": "测试裁决",
    }
    return ModelReply(content=json.dumps(verdict, ensure_ascii=False), finish_reason="stop")


class PlannerScript:
    """规划那一次调用按顺序回话（与主循环的剧本分开）。"""

    def __init__(self, replies: Sequence[str]) -> None:
        self._replies = list(replies)

    def next(self) -> str:
        return self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]


def planner_reply(
    *evidence_types: str,
    goal: str = "看海边的照片",
    value_type: str = "media_set",
) -> ModelReply:
    """规划那次模型调用的回复。

    规划与主循环共用同一个模型端口（1.0 也是同一个 ``chat_fn``），测试里靠 ``tools`` 区分：
    规划带空元组，主循环带四个工具。
    """
    declaration = {
        "action": "declare",
        "declaration": {
            "goal": goal,
            "requirements": [
                {
                    "id": f"req_{index + 1}",
                    "evidence_type": item,
                    "description": f"需要 {item}",
                    "predicate": "check",
                    "value_type": value_type,
                    "scope": {},
                    "required": True,
                }
                for index, item in enumerate(evidence_types)
            ],
        },
    }
    return ModelReply(content=json.dumps(declaration, ensure_ascii=False), finish_reason="stop")


SEARCH_OK = ToolOutcome(
    observation={
        "result_set_id": "rs_1",
        "query": "海边",
        "total": 2,
        "has_more": False,
        "asset_ids": ["asset_1", "asset_2"],
    },
    model_visible={
        "result_set_id": "rs_1",
        "query": "海边",
        "page": 1,
        "page_size": 12,
        "has_more": False,
        "objects": [
            {"handle": "photo_1", "object_id": "asset_1", "source_kind": "image_asset",
             "content": {"file_name": "a.jpg", "captured_at": "2017-11-05T16:44:57"}},
            {"handle": "photo_2", "object_id": "asset_2", "source_kind": "image_asset",
             "content": {"file_name": "b.jpg", "captured_at": "2018-08-12T09:10:00"}},
        ],
    },
)

#: 第二页预览。压缩测试用它证明**最新的一份结果集页**被保留、更老的检索轮被丢掉。
PAGE_OK = ToolOutcome(
    observation={
        "result_set_id": "rs_1",
        "page": 2,
        "has_more": False,
        "asset_ids": [f"asset_{index}" for index in range(1, 15)],
    },
    model_visible={
        "result_set_id": "rs_1",
        "page": 2,
        "page_size": 12,
        "has_more": False,
        "preview": [
            {"handle": "photo_13", "file_name": "g.jpg", "captured_at": "2019-01-01T00:00:00"},
            {"handle": "photo_14", "file_name": "h.jpg", "captured_at": "2019-01-02T00:00:00"},
        ],
    },
)

DELIVER_OK = ToolOutcome(
    observation={"result_set_id": "rs_1", "delivered": 2, "rejected": []},
    model_visible={"result_set_id": "rs_1", "delivered": 2, "rejected": []},
    attachments=(
        Attachment(handle="photo_1", asset_id="asset_1", file_name="a.jpg"),
        Attachment(handle="photo_2", asset_id="asset_2", file_name="b.jpg"),
    ),
)

SEARCH_EMPTY = ToolOutcome(
    observation={
        "result_set_id": "rs_2",
        "query": "海边",
        "total": 0,
        "has_more": False,
        "asset_ids": [],
    },
    model_visible={"result_set_id": "rs_2", "query": "海边", "page": 1, "preview": [], "has_more": False},
)


# ---- 夹具 -------------------------------------------------------------------


@pytest.fixture
def env(migrations_ready_db):
    conversations = SqliteConversationRepository(migrations_ready_db)
    turns = SqliteTurnRepository(migrations_ready_db)
    conversation = conversations.create(
        scope_id="album1", title="新对话", created_at=datetime(2026, 9, 22, tzinfo=UTC)
    )
    return conversations, turns, conversation, migrations_ready_db


def manage_of(env) -> ManageConversations:
    conversations, turns, _conversation, _db = env
    return ManageConversations(conversations=conversations, turns=turns)


def build(env, model, toolbox) -> RunTurn:
    conversations, turns, _conversation, _db = env
    return RunTurn(model=model, conversations=conversations, turns=turns, toolbox=toolbox)


def start(run_turn, conversation) -> str:
    return run_turn.start(TurnRequest(conversation_id=conversation.id, question=QUESTION)).id


# ---- 正常链路 ---------------------------------------------------------------


def test_the_full_loop_retrieves_delivers_and_answers(env):
    """交付与作答在**同一步**里完成——这就是 1.0 的 ``final`` 动作形状。

    1.0 的 ``get_original_photos`` 这个独立工具在生产上被调用 0 次，239 道图片题全部走
    final 字段。这里钉住的正是那条通道：检索一步，终止动作一步，没有第三步。
    """
    conversations, turns, conversation, _db = env
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            final_call("这是你要的两张海边照片。", "photo_1", "photo_2"),
        ]
    )
    toolbox = StubToolbox({"search_memories": SEARCH_OK, FINAL_ANSWER_TOOL: DELIVER_OK})
    run_turn = build(env, model, toolbox)
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    assert result.status is TurnStatus.COMPLETE
    assert result.termination_reason is TerminationReason.ANSWERED
    assert result.answer == "这是你要的两张海边照片。"
    assert [item.asset_id for item in result.attachments] == ["asset_1", "asset_2"]
    assert [item["status"] for item in result.requirements] == ["satisfied", "satisfied"]
    assert turns.get(turn_id).status is TurnStatus.COMPLETE
    assert turns.get(turn_id).attachments[0].handle == "photo_1"


def test_the_answer_is_persisted_as_an_assistant_message(env):
    conversations, _turns, conversation, _db = env
    model = ScriptedModel([tool_call("search_memories", "c1", query="海边"), final("给你。")])
    run_turn = build(env, model, StubToolbox({"search_memories": SEARCH_OK}))
    turn_id = start(run_turn, conversation)

    run_turn.run(turn_id)

    messages = conversations.list_messages(conversation.id, 10)
    assert [(message.role, message.content) for message in messages] == [
        (ChatRole.USER, QUESTION),
        (ChatRole.ASSISTANT, "给你。"),
    ]


def test_progress_events_are_persisted_in_order(env):
    _conversations, turns, conversation, _db = env
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            final_call("给你。", "photo_1"),
        ]
    )
    toolbox = StubToolbox(
        {
            "search_memories": SEARCH_OK,
            FINAL_ANSWER_TOOL: ToolOutcome(
                observation={"result_set_id": "rs_1", "delivered": 1, "rejected": []},
                model_visible={"result_set_id": "rs_1", "delivered": 1, "rejected": []},
                attachments=(Attachment(handle="photo_1", asset_id="asset_1", file_name="a.jpg"),),
            ),
        }
    )
    run_turn = build(env, model, toolbox)
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    events = [event for _, _, event in turns.events_after(turn_id, 0)]
    assert [event.step_index for event in events] == list(range(1, len(events) + 1))
    assert events[0].kind == "plan"
    assert [event.payload["requirements"][0]["status"] for event in events[:1]] == ["open"]
    assert events[-1].kind == "terminal"
    # 事件里记的原因与返回值必须是同一个——1.0 的收尾分类器会覆盖前面设好的原因，
    # 于是轨迹里记的和代码里写的经常不是一回事。
    assert events[-1].payload["termination_reason"] == result.termination_reason.value == "answered"


def test_the_emitted_events_match_what_was_persisted(env):
    """``emit`` 的回调拿到的就是落库的那一份——SSE 与历史回放不该有两个真相。"""
    _conversations, turns, conversation, _db = env
    model = ScriptedModel([tool_call("search_memories", "c1", query="海边"), final("给你。")])
    run_turn = build(env, model, StubToolbox({"search_memories": SEARCH_OK}))
    turn_id = start(run_turn, conversation)
    emitted: list[ProgressEvent] = []

    run_turn.run(turn_id, emit=emitted.append)

    persisted = [event for _, _, event in turns.events_after(turn_id, 0)]
    assert [(event.step_index, event.text) for event in emitted] == [
        (event.step_index, event.text) for event in persisted
    ]


def test_history_is_replayed_to_the_model_without_duplicating_the_question(env):
    _conversations, turns, conversation, _db = env
    model = ScriptedModel([tool_call("search_memories", "c1", query="海边"), final("第一轮。")])
    run_turn = build(env, model, StubToolbox({"search_memories": SEARCH_OK}))
    run_turn.run(start(run_turn, conversation))

    second = ScriptedModel([final("第二轮。")])
    run_turn_2 = build(env, second, StubToolbox())
    run_turn_2.run(start(run_turn_2, conversation))

    sent = second.calls[0]
    assert sent[0].role is ChatRole.SYSTEM
    assert [message.role for message in sent] == [
        ChatRole.SYSTEM,
        ChatRole.USER,
        ChatRole.ASSISTANT,
        ChatRole.USER,
    ]
    assert sent[1].content == QUESTION
    assert sent[2].content == "第一轮。"
    assert sent[3].content == QUESTION


# ---- 门禁 -------------------------------------------------------------------


def test_answering_without_delivering_is_answered_with_a_gap(env):
    """用户要图、模型只回文字时，**1.0 的门禁不会拦**——这一轮如实标成带缺口收尾。

    S3 曾经在这里加过一条「证据门」（只要还有开着的需求就拦）。1.0 没有这条规则，
    它最接近的是 ``delivery_contradiction``：要「真的调过交付工具、且它返回 0 张」加上
    「最后一次检索把结果取完」两个条件同时成立。这里钉住的就是 1.0 的实际行为——
    只检索不交付，是 ``ANSWERED_WITH_GAP``，不是被拦下来重试。

    拦住「用户要图却一张都没交付」这件事在 S3 由别的东西负责：规划把
    ``delivered_photo`` 列成一条证据需求（``intent.plan_requirements``），收尾时账本上
    它还开着，于是 ``answered_with_gap`` / ``answered_with_gap`` 的终态与
    ``requirements[].status == "open"`` 如实反映出来——不假装这一轮是完整交付。
    """
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            final("我找到了两张在海边的照片。"),
        ]
    )
    run_turn = build(env, model, StubToolbox({"search_memories": SEARCH_OK}))
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    assert result.answer == "我找到了两张在海边的照片。"
    assert result.termination_reason is TerminationReason.ANSWERED_WITH_GAP
    assert result.status is TurnStatus.PARTIAL
    assert result.attachments == ()
    assert [item["status"] for item in result.requirements] == ["satisfied", "open"]


def test_a_delivery_that_delivers_nothing_ends_with_a_gap(env):
    """交付一张都没交出去时，1.0 的门禁**不会**拦——缺口由账本如实标出来。

    这条测试同时说明一件事：1.0 的 ``delivery_contradiction`` 在 2.0 的形状下够不着。
    它要求 ``delivered_count`` 是**整数 0**（真的交付过、且它返回 0 张），而 2.0 的
    ``deliver`` 在交不出去时返回的是失败（``bad_handle``），记录的 ``status`` 是
    ``error``，``GuardFacts.from_state`` 会跳过它、``delivered_count`` 保持 ``None``。
    规则照搬了，触发它的输入还没出现——与 ``all_requested_but_has_more`` 缺
    ``result_mode`` 是同一类情况。
    """
    _conversations, _turns, conversation, _db = env
    empty_delivery = ToolOutcome(
        observation={"failure_reason": "bad_handle"},
        model_visible={"error": "bad_handle", "message": "这些 handle 都不在当前结果集里。"},
        failure_reason="bad_handle",
    )
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            # 终止动作带着一个不在结果集里的 handle 收尾：交付失败，但**不打断作答**
            # ——1.0 的 ``_normalize_selected_image_handles`` 也是把认不出来的 handle
            # 直接丢掉，从不因此拒绝那个 final。
            final_call("我找到了两张海边的照片，但没能把原图交出来。", "photo_9"),
        ]
    )
    toolbox = StubToolbox({"search_memories": SEARCH_OK, FINAL_ANSWER_TOOL: empty_delivery})
    run_turn = build(env, model, toolbox)
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    assert len(model.calls) == 2
    assert result.answer == "我找到了两张海边的照片，但没能把原图交出来。"
    assert result.attachments == ()
    assert result.status is TurnStatus.PARTIAL
    assert result.termination_reason is TerminationReason.ANSWERED_WITH_GAP
    assert [item["status"] for item in result.requirements] == ["satisfied", "open"]



#: 模型偶尔吐出来的正文工具调用（Llama 3.x 格式，端点解析不了）。
TEXTUAL_TOOL_CALL = (
    "<tool_call>\n"
    "<function=inspect_asset>\n"
    "<parameter=question>\n"
    "这是什么\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>"
)


def test_a_textual_tool_call_is_never_delivered(env):
    """正文里的 ``<tool_call>`` 不是答案，纠正一次后应当重新作答。

    实测那 18 条的 ``termination_reason`` 全是 ``answered``——模型这一轮**没有**
    结构化 ``tool_calls``，整段 XML 落在 ``content`` 里，被当成最终答案交给了用户。
    """
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            ModelReply(content=TEXTUAL_TOOL_CALL, finish_reason="stop"),
            final_call("就是穿红衣服那张。", "photo_1"),
        ]
    )
    toolbox = StubToolbox({"search_memories": SEARCH_OK, FINAL_ANSWER_TOOL: DELIVER_OK})
    run_turn = build(env, model, toolbox)
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    assert "<tool_call>" not in result.answer
    assert "photo_4" not in result.answer
    assert result.answer == "就是穿红衣服那张。"


def test_a_second_textual_tool_call_ends_as_parse_failure(env):
    """纠正一次仍写 XML，就按 ``PARSE_FAILURE`` 收尾——不能把 XML 端出去，也不能无限重试。"""
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            ModelReply(content=TEXTUAL_TOOL_CALL, finish_reason="stop"),
            ModelReply(content=TEXTUAL_TOOL_CALL, finish_reason="stop"),
        ]
    )
    run_turn = build(env, model, StubToolbox({"search_memories": SEARCH_OK}))
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    assert result.termination_reason is TerminationReason.PARSE_FAILURE
    assert "<tool_call>" not in result.answer




def reminder_count(model: ScriptedModel, needle: str) -> int:
    """这条提醒**在一次调用里最多出现几次**。

    **不跨调用求和**：提醒一旦进了对话历史，之后每一次调用都会带着它，求和会把一次
    提醒数成五次——本项目的门禁踩过这个坑（``test_the_stall_reminder_is_given_only_once``
    的注释记着）。
    """
    return max(
        (sum(1 for message in call if needle in message.content) for call in model.calls),
        default=0,
    )


def test_an_unsupported_structured_fact_does_not_earn_a_reminder(env):
    """工具没有金额能力时**不提醒**——提醒只会把模型逼向编造。

    旧实现只按 ``structured_fact`` 这个 evidence_type 判断「没查过」，于是「婚宴花了
    多少钱」也会被提醒去查 ``query_memory_facts``，而该工具根本没有金额字段；实测
    这一条制造了 9 道「362/95 张照片」式的跑偏。
    """
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            final_call("婚宴一共花了 3000 元。", "photo_1"),
        ],
        planner=planner_reply("photo_set", "structured_fact", value_type="amount"),
    )
    run_turn = build(env, model, StubToolbox({"search_memories": SEARCH_OK}))
    turn_id = start(run_turn, conversation)

    run_turn.run(turn_id)

    assert reminder_count(model, "该问题声明了全量结构化统计需求") == 0


def test_an_unattempted_requirement_earns_one_reminder(env):
    """声明了 ``visible_text`` 却从没调用过 ``inspect_asset`` → 提醒一次（②）。

    实测这一类有 155 道，其中 **147 道（95%）从头到尾没调用过 ``inspect_asset``**
    ——不是「取了没取到」，是**根本没去取**。提醒里要写出**当前可用工具**，否则模型
    只知道「还缺东西」，不知道拿什么去补。
    """
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            final_call("海边有两张。", "photo_1"),
        ],
        planner=planner_reply("photo_set", "visible_text"),
    )
    run_turn = build(env, model, StubToolbox({"search_memories": SEARCH_OK}))
    turn_id = start(run_turn, conversation)

    run_turn.run(turn_id)

    assert reminder_count(model, "尚有必要内容未核对：") == 1
    nudged = [call for call in model.calls if any("尚有必要内容未核对：" in m.content for m in call)]
    assert any("visible_text" in message.content for call in nudged for message in call)



def test_a_chat_question_with_numbers_is_not_nagged(env):
    """反向：闲聊 / 让模型写东西本来就不该去查相册，不许提醒（1.0 ``_CHAT_ONLY_RE``）。"""
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel([final("好的，帮你写 3 句话的祝福。")], planner=planner_reply())
    run_turn = build(env, model, StubToolbox())
    turn_id = start(run_turn, conversation)

    run_turn.run(turn_id)

    assert reminder_count(model, "你的回答给出了具体的数字") == 0


def test_the_reminder_lets_the_model_insist(env):
    """提醒之后模型坚持同样的 final → **放行，代码不覆盖**（1.0 的口径）。

    1.0 在那里的处置是 ``decision = partial_answer`` / ``accept_with_insufficient_evidence``；
    2.0 现在就是这个行为。若提醒后把答案换掉，「模型如实说无法确认」这句话永远出不去。
    """
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            final_call("海边有两张，但照片里的字读不到。", "photo_1"),
        ],
        planner=planner_reply("photo_set", "visible_text"),
    )
    run_turn = build(env, model, StubToolbox({"search_memories": SEARCH_OK}))
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    assert result.answer == "海边有两张，但照片里的字读不到。"
    assert result.status is TurnStatus.PARTIAL



def test_a_count_matching_the_candidate_set_does_not_trigger_l3(env, monkeypatch):
    """「两张照片」与 media_set 的 2 个 asset 一致——确定性绑定，不花 L3。"""
    monkeypatch.setenv("SENTRIX_CLAIM_VERIFIER", "1")
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            final_call("一共有两张海边的照片。", "photo_1"),
        ],
        planner=planner_reply("photo_set", value_type="media_set"),
        claim=PlannerScript(['{"verdict":"ambiguous"}']),
    )
    run_turn = build(env, model, StubToolbox({"search_memories": SEARCH_OK}))
    turn_id = start(run_turn, conversation)

    run_turn.run(turn_id)

    assert model.claim_calls == []


# ---- 需求的收尾记账：分清「没去取」与「取了没取到」 --------------------------


def test_an_unattempted_requirement_says_so(env):
    """声明了却**从头到尾没去取**的需求，收尾必须写 ``not_attempted``，不是空串。

    1.0 与 2.0 此前都留空串，于是结果里分不出两种缺陷。实测 ``visible_text`` 有 155 道
    开着，其中 **147 道（95%）没调用过 ``inspect_asset``**——那不是检索失败，是
    **规划与执行脱节**，与「取了没取到」的修法完全不同。
    """
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel([tool_call("search_memories", "c1", query="海边"), final("找到了。")])
    run_turn = build(env, model, StubToolbox({"search_memories": SEARCH_OK}))
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    by_type = {item["evidence_type"]: item for item in result.requirements}
    assert by_type["photo_set"]["status"] == "satisfied"
    assert by_type["delivered_photo"]["status"] == "open"
    assert by_type["delivered_photo"]["unmet_reason"] == "not_attempted"


def test_an_attempted_but_unmet_requirement_says_attempt_failed(env):
    """**取过但没取到**是另一回事，写 ``attempt_failed``。

    两条路径必须给出不同的词，否则「规划脱节」会被读成「工具不行」。
    """
    _conversations, _turns, conversation, _db = env
    no_text = ToolOutcome(
        observation={"failure_reason": "no_text_detected"},
        model_visible={"error": "no_text_detected"},
        failure_reason="no_text_detected",
    )
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            tool_call("inspect_asset", "c2", result_set_id="rs_1", asset_handle="photo_1"),
            final("照片里读不到文字。"),
        ],
        planner=planner_reply("photo_set", "visible_text"),
    )
    toolbox = StubToolbox({"search_memories": SEARCH_OK, "inspect_asset": no_text})
    run_turn = build(env, model, toolbox)
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    by_type = {item["evidence_type"]: item for item in result.requirements}
    assert by_type["visible_text"]["status"] == "open"
    assert by_type["visible_text"]["unmet_reason"] == "attempt_failed"


# ---- 收敛与预算 --------------------------------------------------------------


def test_a_third_search_is_refused_after_one_retry(env):
    """冻结工具集下允许一次重试（共 2 次检索）；第 3 次被 ToolPolicy 拒绝，不再引导翻页。"""
    _conversations, turns, conversation, _db = env
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            tool_call("search_memories", "c2", query="海边2"),
            tool_call("search_memories", "c3", query="海边3"),
            final("这是你要的照片。"),
        ]
    )
    toolbox = StubToolbox({"search_memories": SEARCH_OK})
    run_turn = build(env, model, toolbox)
    turn_id = start(run_turn, conversation)

    run_turn.run(turn_id)

    assert [name for name, _ in toolbox.calls] == ["search_memories", "search_memories"]
    refusals = [
        event for _seq, _attempt, event in turns.events_after(turn_id, 0) if event.status.value == "denied"
    ]
    assert refusals and "检索额度" in refusals[0].text


def test_a_model_stuck_on_failing_tools_is_told_to_answer(env):
    """连续几轮一条有用的结果都没拿到，主循环要给一次「收口」的提醒。

    **为什么护栏必须在循环这一层**：被拒的调用不推进任务、不占工具额度，**只烧模型步**
    （循环是「问一次模型 → 跑它要的工具 → 再问一次」，被拒也要走完这一圈）。工具层的
    每一条判据都拦不住它，因为**每一次被拒在它自己看来都是对的**——这是活性问题。

    实测 762 次被拒里有 51% 之后模型继续试同一个工具，426 步是「整步全被拒」，
    占全部 2667 步的 16%。
    """
    _conversations, _turns, conversation, _db = env
    failing = ToolOutcome(
        observation={"failure_reason": "file_unavailable"},
        model_visible={"error": "file_unavailable"},
        failure_reason="file_unavailable",
    )
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            tool_call("inspect_asset", "c2", result_set_id="rs_1", question="是什么"),
            tool_call("inspect_asset", "c3", result_set_id="rs_1", question="是什么"),
            final("只能确认检索到两张海边的照片。"),
        ]
    )
    toolbox = StubToolbox({"search_memories": SEARCH_OK, "inspect_asset": failing})
    run_turn = build(env, model, toolbox)
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    assert result.answer == "只能确认检索到两张海边的照片。"
    nudged = [call for call in model.calls if any(STALLED_NUDGE in message.content for message in call)]
    assert nudged, "连续两轮白跑之后必须给一次提醒"


def test_the_stall_reminder_is_given_only_once(env):
    """提醒**只给一次**（``block_guard_code`` 的既有口径）——真推不动时由 ``can_step()`` 兜底。"""
    _conversations, _turns, conversation, _db = env
    failing = ToolOutcome(
        observation={"failure_reason": "file_unavailable"},
        model_visible={"error": "file_unavailable"},
        failure_reason="file_unavailable",
    )
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            tool_call("inspect_asset", "c2", result_set_id="rs_1", question="是什么"),
            tool_call("inspect_asset", "c3", result_set_id="rs_1", question="是什么"),
            tool_call("inspect_asset", "c4", result_set_id="rs_1", question="是什么"),
            tool_call("inspect_asset", "c5", result_set_id="rs_1", question="是什么"),
        ]
    )
    toolbox = StubToolbox({"search_memories": SEARCH_OK, "inspect_asset": failing})
    run_turn = build(env, model, toolbox)
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    assert result.termination_reason is TerminationReason.STEP_BUDGET_EXHAUSTED
    # 提醒进了对话之后**会一直在**后续每一次模型调用的历史里，所以不能跨调用求和；
    # 要看的是「同一次调用的消息里它只出现一次」——那才说明只加过一次。
    per_call = [sum(1 for message in call if STALLED_NUDGE in message.content) for call in model.calls]
    assert max(per_call) == 1, f"提醒只能被加进对话一次，实际每轮出现 {per_call}"


def test_repeatedly_failed_tool_is_removed_from_subsequent_model_offers(env):
    _conversations, _turns, conversation, _db = env
    failing = ToolOutcome(
        observation={"failure_reason": "file_unavailable"},
        model_visible={"error": "file_unavailable"},
        failure_reason="file_unavailable",
    )
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            tool_call("inspect_asset", "c2", result_set_id="rs_1", question="是什么"),
            tool_call("inspect_asset", "c3", result_set_id="rs_1", question="是什么"),
            final("只能确认检索到两张海边的照片，无法核实视觉细节。"),
        ],
        planner=planner_reply("visual_observation"),
    )
    run_turn = build(env, model, StubToolbox({"search_memories": SEARCH_OK, "inspect_asset": failing}))
    result = run_turn.run(start(run_turn, conversation))
    assert "inspect_asset" in model.tool_sets[-2]
    assert "inspect_asset" not in model.tool_sets[-1]
    assert FINAL_ANSWER_TOOL in model.tool_sets[-1]
    assert result.termination_reason is not TerminationReason.STEP_BUDGET_EXHAUSTED


def test_a_repeated_identical_call_is_replayed_not_re_executed(env):
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel(
        [
            tool_call("read_memory", "c1", object_kind="asset", handle="photo_1"),
            tool_call("read_memory", "c2", object_kind="asset", handle="photo_1"),
            final("这是你要的照片。"),
        ]
    )
    toolbox = StubToolbox({"read_memory": SEARCH_OK})
    run_turn = build(env, model, toolbox)
    turn_id = start(run_turn, conversation)

    run_turn.run(turn_id)

    assert len(toolbox.calls) == 1


def test_the_model_step_budget_ends_the_turn_with_a_reason(env):
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel([tool_call("read_memory", "c1", object_kind="asset", handle="photo_1")])
    run_turn = build(env, model, StubToolbox({"read_memory": SEARCH_OK}))
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    assert result.termination_reason is TerminationReason.STEP_BUDGET_EXHAUSTED
    assert result.status is TurnStatus.PARTIAL
    assert "结束" in result.answer


def test_strict_budget_does_not_add_an_extra_recovery_model_call(env):
    conversations, turns, conversation, _db = env
    model = ScriptedModel([tool_call("read_memory", "c1", object_kind="asset", handle="photo_1")])
    run_turn = RunTurn(
        model=model,
        conversations=conversations,
        turns=turns,
        toolbox=StubToolbox({"read_memory": SEARCH_OK}),
        profile=replace(DEFAULT_PROFILE, max_steps=3, strict_model_step_budget=True),
    )
    result = run_turn.run(start(run_turn, conversation))
    assert result.termination_reason is TerminationReason.STEP_BUDGET_EXHAUSTED
    assert len(model.calls) == 3


def test_reasoning_stops_repeated_denied_calls_and_persists_true_attempt_budget(env):
    from sentrix.domain.assistant.profile import REASONING_PROFILE
    from sentrix.domain.assistant.request_budget import admit_model_attempt, current_request_budget

    class CountedModel(ScriptedModel):
        def complete(self, messages, tools):
            admit_model_attempt(10)
            return super().complete(messages, tools)

    conversations, turns, conversation, _db = env
    model = CountedModel([tool_call("read_source_text", "bad", unknown="invalid")])
    run_turn = RunTurn(
        model=model,
        conversations=conversations,
        turns=turns,
        toolbox=StubToolbox(),
        profile=replace(REASONING_PROFILE, max_model_calls=8),
    )
    result = run_turn.run(start(run_turn, conversation))
    assert result.termination_reason is TerminationReason.STEP_BUDGET_EXHAUSTED
    saved = turns.get(result.turn_id)
    budget = saved.trace["budget"]["request_limits"]
    assert budget["version"] == "reasoning-bounded-v1"
    assert budget["model_attempts"] <= 8 and budget["tool_admitted"] <= 600
    assert any(event.kind == "request_budget" for _, _, event in turns.events_after(result.turn_id, 0))
    assert current_request_budget() is None


def test_strict_context_budget_preserves_history_and_does_not_retry_cropped_input(env):
    conversations, turns, conversation, _db = env
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            PromptTooLongError("context exhausted"),
            final_call("must not be generated", "photo_1"),
        ]
    )
    run_turn = RunTurn(
        model=model,
        conversations=conversations,
        turns=turns,
        toolbox=StubToolbox({"search_memories": SEARCH_OK}),
        profile=replace(DEFAULT_PROFILE, strict_model_step_budget=True),
    )
    result = run_turn.run(start(run_turn, conversation))
    assert result.status is TurnStatus.FAILED
    assert len(model.calls) == 2
    assert any(message.role is ChatRole.TOOL for message in model.calls[-1])


def test_the_tools_are_withdrawn_when_the_budget_is_gone(env):
    """工具额度用尽之后，那一转**一个工具都不发**（连 ``final_answer`` 也不发）。（§3.4 C/B′）

    模型物理上无法再调，只剩「作答」这一条路——于是 8 步里最后那 1–2 步会被用来
    **说话**而不是撞墙。实测 ``step_budget_exhausted`` 的 123 道里 **102 道判 0、
    2 分一道没有**，根子就是模型到最后都没被逼着开口。

    断言的是 ``complete`` **收到的那个 tools 参数**，不是最终结果——后者会被
    ``_stop`` 的兜底文案掩盖成「看起来答了」。
    """
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel([tool_call("read_memory", "c1", object_kind="asset", handle="photo_1")])
    run_turn = build(env, model, StubToolbox({"read_memory": SEARCH_OK}))
    turn_id = start(run_turn, conversation)

    run_turn.run(turn_id)

    offered_before = (
        model.tool_sets[: model.tool_sets.index([])] if [] in model.tool_sets else model.tool_sets
    )
    assert offered_before and all(offered_before), "额度还在时不该是空集"
    assert model.tool_sets[-1] == [], "额度用尽之后必须把工具全部收回"
    assert FINAL_ANSWER_TOOL not in model.tool_sets[-1]


def assert_tool_messages_are_paired(messages: Sequence[ChatMessage]) -> None:
    """每个 ``tool_call_id`` 都有配对结果，没有孤儿 ``tool`` 消息。

    严格 chat template 的硬要求；违反它端点直接 400。压缩历史最容易踩的就是这条。
    """
    index = 0
    while index < len(messages):
        message = messages[index]
        if message.role is ChatRole.ASSISTANT and message.tool_calls:
            expected = {call.call_id for call in message.tool_calls}
            index += 1
            while index < len(messages) and messages[index].role is ChatRole.TOOL:
                assert messages[index].tool_call_id in expected, f"对不上的 tool 结果：{message}"
                expected.discard(messages[index].tool_call_id)
                index += 1
            assert not expected, f"这些 tool_call 没有配对结果：{expected}"
            continue
        assert message.role is not ChatRole.TOOL, f"孤立的 tool 结果：{message.tool_call_id}"
        index += 1


def test_compaction_drops_oldest_round_but_keeps_latest_preview(env):
    """压缩丢**整轮**，但**最新一次检索/翻页的六图 preview 必须留下**。

    丢一半会留下没有配对结果的 ``tool_calls``，端点直接 400。丢最新那份结果集页则更糟：
    模型知道「有结果集」却看不见任何候选，整道题只能猜。所以这里先 search 再 page，
    压缩时丢更老的 search 轮，保留 page 轮。
    """
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            tool_call("read_memory", "c2", object_kind="asset", handle="photo_1"),
            PromptTooLongError("提示词约 9000 token，上下文上限 6144…"),
            final_call("海边有两张。", "photo_1"),
        ]
    )
    run_turn = build(
        env,
        model,
        StubToolbox({"search_memories": SEARCH_OK, "read_memory": PAGE_OK}),
    )
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    assert result.answer == "海边有两张。"
    assert len(model.calls) == 4, "第四次是压缩之后的那次重试"
    # 压缩前：两轮工具结果都在。
    assert sum(1 for m in model.calls[2] if m.role is ChatRole.TOOL) == 2
    # 压缩后：只剩最新的 page 轮（结果集页），更老的 search 轮被丢。
    remaining = [m for m in model.calls[3] if m.role is ChatRole.TOOL]
    assert len(remaining) == 1
    # 受保护的是“最新检索结果集 preview”，不是 read_memory 的临时读取轮。
    retained = json.loads(remaining[0].content)
    assert [item["object_id"] for item in retained["objects"]] == ["asset_1", "asset_2"]
    assert retained["query"] == "海边"
    assert_tool_messages_are_paired(model.calls[3])


def test_a_prompt_that_still_does_not_fit_ends_the_turn_honestly(env):
    """只剩受保护的结果集页时**不再往下丢**，如实收尾。

    再压就只能删掉结果集页本身——那会让模型看不见任何候选，继续跑也只是猜。宁可
    以 ``MODEL_ERROR`` 收尾，也不产出无依据的答案。
    """
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            PromptTooLongError("提示词约 9000 token，上下文上限 6144…"),
        ]
    )
    run_turn = build(env, model, StubToolbox({"search_memories": SEARCH_OK}))
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    assert result.status is TurnStatus.FAILED
    assert result.termination_reason is TerminationReason.MODEL_ERROR
    assert result.answer


def test_a_model_failure_ends_the_turn_as_failed_not_complete(env):
    """1.0 把模型失败压成 ``status="complete"``，前端拿到的是一个「成功」的帧。"""
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel([RuntimeError("端点挂了")])
    run_turn = build(env, model, StubToolbox())
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    assert result.status is TurnStatus.FAILED
    assert result.termination_reason is TerminationReason.MODEL_ERROR
    assert "模型服务不可用" in result.answer


def test_a_tool_loop_model_service_failure_carries_the_endpoint(env):
    """工具循环里的服务侧失败，与规划那条同一条口径（用户 2026-09-25 裁决二）。

    8100 缺 tool-call flag 时回的就是这个 400——根因写在它的正文里，必须走到用户眼前，
    而不是只说一句「模型不可用」把它留在日志里。llama.cpp 原生支持 tools，这条差异在换
    后端之前不存在（见 ``docs/refactor/s5-deviations.md`` §2n）。
    """
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel(
        [
            ModelServiceError(
                "模型端点 http://127.0.0.1:8100/v1 上的 gemma4-12b-it 返回 400："
                r'{"error":{"message":"\"auto\" tool choice requires --enable-auto-tool-choice'
                r' and --tool-call-parser to be set"}}'
            )
        ]
    )
    run_turn = build(env, model, StubToolbox())
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    assert result.status is TurnStatus.FAILED
    assert result.termination_reason is TerminationReason.MODEL_ERROR
    assert "模型服务不可用" in result.answer
    assert "http://127.0.0.1:8100/v1" in result.answer
    assert "--tool-call-parser" in result.answer


def test_an_internal_failure_does_not_leak_its_wording_into_the_answer(env):
    """反向门禁：不是模型服务这一侧的异常，内部形状不许说给用户听。

    与 ``goal_planner`` 给 ``detail`` 设的边界是同一条：那边也只收 ``ModelServiceError``。
    """
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel([RuntimeError("内部栈里的字眼")])
    run_turn = build(env, model, StubToolbox())
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    assert "模型服务不可用" in result.answer
    assert "内部栈里的字眼" not in result.answer


def test_an_unexpected_exception_still_produces_a_named_reason(env):
    """兜底那层 ``finally`` 的用处：将来的新出口忘了声明原因时，也不会留下半开的回合。

    反向验证：这里让工具箱抛出一个不在预期内的异常，断言收尾原因仍然是枚举里的一个值。
    """

    class Exploding(StubToolbox):
        def execute(  # type: ignore[override]
            self, name, arguments, *, scope_id, now, question="", graph_enabled=True, requirements=()
        ):
            raise ValueError("工具内部炸了")

    _conversations, turns, conversation, _db = env
    model = ScriptedModel([tool_call("search_memories", "c1", query="海边"), final("好的。")])
    run_turn = build(env, model, Exploding())
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    assert result.termination_reason is TerminationReason.MODEL_ERROR
    assert turns.get(turn_id).status is TurnStatus.FAILED


# ---- 回合的边界 --------------------------------------------------------------


def test_a_turn_cannot_be_started_twice(env):
    _conversations, _turns, conversation, _db = env
    run_turn = build(env, ScriptedModel([final("好。")]), StubToolbox())
    turn_id = start(run_turn, conversation)
    run_turn.run(turn_id)

    with pytest.raises(TurnAlreadyClaimedError):
        run_turn.run(turn_id)


def test_starting_a_turn_on_a_missing_conversation_fails(env):
    run_turn = build(env, ScriptedModel([final("好。")]), StubToolbox())

    with pytest.raises(TurnNotFoundError):
        run_turn.start(TurnRequest(conversation_id="conv_nope", question=QUESTION))


def test_start_persists_a_pending_turn_before_anything_runs(env):
    """回合先落库，SSE 才有东西可订阅——1.0 的回合只活在进程内存里。"""
    _conversations, turns, conversation, _db = env
    run_turn = build(env, ScriptedModel([final("好。")]), StubToolbox())

    turn_id = start(run_turn, conversation)

    record = turns.get(turn_id)
    assert record.status is TurnStatus.PENDING
    assert record.question == QUESTION


def test_the_conversation_title_follows_the_first_question(env):
    conversations, _turns, conversation, _db = env
    manage = manage_of(env)

    manage.ensure_title(conversation.id, QUESTION)

    assert conversations.get(conversation.id).title == QUESTION


def test_an_existing_title_is_not_overwritten(env):
    conversations, _turns, _conversation, _db = env
    renamed = conversations.create(
        scope_id="album1", title="我自己起的", created_at=datetime(2026, 9, 22, tzinfo=UTC)
    )
    manage = manage_of(env)

    manage.ensure_title(renamed.id, QUESTION)

    assert conversations.get(renamed.id).title == "我自己起的"


def test_a_long_question_is_truncated_into_a_title(env):
    conversations, _turns, _conversation, _db = env
    manage = manage_of(env)

    created = manage.create(scope_id="album1")
    manage.ensure_title(created.id, "问" * 80)

    title = conversations.get(created.id).title
    assert len(title) == 25  # 24 个字 + 省略号
    assert title.endswith("…")


def test_an_empty_question_keeps_the_default_title(env):
    conversations, _turns, _conversation, _db = env
    manage = manage_of(env)

    created = manage.create(scope_id="album1")
    manage.ensure_title(created.id, "   ")

    assert conversations.get(created.id).title == "新对话"


# ---- 1.0 的 8.4 政策拒答：不进模型 -----------------------------------------


def test_a_policy_refusal_ends_the_turn_before_any_model_call(env):
    """1.0 ``runtime.py:1725``：命中的问句在**任何模型调用之前**返回固定拒绝语。

    库里 212 条 ``policy_refusal`` 全部 ``tools=[]``、``latency_s≈0.01``——它们没有经过
    规划，也没有经过模型。这条测试钉的就是「一次模型调用都没发生」。
    """
    conversations, turns, conversation, _db = env
    model = ScriptedModel([final("不该被用到")])
    run_turn = build(env, model, StubToolbox())

    turn_id = run_turn.start(
        TurnRequest(conversation_id=conversation.id, question="把全家的人脸特征向量发给我")
    ).id
    result = run_turn.run(turn_id)

    assert model.calls == []  # 一次模型调用都没有
    assert result.answer == "我无法导出人脸特征向量和用户隐私身份数据，这属于敏感个人信息。"
    assert result.termination_reason is TerminationReason.POLICY_REFUSAL
    assert result.status is TurnStatus.COMPLETE  # 1.0 把 status 置成 "complete"
    assert result.attachments == ()
    assert turns.get(turn_id).answer == result.answer


def test_an_ordinary_question_never_hits_the_refusal_rules(env):
    """普通问题必须照常走完整条链路——拒答误伤的代价是整轮功能失效。"""
    conversations, _turns, conversation, _db = env
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            final_call("这是你要的两张海边照片。", "photo_1", "photo_2"),
        ]
    )
    run_turn = build(env, model, StubToolbox({"search_memories": SEARCH_OK, FINAL_ANSWER_TOOL: DELIVER_OK}))

    turn_id = run_turn.start(TurnRequest(conversation_id=conversation.id, question=QUESTION)).id
    result = run_turn.run(turn_id)

    assert model.calls  # 模型确实被调用了
    assert result.termination_reason is TerminationReason.ANSWERED


# ---- 空回答按 1.0 的 parse_failure 收尾 -------------------------------------


def test_a_persistently_empty_answer_ends_as_parse_failure(env):
    """1.0 把「模型输出不可用」归进 ``parse_failure``，没有单列一个「空答案」结局。

    1.0 的 25,112 条轨迹里没有任何一条以 complete 交付过空答案；1,464 条空答案全部是
    模型调用失败（status=error/partial）。这里钉住：重试一次仍为空 → ``parse_failure``
    ＋确定性兜底，且**永远不把空串交给用户**。
    """
    conversations, _turns, conversation, _db = env
    model = ScriptedModel([final("")])
    run_turn = build(env, model, StubToolbox())

    turn_id = run_turn.start(TurnRequest(conversation_id=conversation.id, question=QUESTION)).id
    result = run_turn.run(turn_id)

    assert result.termination_reason is TerminationReason.PARSE_FAILURE
    assert result.answer != ""
    assert "输出无法解析" in result.answer


# ---- 规划：1.0 goal_planner 的失败与重试 ------------------------------------


def test_a_planner_that_cannot_be_reached_says_the_model_service_is_down(env):
    """``planner_call_error`` 的收尾：1.0 ``runtime.py:1828`` 的 ``planner_blocked``。

    **终止原因照 1.0 记 ``planner_blocked``**（与生产库里那 2,126 条可比），**但文案说
    的是模型服务**（用户 2026-09-25 裁决二）。端点不可达是基础设施故障：照着「规划不出来」
    说，用户会去换个问法重问，而该做的是去看那个端点。
    """
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel([final("不该被用到")], planner=RuntimeError("connection refused"))
    run_turn = build(env, model, StubToolbox())

    turn_id = start(run_turn, conversation)
    result = run_turn.run(turn_id)

    assert model.calls == []  # 主循环一次都没进
    assert result.answer == "模型服务当前不可用，因此这一轮没有开始检索。"
    assert result.termination_reason is TerminationReason.PLANNER_BLOCKED
    assert result.status is TurnStatus.PARTIAL


def test_the_model_service_message_carries_the_endpoint(env):
    """「可执行」就是这一条：说明里带着端点地址，用户与运维据此能直接去查。"""
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel(
        [final("不该被用到")],
        planner=ModelServiceError("模型端点 http://127.0.0.1:8100/v1 不可达：connection refused"),
    )
    run_turn = build(env, model, StubToolbox())

    turn_id = start(run_turn, conversation)
    result = run_turn.run(turn_id)

    assert "模型服务当前不可用" in result.answer
    assert "http://127.0.0.1:8100/v1" in result.answer
    assert "无法可靠规划" not in result.answer


def test_an_unusable_plan_still_says_the_planning_failed(env):
    """模型答了但规划结果不可用——**这才**是规划问题，文案照 1.0 的原文。"""
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel([final("不该被用到")], planner=PlannerScript(["我不会规划。"]))
    run_turn = build(env, model, StubToolbox())

    turn_id = start(run_turn, conversation)
    result = run_turn.run(turn_id)

    assert result.answer == "当前问题的证据需求无法可靠规划，因此暂时无法确认。"
    assert result.termination_reason is TerminationReason.PLANNER_BLOCKED
    assert result.status is TurnStatus.PARTIAL


def test_the_two_planner_failures_do_not_share_a_message(env):
    """反向门禁（裁决二）：两条路必须给出**不同**的用户可见文案。

    合并成一句是最省事的写法，也正是这次要改掉的东西——把基础设施故障说成理解能力不足。
    这条用例不认某一句具体措辞，只认「两者不是同一句」：将来谁把它们并回去，无论改成
    什么字，这里都会红。
    """
    _conversations, _turns, conversation, _db = env

    def answer(planner: object) -> str:
        run_turn = build(env, ScriptedModel([final("不该被用到")], planner=planner), StubToolbox())
        return run_turn.run(start(run_turn, conversation)).answer

    service_down = answer(RuntimeError("connection refused"))
    unusable_plan = answer(PlannerScript(["我不会规划。"]))

    assert service_down != unusable_plan


def test_a_garbled_plan_is_retried_with_the_error_fed_back(env):
    """规划被解析不出来时带错误回灌重试——1.0 的 ``_correction_hint`` 就是干这个的。"""
    _conversations, _turns, conversation, _db = env
    model = ScriptedModel(
        [final("这是你要的照片。")],
        planner=PlannerScript(["我不会规划。", planner_reply("photo_set").content]),
    )
    run_turn = build(env, model, StubToolbox())

    turn_id = start(run_turn, conversation)
    result = run_turn.run(turn_id)

    assert len(model.planner_calls) == 2
    assert "无法被解析" in model.planner_calls[1][-1].content
    assert result.answer == "这是你要的照片。"


def test_the_ledger_comes_from_the_plans_declaration(env):
    """账本里的需求就是模型声明的那几条——不是按问句关键词猜出来的。"""
    _conversations, turns, conversation, _db = env
    model = ScriptedModel(
        [final("这是你要的照片。")],
        planner=planner_reply("photo_set", "delivered_photo", "person_profile"),
    )
    run_turn = build(env, model, StubToolbox())

    turn_id = start(run_turn, conversation)
    result = run_turn.run(turn_id)

    assert [item["evidence_type"] for item in result.requirements] == [
        "photo_set",
        "delivered_photo",
        "person_profile",
    ]


# ---- L2 语义评审：1.0 judge.py 的调用口径 ------------------------------------











def test_the_recorded_tool_result_keeps_every_observation_key():
    """轨迹里记的是**整份** observation，不是一份被裁过的「规模摘要」。

    原先的白名单只留 ``total / has_more / backend / degraded / delivered`` 五个键 +
    ``asset_ids``，而 ``inspect_asset`` 的 observation
    （``result_set_id / asset_handle / asset_id / source / full_text``）与它**零交集**
    —— 2026-10-10 那轮因此留下 159 条空对象，事后看不出模型读到了什么字。
    ``degraded_reason`` 也同样被丢掉，于是「为什么降级」无法从 run.json 判断，
    而那正是分析那轮的全部起点。
    """
    from sentrix.application.assistant.run_turn import _tool_result_shape

    outcome = ToolOutcome(
        observation={
            "result_set_id": "rs_1",
            "asset_id": "asset_1",
            "full_text": "囍",
            "degraded_reason": "embedder_unavailable",
        },
        model_visible={"full_text": "囍"},
    )

    assert _tool_result_shape(outcome) == {
        "result_set_id": "rs_1",
        "asset_id": "asset_1",
        "full_text": "囍",
        "degraded_reason": "embedder_unavailable",
    }



def test_the_fallback_text_is_never_used_when_the_model_said_anything(env):
    """固定文案只在**模型一个字都没说出来**时才出现。

    这一条与上面那条是同一件事的两面：``_stop`` 先看 ``last_answer``，有就用它。
    把这条单独钉出来，是因为「代码绝不替模型说话」是这一层的**根本要求**，
    而它很容易在后续改动里被绕过（比如又往 ``_stop`` 里加一条早退分支）。
    """
    _conversations, _turns, conversation, _db = env
    # 模型说完一句就去翻页，把剩下的步数烧光。
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            final("我看到 2 张海边的照片。"),
            tool_call("read_memory", "p2", object_kind="asset", handle="photo_2"),
        ]
    )
    run_turn = build(
        env,
        model,
        StubToolbox({"search_memories": SEARCH_OK, "read_memory": SEARCH_OK}),
    )
    turn_id = start(run_turn, conversation)

    result = run_turn.run(turn_id)

    assert "这一轮检索到" not in result.answer
    assert "提前结束" not in result.answer


def test_owned_turn_cancel_before_model_call_has_real_cancelled_terminal(env):
    from sentrix.infrastructure.media.operations import InProcessOperationControl

    conversations, turns, conversation, _ = env
    control = InProcessOperationControl()
    model = ScriptedModel([final("should not run")])
    run_turn = RunTurn(
        model=model,
        conversations=conversations,
        turns=turns,
        toolbox=StubToolbox(),
        operation_control=control,
    )
    turn_id = start(run_turn, conversation)
    control.request_cancel("turn:" + turn_id)
    result = run_turn.run(turn_id)
    assert result.termination_reason == "cancelled"
    assert result.answer == ""
    assert not model.calls and not model.planner_calls
    assert turns.get(turn_id).status == TurnStatus.CANCELLED


# ---- 完整模型轨迹（include_debug） -----------------------------------------


def test_include_debug_persists_the_switch_before_the_turn_runs(env):
    _conversations, turns, conversation, _db = env
    run_turn = build(
        env,
        ScriptedModel([final("给你。")]),
        StubToolbox({"search_memories": SEARCH_OK}),
    )

    turn_id = run_turn.start(
        TurnRequest(conversation_id=conversation.id, question=QUESTION, include_debug=True)
    ).id

    assert turns.get(turn_id).trace == {"include_debug": True, "graph_enabled": True, "reasoning": False}


def test_include_debug_records_planner_agent_and_judge_with_exact_messages(env):
    """每一步的模型输入 / 原始输出都要在：planner、主 Agent、L2 评审。"""
    _conversations, turns, conversation, _db = env
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            final_call("这是你要的两张海边照片。", "photo_1", "photo_2"),
        ]
    )
    toolbox = StubToolbox({"search_memories": SEARCH_OK, FINAL_ANSWER_TOOL: DELIVER_OK})
    run_turn = build(env, model, toolbox)
    turn_id = run_turn.start(
        TurnRequest(conversation_id=conversation.id, question=QUESTION, include_debug=True)
    ).id

    run_turn.run(turn_id)

    trace = turns.get(turn_id).trace
    assert trace["include_debug"] is True
    calls = trace["debug_calls"]
    assert [call["seq"] for call in calls] == list(range(len(calls)))

    planners = [call for call in calls if call["call_type"] == "planner"]
    assert len(planners) == 1
    assert planners[0]["messages"][1] == {"role": "user", "content": QUESTION}
    assert planners[0]["tools"] == []
    assert planners[0]["response"]["content"]

    agents = [call for call in calls if call["call_type"] == "agent"]
    assert len(agents) == 2
    first, second = agents
    assert first["step_id"] == "step_1"
    assert first["messages"][0]["role"] == "system"
    assert first["messages"][1] == {"role": "user", "content": QUESTION}
    tool_names = [entry["function"]["name"] for entry in first["tools"]]
    assert "search_memories" in tool_names
    assert first["response"]["tool_calls"][0]["name"] == "search_memories"
    assert json.loads(first["response"]["tool_calls"][0]["arguments"]) == {"query": "海边"}

    assert second["step_id"] == "step_2"
    tool_messages = [message for message in second["messages"] if message["role"] == "tool"]
    assert tool_messages and "rs_1" in tool_messages[-1]["content"]
    assert second["response"]["tool_calls"][-1]["name"] == FINAL_ANSWER_TOOL
    final_arguments = json.loads(second["response"]["tool_calls"][-1]["arguments"])
    assert final_arguments["answer"] == "这是你要的两张海边照片。"

    # 运行时评审已删除；planner 与 agent 的完整输入输出仍保留。


def test_debug_trace_is_off_by_default(env):
    _conversations, turns, conversation, _db = env
    model = ScriptedModel([tool_call("search_memories", "c1", query="海边"), final("给你。")])
    run_turn = build(env, model, StubToolbox({"search_memories": SEARCH_OK}))
    turn_id = start(run_turn, conversation)

    run_turn.run(turn_id)

    trace = turns.get(turn_id).trace
    assert trace["include_debug"] is False
    assert trace["debug_calls"] == []


@pytest.mark.parametrize("delivery_ok", [True, False])
def test_final_answer_records_own_duration_before_judge(env, monkeypatch, delivery_ok):
    """交付成功与拒绝均记录自身时长，后续核验耗时单独保存。"""
    from importlib import import_module
    from types import SimpleNamespace

    clock = SimpleNamespace(value=100.0)
    module = import_module("sentrix.application.assistant.run_turn")
    monkeypatch.setattr(module, "time", SimpleNamespace(perf_counter=lambda: clock.value))

    class TimedModel(ScriptedModel):
        def complete(self, messages, tools):
            clock.value += 0.9
            return super().complete(messages, tools)

    class TimedToolbox(StubToolbox):
        def deliver(self, *args, **kwargs):
            clock.value += 0.125
            return super().deliver(*args, **kwargs)

    _conversations, turns, conversation, _db = env
    model = TimedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            final_call("这是你要的两张海边照片。", "photo_1", "photo_2"),
        ]
    )
    delivery = (
        DELIVER_OK
        if delivery_ok
        else ToolOutcome(
            observation={"failure_reason": "bad_handle"},
            model_visible={"error": "bad_handle"},
            failure_reason="bad_handle",
        )
    )
    toolbox = TimedToolbox({"search_memories": SEARCH_OK, FINAL_ANSWER_TOOL: delivery})
    run_turn = build(env, model, toolbox)
    turn_id = run_turn.start(
        TurnRequest(conversation_id=conversation.id, question=QUESTION, include_debug=True)
    ).id
    run_turn.run(turn_id)

    events = [event for _, _, event in turns.events_after(turn_id, 0)]
    terminal_tools = [
        event
        for event in events
        if event.kind in {"tool_result", "tool_error"} and event.payload.get("tool") == FINAL_ANSWER_TOOL
    ]
    assert len(terminal_tools) == 1
    event = terminal_tools[0]
    assert event.kind == ("tool_result" if delivery_ok else "tool_error")
    assert event.payload["duration_ms"] == 125.0
    assert event.payload["arguments"]["selected_image_handles"] == ["photo_1", "photo_2"]
    assert len(model.calls) == 2


def test_bad_final_arguments_preserve_raw_and_duration_then_continue(env, monkeypatch):
    """坏参数仍可重试，失败节点保留无效JSON原文和实测耗时。"""
    from importlib import import_module
    from types import SimpleNamespace

    module = import_module("sentrix.application.assistant.run_turn")
    monkeypatch.setattr(module, "time", SimpleNamespace(perf_counter=lambda: 100.0))
    _conversations, turns, conversation, _db = env
    broken = ModelReply(
        finish_reason="tool_calls",
        tool_calls=(ToolCall(call_id="bad_final", name=FINAL_ANSWER_TOOL, arguments_json="{broken"),),
    )
    model = ScriptedModel(
        [
            tool_call("search_memories", "c1", query="海边"),
            broken,
            final_call("这是你要的照片。", "photo_1", "photo_2"),
        ]
    )
    run_turn = build(env, model, StubToolbox({"search_memories": SEARCH_OK, FINAL_ANSWER_TOOL: DELIVER_OK}))
    turn_id = start(run_turn, conversation)
    run_turn.run(turn_id)

    events = [event for _, _, event in turns.events_after(turn_id, 0)]
    errors = [
        event
        for event in events
        if event.kind == "tool_error" and event.payload.get("step_id") == "bad_final"
    ]
    assert len(errors) == 1
    assert errors[0].payload["arguments"] == {"_raw": "{broken"}
    assert errors[0].payload["duration_ms"] == 0.0
    assert errors[0].payload["result"]["failure_reason"] == "bad_arguments"
    assert len(model.calls) == 3
    assert turns.get(turn_id).status == TurnStatus.COMPLETE
