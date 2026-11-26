"""助手端点的请求/响应模型。字段与设计 §4.3 的 SSE 契约对齐。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ConversationSummary(BaseModel):
    id: str
    scope_id: str
    title: str
    created_at: str
    updated_at: str
    last_message_at: str


class ConversationListResponse(BaseModel):
    items: list[ConversationSummary]


class CreateConversationRequest(BaseModel):
    scope_id: str = "home-default"
    title: str = ""


class RenameConversationRequest(BaseModel):
    title: str = Field(min_length=1, max_length=80)


class MessageSummary(BaseModel):
    id: str
    role: str
    content: str
    turn_id: str
    created_at: str


class AttachmentSummary(BaseModel):
    handle: str
    asset_id: str = ""
    file_name: str = ""
    object_kind: str = "asset"
    event_id: str = ""
    document_id: str = ""
    document_revision: int = 0
    media_type: str = ""
    source_type: str = ""
    source_id: str = ""
    title: str = ""
    source_timestamp: str = ""
    # 原生来源与定位；视频秒数与文本 offset 分开，不互相冒充。
    source_kind: str = ""
    root_asset_id: str = ""
    source_start_sec: float | None = None
    source_end_sec: float | None = None
    offset: int = 0
    end_offset: int = 0
    excerpt: str = ""


class TurnSummary(BaseModel):
    id: str
    question: str
    status: str
    termination_reason: str
    answer: str
    attachments: list[AttachmentSummary]
    created_at: str


class ConversationDetailResponse(BaseModel):
    conversation: ConversationSummary
    messages: list[MessageSummary]
    turns: list[TurnSummary]
    # 向前分页：next_cursor 指向更早一页的最旧回合；has_more 表示还有更早的回合。
    has_more: bool = False
    next_cursor: str | None = None


class StartTurnRequest(BaseModel):
    """建回合的请求。**没有 scope**：回合的 scope 由它所属的会话决定。

    这里曾经有一个 ``scope_id: str = "home-default"``。它让调用方在不传 scope 时
    把回合落到默认值上，而会话自己的 scope 被完全忽略——检索于是在空库里跑，
    失败还是静默的（表现成「搜索质量差」而不是「配置错了」）。
    """

    # 一条空消息不是「一轮空对话」，是一次调用方错误，所以这里直接挡在 422。
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: str = ""
    # **评测/复盘用的开关，默认关闭。** 打开后终态载荷的 ``trace.debug_calls``
    # 会带每次模型调用实际发送的 messages / tools 与原始回复；产品对话不付这份体积。
    include_debug: bool = Field(
        default=False,
        description="是否在回合轨迹里记录每次模型调用的完整输入与原始输出（默认关闭）",
    )
    graph_enabled: bool = Field(
        default=True,
        description="是否启用图记忆拓展检索；评测对照 run 可关闭",
    )
    # 按回合持久化；产品默认关闭，测评客户端默认显式开启。
    reasoning: bool = Field(
        default=False,
        description="是否开启推理模式（全工具、不限步骤和工具次数、至少3600秒墙钟，产品默认关闭）",
    )


class StartTurnResponse(BaseModel):
    turn_id: str
    conversation_id: str
    status: str


class ProgressEventPayload(BaseModel):
    """``progress`` 事件的 ``data``。

    字段集沿用 1.0（``runtime.py:1664-1687``），并补上 ``kind`` 与 ``payload``。
    ``step_index`` 同时是 SSE 的 ``id:`` 值，于是 ``Last-Event-ID`` 断线续传天然可用。
    """

    text: str
    status: str
    stage: str
    step_index: int
    timestamp: str
    kind: str = "status"
    payload: dict[str, Any] = Field(default_factory=dict)


class CompleteEventPayload(BaseModel):
    """``complete`` 事件的 ``data``。

    与 1.0 的一处刻意差异：**不再把整条 ``public_progress`` 又塞一遍**。1.0 的 ``complete``
    帧把已经逐条发过的进度事件完整重发（``app.py:2989``），是纯粹的带宽浪费。
    """

    type: str = "complete"
    turn_id: str
    status: str
    termination_reason: str
    answer: str
    attachments: list[AttachmentSummary]
    requirements: list[dict[str, Any]]
    # **检索抓回来的那批候选**（``asset_id``，按名次）。与 ``attachments`` 是两件事：
    # 后者是模型从里面挑了哪几张，这个是检索给了它哪些。
    #
    # 这是一次**有意放宽契约**：2.0 原先不暴露候选集，评测侧只能拿交付集冒充检索集，
    # 于是「检索没找到」与「找到了没交付」在指标上完全一样。``behaviour-baseline.md``
    # 的「2.0 不再暴露的轨迹」一节里 ``retrieved_candidate_media`` 那一行随之改掉。
    retrieved_candidates: list[str] = []
    # **这一轮到底怎么走的**：模型调用（token / 耗时 / 步号）、规划、证据账本、门禁、
    # 预算。与 ``retrieved_candidates`` 同一条路——回合级事实进终态载荷，**不进**进度流。
    #
    # 进度流（``public_progress``）同时是终端用户看到的进度条，``apps/web`` 的
    # ``AssistantPanel`` 把每一条都渲染成一行；往里加事件就是给用户每一步多加一行噪音。
    trace: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Execution facts. model_calls optionally includes status, attempt, duration_ms and "
            "call_observation (kind/purpose/trigger/outcome/source/observation_version), "
            "tool_argument_parse_facts (json_object_valid per native tool envelope), "
            "json_output (required/attempted/json_object_valid for explicit JSON-object output); "
            "plain-text completion is not a JSON parse attempt."
        ),
    )
    error: str = ""


class TurnPollResponse(BaseModel):
    """``GET /api/v1/assistant/turns/{turn_id}`` 的响应——1.0 ``app.py:2938`` 的 B3.4 契约。

    形状照抄 1.0：``turn_id`` / ``status`` / ``public_progress``，终态时多一个 ``result``
    （就是 SSE 的 ``complete`` 载荷），失败时 ``error`` 里带上原因。

    为什么这条端点在 2.0 必须存在：SSE 是浏览器专用的（``EventSource``），非浏览器调用方
    只能轮询。1.0 的 ``services/photobench`` 就是靠 ``wait_for_assistant_turn`` 每 0.5 秒
    打这条端点（``benchmark_orchestrator.py:881``）把一个回合跑完的——8091 访问日志里
    ``GET /api/assistant/turn/{id}`` 被调了 668,552 次，而 SSE 端点只有 62 次。
    """

    turn_id: str
    status: str
    # queued/recovering/waiting_dependency/retry_scheduled 由执行子状态表达；
    # 业务终态仍只看 status。
    execution_state: str = ""
    attempt_no: int = 0
    waiting_reason: str = ""
    next_retry_at: str | None = None
    public_progress: list[ProgressEventPayload]
    result: CompleteEventPayload | None = None
    error: str = ""
