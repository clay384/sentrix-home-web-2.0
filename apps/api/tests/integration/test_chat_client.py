"""模型客户端对真 HTTP 的测试。

用一个真的本地 HTTP 服务（stdlib ``http.server`` 起在线程里）而不是 mock transport：
被测的行为里有一半是「请求长什么样、响应怎么解析」，用假 transport 会把请求序列化也一起
替换掉，而那正是 1.0 出问题的地方（``400 System message must be at the beginning``）。
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from sentrix.domain.assistant.models import ChatMessage, ChatRole, ToolCall
from sentrix.domain.assistant.ports import (
    ModelServiceError,
    OutputTruncatedError,
    PromptTooLongError,
)
from sentrix.domain.assistant.tools import TOOL_SPECS, openai_tools
from sentrix.infrastructure.assistant.chat_client import (
    CONTEXT_SAFETY_TOKENS,
    DEFAULT_CONTEXT_TOKENS,
    MAX_ANSWER_TOKENS,
    PROMPT_COMPACTION_RATIO,
    TOKENS_PER_CHAR,
    TOOLS_TOKENS_PER_CHAR,
    ChatModelError,
    OpenAIChatModel,
)
from sentrix.infrastructure.assistant.model_endpoint import ServedModel

#: 固定小窗口用于验证软、硬拒发边界。携带六工具时按实际 schema 大小构造预算。
CONTEXT_TOKENS = 6000


class _Handler(BaseHTTPRequestHandler):
    received: list[dict] = []
    response: dict = {}
    status: int = 200
    # 这个假端点**服务哪些模型名**。POST 里带的名字不在其中就回 vLLM 那个 404，
    # 形状照抄实测响应（``{"error":{"message":"The model `X` does not exist.",
    # "type":"NotFoundError","code":404}}``）。llama.cpp 不校验名字，所以它没有这一条
    # ——这里选严的那个，宽的那个（不校验）是它的子集。
    served: list[str] = ["test-model"]
    #: 模拟「端点不认 response_format」：只拒绝带结构化字段的那次请求。
    reject_structured: bool = False
    models_delay_s: float = 0.0
    context_window: int | None = None

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 的接口
        time.sleep(type(self).models_delay_s)
        payload = json.dumps(self._models()).encode()
        # A bounded metadata timeout can close the socket first.
        with suppress(BrokenPipeError):
            self._send(payload, 200)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 的接口
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        type(self).received.append({"path": self.path, "body": body})
        if body.get("model") not in type(self).served:
            message = f"The model `{body.get('model')}` does not exist."
            payload = json.dumps(
                {"error": {"message": message, "type": "NotFoundError", "code": 404}}
            ).encode()
            self._send(payload, 404)
            return
        if body.get("response_format") and type(self).reject_structured:
            self._send(b'{"error":"response_format is not supported"}', 400)
            return
        self._send(json.dumps(type(self).response).encode(), type(self).status)

    @classmethod
    def _models(cls) -> dict:
        window = {} if cls.context_window is None else {"max_model_len": cls.context_window}
        return {"object": "list", "data": [{"id": name, "object": "model", **window} for name in cls.served]}

    def _send(self, payload: bytes, status: int) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args: object) -> None:
        pass  # 测试输出里不要 HTTP 访问日志


@pytest.fixture
def server() -> Iterator[str]:
    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}/v1"
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture(autouse=True)
def _reset_handler(fake_embedding_startup) -> None:
    _Handler.received = []
    _Handler.response = {}
    _Handler.status = 200
    _Handler.served = ["test-model"]
    _Handler.reject_structured = False
    _Handler.models_delay_s = 0.0
    _Handler.context_window = None


def chat_model(server: str) -> OpenAIChatModel:
    """被测客户端：名字由 ``ServedModel`` 问端点要，与生产装配完全一样。

    测试里不再传字符串——构造参数已经收成一个 ``ServedModel``，因为「客户端能拿一个
    写死的名字」正是 2026-09-24 那次事故的入口。
    """
    return OpenAIChatModel(server, ServedModel(server))


def test_http_retries_consume_the_shared_model_limit(server):
    from sentrix.domain.assistant.request_budget import (
        RequestBudget,
        RequestBudgetExceeded,
        final_model_request,
        reset_request_budget,
        set_request_budget,
    )

    _Handler.status = 503
    model = OpenAIChatModel(
        server,
        ServedModel(server),
        retry={
            "max_attempts": 10,
            "base_delay_s": 0,
            "jitter_s": 0,
        },
    )
    budget = RequestBudget(max_model_calls=5)
    token = set_request_budget(budget)
    try:
        with pytest.raises(RequestBudgetExceeded):
            model.complete(
                [ChatMessage(ChatRole.SYSTEM, "assistant"), ChatMessage(ChatRole.USER, "hello")], ()
            )
        assert len(_Handler.received) == budget.model_attempts == 3
        with final_model_request(), pytest.raises(RequestBudgetExceeded):
            model.complete(
                [ChatMessage(ChatRole.SYSTEM, "assistant"), ChatMessage(ChatRole.USER, "finish")], ()
            )
        assert len(_Handler.received) == budget.model_attempts == 5
    finally:
        reset_request_budget(token)


def test_tool_internal_vlm_format_retry_uses_the_same_budget(server):
    from sentrix.domain.assistant.request_budget import (
        RequestBudget,
        RequestBudgetExceeded,
        reset_request_budget,
        set_request_budget,
    )
    from sentrix.infrastructure.media.vlm_observer import chat_json

    _Handler.reject_structured = True
    budget = RequestBudget(max_model_calls=3)
    token = set_request_budget(budget)
    try:
        with pytest.raises(RequestBudgetExceeded):
            chat_json(
                server + "/chat/completions", ServedModel(server), "read image", None, 10, json_mode=True
            )
        assert len(_Handler.received) == budget.model_attempts == 1
    finally:
        reset_request_budget(token)


def context_model(server: str, window: int = CONTEXT_TOKENS) -> OpenAIChatModel:
    """带显式窗口的客户端。窗口是**部署事实**，生产由 ``Settings.vlm_context_tokens``
    给；测试里指定一个小值，构造超预算的提示词不必真写 6000 个 token。"""
    return OpenAIChatModel(server, ServedModel(server), context_tokens=window)


def reply(content: str = "好的。", tool_calls: list[dict] | None = None) -> dict:
    message: dict = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "choices": [{"message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 3},
    }


def messages() -> list[ChatMessage]:
    return [
        ChatMessage(ChatRole.SYSTEM, "你是家庭相册助手。"),
        ChatMessage(ChatRole.USER, "给我看看在海边的照片"),
    ]


def test_container_waits_for_busy_metadata_within_configured_model_deadline(server, tmp_path):
    """A busy local model can answer /models after the old independent 10s limit."""
    from sentrix.bootstrap.container import Container
    from sentrix.config import Settings

    container = Container.build(
        Settings(data_dir=tmp_path, vlm_base_url=server, chat_timeout_s=15, vlm_timeout_s=15)
    )
    _Handler.response = reply()
    _Handler.models_delay_s = 10.5
    result = container.chat_model.complete(messages(), ())

    assert result.content == "好的。"
    assert len(_Handler.received) == 1, "Metadata discovery must not duplicate a generation POST"
    assert _Handler.received[0]["body"]["model"] == "test-model"


@pytest.mark.parametrize("chat_timeout,vlm_timeout", [(0.05, 1.0), (1.0, 0.05)])
def test_shared_metadata_respects_shorter_model_deadline_and_marks_unsent(
    server, tmp_path, chat_timeout, vlm_timeout
):
    from sentrix.bootstrap.container import Container
    from sentrix.config import Settings

    container = Container.build(
        Settings(
            data_dir=tmp_path,
            vlm_base_url=server,
            chat_timeout_s=chat_timeout,
            vlm_timeout_s=vlm_timeout,
        )
    )
    _Handler.response = reply()
    _Handler.models_delay_s = 0.2
    with pytest.raises(ModelServiceError) as error:
        container.chat_model.complete(messages(), ())

    assert error.value.diagnostics["request_sent"] is False
    assert error.value.diagnostics["error_category"] == "model_metadata_unavailable"
    assert _Handler.received == [], "No generation may be dispatched without a verified model name"


def test_structured_completion_sends_schema_and_template_kwargs(server: str):
    _Handler.response = reply('{"ok": true}')

    result = chat_model(server).complete_structured(
        messages(),
        (),
        response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": {}}},
        chat_template_kwargs={"enable_thinking": False},
    )

    assert result.content == '{"ok": true}'
    body = _Handler.received[-1]["body"]
    assert body["response_format"]["type"] == "json_schema"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_structured_completion_falls_back_when_the_endpoint_rejects_it(server: str):
    _Handler.response = reply("普通回答")
    _Handler.reject_structured = True

    result = chat_model(server).complete_structured(
        messages(),
        (),
        response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": {}}},
        chat_template_kwargs={"enable_thinking": False},
    )

    assert result.content == "普通回答"
    assert len(_Handler.received) == 2
    assert "response_format" in _Handler.received[0]["body"]
    assert "response_format" not in _Handler.received[1]["body"]


def test_a_plain_reply_is_parsed(server: str):
    _Handler.response = reply("这是你要的海边照片。")

    result = chat_model(server).complete(messages(), TOOL_SPECS)

    assert result.content == "这是你要的海边照片。"
    assert result.diagnostics["streamed"] is False
    assert result.tool_calls == ()
    assert result.wants_tools is False
    assert (result.prompt_tokens, result.completion_tokens) == (11, 3)
    assert _Handler.received[0]["path"] == "/v1/chat/completions"


def test_native_tool_calls_are_parsed(server: str):
    """1.0 让模型在正文里写 JSON，为此写了 150 行解析修复器。原生协议下这些都不需要。"""
    _Handler.response = reply(
        content="",
        tool_calls=[
            {
                "id": "call_abc",
                "type": "function",
                "function": {"name": "search_memories", "arguments": '{"query": "海边"}'},
            }
        ],
    )

    result = chat_model(server).complete(messages(), TOOL_SPECS)

    assert result.wants_tools is True
    assert result.tool_calls[0].name == "search_memories"
    assert result.tool_calls[0].call_id == "call_abc"
    assert result.tool_calls[0].parse() == {"query": "海边"}


def test_the_tools_field_carries_standard_json_schema(server: str):
    _Handler.response = reply()

    chat_model(server).complete(messages(), TOOL_SPECS)

    sent = _Handler.received[0]["body"]
    assert sent["tool_choice"] == "auto"
    wire_tools = [tool["function"] for tool in sent["tools"]]
    # 顺序与 ``TOOL_SPECS`` 一致（``query_photo_people`` 是 S6 T122 加的第五个）。
    # 与 ``test_assistant_policy.test_the_tool_list_is_exactly_what_ships`` 是两处
    # 故意的重复：那条钉**注册表**，这条钉**真的上了线的那份**（发出去的就是它们）。
    assert [tool["name"] for tool in wire_tools] == [
        "search_memories",
        "read_memory",
        "get_person_profile",
        "query_memory_facts",
        "inspect_asset",
        "final_answer",
    ]
    assert wire_tools[0]["parameters"]["type"] == "object"
    reader = next(tool for tool in wire_tools if tool["name"] == "read_memory")
    # Text references can be paged using their handle alone; explicit media kind remains supported.
    assert reader["parameters"]["required"] == []
    for name in ("handle", "ref_token", "object_id", "continuation"):
        assert reader["parameters"]["properties"][name]["type"] == "string"
    assert reader["parameters"]["properties"]["object_kind"]["enum"] == ["asset", "event"]


def test_qwen_final_only_turn_enforces_the_only_advertised_function(server: str):
    arguments = '{"answer":"无法确认", "selected_image_handles":[]}'
    _Handler.response = reply(content=arguments)
    model = OpenAIChatModel(server, ServedModel(server, generation_profile="qwen35_nonthinking"))
    final = tuple(tool for tool in TOOL_SPECS if tool.name == "final_answer")
    original_messages = messages()
    result = model.complete(original_messages, final)
    assert result.tool_calls[0].name == "final_answer"
    assert result.tool_calls[0].arguments_json == arguments
    assert result.content == ""
    assert result.prompt_tokens == _Handler.response["usage"]["prompt_tokens"]
    assert result.completion_tokens == _Handler.response["usage"]["completion_tokens"]
    assert result.finish_reason == _Handler.response["choices"][0]["finish_reason"]
    assert result.diagnostics["tool_transport"] == "json_schema"
    sent = _Handler.received[-1]["body"]
    assert "tools" not in sent and "tool_choice" not in sent
    assert sent["response_format"]["json_schema"]["schema"] == final[0].parameters
    assert sent["response_format"]["json_schema"]["strict"] is True
    assert original_messages == messages()


@pytest.mark.parametrize(
    "content",
    [
        "not JSON",
        "[]",
        "{}",
        '{"answer":42,"selected_image_handles":[]}',
        '{"answer":"x","selected_image_handles":[42]}',
        '{"answer":"x","selected_image_handles":[],"tool":"query_memory_facts"}',
    ],
)
def test_qwen_final_schema_does_not_repair_or_retry_invalid_output(server: str, content: str):
    _Handler.response = reply(content=content)
    model = OpenAIChatModel(server, ServedModel(server, generation_profile="qwen35_nonthinking"))
    final = tuple(tool for tool in TOOL_SPECS if tool.name == "final_answer")
    with pytest.raises(ModelServiceError) as error:
        model.complete(messages(), final)
    assert error.value.diagnostics["error_category"] == "forced_tool_schema_invalid"
    assert len(_Handler.received) == 1


def test_qwen_final_schema_rejection_does_not_fall_back_to_prompt_only(server: str):
    _Handler.reject_structured = True
    model = OpenAIChatModel(server, ServedModel(server, generation_profile="qwen35_nonthinking"))
    final = tuple(tool for tool in TOOL_SPECS if tool.name == "final_answer")
    with pytest.raises(ModelServiceError):
        model.complete(messages(), final)
    assert len(_Handler.received) == 1


def test_qwen_final_schema_never_renames_an_unavailable_tool_response(server: str):
    _Handler.response = reply(
        tool_calls=[
            {
                "id": "stale",
                "type": "function",
                "function": {"name": "query_memory_facts", "arguments": "{}"},
            }
        ]
    )
    model = OpenAIChatModel(server, ServedModel(server, generation_profile="qwen35_nonthinking"))
    final = tuple(tool for tool in TOOL_SPECS if tool.name == "final_answer")
    with pytest.raises(ModelServiceError):
        model.complete(messages(), final)
    assert len(_Handler.received) == 1


def test_the_system_message_is_first_and_only_once(server: str):
    """严格 chat template（Qwen 系、llama.cpp 的 jinja）要求 system 只能在开头。

    1.0 因为中途 append 一条 ``role=system`` 而报 ``400 System message must be at the
    beginning``；生产路径跑的是宽松的 Gemma 模板所以看不出来，PhotoBench 上的严格模板
    有 84% 的题在第二步就挂。这里的守卫在客户端里，越界直接抛，不会发出请求。
    """
    _Handler.response = reply()

    chat_model(server).complete(messages(), TOOL_SPECS)

    roles = [message["role"] for message in _Handler.received[0]["body"]["messages"]]
    assert roles == ["system", "user"]


def test_a_system_message_in_the_middle_is_refused_before_the_request(server: str):
    broken = [
        ChatMessage(ChatRole.SYSTEM, "系统提示"),
        ChatMessage(ChatRole.USER, "问题"),
        ChatMessage(ChatRole.SYSTEM, "中途追加的约束"),
    ]

    with pytest.raises(ChatModelError):
        chat_model(server).complete(broken, TOOL_SPECS)

    assert _Handler.received == []


def test_a_conversation_must_start_with_a_system_message(server: str):
    with pytest.raises(ChatModelError):
        chat_model(server).complete([ChatMessage(ChatRole.USER, "没有 system")], TOOL_SPECS)

    assert _Handler.received == []


def test_tool_results_are_sent_back_with_their_call_id(server: str):
    _Handler.response = reply()
    conversation = [
        ChatMessage(ChatRole.SYSTEM, "你是家庭相册助手。"),
        ChatMessage(ChatRole.USER, "给我看看在海边的照片"),
        ChatMessage(
            ChatRole.ASSISTANT,
            "",
            # 与模型返回的形状一致：arguments 是 JSON 字符串
            tool_calls=(
                ToolCall(call_id="call_abc", name="search_memories", arguments_json='{"query": "海边"}'),
            ),
        ),
        ChatMessage(ChatRole.TOOL, '{"result_set_id": "rs_1"}', tool_call_id="call_abc"),
    ]

    chat_model(server).complete(conversation, TOOL_SPECS)

    sent = _Handler.received[0]["body"]["messages"]
    assert sent[2]["tool_calls"][0]["id"] == "call_abc"
    assert sent[2]["tool_calls"][0]["function"]["arguments"] == '{"query": "海边"}'
    assert sent[3]["role"] == "tool"
    assert sent[3]["tool_call_id"] == "call_abc"


def test_an_assistant_tool_call_message_sends_null_content(server: str):
    """带 tool_calls 的 assistant 消息，``content`` 必须是 null 而不是空串。

    实测 8100（gemma4 模板）：写成 ``""`` 时工具结果回填后的下一轮，模型直接吐一个 EOS
    （``finish_reason="stop"``、1 个 token、content 为空），回合以「模型不可用」收场。
    这条断言看起来吹毛求疵，但它挡的是一个只有打真模型才会暴露的失败。
    """
    _Handler.response = reply()
    conversation = [
        ChatMessage(ChatRole.SYSTEM, "你是家庭相册助手。"),
        ChatMessage(ChatRole.USER, "给我看看在海边的照片"),
        ChatMessage(
            ChatRole.ASSISTANT,
            "",
            tool_calls=(ToolCall(call_id="c1", name="search_memories", arguments_json='{"query": "海边"}'),),
        ),
        ChatMessage(ChatRole.TOOL, "{}", tool_call_id="c1"),
    ]

    chat_model(server).complete(conversation, TOOL_SPECS)

    sent = _Handler.received[0]["body"]["messages"]
    assert sent[2]["content"] is None
    assert sent[2]["tool_calls"][0]["id"] == "c1"
    # 不确定结果的普通 assistant 消息仍然带字符串内容。
    assert sent[0]["content"] == "你是家庭相册助手。"


def test_a_non_200_response_is_a_model_service_error(server: str):
    """非 200 是**服务这一侧**的失败，所以是 ``ModelServiceError``——用户会看到
    「模型服务当前不可用」，而不是「规划不出来」."""
    _Handler.status = 500
    _Handler.response = {"error": "boom"}

    with pytest.raises(ModelServiceError) as error:
        chat_model(server).complete(messages(), TOOL_SPECS)

    assert "500" in str(error.value)


def test_an_unreachable_endpoint_is_a_model_service_error():
    """端点整个连不上时，**探测**就先炸了（``/v1/models`` 打不通）。"""
    model = OpenAIChatModel(
        "http://127.0.0.1:1/v1", ServedModel("http://127.0.0.1:1/v1", timeout_s=1.0), timeout_s=1.0
    )

    with pytest.raises(ModelServiceError) as error:
        model.complete(messages(), TOOL_SPECS)

    assert "元数据查询失败" in str(error.value)
    assert error.value.diagnostics["request_sent"] is False
    assert error.value.diagnostics["error_category"] == "model_metadata_unavailable"


def test_an_unrecognisable_body_is_a_model_service_error(server: str):
    _Handler.response = {"nope": True}

    with pytest.raises(ModelServiceError):
        chat_model(server).complete(messages(), TOOL_SPECS)


# ---- 后端被换掉（裁决一的那次事故） -----------------------------------------


def test_the_swapped_backend_is_picked_up_on_the_same_request(server: str):
    """8100 从 llama.cpp 换成 vLLM 的那一刻：下一个请求自己重新问、自己用新名字成功。

    这是缓存策略的另一半——TTL 决定「多久白探一次」，这条决定「换完之后多久恢复」。
    只靠 TTL 的话，换后端之后会有一整个 TTL 窗口的请求全部以 404 收场。
    """
    _Handler.served = ["gemma4-qat-iq3xxs"]
    _Handler.response = reply("这是你要的海边照片。")
    model = chat_model(server)

    assert model.complete(messages(), TOOL_SPECS).content == "这是你要的海边照片。"

    # 运维把 8100 换成了 vLLM，服务的是另一个名字。客户端手里还是旧的那个（缓存没过期）。
    _Handler.served = ["gemma4-12b-it"]

    # 同一个请求里自己恢复：带旧名字撞 404 → 重探 → 用新名字重发 → 成功。
    assert model.complete(messages(), TOOL_SPECS).content == "这是你要的海边照片。"

    assert [item["body"]["model"] for item in _Handler.received] == [
        "gemma4-qat-iq3xxs",  # 换后端之前的那次
        "gemma4-qat-iq3xxs",  # 换后端之后的第一次：手里还是旧名字，撞 404
        "gemma4-12b-it",  # 重探之后重发，用的是端点现在真正服务的名字
    ]


def test_a_404_that_is_not_a_swapped_backend_is_not_retried(server: str):
    """名字没变过就不重发：拿同一个名字再问一次只会拿到同一个错，白花一次调用。

    端点长这样：「``/v1/models`` 说服务 test-model，``/v1/chat/completions`` 却 404」——
    路由没挂对、反向代理配错都会长成这样。它与「后端被换掉」的区别只有一个：重探拿回来
    的名字**没变**。
    """
    _Handler.status = 404
    _Handler.response = {"error": "not found"}

    with pytest.raises(ModelServiceError):
        chat_model(server).complete(messages(), TOOL_SPECS)

    assert len(_Handler.received) == 1, "名字没变就只该打一次"


def test_a_chat_call_on_an_endpoint_with_no_models_fails_loudly(server: str):
    """探测失败在**发请求之前**就收场：不会带着一个猜出来的名字打过去。"""
    _Handler.served = []

    with pytest.raises(ModelServiceError) as error:
        chat_model(server).complete(messages(), TOOL_SPECS)

    assert "没有任何模型" in str(error.value)
    assert _Handler.received == []


def test_a_prompt_that_leaves_no_room_is_refused_not_truncated(server: str):
    """提示词大到写不完一次工具调用时，**不发明知会失败的请求**，抛具名异常。

    旧公式 ``max(64, min(1501, 4400 - prompt))`` 的下限 64 把这件事盖住了：它照样发请求，
    端点在生成被截断之后回 500（JSON 解析不了）或 400（超窗），而 ``complete`` 把两者
    统一报成「模型服务不可用」——真因（提示词太大）与用户看到的那句话完全无关。
    实测两轮 487 题里 22 道是这么来的。
    """
    _Handler.response = reply()
    huge = "问" * (CONTEXT_TOKENS * 2 + 4000)

    with pytest.raises(PromptTooLongError) as error:
        context_model(server).complete(
            [ChatMessage(ChatRole.SYSTEM, "系统"), ChatMessage(ChatRole.USER, huge)],
            TOOL_SPECS,
        )

    assert _Handler.received == [], "这条请求根本不该发出去"
    # 文案要带**真实数字**：运维据此判断该压历史还是该改部署。
    assert str(CONTEXT_TOKENS) in str(error.value)
    assert "不足以写完一次工具调用" in str(error.value)


def test_a_prompt_over_the_soft_limit_is_refused_before_the_hard_edge(server: str):
    """超过窗口 85% 就先压缩，不等「只剩 256 token」的硬边。

    158（6144/槽）实测大量请求在 6.0–6.4k 才压缩，那时已经丢了检索结果；
    软上限把触发点提前到 85%，给下一轮工具结果与回答留出约 1/4 窗口。
    """
    _Handler.received = []
    chars = int(5300 / TOKENS_PER_CHAR)
    with pytest.raises(PromptTooLongError) as error:
        context_model(server).complete(
            [ChatMessage(ChatRole.SYSTEM, "系统"), ChatMessage(ChatRole.USER, "问" * chars)],
            (),
        )

    assert _Handler.received == [], "超过软上限的请求不该发出去"
    assert "超过软上限" in str(error.value)
    assert str(int(CONTEXT_TOKENS * PROMPT_COMPACTION_RATIO)) in str(error.value)


def test_the_output_budget_is_derived_from_the_real_window(server: str):
    """断言的是**关系**，不是抄一个数。

    窗口是部署事实（8100 的 ``--ctx-size 24576 ÷ --parallel 4``），不是代码常量——
    ``4400`` 那个数就是照 1.0 自己的 ``max_model_len = 4501`` 算出来的，端点换了它没换。
    这条钉住「预算确实是从传进来的窗口算的」：换一个窗口，预算跟着换。
    """
    _Handler.response = reply()
    messages_ = [ChatMessage(ChatRole.SYSTEM, "系统"), ChatMessage(ChatRole.USER, "问" * 1000)]

    prompt_tokens = OpenAIChatModel.estimate_prompt_tokens(messages_, TOOL_SPECS)
    for available in (MAX_ANSWER_TOKENS * 3 // 4, MAX_ANSWER_TOKENS * 7 // 8):
        window = prompt_tokens + CONTEXT_SAFETY_TOKENS + available
        context_model(server, window).complete(messages_, TOOL_SPECS)
        assert _Handler.received[-1]["body"]["max_tokens"] == available


def test_the_estimate_counts_the_tool_schemas(server: str):
    """**工具 schema 走的是同一个上下文窗口，必须一起算。**

    原先这一项根本没有被计入——JIT 之后每转仍要带 900–1800 字符的工具 JSON，那几百
    token 是实打实占着窗口的。漏掉它的后果是实测出来的：2026-10-09 那一轮 487 题里
    **16 道**以「估算说装得下、端点回 400（``request (6591 tokens) exceeds the
    available context size``）」死掉。
    """
    messages_ = [ChatMessage(ChatRole.SYSTEM, "系统"), ChatMessage(ChatRole.USER, "海边")]

    without = OpenAIChatModel.estimate_prompt_tokens(messages_)
    with_tools = OpenAIChatModel.estimate_prompt_tokens(messages_, TOOL_SPECS)

    assert with_tools > without
    # 差的就是那几份 schema：逐字节算得出来，不是「大概多一点」。
    # 写成**代码用的那个式子**而不是「两者的差」，因为 int() 会把两次取整的误差
    # 落成 ±1——那与「有没有算 schema」无关，却会让断言随机红。
    schemas = len(json.dumps(list(openai_tools(TOOL_SPECS)), ensure_ascii=False))
    characters = sum(len(message.content) for message in messages_)
    assert without == int(characters * TOKENS_PER_CHAR)
    # **两段分开算**：工具表是 JSON，token/字符比只有正文的七成。
    assert with_tools == int(characters * TOKENS_PER_CHAR + schemas * TOOLS_TOKENS_PER_CHAR)


def test_the_estimate_is_conservative_against_the_measured_ratio(server: str):
    """系数不许回到「乐观」那一侧。

    实测：1449 个汉字 → 902 prompt tokens（**0.622**），JIT 工具表 2254 字符 → 972
    （**0.431**）。两段**差了 44%**，所以必须分开算——一刀切 0.7 曾把工具表高估 62%，
    让真实 5500 token（离 6144 还有 600 余量）的请求被拒发，实测一道闸响了 222 次而
    端点一次真超窗都没有。

    两个系数都取在实测值**之上**留余量：这道闸两个方向的代价不对称——估高了少发几个
    请求（走压缩，用户无感），估低了是一次必然失败的调用（用户看到「模型服务不可用」）。
    """
    assert TOKENS_PER_CHAR >= 0.622
    assert TOOLS_TOKENS_PER_CHAR >= 0.431
    # 分开算的意义就在这里：工具表那个必须**明显低于**正文，否则等于没分。
    assert TOOLS_TOKENS_PER_CHAR < TOKENS_PER_CHAR


def test_a_short_prompt_gets_the_full_answer_budget(server: str):
    _Handler.response = reply()

    prompt = OpenAIChatModel.estimate_prompt_tokens(messages(), TOOL_SPECS)
    chat_model(server).complete(messages(), TOOL_SPECS)
    assert _Handler.received[-1]["body"]["max_tokens"] == min(
        MAX_ANSWER_TOKENS, DEFAULT_CONTEXT_TOKENS - prompt - CONTEXT_SAFETY_TOKENS
    )
    full_window = prompt + CONTEXT_SAFETY_TOKENS + MAX_ANSWER_TOKENS
    context_model(server, full_window).complete(messages(), TOOL_SPECS)
    assert _Handler.received[-1]["body"]["max_tokens"] == MAX_ANSWER_TOKENS


# ---- 生成被截断：它长得像 500，但不是服务故障 -------------------------------


TRUNCATION_500 = {
    "error": {
        "code": 500,
        "message": "Failed to parse tool call arguments as JSON: [json.exception.parse_error.101]"
        " parse error at line 1, column 5683: syntax error while parsing value"
        " - invalid string: missing terminating quote; last read: '\"海滩'",
    }
}


def test_a_truncated_tool_call_is_not_reported_as_a_service_failure(server: str):
    """**这一条是 20261009 那 11 道题的修复。**

    端点回 500，但原因是 ``max_tokens`` 把工具调用的 JSON 切在半句上——不是端点坏了，
    是这一轮留给输出的余量不够。归成 ``ModelServiceError`` 会让用户看到「模型服务当前
    不可用」（端点好好的），而且**下一轮还会一模一样地失败**：提示词没变小，余量就没变多。

    归成 ``PromptTooLongError`` 的子孙，是因为修法是同一条：**压缩历史 → 余量回来**。
    """
    _Handler.response = TRUNCATION_500
    _Handler.status = 500

    with pytest.raises(OutputTruncatedError) as error:
        chat_model(server).complete(messages(), TOOL_SPECS)

    # 它必须**同时**是 PromptTooLongError：``run_turn`` 的压缩重试按那个类捕获。
    assert isinstance(error.value, PromptTooLongError)
    # 文案要说清是「写不完」，不是「服务不可用」。
    assert "被截断" in str(error.value)


def test_a_context_overflow_400_is_retried_as_a_prompt_too_long(server: str):
    """**端点说「装不下」时信端点，不信自己的估算。**（②）

    上面那道闸是**预测**，而预测永远追不上服务端真实的 tokenizer——实测两轮都翻过车：
    先低估 24% 放过 16 条注定 400 的请求，后高估 62% 误拒 222 次。

    端点真超窗时回的就是这句 400，它是**反馈**。归成 ``PromptTooLongError`` 而不是
    ``ModelServiceError``，因为修法是同一条（压缩历史再试），而「模型服务不可用」
    这句话在这里不成立。
    """
    _Handler.response = {
        "error": {
            "code": 400,
            "message": "request (6591 tokens) exceeds the available context size, try increasing it",
        }
    }
    _Handler.status = 400

    with pytest.raises(PromptTooLongError) as error:
        chat_model(server).complete(messages(), TOOL_SPECS)

    assert not isinstance(error.value, OutputTruncatedError)
    assert "上下文窗口" in str(error.value)


def test_an_ordinary_500_is_still_a_service_failure(server: str):
    """反向：**不能把所有 500 都当成截断**。

    判据是端点正文里那句 ``Failed to parse tool call arguments``——它只在生成被切在
    半句上时出现。别的 500 仍然是服务故障，用户该被告知去看端点。
    """
    _Handler.response = {"error": {"code": 500, "message": "internal server error"}}
    _Handler.status = 500

    with pytest.raises(ModelServiceError) as error:
        chat_model(server).complete(messages(), TOOL_SPECS)

    assert not isinstance(error.value, PromptTooLongError)


# ---- 思考通道不能漏进用户可见的答案 -------------------------------------------
#
# 实测（2026-09-25，8100 的 vLLM + gemma-4-12B-it）：工具往返两轮之后，模型给出的
# 最终 content 是 ``'<|channel>thought\n<channel|>为您找到了去年在海边的照片，请查看。'``
# —— 前半段是 Gemma 4 的思考通道标记，用户不该看到。
#
# **为什么只能在客户端剥、不能加服务端 flag。** 8100 是 1.0 与 2.0 共用的端点，
# ``--reasoning-parser`` 一加，8091 那边 1.0 的答案也跟着变。所以剥的动作落在 2.0
# 自己的客户端里。
#
# **为什么不是 ``chat_template_kwargs={"enable_thinking": False}``。** 实测 vLLM
# 0.26.0 确实支持这个 per-request 字段（``enable_thinking=True`` 会改变输出，说明它
# 被吃进去了），但 gemma-4 模板里 ``enable_thinking | default(false)`` 本来就是 False
# ——传 False 与不传逐字相同，挡不住这段标记。所以只能在响应侧剥。

_THOUGHT = "<|channel>thought\n<channel|>"


def test_a_thought_channel_is_not_shown_in_the_answer(server: str):
    """空思考通道 + 答案：用户只该看到答案那一半。"""
    _Handler.response = reply(f"{_THOUGHT}为您找到了去年在海边的照片，请查看。")

    result = chat_model(server).complete(messages(), TOOL_SPECS)

    assert result.content == "为您找到了去年在海边的照片，请查看。"
    assert "<|channel>" not in result.content
    assert "<channel|>" not in result.content
    # 空的思考通道没有内容可留。
    assert result.thought == ""


def test_a_non_empty_thought_channel_is_kept_but_off_the_answer(server: str):
    """模型真的推理了：推理过程不出现在答案里，也不无声丢掉——它留在 ``ModelReply`` 上。

    丢掉是错的（这是模型的推理，是这一回合唯一能解释「它为什么这么答」的东西），
    塞进答案是错的（用户问的是照片，不是模型的独白）。所以：答案给用户，
    推理挂在回复对象上，同一条 DEBUG 日志留痕。
    """
    _Handler.response = reply(
        "<|channel>thought\n用户问的是海边，我应该先查检索再交付原图。\n<channel|>为您找到了 2 张海边的照片。"
    )

    result = chat_model(server).complete(messages(), TOOL_SPECS)

    assert result.content == "为您找到了 2 张海边的照片。"
    assert result.thought == "用户问的是海边，我应该先查检索再交付原图。"


def test_a_dangling_channel_close_is_dropped(server: str):
    """半截标记也要清掉：``enable_thinking=True`` 下实测到 ``'<channel|>我为您找到了…'``
    ——只有闭合符、没有开始符，同样不能端给用户。"""
    _Handler.response = reply("<channel|>我为您找到了这些照片。")

    result = chat_model(server).complete(messages(), TOOL_SPECS)

    assert result.content == "我为您找到了这些照片。"


def test_an_unterminated_thought_channel_never_becomes_the_answer(server: str):
    """思考通道开了就没闭合（截断）：被它吞掉的正文宁可判成「这轮没有答案」，
    也不能原样端出去。空答案会走 ``parse_failure`` 的重试，带标记的答案是静默的错。"""
    _Handler.response = reply("<|channel>thought\n用户好像是想找海边的照片……")

    result = chat_model(server).complete(messages(), TOOL_SPECS)

    assert result.content == ""
    assert result.thought == "用户好像是想找海边的照片……"


def test_a_thought_channel_in_the_middle_keeps_both_halves(server: str):
    """标记出现在正文中间时，只删通道本身，两边的正文都要留下。"""
    _Handler.response = reply("好的，<|channel>thought\n先查检索。\n<channel|>我这就去找。")

    result = chat_model(server).complete(messages(), TOOL_SPECS)

    assert result.content == "好的，我这就去找。"
    assert result.thought == "先查检索。"


def test_an_answer_without_any_channel_is_untouched(server: str):
    """反向门禁：剥的动作只删通道，别的一个字都不许动。

    这条不是凑数——它把「顺手 strip 一下」「顺手把空行规整一下」这类跟本次修复
    无关的行为变更堵在门外。首尾空白照原样透传（``run_turn`` 自己会 strip，
    那是它的事）。
    """
    _Handler.response = reply("  这是你要的海边照片。  ")

    result = chat_model(server).complete(messages(), TOOL_SPECS)

    assert result.content == "  这是你要的海边照片。  "
    assert result.thought == ""


def test_diagnostics_preserve_actual_tokens_and_preflight_does_not_send(server: str):
    _Handler.response = reply("answer")
    result = context_model(server).complete(messages(), ())
    assert result.prompt_tokens == 11 and result.completion_tokens == 3
    assert result.diagnostics["request_sent"] is True
    assert result.diagnostics["http_status"] == 200
    assert result.diagnostics["context_window_tokens"] == CONTEXT_TOKENS
    assert result.diagnostics["output_budget_tokens"] > 0
    before = len(_Handler.received)
    with pytest.raises(PromptTooLongError) as exc:
        context_model(server).complete(
            [ChatMessage(ChatRole.SYSTEM, "系统"), ChatMessage(ChatRole.USER, "问" * 20000)], ()
        )
    assert len(_Handler.received) == before
    assert exc.value.diagnostics["request_sent"] is False
    assert exc.value.diagnostics["error_category"] == "context_output_insufficient"
    assert exc.value.diagnostics["prompt_tokens_estimated"] > CONTEXT_TOKENS


def test_reasoning_long_prompt_and_normal_budget_are_isolated(server, tmp_path):
    from sentrix.bootstrap.assistant_wiring import build_run_turn
    from sentrix.bootstrap.container import Container
    from sentrix.config import Settings

    container = Container.build(
        Settings(
            data_dir=tmp_path,
            vlm_base_url=server,
            vlm_context_tokens=16384,
            vlm_reasoning_context_tokens=131072,
        )
    )
    normal = build_run_turn(container)._model
    reasoning = build_run_turn(container, reasoning=True)._model
    long_prompt = [ChatMessage(ChatRole.SYSTEM, "test"), ChatMessage(ChatRole.USER, "x" * 100_000)]
    _Handler.response = reply("ok")

    with ThreadPoolExecutor(max_workers=3) as pool:
        longer = pool.submit(reasoning.complete, long_prompt, ())
        shorter = pool.submit(normal.complete, messages(), ())
        rejected = pool.submit(normal.complete, long_prompt, ())
        assert longer.result().diagnostics["context_window_tokens"] == 131072
        assert shorter.result().diagnostics["context_window_tokens"] == 16384
        with pytest.raises(PromptTooLongError):
            rejected.result()
    assert len(_Handler.received) == 2
    request = next(r["body"] for r in _Handler.received if len(r["body"]["messages"][1]["content"]) > 1000)
    assert request["messages"][1]["content"] == "x" * 100_000
    assert request["max_tokens"] == MAX_ANSWER_TOKENS
    assert "context_length" not in request

    # 进入128K窗口的95%后，才触发应用侧压缩；普通回合仍保留原预算。
    with pytest.raises(PromptTooLongError) as error:
        reasoning.complete(
            [ChatMessage(ChatRole.SYSTEM, "test"), ChatMessage(ChatRole.USER, "x" * 185_000)], ()
        )
    assert error.value.diagnostics["context_window_tokens"] == 131072
    assert error.value.diagnostics["error_category"] == "context_soft_limit"
    assert normal.complete(messages(), ()).diagnostics["context_window_tokens"] == 16384


@pytest.mark.parametrize(
    "reported,declared,expected",
    [
        (16384, 131072, 16384),
        (32768, 131072, 32768),
        (262144, None, 131072),
        (None, None, 16384),
        (None, 131072, 131072),
    ],
)
def test_reasoning_respects_reported_local_capacity(server, tmp_path, reported, declared, expected):
    from sentrix.bootstrap.assistant_wiring import build_run_turn
    from sentrix.bootstrap.container import Container
    from sentrix.config import Settings

    _Handler.context_window = reported
    container = Container.build(
        Settings(
            data_dir=tmp_path,
            vlm_base_url=server,
            vlm_context_tokens=16384,
            vlm_reasoning_context_tokens=declared,
        )
    )
    _Handler.response = reply()
    result = build_run_turn(container, reasoning=True)._model.complete(messages(), ())
    assert result.diagnostics["context_window_tokens"] == expected
    ordinary = build_run_turn(container)._model.complete(messages(), ())
    assert ordinary.diagnostics["context_window_tokens"] == (reported or 16384)


def test_cloud_reasoning_expands_application_budget_and_preserves_provider_options(
    server, tmp_path, monkeypatch
):
    from sentrix.bootstrap.assistant_wiring import build_run_turn
    from sentrix.bootstrap.container import Container
    from sentrix.config import Settings

    monkeypatch.setenv("TEST_REASONING_KEY", "test-key")
    role = {
        "base_url": server,
        "model": "test-model",
        "api_key_env": "TEST_REASONING_KEY",
        "context_tokens": 16384,
        "max_output_tokens": 4096,
        "supports_vision": True,
        "payload": {"extra_body": {"enable_thinking": False}},
    }
    path = tmp_path / "roles.json"
    path.write_text(json.dumps({"roles": {"chat": role, "vision": role}}))
    container = Container.build(Settings(data_dir=tmp_path, llm_profile="cloud", llm_config_path=path))
    _Handler.response = reply()
    result = build_run_turn(container, reasoning=True)._model.complete(
        [ChatMessage(ChatRole.SYSTEM, "test"), ChatMessage(ChatRole.USER, "x" * 100_000)], ()
    )
    assert result.diagnostics["context_window_tokens"] == 131072
    assert _Handler.received[-1]["body"]["max_tokens"] == 4096
    assert _Handler.received[-1]["body"]["enable_thinking"] is False
    assert (
        build_run_turn(container)._model.complete(messages(), ()).diagnostics["context_window_tokens"]
        == 16384
    )
