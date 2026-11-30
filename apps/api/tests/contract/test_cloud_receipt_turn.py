"""Run the production HTTP client and assistant worker against a loopback cloud stand-in."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Barrier, Thread

import pytest

from sentrix.domain.assistant.models import ChatMessage, ChatRole
from sentrix.domain.assistant.ports import ModelServiceError
from sentrix.domain.assistant.request_budget import RequestBudget, reset_request_budget, set_request_budget
from sentrix.domain.assistant.request_context import turn_identity
from sentrix.infrastructure.assistant.chat_client import OpenAIChatModel
from sentrix.infrastructure.assistant.model_endpoint import FixedModelName


@pytest.fixture
def wire(tmp_path):
    replies, requests = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((body, self.headers["Idempotency-Key"]))
            status, response, delay = replies.pop(0)
            time.sleep(delay)
            if status == 0:
                self.close_connection = True
                return
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("X-Request-Id", "wire-" + str(len(requests)))
            self.send_header("Retry-After", "0")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    model = OpenAIChatModel(
        url,
        FixedModelName(url, "fixture"),
        context_tokens=32000,
        timeout_s=0.02,
        retry={"receipt_directory": str(tmp_path), "max_attempts": 2, "provider_timeout_s": 5},
    )
    try:
        yield model, replies, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def completion(content):
    return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}


def test_confirmed_rejection_can_retry_and_replay_without_spending_budget(wire):
    model, replies, requests = wire
    replies.extend([(429, {"error": {"message": "rate limited"}}, 0), (200, completion("ok"), 0)])
    messages = [ChatMessage(ChatRole.SYSTEM, "assistant"), ChatMessage(ChatRole.USER, "hello")]
    budget = RequestBudget()
    budget_token = set_request_budget(budget)
    turn_token = turn_identity.set("same-turn")
    try:
        assert model.complete(messages, ()).content == "ok"
        recovered = model.complete(messages, ())
    finally:
        turn_identity.reset(turn_token)
        reset_request_budget(budget_token)
    assert recovered.diagnostics["receipt_replayed"]
    assert recovered.diagnostics["provider_request_id"] == "wire-2"
    assert budget.model_attempts == len(requests) == 2
    assert requests[0][1] != requests[1][1] == recovered.diagnostics["receipt_id"]


def test_late_planner_response_rejoins_original_worker(client, wire):
    from test_assistant_routes import make_conversation, planner_reply, poll_until_terminal
    from test_document_sources import package, upload

    def tool(name, args):
        call = {
            "id": f"c-{name}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        return {
            "choices": [{"message": {"content": "", "tool_calls": [call]}, "finish_reason": "tool_calls"}]
        }

    model, replies, requests = wire
    client.app.state.container = replace(client.app.state.container, chat_model=model)
    assert upload(client).json()["failed"] == 0
    source = package()[0]["detail"]
    index = source.index("$64.08")
    replies.extend(
        [
            (200, completion(planner_reply("source_text").content), 0.15),
            (
                200,
                tool(
                    "search_memories",
                    {
                        "query": "Cairo booking",
                        "granularity": "asset",
                        "modalities": ["text"],
                        "match": "exact",
                        "filters": {"fields": ["source_text"]},
                    },
                ),
                0,
            ),
            (200, tool("read_memory", {"handle": "text_1"}), 0),
            (
                200,
                tool(
                    "final_answer",
                    {
                        "answer": "$64.08",
                        "selected_object_handles": ["text_1"],
                        "source_citations": [{"handle": "text_1", "offset": index, "end_offset": index + 6}],
                    },
                ),
                0,
            ),
        ]
    )
    cid = make_conversation(client, scope_id="emails")["id"]
    turn = client.post(
        f"/api/v1/assistant/conversations/{cid}/turns",
        json={"message": "返回 Cairo booking 的金额及邮件", "reasoning": True, "graph_enabled": False},
    ).json()
    result = poll_until_terminal(client, turn["turn_id"])["result"]
    trace = result["trace"]
    assert result["status"] == "complete" and "$64.08" in result["answer"], (
        result["requirements"],
        [body["messages"][-1]["content"][:600] for body, _ in requests],
    )
    assert len(requests) == 4
    assert not trace.get("model_receipt_hold")
    assert trace["model_calls"][0]["status"] == "complete"
    assert trace["model_calls"][0]["diagnostics"]["provider_request_id"] == "wire-1"
    assert len({key for _, key in requests}) == len(requests)
    assert len([body for body, _ in requests if body.get("response_format")]) == 1


def test_ambiguous_provider_disconnect_exposes_held_receipt_in_turn(client, wire):
    from test_assistant_routes import make_conversation, poll_until_terminal, start_turn

    model, replies, requests = wire
    client.app.state.container = replace(client.app.state.container, chat_model=model)
    replies.append((0, None, 0))
    turn = start_turn(client, make_conversation(client)["id"])
    trace = poll_until_terminal(client, turn["turn_id"])["result"]["trace"]
    assert len(requests) == 1
    assert trace["model_receipt_hold"] == {
        "receipt_id": requests[0][1],
        "state": "unknown",
        "provider_error": "RemoteProtocolError",
    }

    # A restarted worker can rebuild a tool result with a different transient handle.
    # It must still respect the unresolved receipt from the original POST.
    token = turn_identity.set(turn["turn_id"])
    try:
        with pytest.raises(ModelServiceError) as held:
            model.complete(
                [ChatMessage(ChatRole.SYSTEM, "assistant"), ChatMessage(ChatRole.USER, "changed")], ()
            )
    finally:
        turn_identity.reset(token)
    assert held.value.diagnostics["receipt_id"] == requests[0][1]
    assert len(requests) == 1


def test_concurrent_observers_share_dispatch_and_charge(wire):
    model, replies, requests = wire
    replies.append((200, completion("shared"), 0.15))
    barrier = Barrier(2)
    budget = RequestBudget()
    messages = [ChatMessage(ChatRole.SYSTEM, "assistant"), ChatMessage(ChatRole.USER, "hello")]

    def observe():
        turn_token = turn_identity.set("concurrent-turn")
        budget_token = set_request_budget(budget)
        try:
            barrier.wait(timeout=5)
            return model.complete(messages, ())
        finally:
            reset_request_budget(budget_token)
            turn_identity.reset(turn_token)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(observe) for _ in range(2)]
        results = [future.result(timeout=5) for future in futures]
    assert [result.content for result in results] == ["shared", "shared"]
    assert sorted(result.diagnostics["receipt_replayed"] for result in results) == [False, True]
    assert len(requests) == budget.model_attempts == 1
