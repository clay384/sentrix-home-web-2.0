"""Run the released-import and batch-QA clients against the real in-process FastAPI app."""

import importlib
from dataclasses import replace
from pathlib import Path


def test_campaign_to_product_source_and_turn(client, tmp_path, monkeypatch):
    from test_assistant_routes import PLANNER_MARKER, ScriptedChatModel, planner_reply, tool_call

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "benchmarks/atmbench_s2"))
    campaign = importlib.import_module("atmbench.product")
    inputs = importlib.import_module("atmbench.inputs")
    client.base_url = "http://testserver/api/v1/"
    state = client.app.state
    state.container.settings.upload_min_free_bytes = 1024**2
    album, sid = "campaign-contract", "email202401020001"
    body = "Subject: ORCHID\n\nTicket number is 1130."
    question = {"id": "d0fcc0aa-8c51-43f8-a3db-995f1a20cf96", "question": "返回票号和这封邮件。"}
    receipt = campaign.upload(
        client,
        album,
        {
            "source_id": sid,
            "modality": "email",
            "detail": body,
            "source_sha256": "published-record-hash",
            "timestamp": "2024-01-02T11:30:00",
            "short_summary": "ORCHID",
        },
        None,
    )
    for _ in range(12):
        if not state.import_executor._run_once():
            break
    status = client.get("memory/operations/" + receipt["operation_id"], params={"scope_id": album}).json()
    assert status["status"] == "ready", status

    class TicketModel(ScriptedChatModel):
        def complete(self, messages, tools):
            if messages and PLANNER_MARKER in messages[0].content:
                return planner_reply("source_text", goal=question["question"])
            return super().complete(messages, tools)

    model = TicketModel(
        [
            tool_call(
                "search_memories",
                "s",
                query="ORCHID",
                granularity="asset",
                modalities=["text"],
                match="exact",
                filters={"fields": ["source_text"]},
            ),
            tool_call("read_memory", "r", handle="text_1"),
            tool_call(
                "final_answer",
                "f",
                answer="1130",
                selected_object_handles=["text_1"],
                source_citations=[
                    {"handle": "text_1", "offset": body.index("1130"), "end_offset": body.index("1130") + 4}
                ],
            ),
        ]
    )
    state.container = replace(state.container, chat_model=model)
    status = campaign.answer_one(
        client, album, tmp_path, "hard", question, {sid}, timeout=18, reasoning=True, retry_failed=False
    )
    attempt = inputs.read_json(tmp_path / "questions" / "hard" / (question["id"] + ".json"))["attempts"][-1]
    assert status == "answered", attempt
    assert attempt["selected_source_ids"] == [sid] and not attempt["unmapped_attachments"]
    trace = inputs.read_json(tmp_path / attempt["trace"])
    assert trace["trace"]["answer_references"][0]["excerpt"] == "1130"
    assert (
        campaign.answer_one(
            client, album, tmp_path, "hard", question, {sid}, timeout=1, reasoning=True, retry_failed=False
        )
        == status
    )
