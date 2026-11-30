"""Run all four CLI commands against one live, isolated FastAPI application and frozen synthetic release."""

import hashlib
import importlib
import json
import socket
import threading
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
import uvicorn

from sentrix.domain.media.ports import AudioTranscriber
from sentrix.domain.retrieval.scheme import WEMM9B_MODEL
from sentrix.infrastructure.models.reranker import QwenVLSidecarReranker
from sentrix.infrastructure.models.wemm import WeMMSidecarEmbedder

SID = "email202401020001"
MAIL = "Subject: ORCHID\n\nTicket number is 1130."
QUESTIONS = {
    "main": {"id": "df815e96-2054-4e60-8826-582bdf106174", "question": "请交付 ORCHID 原邮件。"},
    "hard": {"id": "99d37b06-c610-471a-b7d2-f60984d8be66", "question": "ORCHID 邮件里的票号是多少？"},
}


def _freeze(root, inputs, score, monkeypatch):
    def put(name, row):
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        return inputs.sha256(path)

    release = {
        "ingest/sources.jsonl": put(
            "ingest/sources.jsonl",
            {
                "source_id": SID,
                "parent_id": SID,
                "modality": "email",
                "detail": MAIL,
                "source_sha256": hashlib.sha256(MAIL.encode()).hexdigest(),
            },
        )
    }
    for split, question in QUESTIONS.items():
        filename = f"queries/{split}.jsonl"
        release[filename] = put(filename, question)
        kind, answer = ("list_recall", SID) if split == "main" else ("number", "1130")
        gold_hash = put(f"evaluator_private/{split}.jsonl", {**question, "qtype": kind, "answer": answer})
        monkeypatch.setitem(score.GOLD_HASH, split, gold_hash)
    monkeypatch.setattr(inputs, "RELEASE", release)
    monkeypatch.setattr(inputs, "SOURCE_COUNTS", {"email": 1})
    monkeypatch.setattr(inputs, "SPLIT_COUNTS", {"main": 1, "hard": 1})
    inputs.save(root / "manifest.json", {"dataset_revision": inputs.REVISION, "outputs_sha256": release})


@contextmanager
def _serve(app):
    # The product executor owns queue transitions. Startup health checks are covered by separate contracts.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        host, port = sock.getsockname()
        server = uvicorn.Server(uvicorn.Config(app, lifespan="off", log_level="error", access_log=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        app.state.import_executor.start()
        thread.start()
        try:
            end = time.monotonic() + 10
            while not server.started and thread.is_alive() and time.monotonic() < end:
                time.sleep(0.01)
            assert server.started
            yield f"http://{host}:{port}/api/v1"
        finally:
            server.should_exit = True
            thread.join(10)
            app.state.import_executor.stop()
            assert not thread.is_alive()


def test_cli_preflight_ingest_qa_score_and_replay(isolated_app, tmp_path, monkeypatch):
    from test_assistant_routes import PLANNER_MARKER, ScriptedChatModel, planner_reply, tool_call

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4] / "benchmarks/atmbench_s2"))
    cli = importlib.import_module("atmbench.__main__")
    inputs = importlib.import_module("atmbench.inputs")
    score = importlib.import_module("atmbench.score")
    freeze, out = tmp_path / "fixture", tmp_path / "run"
    _freeze(freeze, inputs, score, monkeypatch)
    state = isolated_app.state
    state.container.settings.embedding_scheme = "wemm9b"
    state.container.settings.upload_min_free_bytes = 1024**2
    scope = "cli-e2e"
    posts = Counter()

    @isolated_app.middleware("http")
    async def count_writes(request, call_next):
        if request.method == "POST":
            posts[request.url.path] += 1
        return await call_next(request)

    def inference(req):
        identity = {"model_id": WEMM9B_MODEL, "model_fingerprint": "f" * 64, "dimension": 4096}
        if req.url.path == "/health":
            return httpx.Response(200, json=identity)
        if req.url.path == "/embed_text":
            return httpx.Response(200, json={**identity, "vector": [1.0] + [0.0] * 4095})
        assert req.url.path == "/rerank"
        body = json.loads(req.content)
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "results": [{"index": i, "relevance_score": 0.9} for i in range(len(body["documents"]))],
            },
        )

    class MailModel(ScriptedChatModel):
        def complete(self, messages, tools):
            if PLANNER_MARKER in messages[0].content:
                self.calls = 0
                self.question = messages[1].content
                return planner_reply("source_text", goal=self.question)
            if self.calls < 2:
                return super().complete(messages, tools)
            answer = "text_1" if self.question == QUESTIONS["main"]["question"] else "1130"
            return tool_call(
                "final_answer",
                "answer",
                answer=answer,
                selected_object_handles=["text_1"],
                source_citations=[
                    {"handle": "text_1", "offset": MAIL.index("1130"), "end_offset": MAIL.index("1130") + 4}
                ],
            )

    with httpx.Client(transport=httpx.MockTransport(inference)) as models:
        encoder = WeMMSidecarEmbedder.wemm9b("http://encoder", timeout_s=1, client=models)
        ranker = QwenVLSidecarReranker("http://ranker", timeout_s=1, client=models)
        state.container = replace(
            state.container,
            visual_embedder=encoder,
            text_embedder=encoder,
            reranker=ranker,
            audio_transcriber=Mock(spec_set=AudioTranscriber),
        )
        state.import_executor = state.container.build_import_executor()
        with _serve(isolated_app) as url:
            base = [
                "--freeze",
                str(freeze),
                "--out",
                str(out),
                "--scope",
                scope,
                "--url",
                url,
                "--workers",
                "1",
                "--timeout",
                "25",
                "--split",
                "all",
            ]
            assert cli.main(["preflight", *base, "--verify-media"]) == 0
            plan = inputs.read_json(out / "plan-all.json")
            assert [x["id"] for x in plan["items"]] == [q["id"] for q in QUESTIONS.values()]
            assert plan["integrity"]["published_emails"] == 1

            # Before import, the serving scope is empty. QA must stop before creating a conversation.
            with pytest.raises(ValueError, match="bound scope"):
                cli.main(["qa", *base, "--allow-cloud"])
            assert not posts
            assert cli.main(["ingest", *base, "--allow-cloud"]) == 0
            assert inputs.read_json(out / "ingest-summary.json") == {"ready": 1}
            assert inputs.read_json(out / "source-ids.json") == [SID]
            receipt = inputs.read_json(out / "sources" / (SID + ".json"))
            assert receipt["status"] == "ready" and receipt["operation_id"]
            assert inputs.read_json(out / "campaign.json")["scope"] == scope

            with httpx.Client(base_url=url + "/", trust_env=False) as api:
                info = api.get("memory/capabilities", params={"scope_id": scope}).json()
            assert info["scope_binding"]["matches"] is True
            assert info["scope_source_count"] == 1
            assert info["scope_source_ids_sha256"] == hashlib.sha256((SID + "\n").encode()).hexdigest()
            assert inputs.read_json(out / "index-binding.json") == {
                "embedding": info["embedding"],
                "reranker": info["reranker"],
            }
            state.container = replace(
                state.container,
                chat_model=MailModel(
                    [
                        tool_call(
                            "search_memories",
                            "search",
                            query="ORCHID",
                            granularity="asset",
                            modalities=["text"],
                            match="exact",
                            filters={"fields": ["source_text"]},
                        ),
                        tool_call("read_memory", "read", handle="text_1"),
                    ]
                ),
            )
            assert cli.main(["qa", *base, "--allow-cloud"]) == 0
            assert inputs.read_json(out / "qa-all.json") == {"expected": 2, "states": {"answered": 2}}
            for split, question in QUESTIONS.items():
                record = inputs.read_json(out / "questions" / split / (question["id"] + ".json"))
                [attempt] = record["attempts"]
                assert attempt["state"] == "answered" and attempt["selected_source_ids"] == [SID]
                trace = inputs.read_json(out / attempt["trace"])
                assert trace["trace"]["answer_references"][0]["excerpt"] == "1130"
                if split == "main":
                    assert attempt["answer_aliases"]["text_1"] == SID
            assert cli.main(["score", *base]) == 0
            for split, expected in [("main", [0, 1, 1]), ("hard", [1, 1, 1])]:
                totals = inputs.read_json(out / "scores" / (split + "-summary.json"))["tracks"]
                assert [totals[k]["full_mean"] for k in score.TRACKS] == expected
            original_posts = posts.copy()
            assert posts["/api/v1/memory/add"] == 1 and posts["/api/v1/assistant/conversations"] == 2
            assert sum(n for path, n in posts.items() if path.endswith("/turns")) == 2
            for cmd in ("preflight", "ingest", "qa", "score"):
                flags = ["--allow-cloud"] if cmd in {"ingest", "qa"} else []
                assert cli.main([cmd, *base, *flags]) == 0
            assert posts == original_posts
