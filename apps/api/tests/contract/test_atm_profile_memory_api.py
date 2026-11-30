"""Use the real Memory API, SQLite, FTS and Qdrant. Only model/media inference is simulated."""

import json
from collections import Counter
from dataclasses import replace

import httpx

from sentrix.domain.retrieval.scheme import WEMM9B_MODEL
from sentrix.infrastructure.models.reranker import QwenVLSidecarReranker
from sentrix.infrastructure.models.wemm import WeMMSidecarEmbedder


def test_live_memory_api_indexes_and_searches_mail_and_video_in_one_wemm_space(client):
    state = client.app.state
    original = state.container
    identity = {"model_id": WEMM9B_MODEL, "model_fingerprint": "a" * 64, "dimension": 4096}
    calls = Counter()
    fail_rerank = False

    def respond(request):
        path = request.url.path
        calls[path] += 1
        if path == "/health":
            return httpx.Response(200, json=identity)
        if path in ("/embed_text", "/embed_image"):
            return httpx.Response(200, json={**identity, "vector": [1.0] + [0.0] * 4095})
        assert path == "/rerank"
        if fail_rerank:
            return httpx.Response(503, json={"error": "CPU worker offline"})
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "results": [{"index": i, "relevance_score": 0.6} for i in range(len(body["documents"]))],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as model_client:
        encoder = WeMMSidecarEmbedder.wemm9b("http://encoder", timeout_s=1, client=model_client)
        reranker = QwenVLSidecarReranker("http://ranker", timeout_s=1, client=model_client)
        original.settings.embedding_scheme = "wemm9b"
        original.settings.upload_min_free_bytes = 1024**2
        state.container = replace(original, visual_embedder=encoder, text_embedder=encoder, reranker=reranker)
        state.import_executor = state.container.build_import_executor()
        receipts = []
        for sid, name, raw, mime, metadata in (
            (
                "email-1",
                "invite.txt",
                b"Holiday invitation. Meet at the harbour at noon.",
                "text/plain",
                {"document_type": "email", "title": "Holiday invitation"},
            ),
            ("video-1", "trip.mov", b"fake-video-payload", "video/quicktime", {}),
        ):
            received = client.post(
                "/api/v1/memory/add",
                data={
                    "scope_id": "collection",
                    "external_source_id": sid,
                    "source_metadata": json.dumps(metadata),
                },
                files={"file": (name, raw, mime)},
            )
            assert received.status_code == 202, received.text
            receipts.append(received.json())
        for _ in range(15):
            if not state.import_executor._run_once():
                break
        previous_reranks = calls["/rerank"]
        result = client.post(
            "/api/v1/memory/search",
            json={
                "scope_id": "collection",
                "mode": "semantic",
                "arguments": {
                    "granularity": "asset",
                    "modalities": ["text", "video"],
                    "query": "holiday",
                },
            },
        )
        assert result.status_code == 200, result.text
        body = result.json()
        assert body["ok"], body
        objects = {obj["object_id"]: obj for obj in body["result"]["objects"]}
        assert set(objects) == {r["asset_id"] for r in receipts}, body
        assert body["result"]["coverage"]["parent_dedup_before_rerank"]
        mail = objects[receipts[0]["asset_id"]]
        video = objects[receipts[1]["asset_id"]]
        assert any(r["source_kind"] == "video_keyframe" for r in video["content"]["matched_refs"]), video
        evidence = client.post(
            "/api/v1/memory/evidence",
            json={
                "scope_id": "collection",
                "arguments": {"ref_token": mail["delivery_ref"]},
            },
        ).json()
        assert evidence["ok"] and "harbour" in evidence["trace"]["source_read"]["text"]
        assert calls["/embed_text"] and calls["/embed_image"] and calls["/rerank"]
        assert calls["/rerank"] == previous_reranks + 1
        assert calls["/health"] == 1
        assert state.container.vector_repository.count(space="visual", model_name=encoder.model_id)
        assert state.container.text_vector_repository.count(space="semantic", model_name=encoder.model_id)
        fail_rerank = True
        broken = client.post(
            "/api/v1/memory/search",
            json={
                "scope_id": "collection",
                "mode": "semantic",
                "arguments": {
                    "granularity": "asset",
                    "modalities": ["text", "video"],
                    "query": "invitation",
                },
            },
        )
        assert broken.status_code == 503, broken.text
        detail = broken.json()
        assert detail["ok"] is False and detail["error"] == "retrieval_unavailable", detail
