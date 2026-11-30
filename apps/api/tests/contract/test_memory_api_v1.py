"""Memory API exercises the product queue/SQLite/FTS using the deterministic model fixture."""

import hashlib
import json


def add_email(client, scope="album", body=b"Subject: ORCHID\nContent: Meet at noon.", **overrides):
    data = {
        "scope_id": scope,
        "external_source_id": "mail/001",
        "source_timestamp": "2026-11-29T09:00:00+08:00",
        "source_metadata": json.dumps({"document_type": "email", "title": "ORCHID"}),
        "content_sha256": hashlib.sha256(body).hexdigest(),
        **overrides,
    }
    return client.post("/api/v1/memory/add", data=data, files={"file": ("mail.txt", body, "text/plain")})


def test_add_replay_conflict_isolation_and_failure_visibility(client, monkeypatch):
    # The isolated fixture writes two tiny synthetic documents.
    client.app.state.container.settings.upload_min_free_bytes = 1024**2
    first = add_email(client)
    assert first.status_code == 202, first.text
    receipt = first.json()
    assert add_email(client).json() == receipt
    assert add_email(client, body=b"changed").status_code == 409
    assert add_email(client, content_sha256="0" * 64).status_code == 422
    assert add_email(client, scope="other").json()["operation_id"] != receipt["operation_id"]
    url = "/api/v1/memory/operations/" + receipt["operation_id"]
    assert client.get(url, params={"scope_id": "other"}).status_code == 404

    def status():
        return client.get(url, params={"scope_id": "album"}).json()

    assert status()["status"] == "accepted"
    executor = client.app.state.import_executor
    assert executor._run_once()
    assert status()["status"] == "processing"
    monkeypatch.setattr("sentrix.bootstrap.import_wiring.refresh_memory_graph", lambda *_: None)
    for _ in range(2):
        executor._run_once()
    result = status()
    assert result["status"] == "partial", result
    assert "memory_graph" in result["error"]
    assert result["capabilities"]["observation_saved"] == "done"
    search = client.post(
        "/api/v1/memory/search",
        json={
            "scope_id": "album",
            "mode": "semantic",
            "arguments": {"granularity": "asset", "modalities": ["text"], "query": "ORCHID"},
        },
    ).json()
    assert search["ok"], search
    obj = search["result"]["objects"][0]
    read_args = {"ref_token": obj["delivery_ref"]}
    read = client.post("/api/v1/memory/evidence", json={"scope_id": "album", "arguments": read_args}).json()
    assert read["ok"], read
    assert read["trace"]["source_read"]["asset_id"] == receipt["asset_id"]
    assert "Meet at noon" in read["trace"]["source_read"]["text"]
    ref = read["trace"]["ref"]
    assert ref["read_fingerprint"]
    for args in ({"object_id": ref["object_id"]}, {"handle": ref["object_id"]}):
        blocked = client.post("/api/v1/memory/evidence", json={"scope_id": "album", "arguments": args})
        assert blocked.status_code == 404
    stripped = {key: ref[key] for key in ("object_id", "object_kind", "scope_id", "source_kind")}
    missing = client.post(
        "/api/v1/memory/evidence", json={"scope_id": "album", "arguments": {"ref": stripped}}
    ).json()
    assert missing["error"] == "unversioned_reference", missing
    altered = client.post(
        "/api/v1/memory/evidence",
        json={
            "scope_id": "album",
            "arguments": {"ref": {**ref, "read_fingerprint": "old-version"}, "handle": ref["object_id"]},
        },
    ).json()
    assert not altered["ok"] and altered["error"] in {"source_text_changed", "stale_reference"}, altered
    assert (
        client.post("/api/v1/memory/evidence", json={"scope_id": "other", "arguments": read_args}).status_code
        == 404
    )
    asset = "/api/v1/memory/assets/" + receipt["asset_id"]
    assert client.get(asset + "/sources", params={"scope_id": "album"}).json()["source_ids"] == ["mail/001"]
    assert client.get(asset + "/file", params={"scope_id": "other"}).status_code == 404
    assert client.get(asset + "/file", params={"scope_id": "album"}).content.startswith(b"Subject:")
    # A product correction supersedes the previously issued views.
    record = client.get("/api/v1/assets/" + receipt["asset_id"] + "/memories").json()["items"][0]
    corrected = client.patch(
        "/api/v1/memories/observation/" + ref["observation_id"],
        json={
            "revision": record["revision"],
            "changes": {"detail_caption": "Corrected meeting location"},
            "reason": "user correction",
        },
    )
    assert corrected.status_code == 200, corrected.text
    for args in (read_args, {"ref": ref}):
        stale = client.post("/api/v1/memory/evidence", json={"scope_id": "album", "arguments": args}).json()
        assert not stale["ok"] and stale["error"] == "stale_reference", stale
    replacement = client.post(
        "/api/v1/memory/search",
        json={
            "scope_id": "album",
            "mode": "semantic",
            "arguments": {"granularity": "asset", "modalities": ["text"], "query": "ORCHID"},
        },
    ).json()["result"]["objects"][0]["delivery_ref"]
    current = client.post(
        "/api/v1/memory/evidence", json={"scope_id": "album", "arguments": {"ref_token": replacement}}
    ).json()
    assert current["ok"] and current["trace"]["ref"]["authority_fingerprint"] != ref["authority_fingerprint"]
    deleted = client.delete("/api/v1/assets/" + receipt["asset_id"])
    assert deleted.status_code == 200
    assert client.get(asset + "/sources", params={"scope_id": "album"}).status_code == 404
    assert status()["status"] == "failed"
    after = client.post("/api/v1/memory/evidence", json={"scope_id": "album", "arguments": read_args})
    assert after.status_code == 404 or not after.json()["ok"]


def test_explicit_query_modes(client):
    capabilities = client.get("/api/v1/memory/capabilities", params={"scope_id": "album"}).json()
    assert capabilities["api_version"] == "1.0" and capabilities["storage"]["used_bytes"] == 0
    assert capabilities["embedding"]["dimension"] == client.app.state.container.text_embedder.dimension
    assert not capabilities["video_asr_configured"]
    assert "path" not in json.dumps(capabilities)
    result = client.post(
        "/api/v1/memory/search",
        json={"scope_id": "album", "mode": "entity", "arguments": {"person": "no person"}},
    ).json()
    assert result["ok"] and not result["result"]["found"]
    result = client.post(
        "/api/v1/memory/search",
        json={
            "scope_id": "album",
            "mode": "aggregate",
            "arguments": {"operation": "count", "subject": "asset", "filters": {"media": "image"}},
        },
    ).json()
    assert result["ok"] and result["result"]["value"] == 0, result
    assert result["trace"]["memory_operation"] == "Search/aggregate"
    assert (
        client.post(
            "/api/v1/memory/search", json={"scope_id": "album", "mode": "auto", "arguments": {}}
        ).status_code
        == 422
    )


def test_two_ids_for_same_photo_resolve_after_worker_deduplication(client):
    from io import BytesIO

    from PIL import Image

    buffer = BytesIO()
    Image.new("RGB", (16, 16), "red").save(buffer, "JPEG")
    client.app.state.container.settings.upload_min_free_bytes = 1024**2
    original_ids = ["camera/a", "backup/a"]
    receipts = []
    for original_id in original_ids:
        receipt = client.post(
            "/api/v1/memory/add",
            files={"file": ("image.jpg", buffer.getvalue(), "image/jpeg")},
            data={
                "scope_id": "photos",
                "external_source_id": original_id,
                "source_timestamp": "2026-11-29T03:04:00+08:00",
            },
        )
        assert receipt.status_code == 202, receipt.text
        receipts.append(receipt.json())
    assert client.app.state.import_executor._run_once()
    ids = {
        client.get(
            "/api/v1/memory/operations/" + receipt["operation_id"], params={"scope_id": "photos"}
        ).json()["asset_id"]
        for receipt in receipts
    }
    assert len(ids) == 1
    asset_id = ids.pop()
    sources = client.get("/api/v1/memory/assets/" + asset_id + "/sources", params={"scope_id": "photos"})
    assert sources.json()["source_ids"] == original_ids
    inventory = client.get("/api/v1/memory/capabilities", params={"scope_id": "photos"}).json()
    assert inventory["scope_source_count"] == 2
    assert inventory["scope_source_ids_sha256"] == hashlib.sha256(b"backup/a\ncamera/a\n").hexdigest()
    actual = client.app.state.container.asset_repository.get(asset_id)
    assert actual.capture_time.source == "external_source"
    assert client.delete("/api/v1/assets/" + asset_id).status_code == 200
    after = client.get("/api/v1/memory/capabilities", params={"scope_id": "photos"}).json()
    assert after["scope_source_count"] == 0
    assert after["scope_source_ids_sha256"] == hashlib.sha256(b"").hexdigest()


def test_video_audio_status_is_independent_of_completed_visual_stages():
    from types import SimpleNamespace

    from sentrix.application.memory_engine.operations import operation_view

    job = SimpleNamespace(
        id="job1",
        scope_id="scope",
        asset_id="video",
        external_source_id="v1",
        media_type="video",
        stage="completed",
        status="completed",
        error_message="",
    )
    args = dict(
        stages=[SimpleNamespace(stage="video_scenes_done", status="done", reason="")],
        album={"dirty_generation": 1, "processed_generation": 1},
        asset=object(),
        observations=[],
        video_job={"status": "COMPLETED"},
        video_stages=[],
    )
    for audio, status in [
        ("success", "ready"),
        ("no_audio", "ready"),
        ("failed", "partial"),
        ("partial", "partial"),
        ("disabled", "partial"),
        ("", "partial"),
    ]:
        state = operation_view(job, audio_status=audio, **args)
        assert state["status"] == status
        assert state["capabilities"]["audio_status"] == (audio or "pending")
    job.media_type = "audio"
    standalone = operation_view(job, audio_status=None, **args)
    assert standalone["status"] == "partial"
    assert standalone["capabilities"]["standalone_audio_memory"] == "unsupported"
    assert standalone["capabilities"]["source"] == "available"


def test_model_binding_checks_replays_changes_in_either_slot_and_new_scopes(client, monkeypatch):
    from dataclasses import replace

    container = client.app.state.container
    container.settings.upload_min_free_bytes = 1024**2
    cls = type(container.text_embedder)
    monkeypatch.setattr(cls, "model_id", "synthetic-wemm@" + "a" * 64)
    assert add_email(client).status_code == 202

    def binding(scope):
        return client.get("/api/v1/memory/capabilities", params={"scope_id": scope}).json()["scope_binding"]

    original = binding("album")
    assert original["status"] == "bound" and original["matches"] is True
    assert original["profile"]["text"]["fingerprint"] == "a" * 64
    for slot, dimension, fingerprint in [
        ("text_embedder", cls.dimension, "b" * 64),
        ("visual_embedder", cls.dimension + 1, "a" * 64),
    ]:
        adapter = cls()
        adapter.model_id, adapter.dimension = "synthetic-wemm@" + fingerprint, dimension
        client.app.state.container = replace(container, **{slot: adapter})
        assert binding("album")["matches"] is False
        for source in ("mail/001", "mail/new"):
            conflict = add_email(client, external_source_id=source)
            assert conflict.status_code == 409 and "scope_embedding_mismatch" in conflict.text
        query = client.post(
            "/api/v1/memory/search",
            json={"scope_id": "album", "mode": "semantic", "arguments": {"query": "ORCHID"}},
        )
        assert query.status_code == 409 and "scope_embedding_mismatch" in query.text
        assert add_email(client, scope=slot).status_code == 202
    client.app.state.container = container
    assert binding("album") == original
    assert add_email(client).status_code == 202
    assert len(container.import_jobs.list_for_scope("album")) == 1


def test_existing_unbound_scope_is_reported_and_never_adopted(client):
    container = client.app.state.container
    container.settings.upload_min_free_bytes = 1024**2
    response = client.post(
        "/api/v1/documents/import",
        data={"scope_id": "legacy"},
        files={"file": ("note.md", b"Existing source", "text/markdown")},
    )
    assert response.json()["failed"] == 0
    # Model a database migrated from pre-v1: its assets are preserved, and have no verifiable binding.
    with container.database.connect() as connection, connection:
        connection.execute("DELETE FROM memory_scope_embedding_bindings WHERE scope_id = 'legacy'")
    for _ in range(2):
        response = add_email(client, scope="legacy")
        assert response.status_code == 409 and "legacy_scope_unbound" in response.text
    binding = client.get("/api/v1/memory/capabilities", params={"scope_id": "legacy"}).json()["scope_binding"]
    assert binding == {"status": "legacy_unbound", "profile": None, "matches": None}
    assert not container.import_jobs.list_for_scope("legacy")
    assert add_email(client, scope="rebuilt").status_code == 202


def test_competing_models_cannot_both_claim_a_new_scope(client):
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace
    from threading import Barrier

    from sentrix.bootstrap.memory_wiring import embedding_identity
    from sentrix.domain.media.import_jobs import ScopeEmbeddingConflict

    container = client.app.state.container
    container.settings.upload_min_free_bytes = 1024**2
    receipt = add_email(client, scope="template").json()
    repo = container.import_jobs
    template = repo.get(receipt["operation_id"])
    identity = json.loads(embedding_identity(container))
    start = Barrier(2)

    def write(fingerprint):
        profile = {**identity, "text": {**identity["text"], "fingerprint": fingerprint * 64}}
        job = replace(
            template,
            id="job-" + fingerprint,
            asset_id="asset-" + fingerprint,
            scope_id="race",
            idempotency_key="race-" + fingerprint,
            external_source_id=fingerprint,
        )
        start.wait(timeout=5)
        try:
            _, created = repo.accept(
                job,
                quota_bytes=container.settings.upload_quota_bytes,
                reservation_id=None,
                embedding_identity=json.dumps(profile, sort_keys=True, separators=(",", ":")),
            )
            assert created
            return "accepted"
        except ScopeEmbeddingConflict:
            return "conflict"

    with ThreadPoolExecutor(2) as workers:
        assert sorted(workers.map(write, ("a", "b"))) == ["accepted", "conflict"]
    (job,) = repo.list_for_scope("race")
    _, pinned = repo.scope_embedding("race")
    assert json.loads(pinned)["text"]["fingerprint"] == job.external_source_id * 64
