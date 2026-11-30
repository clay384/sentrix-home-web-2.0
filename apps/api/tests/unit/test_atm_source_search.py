"""Model-free checks of the live-index S2 fusion and both local model protocols."""

from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from sentrix.application.retrieval.source_search import SearchSources, SourceSearchUnavailable
from sentrix.domain.media.memory_refs import (
    IMAGE_ASSET,
    VIDEO_ASSET,
    VIDEO_KEYFRAME,
    MemoryObjectRef,
    ObjectKind,
)
from sentrix.domain.retrieval import scheme
from sentrix.domain.retrieval.memory_search import (
    ChannelReport,
    ChannelStatus,
    SearchGranularity,
    SearchHit,
    SearchRequest,
    SearchResult,
)
from sentrix.infrastructure.models.reranker import QwenVLSidecarReranker
from sentrix.infrastructure.models.wemm import WeMMSidecarEmbedder

FP = "a" * 64


def _ref(kind, asset_id, root=""):
    return MemoryObjectRef(ObjectKind.ASSET, "album", asset_id, source_kind=kind, root_asset_id=root)


class Native:
    def __init__(self):
        self.requests = []

    def execute(self, request, **_):
        self.requests.append(request)
        root = _ref(VIDEO_ASSET, "video-1")
        hits = []
        if request.granularity is SearchGranularity.ASSET:
            if request.modalities == ("video",):
                hits = [
                    SearchHit(
                        _ref(VIDEO_KEYFRAME, str(i), root.object_id),
                        channels={"visual": i},
                        related=(root,),
                        content={"caption": "video frame"},
                    )
                    for i in range(1, 4)
                ]
            else:
                hits = [SearchHit(_ref(IMAGE_ASSET, "photo"), content={"caption": "one photo"})]
        return SearchResult(request, hits=tuple(hits), channels=(ChannelReport("native", ChannelStatus.OK),))


class Ranker:
    model_id = "reranker"

    def rerank(self, query, docs):
        assert query == "holiday"
        assert len(docs) == 2
        return [float("one photo" in doc) for doc in docs]


def make_search(reranker):
    versions = SimpleNamespace(get=lambda _: SimpleNamespace(content_generation=1, index_generations={}))
    return SearchSources(Native(), reranker=reranker, versions=versions, embedding_model="space@1")


def test_model_free_merge_before_reranking_and_stable_bound_pagination():
    search = make_search(Ranker())
    request = SearchRequest(
        query="holiday", granularity=SearchGranularity.ASSET, modalities=("image", "video"), limit=1
    )
    first = search.execute(request, scope_id="album", queries=("trip",))
    assert first.hits[0].ref.object_id == "photo" and first.candidate_count == 2
    assert first.has_more and first.coverage["parent_dedup_before_rerank"]
    second = search.execute(
        replace(request, continuation=first.continuation), scope_id="album", queries=("trip",)
    )
    hit = second.hits[0]
    assert hit.ref == _ref(VIDEO_ASSET, "video-1")
    assert {ref.object_id for ref in hit.related} == {"1", "2", "3"}
    assert set(hit.channels.values()) == {1}
    assert not second.has_more
    with pytest.raises(ValueError, match="stale_continuation"):
        search.execute(replace(request, continuation=first.continuation), scope_id="album")


def test_operational_failure_never_means_empty_sources():
    ranker = SimpleNamespace(model_id="failed", rerank=lambda *_: [], load_error="offline")
    with pytest.raises(SourceSearchUnavailable, match="offline"):
        make_search(ranker).execute(
            SearchRequest(
                query="holiday", granularity=SearchGranularity.ASSET, modalities=("video", "image")
            ),
            scope_id="album",
        )


def test_wemm9b_space_identified_during_startup_and_for_each_vector():
    identity = {"model_id": scheme.WEMM9B_MODEL, "model_fingerprint": FP, "dimension": 4096}

    def respond(request):
        if request.method == "GET":
            return httpx.Response(200, json=identity)
        return httpx.Response(200, json={**identity, "vector": [1.0, *([0.0] * 4095)]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        embedder = WeMMSidecarEmbedder.wemm9b("http://fake", timeout_s=2, client=client)
        assert embedder.model_id == f"{scheme.WEMM9B_MODEL}@{FP}" and embedder.dimension == 4096
        assert len(embedder.embed_query("trip")) == 4096
        identity["model_fingerprint"] = "b" * 64
        with pytest.raises(RuntimeError, match="fingerprint changed"):
            embedder.embed_query("trip")


def test_qwen_rerank_recovers_input_order_and_rejects_missing_index():
    rows = [{"index": 1, "relevance_score": 0.8}, {"index": 0, "relevance_score": 0.4}]
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json={"model": "Qwen/Qwen3-VL-Reranker-2B", "results": rows})
        )
    ) as client:
        ranker = QwenVLSidecarReranker("http://fake", timeout_s=1, client=client)
        assert ranker.rerank("trip", ["a", "b"]) == [0.4, 0.8]
        rows[1]["index"] = 1
        assert ranker.rerank("trip", ["a", "b"]) == [] and "permutation" in ranker.load_error


def test_actual_sidecar_routes_with_model_free_encoders(monkeypatch, tmp_path):
    import importlib.util
    from pathlib import Path

    from fastapi.testclient import TestClient

    module_path = Path(__file__).resolve().parents[4] / "scripts/maintenance/atm_model_sidecar.py"
    spec = importlib.util.spec_from_file_location("sentrix_test_sidecar", module_path)
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    monkeypatch.setattr(server, "model_fingerprint", lambda root: FP)
    monkeypatch.setattr(server, "load_wemm", lambda root, device: lambda **payload: [1.0] + [0.0] * 4095)
    app = server.create_app("wemm9b", tmp_path, "cuda:0")
    photo = tmp_path / "example.png"
    photo.touch()
    with TestClient(app) as client:
        encoder = WeMMSidecarEmbedder.wemm9b("http://testserver", timeout_s=1, client=client)
        assert encoder.embed_image(photo) == encoder.embed_query("holiday")
        assert client.post("/embed_image", json={"path": str(tmp_path / "absent")}).status_code == 422
        assert client.get("/health").json()["model"] == str(tmp_path)
    devices = []

    def fake_ranker(weights, device):
        devices.append(device)
        return lambda query, docs: [{"index": 0, "relevance_score": 0.8}]

    monkeypatch.setattr(server, "load_reranker", fake_ranker)
    with TestClient(server.create_app("reranker", tmp_path, "cpu")) as client:
        ranker = QwenVLSidecarReranker("http://testserver", timeout_s=1, client=client)
        assert ranker.rerank("holiday", ["postcard"]) == [0.8]
        assert devices == ["cpu"]


def test_another_albums_new_vectors_do_not_hide_an_unrebuilt_scope():
    from sentrix.application.retrieval.scheme_drift import scheme_drift_reason

    class Counts:
        def count(self, *, space, scope_id=None, model_name=None):
            models = {"old-album": "9B@old", "new-album": "9B@new"}
            return sum(
                (scope_id is None or scope == scope_id) and (model_name is None or model_name == model)
                for scope, model in models.items()
            )

    assert "scheme_out_of_sync" in scheme_drift_reason(
        Counts(), space="visual", scope_id="old-album", model_name="9B@new"
    )
    assert not scheme_drift_reason(Counts(), space="visual", scope_id="new-album", model_name="9B@new")
