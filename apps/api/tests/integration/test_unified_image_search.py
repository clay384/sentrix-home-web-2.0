from __future__ import annotations

from sentrix.application.memories.search_events import SearchEventDocuments
from sentrix.domain.memories.events import (
    EventCoverage,
    EventDocument,
    EventPlaceProjection,
    EventSearchHit,
    EventTimeProjection,
)
from sentrix.domain.retrieval.ports import VectorHit


def _document(event_id: str) -> EventDocument:
    return EventDocument(
        id=f"doc_{event_id}",
        scope_id="s",
        event_id=event_id,
        revision=1,
        status="active",
        doc_version="event-doc-v1",
        title=event_id,
        short_summary="",
        summary="",
        summary_source="deterministic",
        summary_state="supported_by_content_items",
        source_modalities=("image",),
        content_items=(),
        members=(),
        participants=(),
        time=EventTimeProjection(),
        place=EventPlaceProjection(),
        coverage=EventCoverage(),
        dependencies={},
        input_hash="h",
    )


class _Documents:
    def search_terms(self, query, *, scope_id, limit, eligible_event_ids=None):
        return (
            EventSearchHit(
                event_id="e1",
                document_id="doc_e1",
                matched_fields=("title",),
                evidence_refs=(),
                content_observation_ids=(),
                score=10.0,
            ),
            EventSearchHit(
                event_id="e2",
                document_id="doc_e2",
                matched_fields=("summary",),
                evidence_refs=(),
                content_observation_ids=(),
                score=5.0,
            ),
        )

    def active_for_events(self, event_ids):
        return {event_id: _document(event_id) for event_id in event_ids}

    def active_for_event(self, event_id):
        return _document(event_id)

    def count_active(self, scope_id):
        return 2

    def canonical_event_id(self, event_id):
        return event_id, ""

    def redirect_target(self, event_id):
        return None


class _Embedder:
    dimension = 4
    model_id = "fake"

    def embed_query(self, text: str):
        return [1.0, 0.0, 0.0, 0.0]


class _Index:
    def search(self, **kwargs):
        return (
            VectorHit(
                source_id="e2",
                scope_id="s",
                source_type="event_document",
                model_name="fake",
                score=0.9,
            ),
            VectorHit(
                source_id="e1",
                scope_id="s",
                source_type="event_document",
                model_name="fake",
                score=0.1,
            ),
        )


def test_three_channel_rrf_uses_ranks_not_raw_scores() -> None:
    searcher = SearchEventDocuments(
        documents=_Documents(), embedder=_Embedder(), index=_Index(), vectors=None
    )
    results = searcher.execute(
        query="海边", scope_id="s", limit=10, member_detail_ranks={"e1": 1}
    )
    by_id = {item.event_id: item for item in results}
    # e1: fts 第1 + vector 第2 + member_detail 第1；e2: fts 第2 + vector 第1。
    assert set(by_id["e1"].channels) == {"event_fts", "event_vector", "member_detail"}
    assert set(by_id["e2"].channels) == {"event_fts", "event_vector"}
    assert 0 < by_id["e1"].score < 1
    assert 0 < by_id["e2"].score < 1
    assert results[0].event_id == "e1"
    # 通道名次是权威：e1 在向量通道是第 2（e2 的相似度更高）。
    assert by_id["e1"].rank_by_channel["event_vector"] == 2
    assert by_id["e2"].rank_by_channel["event_vector"] == 1
