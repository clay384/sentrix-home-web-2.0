from __future__ import annotations

from datetime import UTC, datetime

from sentrix.application.memories.read_memory_view import ReadMemoryViews
from sentrix.domain.identity.models import PersonOccurrenceRecord
from sentrix.domain.media.models import Asset, AssetStatus, MediaType, Observation
from sentrix.domain.memories.events import (
    EventContentItem,
    EventCoverage,
    EventDocument,
    EventDocumentMember,
    EventPlaceProjection,
    EventRecord,
    EventTimeProjection,
)


def _asset() -> Asset:
    now = datetime(2024, 1, 1, tzinfo=UTC)
    return Asset(
        id="a1",
        scope_id="s",
        file_name="a1.jpg",
        media_type=MediaType.IMAGE,
        path="/tmp/a1.jpg",
        mime_type="image/jpeg",
        size_bytes=1,
        status=AssetStatus.PROCESSED,
        content_sha256="sha",
        captured_at=now,
        captured_location=None,
        created_at=now,
        updated_at=now,
    )


def _observation(revision: int) -> Observation:
    now = datetime(2024, 1, 1, tzinfo=UTC)
    return Observation(
        id="o1",
        scope_id="s",
        asset_id="a1",
        source_type="vision",
        captured_at=now,
        confidence=1.0,
        created_at=now,
        updated_at=now,
        short_caption="海边",
        detail_caption="海边的合影",
        revision=revision,
        active_build_id="b1",
    )


def _document(*, member_revision: int, summary: str) -> EventDocument:
    return EventDocument(
        id="doc1",
        scope_id="s",
        event_id="e1",
        revision=1,
        status="active",
        doc_version="event-doc-v1",
        title="海边",
        short_summary=summary,
        summary=summary,
        summary_source="event_summary",
        summary_state="model_generated_unverified",
        source_modalities=("image",),
        content_items=(
            EventContentItem(
                item_id="i1",
                text="海边的合影",
                observation_id="o1",
                asset_id="a1",
                observation_revision=2,
            ),
        ),
        members=(
            EventDocumentMember(
                observation_id="o1",
                asset_id="a1",
                media_type="image",
                observation_revision=member_revision,
            ),
        ),
        participants=(),
        time=EventTimeProjection(),
        place=EventPlaceProjection(display_place="青岛"),
        coverage=EventCoverage(included_members=1),
        dependencies={},
        input_hash="h",
    )


class _Events:
    def get(self, event_id: str) -> EventRecord | None:
        return EventRecord(
            id=event_id,
            scope_id="s",
            title="海边",
            event_type="旅行",
            time_start=None,
            time_end=None,
            place="青岛",
            admin_district="",
            activity="",
            summary="",
            confidence=1.0,
            aggregation_score=1.0,
            aggregation_breakdown={},
        )

    def observation_ids(self, event_id: str) -> tuple[str, ...]:
        return ("o1",)


class _Observations:
    def get_many(self, ids):
        return {"o1": _observation(2)}

    def get(self, observation_id: str):
        return _observation(2)

    def list_by_asset(self, asset_id: str):
        return (_observation(2),)


class _Assets:
    def get_many(self, ids):
        return {"a1": _asset()}

    def get(self, asset_id: str):
        return _asset()


class _Documents:
    def __init__(self, document: EventDocument) -> None:
        self.document = document

    def active_for_event(self, event_id: str):
        return self.document

    def active_for_events(self, event_ids):
        return {event_id: self.document for event_id in event_ids}

    def redirect_target(self, event_id: str):
        return None


class _Participants:
    def list_participants(self, event_id: str):
        return ()


class _Faces:
    def list_occurrences(self, **kwargs):
        record = PersonOccurrenceRecord(
            face_instance_id="f1",
            asset_id="a1",
            observation_id="o1",
            scope_id="s",
            cluster_id="c1",
            person_id="entity_abcdef",
            display_label="张三",
            identity_state="candidate",
            bbox=(),
            description="",
            description_source="",
            description_state="",
            description_build_id="",
            description_revision=1,
        )
        return (record,)


class _Places:
    def get(self, asset_id: str):
        return None


class _Versions:
    def get(self, scope_id: str):
        class _V:
            content_generation = 3
            index_generations = {"fts": 2}

        return _V()


def _views(document: EventDocument) -> ReadMemoryViews:
    return ReadMemoryViews(
        assets=_Assets(),
        observations=_Observations(),
        events=_Events(),
        documents=_Documents(document),
        participants=_Participants(),
        faces=_Faces(),
        places=_Places(),
        versions=_Versions(),
    )


def test_stale_document_keeps_valid_items_but_not_summary() -> None:
    view = _views(_document(member_revision=1, summary="旧摘要")).event("e1", scope_id="s")
    assert view is not None
    assert view.stale_reason == "document_members_changed"
    assert view.summary == ""
    assert view.summary_usable is False
    assert len(view.content_items) == 1


def test_candidate_occurrence_never_releases_name() -> None:
    view = _views(_document(member_revision=2, summary="当前摘要")).event("e1", scope_id="s")
    assert view is not None
    assert view.stale_reason == ""
    assert view.summary == "当前摘要"
    assert view.people[0].name == ""
    assert view.people[0].label.startswith("人物…")
    assert view.people[0].identity_states == ("candidate",)
