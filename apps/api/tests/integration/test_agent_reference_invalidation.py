from __future__ import annotations

from sentrix.application.memories.read_memory_view import ReadMemoryViews
from sentrix.domain.memories.events import EventRecord


def _event(event_id: str) -> EventRecord:
    return EventRecord(
        id=event_id,
        scope_id="s",
        title=event_id,
        event_type="",
        time_start=None,
        time_end=None,
        place="",
        admin_district="",
        activity="",
        summary="",
        confidence=1.0,
        aggregation_score=1.0,
        aggregation_breakdown={},
    )


class _Events:
    def get(self, event_id: str):
        return _event(event_id) if event_id in {"b", "a"} else None

    def observation_ids(self, event_id: str):
        return ()


class _Observations:
    def get_many(self, ids):
        return {}


class _Assets:
    def get_many(self, ids):
        return {}

    def get(self, asset_id: str):
        return None


class _Documents:
    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping

    def active_for_event(self, event_id: str):
        return None

    def active_for_events(self, event_ids):
        return {}

    def redirect_target(self, event_id: str):
        return self.mapping.get(event_id)


class _Participants:
    def list_participants(self, event_id: str):
        return ()


class _Faces:
    def list_occurrences(self, **kwargs):
        return ()


class _Places:
    def get(self, asset_id: str):
        return None


class _Versions:
    def get(self, scope_id: str):
        class _V:
            content_generation = 0
            index_generations = {}

        return _V()


def _views(mapping: dict[str, str]) -> ReadMemoryViews:
    return ReadMemoryViews(
        assets=_Assets(),
        observations=_Observations(),
        events=_Events(),
        documents=_Documents(mapping),
        participants=_Participants(),
        faces=_Faces(),
        places=_Places(),
        versions=_Versions(),
    )


def test_redirect_resolves_to_current_event_and_keeps_chain() -> None:
    view = _views({"a": "b"}).event("a", scope_id="s")
    assert view is not None
    assert view.ref.object_id == "b"
    assert view.redirect_chain == ("b",)
    assert view.stale_reason == "event_document_not_ready"


def test_redirect_cycle_is_invalid_not_guessed() -> None:
    view = _views({"a": "b", "b": "a"}).event("a", scope_id="s")
    assert view is not None
    assert view.stale_reason == "redirect_cycle"
    assert view.ref.stale is True


def test_cross_scope_event_is_not_returned() -> None:
    view = _views({}).event("missing", scope_id="s")
    assert view is not None
    assert view.stale_reason == "event_missing_or_cross_scope"
