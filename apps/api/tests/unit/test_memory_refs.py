from __future__ import annotations

import pytest

from sentrix.domain.media.memory_refs import (
    ObjectKind,
    MemoryObjectRef,
    fingerprint,
    stable_person_label,
)


def test_event_ref_requires_document_or_stale_reason() -> None:
    with pytest.raises(ValueError):
        MemoryObjectRef(object_kind=ObjectKind.EVENT, scope_id="s", object_id="e")
    ref = MemoryObjectRef(
        object_kind=ObjectKind.EVENT,
        scope_id="s",
        object_id="e",
        stale=True,
        stale_reason="event_document_not_ready",
    )
    assert ref.is_event
    assert ref.stale_reason == "event_document_not_ready"


def test_ref_round_trip_and_fingerprint() -> None:
    ref = MemoryObjectRef(
        object_kind=ObjectKind.ASSET,
        scope_id="s",
        object_id="a",
        content_sha256="abc",
        observation_id="o",
        observation_revision=3,
        redirect_chain=("x",),
    )
    restored = MemoryObjectRef.from_dict(ref.as_dict())
    assert restored == ref
    assert fingerprint({"a": 1, "b": 2}) == fingerprint({"b": 2, "a": 1})
    assert stable_person_label("person_abcdef").endswith("abcdef")
