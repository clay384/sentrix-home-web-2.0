from __future__ import annotations

from sentrix.domain.identity.identity_policy import (
    is_pending,
    name_authorized,
    occurrence_label,
    participant_name,
    release_name,
)
from sentrix.domain.identity.models import PersonOccurrenceRecord


def _occurrence(state: str, name: str = "张三") -> PersonOccurrenceRecord:
    return PersonOccurrenceRecord(
        face_instance_id="f1",
        asset_id="a1",
        observation_id="o1",
        scope_id="s",
        cluster_id="c1",
        person_id="entity_123456",
        display_label=name,
        identity_state=state,
        bbox=(0.0, 0.0, 1.0, 1.0),
        description="穿红衣服",
        description_source="model",
        description_state="effective",
        description_build_id="b1",
        description_revision=1,
    )


def test_only_user_verified_releases_name() -> None:
    assert name_authorized("user_verified")
    assert not name_authorized("auto_trusted")
    assert release_name("candidate", "张三") == ""
    assert release_name("user_verified", "张三") == "张三"
    assert occurrence_label(_occurrence("candidate")) == "人物…123456"
    assert occurrence_label(_occurrence("user_verified")) == "张三"
    assert is_pending("local_only")


def test_participant_confirmed_is_event_level_only() -> None:
    assert participant_name("confirmed", "李四") == "李四"
    assert participant_name("pending", "李四") == ""
