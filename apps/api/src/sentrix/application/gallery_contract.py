"""Product gallery query: source assets, face evidence and retrieval diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from sentrix.domain.identity.models import AmbiguousPersonName as AmbiguousPersonName
from sentrix.domain.media.models import Asset
from sentrix.domain.retrieval.models import ChannelTrace


class InvalidGalleryQuery(ValueError):
    """The request cannot be executed (empty criteria or invalid time expression)."""


class UnknownGalleryMediaType(ValueError):
    """The legacy gallery endpoint rejects an unknown media filter separately."""


@dataclass(frozen=True, slots=True)
class GallerySearchRequest:
    """An absent scope explicitly selects the legacy all-albums search."""

    query: str = ""
    scope_id: str | None = None
    limit: int = 20
    time_range: str = ""
    person_names: tuple[str, ...] = ()
    person_ids: tuple[str, ...] = ()
    description: str = ""
    place: str = ""
    media_type: str = ""
    as_of: datetime | None = None
    timezone: str = ""


@dataclass(frozen=True, slots=True)
class GalleryAsset:
    id: str
    file_name: str
    media_type: str
    mime_type: str | None
    size_bytes: int
    status: str
    captured_at: str | None
    gps: dict[str, float] | None
    place: str = ""
    derived_kind: str | None = None
    parent_asset_id: str | None = None
    source_timestamp_sec: float | None = None
    external_source_id: str | None = None
    source_metadata: dict[str, object] = field(default_factory=dict)

    @classmethod
    def from_asset(cls, asset: Asset, place: str = "") -> GalleryAsset:
        position = asset.captured_location
        return cls(
            id=asset.id,
            file_name=asset.file_name,
            media_type=asset.media_type.value,
            mime_type=asset.mime_type,
            size_bytes=asset.size_bytes,
            status=asset.status.value,
            captured_at=asset.captured_at.isoformat() if asset.captured_at else None,
            gps={"latitude": position.latitude, "longitude": position.longitude} if position else None,
            place=place,
            derived_kind=asset.derived_kind,
            parent_asset_id=asset.parent_asset_id,
            source_timestamp_sec=asset.source_timestamp_sec,
            external_source_id=asset.external_source_id,
            source_metadata=asset.source_metadata.to_dict(),
        )


@dataclass(frozen=True, slots=True)
class GalleryOccurrence:
    face_instance_id: str
    asset_id: str
    observation_id: str
    person_id: str | None
    display_label: str
    identity_state: str
    bbox: tuple[float, ...]
    description: str
    matched_fields: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    source_revision: int


@dataclass(frozen=True, slots=True)
class GalleryHit:
    asset: GalleryAsset
    score: float
    channels: dict[str, int] = field(default_factory=dict)
    raw_scores: dict[str, float] = field(default_factory=dict)
    matched_fields: tuple[str, ...] = ()
    matched_occurrences: tuple[GalleryOccurrence, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    source_revision: int = 0


@dataclass(frozen=True, slots=True)
class GallerySearchResult:
    query: str
    items: tuple[GalleryHit, ...]
    backend: str = "none"
    degraded: bool = False
    degraded_reason: str = ""
    authoritative_vectors: int = 0
    excluded_count: int = 0
    channel_trace: tuple[ChannelTrace, ...] = ()
