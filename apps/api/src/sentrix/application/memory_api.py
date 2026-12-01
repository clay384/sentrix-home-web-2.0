"""Transport-independent contracts shared by the gallery, public API and assistant."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Generic, Literal, NotRequired, Protocol, TypedDict, TypeVar

from sentrix.application.gallery_contract import GallerySearchRequest, GallerySearchResult
from sentrix.domain.media.delivery_selection import DeliverySelection
from sentrix.domain.media.import_jobs import ImportJob
from sentrix.domain.retrieval.fact_query import FactRequest
from sentrix.domain.retrieval.memory_search import SearchRequest

MEMORY_API_VERSION = "1.0"


class SearchMode(StrEnum):
    SEMANTIC = "semantic"
    ENTITY = "entity"
    AGGREGATE = "aggregate"


@dataclass(frozen=True, slots=True)
class SemanticQuery:
    request: SearchRequest
    variants: tuple[str, ...] = ()
    targets: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PersonQuery:
    person: str
    include_portrait: bool = False


@dataclass(frozen=True, slots=True)
class AggregateQuery:
    request: FactRequest
    requested_filters: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RejectedQuery:
    """A legacy validation failure; scope binding still takes precedence for semantic requests."""

    mode: SearchMode
    reason: str
    detail: str


SearchQuery = SemanticQuery | PersonQuery | AggregateQuery | RejectedQuery


class MemoryObject(TypedDict, total=False):
    token: str
    handle: str
    ref_token: str
    delivery_ref: str
    object_id: str
    object_kind: str
    source_kind: str
    root_asset_id: str
    content: Mapping[str, object]
    matched_fields: list[str]
    score: float
    channels: Mapping[str, int]


class SemanticPage(TypedDict):
    result_set_id: str
    objects: list[MemoryObject]
    has_more: bool
    continuation: str
    channels: list[Mapping[str, object]]
    coverage: Mapping[str, object]
    note: NotRequired[str]


class PersonProfile(TypedDict):
    person: str
    found: NotRequired[bool]
    aliases: NotRequired[list[str]]
    membership: NotRequired[str]
    relationships: NotRequired[list[Mapping[str, str]]]
    membership_source: NotRequired[str]
    family_role_label: NotRequired[str]
    photo_portrait: NotRequired[str]
    summary: NotRequired[str]
    summary_source: NotRequired[str]
    note: NotRequired[str]


class AggregateValue(TypedDict):
    status: Literal["ok"]
    fact_type: str
    subject: str
    value: object
    total: int
    unit: str
    rows: list[Mapping[str, object]]
    filters_applied: Mapping[str, object]
    samples: list[Mapping[str, object]]
    coverage: Mapping[str, object]


class RefInput(TypedDict, total=False):
    handle: str
    ref_token: str
    ref: str | Mapping[str, object]
    object_id: str
    object_kind: str


class EvidenceInput(RefInput, total=False):
    fields: Sequence[str]
    limit: int
    relation: str
    continuation: str | Mapping[str, object]
    result_set_id: str
    asset_handle: str
    offset: int


@dataclass(frozen=True, slots=True)
class EvidenceRead:
    selection: EvidenceInput
    access: Literal["turn", "published", "source_text"] = "turn"


class EvidencePage(TypedDict, total=False):
    content: Mapping[str, object]
    continuation: Mapping[str, object]
    deliverable_refs: list[MemoryObject]
    result_set_id: str
    asset_handle: str
    text: str
    offset: int
    next_offset: int | None
    total_chars: int
    note: str


class InspectInput(RefInput, total=False):
    question: str


class Inspection(TypedDict):
    asset_ref: MemoryObject
    asset_handle: str
    question: str
    result: Mapping[str, object]


class DeliveryResult(TypedDict, total=False):
    delivered: int
    rejected: list[str]
    note: str


class EvidenceCitation(TypedDict, total=False):
    result_set_id: str
    asset_handle: str
    handle: str
    ref_token: str
    object_id: str
    offset: int
    end_offset: int


class EvidenceReadReceipt(TypedDict, total=False):
    result_set_id: str
    asset_handle: str
    asset_id: str
    scope_id: str
    source_version: str
    text: str
    offset: int
    end_offset: int


@dataclass(frozen=True, slots=True)
class MemoryAttachment:
    handle: str
    asset_id: str = ""
    file_name: str = ""
    object_kind: str = "asset"
    event_id: str = ""
    document_id: str = ""
    document_revision: int = 0
    media_type: str = ""
    source_type: str = ""
    source_id: str = ""
    title: str = ""
    source_timestamp: str = ""
    source_kind: str = ""
    root_asset_id: str = ""
    source_start_sec: float | None = None
    source_end_sec: float | None = None
    offset: int = 0
    end_offset: int = 0
    excerpt: str = ""


class OperationReceipt(TypedDict):
    api_version: str
    operation_id: str
    external_source_id: str
    asset_id: str
    scope_id: str
    status: Literal["accepted", "processing", "ready", "partial", "failed"]
    stage: str
    capabilities: Mapping[str, str | Mapping[str, str]]
    error: str


class MemoryFailure(TypedDict, total=False):
    error: str
    message: str
    status: str
    reason: str
    unsupported: list[str]


Result = TypeVar("Result", covariant=True)


@dataclass(frozen=True, slots=True)
class MemoryReply(Generic[Result]):
    """The typed response data and independent execution details of one memory operation."""

    data: Result | MemoryFailure
    trace: Mapping[str, object] = field(default_factory=dict)
    error: str = ""
    attachments: tuple[MemoryAttachment, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.error


class MemoryBuildAPI(Protocol):
    def add(self, job: ImportJob, *, reservation_id: str) -> tuple[ImportJob, bool]: ...

    def get_operation(self, operation_id: str, scope_id: str) -> OperationReceipt | None: ...


class MemoryQueryAPI(Protocol):
    def search(
        self, request: SearchQuery, *, scope_id: str, now: datetime
    ) -> MemoryReply[SemanticPage | PersonProfile | AggregateValue]: ...

    def search_assets(self, request: GallerySearchRequest) -> GallerySearchResult: ...

    def get_evidence(self, request: EvidenceRead, *, scope_id: str) -> MemoryReply[EvidencePage]: ...

    def has_source_text(self, scope_id: str) -> bool: ...


class AssetAccessAPI(Protocol):
    def inspect(self, request: InspectInput, *, scope_id: str) -> MemoryReply[Inspection]: ...

    def deliver(
        self,
        result_set_id: str,
        selection: DeliverySelection,
        *,
        scope_id: str,
        fallback_result_set_ids: Sequence[str] = (),
    ) -> MemoryReply[DeliveryResult]: ...

    def cite_objects(
        self,
        citations: Sequence[EvidenceCitation],
        *,
        scope_id: str,
        allowed_result_set_ids: Sequence[str] = (),
        reads: Sequence[EvidenceReadReceipt] = (),
    ) -> tuple[MemoryAttachment, ...]: ...

    def cite_sources(
        self,
        citations: Sequence[EvidenceCitation],
        *,
        scope_id: str,
        reads: Sequence[EvidenceReadReceipt] = (),
    ) -> tuple[MemoryAttachment, ...]: ...
