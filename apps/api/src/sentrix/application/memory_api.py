"""Transport-independent contracts shared by the gallery, public API and assistant."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Final, Generic, Literal, NotRequired, Protocol, TypedDict, TypeVar, overload

from sentrix.application.gallery_contract import GallerySearchRequest, GallerySearchResult
from sentrix.domain.media.delivery_selection import DeliverySelection
from sentrix.domain.media.import_jobs import ImportJob
from sentrix.domain.retrieval.fact_query import FactRequest
from sentrix.domain.retrieval.memory_search import SearchRequest

MEMORY_API_VERSION: Final = "1.0"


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


JSONValue = str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]


class MatchingChannel(TypedDict):
    channel: str
    status: str
    candidate_count: int
    backend: str
    reason: str


class SearchCoverage(TypedDict, total=False):
    execution_complete: bool
    search_partial: bool
    scope_exhausted: bool
    candidate_pool_exhausted: bool
    no_match: bool
    ranking_protocol: str


class MemoryObject(TypedDict):
    handle: str
    ref_token: str
    delivery_ref: str
    object_id: str
    object_kind: Literal["asset", "event"]
    source_kind: str
    root_asset_id: NotRequired[str]
    content: Mapping[str, JSONValue]
    matched_fields: list[str]
    score: float
    channels: Mapping[str, int]


class SemanticPage(TypedDict):
    result_set_id: str
    objects: list[MemoryObject]
    has_more: bool
    continuation: str
    channels: list[MatchingChannel]
    coverage: SearchCoverage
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


class FactGroup(TypedDict):
    group: str
    count: int


class AggregateValue(TypedDict):
    status: Literal["ok"]
    fact_type: str
    subject: str
    value: int | bool | str | list[FactGroup] | None
    total: int
    unit: str
    rows: list[FactGroup]
    filters_applied: Mapping[str, JSONValue]
    samples: list[Mapping[str, JSONValue]]
    coverage: Mapping[str, JSONValue]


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
    access: Literal["turn", "published"] = "turn"


@dataclass(frozen=True, slots=True)
class SourceTextRead:
    selection: EvidenceInput


class AssetReference(TypedDict):
    token: str
    object_kind: str
    object_id: str


class DeliveryReference(AssetReference):
    delivery_ref: str


class EvidencePage(TypedDict):
    content: Mapping[str, JSONValue]
    continuation: Mapping[str, JSONValue]
    deliverable_refs: list[DeliveryReference]
    note: NotRequired[str]


class SourceTextPage(TypedDict):
    result_set_id: str
    asset_handle: str
    text: str
    offset: int
    next_offset: int | None
    total_chars: int


class InspectInput(RefInput, total=False):
    question: str


class Inspection(TypedDict):
    asset_ref: AssetReference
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


OperationStatus = Literal["accepted", "processing", "ready", "partial", "failed"]


class OperationReceipt(TypedDict):
    api_version: str
    operation_id: str
    external_source_id: str
    asset_id: str
    scope_id: str
    status: OperationStatus
    stage: str
    capabilities: Mapping[str, str | Mapping[str, str]]
    error: str


class MemoryFailure(TypedDict, total=False):
    error: str
    message: str
    status: str
    reason: str
    unsupported: list[str]


class QueryTrace(TypedDict):
    memory_api_version: Literal["1.0"]
    memory_operation: str


class SemanticTrace(QueryTrace):
    result_set_id: str
    candidate_count: int
    returned: int
    coverage: SearchCoverage
    asset_ids: list[str]
    event_ids: list[str]


class VersionedReference(TypedDict):
    object_id: str
    object_kind: Literal["asset", "event"]
    scope_id: str
    source_kind: NotRequired[str]
    root_asset_id: NotRequired[str]
    read_fingerprint: NotRequired[str]
    authority_fingerprint: NotRequired[str]
    document_revision: NotRequired[int]
    native_locator: NotRequired[Mapping[str, JSONValue]]


class SourceReadTrace(TypedDict):
    asset_id: str
    scope_id: str
    source_version: str
    text: str


class EvidenceTrace(QueryTrace):
    ref: VersionedReference
    returned_asset_ids: list[str]
    source_read: NotRequired[SourceReadTrace]


Result = TypeVar("Result", covariant=True)
Trace = TypeVar("Trace", covariant=True, bound=Mapping[str, object])


@dataclass(frozen=True, slots=True)
class MemoryReply(Generic[Result, Trace]):
    """Provider success: the result and its minimum operation trace must both be supplied."""

    data: Result
    trace: Trace
    attachments: tuple[MemoryAttachment, ...] = ()

    @property
    def ok(self) -> Literal[True]:
        return True

    @property
    def error(self) -> Literal[""]:
        return ""


@dataclass(frozen=True, slots=True)
class MemoryErrorReply:
    data: MemoryFailure
    trace: QueryTrace
    error: str
    attachments: tuple[MemoryAttachment, ...] = ()

    def __post_init__(self) -> None:
        if not self.error:
            raise ValueError("A failed memory operation requires an error code")

    @property
    def ok(self) -> Literal[False]:
        return False


SemanticReply = MemoryReply[SemanticPage, SemanticTrace] | MemoryErrorReply
PersonReply = MemoryReply[PersonProfile, QueryTrace] | MemoryErrorReply
AggregateReply = MemoryReply[AggregateValue, QueryTrace] | MemoryErrorReply
SearchReply = SemanticReply | PersonReply | AggregateReply
EvidenceReply = MemoryReply[EvidencePage, EvidenceTrace] | MemoryErrorReply
SourceTextReply = MemoryReply[SourceTextPage, QueryTrace] | MemoryErrorReply
InspectionReply = MemoryReply[Inspection, QueryTrace] | MemoryErrorReply
DeliveryReply = MemoryReply[DeliveryResult, Mapping[str, object]] | MemoryErrorReply


class MemoryBuildAPI(Protocol):
    def add(self, job: ImportJob, *, reservation_id: str) -> tuple[ImportJob, bool]: ...

    def get_operation(self, operation_id: str, scope_id: str) -> OperationReceipt | None: ...


class MemoryQueryAPI(Protocol):
    @overload
    def search(self, request: SemanticQuery, *, scope_id: str, now: datetime) -> SemanticReply: ...
    @overload
    def search(self, request: PersonQuery, *, scope_id: str, now: datetime) -> PersonReply: ...
    @overload
    def search(self, request: AggregateQuery, *, scope_id: str, now: datetime) -> AggregateReply: ...
    @overload
    def search(self, request: RejectedQuery, *, scope_id: str, now: datetime) -> MemoryErrorReply: ...

    def search_assets(self, request: GallerySearchRequest) -> GallerySearchResult: ...

    @overload
    def get_evidence(self, request: EvidenceRead, *, scope_id: str) -> EvidenceReply: ...
    @overload
    def get_evidence(self, request: SourceTextRead, *, scope_id: str) -> SourceTextReply: ...

    def has_source_text(self, scope_id: str) -> bool: ...


class AssetAccessAPI(Protocol):
    def inspect(self, request: InspectInput, *, scope_id: str) -> InspectionReply: ...

    def deliver(
        self,
        result_set_id: str,
        selection: DeliverySelection,
        *,
        scope_id: str,
        fallback_result_set_ids: Sequence[str] = (),
    ) -> DeliveryReply: ...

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
