"""Published v1 Memory Engine response contracts."""

from typing import Annotated, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, JsonValue
from pydantic.json_schema import SkipJsonSchema

from sentrix.domain.retrieval.fact_query import FactOperation, FactSubject
from sentrix.domain.retrieval.memory_search import ConditionScope, MatchMode, SearchGranularity


class MemoryAccepted(BaseModel):
    operation_id: str
    asset_id: str = Field(description="Provisional until GetOperation resolves duplicate media.")
    external_source_id: str
    status: Literal["accepted"]


class MemoryOperationCapabilities(BaseModel):
    """Additional keys contain the per-stage status of the durable import job."""

    model_config = ConfigDict(extra="allow")
    album_postprocess: Literal["ready", "pending", "partial"]
    source: Literal["available", "withdrawn"] | None = None
    video: str | None = None
    video_stages: dict[str, str] | None = None
    audio_status: str | None = Field(default=None, description="Native video audio/transcription status.")


class MemoryOperation(BaseModel):
    api_version: Literal["1.0"]
    operation_id: str
    external_source_id: str
    asset_id: str
    scope_id: str
    status: Literal["accepted", "processing", "ready", "partial", "failed"]
    stage: str
    capabilities: MemoryOperationCapabilities
    error: str


class WireObject(BaseModel):
    """Preserve additive provider fields and missing v1 fields during projection."""

    model_config = ConfigDict(extra="allow", strict=True)


class SemanticFilters(WireObject):
    time: str | None = None
    time_role: str | None = None
    time_strict: bool | None = None
    place: str | None = None
    place_strict: bool | None = None
    scene: str | None = None
    person_ids: list[str] | str | None = None
    person_names: list[str] | str | None = None
    media_types: list[str] | str | None = None
    fields: list[str] | str | None = None


class SemanticArguments(SemanticFilters):
    query: str | None = None
    queries: list[str] | None = Field(default=None, max_length=2)
    granularity: Annotated[SearchGranularity, Field(strict=False)] | None = None
    modalities: list[str] | str | None = None
    content_sources: list[str] | str | None = None
    match: Annotated[MatchMode, Field(strict=False)] | None = None
    filters: SemanticFilters | None = None
    condition_scope: Annotated[ConditionScope, Field(strict=False)] | None = None
    limit: int | None = Field(default=None, ge=1, le=100)
    continuation: str | None = None
    time_range: str | list[str] | dict[str, str] | None = None
    date_range: str | list[str] | dict[str, str] | None = None
    start_date: str | None = None
    end_date: str | None = None
    start_time: str | None = None
    end_time: str | None = None


class EntityArguments(WireObject):
    person: str


class FactFilters(WireObject):
    time: str | None = None
    media: str | None = None
    place: str | None = None
    person: str | None = None


class AggregateArguments(WireObject):
    operation: Annotated[FactOperation, Field(strict=False)]
    subject: Annotated[FactSubject, Field(strict=False)]
    filters: FactFilters | None = None
    group_by: str | None = None


class ObjectReference(WireObject):
    object_id: str
    object_kind: Literal["asset", "event"]
    scope_id: str
    source_kind: str | None = None
    root_asset_id: str | None = None
    read_fingerprint: str | None = None
    authority_fingerprint: str | None = None
    document_revision: int | None = None
    native_locator: dict[str, JsonValue] | None = None


class EvidenceArguments(WireObject):
    ref_token: str | None = None
    handle: str | None = None
    ref: ObjectReference | str | None = None
    object_ref: ObjectReference | str | None = None
    relation: str | None = None
    fields: list[str] | str | None = None
    limit: int | None = None
    continuation: str | dict[str, JsonValue] | None = None


Args = TypeVar("Args", bound=WireObject)


class ScopedRequest(BaseModel, Generic[Args]):
    scope_id: str = Field(min_length=1, max_length=64)
    # A malformed arguments object was always delivered to the domain parser. Keep its
    # precedence, rejection code and HTTP 200. A malformed envelope still yields 422.
    arguments: Annotated[Args | SkipJsonSchema[dict[str, JsonValue]], Field(union_mode="left_to_right")]

    def wire_arguments(self) -> dict[str, object]:
        if isinstance(self.arguments, WireObject):
            return self.arguments.model_dump(mode="json", exclude_unset=True)
        return dict(self.arguments)


class SemanticSearchBody(ScopedRequest[SemanticArguments]):
    mode: Literal["semantic"]


class EntitySearchBody(ScopedRequest[EntityArguments]):
    mode: Literal["entity"]


class AggregateSearchBody(ScopedRequest[AggregateArguments]):
    mode: Literal["aggregate"]


class QueryBody(ScopedRequest[EvidenceArguments]):
    """Read a persisted result-set token or a versioned reference in its original scope."""


SearchBody = Annotated[
    SemanticSearchBody | EntitySearchBody | AggregateSearchBody, Field(discriminator="mode")
]


class SearchCoverage(WireObject):
    execution_complete: bool | None = None
    search_partial: bool | None = None
    scope_exhausted: bool | None = None
    candidate_pool_exhausted: bool | None = None
    no_match: bool | None = None
    ranking_protocol: str | None = None


class MatchingChannel(WireObject):
    channel: str
    status: str
    candidate_count: int
    backend: str
    reason: str


class MatchingObject(WireObject):
    handle: str
    ref_token: str
    delivery_ref: str
    object_kind: Literal["asset", "event"]
    object_id: str
    source_kind: str
    score: float
    channels: dict[str, int]
    matched_fields: list[str]
    content: dict[str, JsonValue]


class SemanticData(WireObject):
    result_set_id: str
    objects: list[MatchingObject]
    has_more: bool
    continuation: str
    channels: list[MatchingChannel]
    coverage: SearchCoverage


class EntityData(WireObject):
    person: str
    found: bool | None = Field(default=None, description="v1 missing profiles explicitly return false.")
    membership: str | None = None
    aliases: list[str] | None = None
    relationships: list[dict[str, str]] | None = None


class FactGroup(WireObject):
    group: str
    count: int


class AggregateData(WireObject):
    status: Literal["ok"]
    fact_type: str
    subject: str
    value: int | bool | str | list[FactGroup] | None
    total: int
    unit: str
    rows: list[FactGroup]
    filters_applied: dict[str, JsonValue]
    samples: list[dict[str, JsonValue]]
    coverage: dict[str, JsonValue]


class DeliveryReference(WireObject):
    object_id: str
    token: str
    delivery_ref: str
    object_kind: str


class EvidenceData(WireObject):
    content: dict[str, JsonValue]
    continuation: dict[str, JsonValue]
    deliverable_refs: list[DeliveryReference]


class RetrievalStagesV2(WireObject):
    """Versioned parent-source ranking audit, emitted only by a V2 trace-enabled search."""

    version: Literal[2]
    ranking_protocol: str
    features: list[str]
    description_mode: str
    channels: dict[str, list[str]]
    fused: list[str]
    text_ranked: list[str]
    ranked: list[str]
    source_aliases: dict[str, list[str]]
    reranker_model: str | None
    reranker_fingerprint: str | None
    degraded: bool


class QueryTrace(WireObject):
    memory_api_version: Literal["1.0"]
    memory_operation: str


class EntityTrace(QueryTrace):
    memory_operation: Literal["Search/entity"]


class AggregateTrace(QueryTrace):
    memory_operation: Literal["Search/aggregate"]


class SemanticTrace(QueryTrace):
    memory_operation: Literal["Search/semantic"]
    result_set_id: str
    candidate_count: int
    returned: int
    coverage: SearchCoverage
    asset_ids: list[str]
    event_ids: list[str]
    retrieval_stages: RetrievalStagesV2 | None = None


class SourceRead(WireObject):
    asset_id: str
    scope_id: str
    source_version: str
    text: str


class EvidenceTrace(QueryTrace):
    memory_operation: Literal["GetEvidence"]
    ref: ObjectReference
    returned_asset_ids: list[str]
    source_read: SourceRead | None = None


Data = TypeVar("Data", bound=WireObject)
Trace = TypeVar("Trace", bound=QueryTrace)


class SuccessfulQuery(BaseModel, Generic[Data, Trace]):
    api_version: Literal["1.0"]
    ok: Literal[True]
    result: Data
    trace: Trace
    error: Literal[""]


class FailedQueryData(WireObject):
    error: str | None = None
    message: str | None = None
    status: str | None = None
    reason: str | None = None


class FailedQuery(BaseModel):
    api_version: Literal["1.0"]
    ok: Literal[False]
    result: FailedQueryData
    trace: QueryTrace
    error: str = Field(min_length=1, description="Stable failure code, separate from display messages.")


SemanticResponse = SuccessfulQuery[SemanticData, SemanticTrace]
EntityResponse = SuccessfulQuery[EntityData, EntityTrace]
AggregateResponse = SuccessfulQuery[AggregateData, AggregateTrace]
EvidenceResponse = SuccessfulQuery[EvidenceData, EvidenceTrace]
MemoryQueryResult = SemanticResponse | EntityResponse | AggregateResponse | FailedQuery


class MemoryEmbedding(BaseModel):
    model: str
    dimension: int
    fingerprint: str | None


class ConfiguredMemoryEmbedding(MemoryEmbedding):
    scheme: str


class MemoryEmbeddingProfile(BaseModel):
    scheme: str
    text: MemoryEmbedding
    visual: MemoryEmbedding


class MemoryScopeBinding(BaseModel):
    status: Literal["empty", "legacy_unbound", "bound"]
    profile: MemoryEmbeddingProfile | None
    matches: bool | None


class MemoryReranker(BaseModel):
    model: str | None


class MemoryStorage(BaseModel):
    free_bytes: int
    min_free_bytes: int
    quota_bytes: int
    used_bytes: int


class MemoryCapabilities(BaseModel):
    api_version: Literal["1.0"]
    scope_id: str
    scope_source_count: int = Field(
        description="External source IDs currently resolving to live scope assets."
    )
    scope_source_ids_sha256: str = Field(
        pattern="^[0-9a-f]{64}$",
        description="SHA-256 of live external source IDs in UTF-8 byte order, each terminated with LF.",
    )
    embedding: ConfiguredMemoryEmbedding
    scope_binding: MemoryScopeBinding
    reranker: MemoryReranker
    video_asr_configured: bool
    storage: MemoryStorage


class MemoryAssetSources(BaseModel):
    scope_id: str
    asset_id: str
    root_asset_id: str
    source_ids: list[str]
    source_timestamp_sec: float | None


class MemoryHTTPError(BaseModel):
    detail: str
