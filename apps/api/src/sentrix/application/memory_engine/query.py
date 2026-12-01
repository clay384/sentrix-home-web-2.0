"""Native implementation of the scoped, provider-neutral memory business contracts."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import datetime
from typing import Protocol, cast, overload

from sentrix.application.gallery_contract import GallerySearchRequest, GallerySearchResult
from sentrix.application.memory_api import (
    MEMORY_API_VERSION,
    AggregateQuery,
    AggregateReply,
    DeliveryReply,
    EvidenceCitation,
    EvidenceRead,
    EvidenceReadReceipt,
    EvidenceReply,
    InspectInput,
    InspectionReply,
    MemoryAttachment,
    MemoryErrorReply,
    MemoryFailure,
    MemoryReply,
    PersonQuery,
    PersonReply,
    QueryTrace,
    RejectedQuery,
    SearchMode,
    SearchQuery,
    SearchReply,
    SemanticQuery,
    SemanticReply,
    SourceTextRead,
    SourceTextReply,
)
from sentrix.application.memory_engine.tool_reads import MemoryReadTools
from sentrix.application.memory_engine.tools import AssistantToolbox
from sentrix.application.memory_result import ToolOutcome, failure
from sentrix.application.retrieval.source_search import SourceSearchUnavailable
from sentrix.domain.media.delivery_selection import DeliverySelection
from sentrix.domain.media.import_jobs import ScopeEmbeddingConflict


class GalleryReader(Protocol):
    def search_assets(self, request: GallerySearchRequest) -> GallerySearchResult: ...


class AggregateRejectionTrace(QueryTrace):
    status: str
    reason: str
    filters_applied: Mapping[str, object]
    filters_not_applied: list[str]


def _public_fields(value: Mapping[str, object]) -> dict[str, object]:
    return {
        key: _public_value(item)
        for key, item in value.items()
        if key not in {"path", "file_path", "source_path", "original_path", "preview_path"}
    }


def _public_value(value: object) -> object:
    if isinstance(value, Mapping):
        return _public_fields(value)
    if isinstance(value, (list, tuple)):
        return [_public_value(item) for item in value]
    return value


def _response(
    result: ToolOutcome, operation: str
) -> MemoryReply[Mapping[str, object], Mapping[str, object]] | MemoryErrorReply:
    trace = {
        **_public_fields(result.observation),
        "memory_api_version": MEMORY_API_VERSION,
        "memory_operation": operation,
    }
    data = _public_fields(result.model_visible)
    attachments = tuple(MemoryAttachment(**asdict(item)) for item in result.attachments)
    if not result.ok:
        return MemoryErrorReply(
            data=cast(MemoryFailure, data),
            trace=cast(QueryTrace, trace),
            error=result.failure_reason,
            attachments=attachments,
        )
    return MemoryReply(data=data, trace=trace, attachments=attachments)


class NativeMemoryQuery:
    def __init__(
        self,
        handlers: AssistantToolbox,
        reads: MemoryReadTools,
        has_source_text: Callable[[str], bool],
        verify_scope_embedding: Callable[[str], None],
        gallery: GalleryReader,
    ) -> None:
        self._handlers = handlers
        self._verify_scope_embedding = verify_scope_embedding
        self.has_source_text = has_source_text
        self._reads = reads
        self._gallery = gallery

    def search_assets(self, request: GallerySearchRequest) -> GallerySearchResult:
        return self._gallery.search_assets(request)

    @overload
    def search(self, request: SemanticQuery, *, scope_id: str, now: datetime) -> SemanticReply: ...
    @overload
    def search(self, request: PersonQuery, *, scope_id: str, now: datetime) -> PersonReply: ...
    @overload
    def search(self, request: AggregateQuery, *, scope_id: str, now: datetime) -> AggregateReply: ...
    @overload
    def search(self, request: RejectedQuery, *, scope_id: str, now: datetime) -> MemoryErrorReply: ...

    def search(self, request: SearchQuery, *, scope_id: str, now: datetime) -> SearchReply:
        if isinstance(request, RejectedQuery):
            mode = request.mode
        elif isinstance(request, SemanticQuery):
            mode = SearchMode.SEMANTIC
        elif isinstance(request, PersonQuery):
            mode = SearchMode.ENTITY
        else:
            mode = SearchMode.AGGREGATE
        try:
            if mode == SearchMode.SEMANTIC and scope_id:
                self._verify_scope_embedding(scope_id)
            if isinstance(request, RejectedQuery):
                if mode == SearchMode.AGGREGATE:
                    rejection_trace: AggregateRejectionTrace = {
                        "status": request.detail,
                        "reason": request.reason,
                        "filters_applied": {},
                        "filters_not_applied": [],
                        "memory_api_version": MEMORY_API_VERSION,
                        "memory_operation": "Search/aggregate",
                    }
                    return MemoryErrorReply(
                        data={"status": request.detail, "reason": request.reason},
                        error=request.reason,
                        trace=rejection_trace,
                    )
                result = failure(request.reason, request.detail)
            elif isinstance(request, SemanticQuery):
                result = self._reads.search_query(request, scope_id=scope_id, now=now)
            elif isinstance(request, PersonQuery):
                result = self._handlers.person_profile(
                    request.person, scope_id=scope_id, include_portrait=request.include_portrait
                )
            else:
                result = self._handlers.aggregate(request, scope_id=scope_id, now=now)
        except ScopeEmbeddingConflict as error:
            result = failure("scope_embedding_mismatch", str(error))
        except SourceSearchUnavailable as error:
            result = failure("retrieval_unavailable", str(error))
        except ValueError as error:
            result = failure("invalid_search_request", str(error))
        return cast(SearchReply, _response(result, "Search/" + mode))

    @overload
    def get_evidence(self, request: EvidenceRead, *, scope_id: str) -> EvidenceReply: ...
    @overload
    def get_evidence(self, request: SourceTextRead, *, scope_id: str) -> SourceTextReply: ...

    def get_evidence(
        self, request: EvidenceRead | SourceTextRead, *, scope_id: str
    ) -> EvidenceReply | SourceTextReply:
        if isinstance(request, SourceTextRead):
            result = self._handlers.read_source_text(request.selection, scope_id=scope_id)
        elif request.access == "published":
            result = self._reads.read_published(request.selection, scope_id=scope_id)
        else:
            result = self._reads.read(request.selection, scope_id=scope_id)
        return cast(EvidenceReply | SourceTextReply, _response(result, "GetEvidence"))


class NativeAssetAccess:
    """Resolve references against this turn's authorised handles and current source versions."""

    def __init__(self, handlers: AssistantToolbox, reads: MemoryReadTools) -> None:
        self._handlers = handlers
        self._reads = reads

    def inspect(self, request: InspectInput, *, scope_id: str) -> InspectionReply:
        return cast(
            InspectionReply, _response(self._reads.inspect(request, scope_id=scope_id), "InspectAsset")
        )

    def deliver(
        self,
        result_set_id: str,
        selection: DeliverySelection,
        *,
        scope_id: str,
        fallback_result_set_ids: Sequence[str] = (),
    ) -> DeliveryReply:
        result = self._handlers.deliver_selection(
            result_set_id, selection, scope_id=scope_id, fallback_result_set_ids=fallback_result_set_ids
        )
        return cast(DeliveryReply, _response(result, "Deliver"))

    def cite_objects(
        self,
        citations: Sequence[EvidenceCitation],
        *,
        scope_id: str,
        allowed_result_set_ids: Sequence[str] = (),
        reads: Sequence[EvidenceReadReceipt] = (),
    ) -> tuple[MemoryAttachment, ...]:
        items = self._handlers.cite_objects(
            citations, scope_id=scope_id, allowed_result_set_ids=allowed_result_set_ids, reads=reads
        )
        return tuple(MemoryAttachment(**asdict(item)) for item in items)

    def cite_sources(
        self,
        citations: Sequence[EvidenceCitation],
        *,
        scope_id: str,
        reads: Sequence[EvidenceReadReceipt] = (),
    ) -> tuple[MemoryAttachment, ...]:
        items = self._handlers.cite_sources(citations, scope_id=scope_id, reads=reads)
        return tuple(MemoryAttachment(**asdict(item)) for item in items)
