"""Native Memory API implementation. Each Agent turn owns one reference ledger."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from sentrix.application.memory_api import MEMORY_API_VERSION, SearchMode
from sentrix.application.memory_engine.tool_reads import MemoryReadTools
from sentrix.application.memory_engine.tools import AssistantToolbox
from sentrix.application.memory_result import ToolOutcome, failure
from sentrix.application.retrieval.source_search import SourceSearchUnavailable
from sentrix.domain.assistant.evidence_ledger import EvidenceRequirement
from sentrix.domain.media.import_jobs import ScopeEmbeddingConflict


def _public_fields(value):
    if isinstance(value, Mapping):
        return {
            key: _public_fields(item)
            for key, item in value.items()
            if key not in {"path", "file_path", "source_path", "original_path", "preview_path"}
        }
    if isinstance(value, (list, tuple)):
        return [_public_fields(item) for item in value]
    return value


def _response(result: ToolOutcome, operation: str) -> ToolOutcome:
    return replace(
        result,
        observation={
            **_public_fields(result.observation),
            "memory_api_version": MEMORY_API_VERSION,
            "memory_operation": operation,
        },
        model_visible=_public_fields(result.model_visible),
    )


class NativeMemoryQuery:
    def __init__(
        self,
        handlers: AssistantToolbox,
        reads: MemoryReadTools,
        has_source_text: Callable[[str], bool],
        verify_scope_embedding: Callable[[str], None],
    ) -> None:
        self._handlers = handlers
        self._verify_scope_embedding = verify_scope_embedding
        self.has_source_text = has_source_text
        self._reads = reads

    def search(
        self,
        mode: SearchMode,
        arguments: Mapping[str, Any],
        *,
        scope_id: str,
        now: datetime,
        requirements: Sequence[EvidenceRequirement] = (),
    ) -> ToolOutcome:
        tool = {
            SearchMode.SEMANTIC: "search_memories",
            SearchMode.ENTITY: "get_person_profile",
            SearchMode.AGGREGATE: "query_memory_facts",
        }[SearchMode(mode)]
        try:
            if mode == SearchMode.SEMANTIC and scope_id:
                self._verify_scope_embedding(scope_id)
            result = self._handlers.execute(
                tool, arguments, scope_id=scope_id, now=now, requirements=requirements
            )
        except ScopeEmbeddingConflict as error:
            result = failure("scope_embedding_mismatch", str(error))
        except SourceSearchUnavailable as error:
            result = failure("retrieval_unavailable", str(error))
        except ValueError as error:
            result = failure("invalid_search_request", str(error))
        return _response(result, "Search/" + mode)

    def get_evidence(
        self,
        arguments: Mapping[str, Any],
        *,
        scope_id: str,
        source_text: bool = False,
        published: bool = False,
    ) -> ToolOutcome:
        if published:
            return _response(self._reads.read_published(arguments, scope_id=scope_id), "GetEvidence")
        tool = "read_source_text" if source_text else "read_memory"
        return _response(
            self._handlers.execute(tool, arguments, scope_id=scope_id, now=datetime.now(UTC)), "GetEvidence"
        )


class NativeAssetAccess:
    """Resolve only authorized handles registered in this turn, including legacy source citations."""

    def __init__(self, handlers: AssistantToolbox) -> None:
        self._handlers = handlers
        self.deliver = handlers.deliver
        self.cite_objects = handlers.cite_objects
        self.cite_sources = handlers.cite_sources

    def inspect(self, arguments: Mapping[str, Any], *, scope_id: str) -> ToolOutcome:
        return _response(
            self._handlers.execute("inspect_asset", arguments, scope_id=scope_id, now=datetime.now(UTC)),
            "InspectAsset",
        )
