"""Versioned in-process query and scoped media interfaces shared by product and evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from enum import StrEnum
from typing import Any, Protocol

from sentrix.application.memory_result import ToolOutcome
from sentrix.domain.assistant.evidence_ledger import EvidenceRequirement
from sentrix.domain.assistant.models import Attachment
from sentrix.domain.media.import_jobs import ImportJob

MEMORY_API_VERSION = "1.0"


class SearchMode(StrEnum):
    SEMANTIC = "semantic"
    ENTITY = "entity"
    AGGREGATE = "aggregate"


class MemoryBuildAPI(Protocol):
    def add(self, job: ImportJob, *, reservation_id: str) -> tuple[ImportJob, bool]: ...

    def get_operation(self, operation_id: str, scope_id: str) -> dict | None: ...


class MemoryQueryAPI(Protocol):
    def search(
        self,
        mode: SearchMode,
        arguments: Mapping[str, Any],
        *,
        scope_id: str,
        now: datetime,
        requirements: Sequence[EvidenceRequirement] = (),
    ) -> ToolOutcome: ...

    def get_evidence(
        self,
        arguments: Mapping[str, Any],
        *,
        scope_id: str,
        source_text: bool = False,
        published: bool = False,
    ) -> ToolOutcome: ...

    def has_source_text(self, scope_id: str) -> bool: ...


class AssetAccessAPI(Protocol):
    def inspect(self, arguments: Mapping[str, Any], *, scope_id: str) -> ToolOutcome: ...

    def deliver(
        self,
        result_set_id: str,
        handles: object = None,
        *,
        scope_id: str,
        fallback_result_set_ids: Sequence[str] = (),
    ) -> ToolOutcome: ...

    def cite_objects(
        self,
        citations: Sequence[Mapping[str, Any]],
        *,
        scope_id: str,
        allowed_result_set_ids: Sequence[str] = (),
        reads: Sequence[Mapping[str, Any]] = (),
    ) -> tuple[Attachment, ...]: ...

    def cite_sources(
        self,
        citations: Sequence[Mapping[str, Any]],
        *,
        scope_id: str,
        reads: Sequence[Mapping[str, Any]],
    ) -> tuple[Attachment, ...]: ...
