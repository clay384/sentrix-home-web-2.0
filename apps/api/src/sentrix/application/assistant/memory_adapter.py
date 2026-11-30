"""Translate model tool calls into the versioned Memory and Asset business APIs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from sentrix.application.memory_api import AssetAccessAPI, MemoryQueryAPI, SearchMode
from sentrix.application.memory_result import ToolOutcome, failure
from sentrix.domain.assistant.evidence_ledger import EvidenceRequirement
from sentrix.domain.assistant.models import Attachment


class MemoryToolAdapter:
    def __init__(self, memory: MemoryQueryAPI, assets: AssetAccessAPI) -> None:
        self.memory = memory
        self.assets = assets

    def execute(
        self,
        name: str,
        arguments: Mapping[str, Any],
        *,
        scope_id: str,
        now: datetime,
        question: str = "",
        graph_enabled: bool = True,
        requirements: Sequence[EvidenceRequirement] = (),
    ) -> ToolOutcome:
        modes = {
            "search_memories": SearchMode.SEMANTIC,
            "get_person_profile": SearchMode.ENTITY,
            "query_memory_facts": SearchMode.AGGREGATE,
        }
        if name in modes:
            return self.memory.search(
                modes[name], arguments, scope_id=scope_id, now=now, requirements=requirements
            )
        if name in {"read_memory", "read_source_text"}:
            return self.memory.get_evidence(
                arguments, scope_id=scope_id, source_text=name == "read_source_text"
            )
        if name == "inspect_asset":
            return self.assets.inspect(arguments, scope_id=scope_id)
        return failure("unknown_tool", f"没有名为 {name} 的工具。")

    def deliver(
        self,
        result_set_id: str,
        handles: object = None,
        *,
        scope_id: str,
        fallback_result_set_ids: Sequence[str] = (),
    ) -> ToolOutcome:
        return self.assets.deliver(
            result_set_id, handles, scope_id=scope_id, fallback_result_set_ids=fallback_result_set_ids
        )

    def cite_objects(
        self,
        citations: Sequence[Mapping[str, Any]],
        *,
        scope_id: str,
        allowed_result_set_ids: Sequence[str] = (),
        reads: Sequence[Mapping[str, Any]] = (),
    ) -> tuple[Attachment, ...]:
        return self.assets.cite_objects(
            citations, scope_id=scope_id, allowed_result_set_ids=allowed_result_set_ids, reads=reads
        )

    def cite_sources(
        self, citations: Sequence[Mapping[str, Any]], *, scope_id: str, reads: Sequence[Mapping[str, Any]]
    ) -> tuple[Attachment, ...]:
        return self.assets.cite_sources(citations, scope_id=scope_id, reads=reads)
