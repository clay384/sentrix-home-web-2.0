"""Translate model tool calls into the versioned Memory and Asset business APIs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import datetime
from typing import Any, cast

from sentrix.application.memory_api import (
    AssetAccessAPI,
    EvidenceCitation,
    EvidenceReadReceipt,
    MemoryErrorReply,
    MemoryQueryAPI,
    MemoryReply,
    SearchMode,
)
from sentrix.application.memory_requests import inspect_request, run_evidence, run_search
from sentrix.application.memory_result import ToolOutcome, failure
from sentrix.domain.assistant.evidence_ledger import EvidenceRequirement, EvidenceType, RequirementValueType
from sentrix.domain.assistant.models import Attachment
from sentrix.domain.media.delivery_selection import normalize_delivery_selection


def _tool_result(
    reply: MemoryReply[Mapping[str, object], Mapping[str, object]] | MemoryErrorReply,
    *,
    person_lookup: bool = False,
) -> ToolOutcome:
    return ToolOutcome(
        observation=reply.trace,
        model_visible=reply.data,
        failure_reason=reply.error,
        blocks=(
            EvidenceType.PERSON_PROFILE
            if person_lookup and reply.ok and reply.data.get("found") is False
            else None
        ),
        attachments=tuple(Attachment(**asdict(item)) for item in reply.attachments),
    )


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
            mode = modes[name]
            hints = tuple(
                item.description for item in requirements if item.required and str(item.status) == "open"
            )
            portrait = any(
                item.evidence_type is EvidenceType.PERSON_PROFILE
                and item.value_type is RequirementValueType.DESCRIPTION
                for item in requirements
            )
            return _tool_result(
                run_search(
                    self.memory,
                    mode,
                    arguments,
                    scope_id=scope_id,
                    now=now,
                    targets=hints,
                    include_portrait=portrait,
                ),
                person_lookup=mode is SearchMode.ENTITY,
            )
        if name in {"read_memory", "read_source_text"}:
            return _tool_result(
                run_evidence(
                    self.memory, arguments, scope_id=scope_id, source_text=name == "read_source_text"
                )
            )
        if name == "inspect_asset":
            return _tool_result(self.assets.inspect(inspect_request(arguments), scope_id=scope_id))
        return failure("unknown_tool", f"没有名为 {name} 的工具。")

    def deliver(
        self,
        result_set_id: str,
        handles: object = None,
        *,
        scope_id: str,
        fallback_result_set_ids: Sequence[str] = (),
    ) -> ToolOutcome:
        return _tool_result(
            self.assets.deliver(
                result_set_id,
                normalize_delivery_selection(handles),
                scope_id=scope_id,
                fallback_result_set_ids=fallback_result_set_ids,
            )
        )

    def cite_objects(
        self,
        citations: Sequence[Mapping[str, Any]],
        *,
        scope_id: str,
        allowed_result_set_ids: Sequence[str] = (),
        reads: Sequence[Mapping[str, Any]] = (),
    ) -> tuple[Attachment, ...]:
        items = self.assets.cite_objects(
            cast(Sequence[EvidenceCitation], citations),
            scope_id=scope_id,
            allowed_result_set_ids=allowed_result_set_ids,
            reads=cast(Sequence[EvidenceReadReceipt], reads),
        )
        return tuple(Attachment(**asdict(item)) for item in items)

    def cite_sources(
        self, citations: Sequence[Mapping[str, Any]], *, scope_id: str, reads: Sequence[Mapping[str, Any]]
    ) -> tuple[Attachment, ...]:
        items = self.assets.cite_sources(
            cast(Sequence[EvidenceCitation], citations),
            scope_id=scope_id,
            reads=cast(Sequence[EvidenceReadReceipt], reads),
        )
        return tuple(Attachment(**asdict(item)) for item in items)
