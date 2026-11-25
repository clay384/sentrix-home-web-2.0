"""统一记忆搜索契约：一个入口，``granularity=event/asset``。

本轮只实现图片；未来视频/音频/文本沿用同一对象与条件形状，但不在这里放空 provider。

几条硬规则：

- 相关性（rank/score/命中字段）与可信度（identity_state/field_states/版本）分开；
  不能由一个有效引用推导“事实已核实”。
- 严格条件与偏好条件分开记录；未知不能自动填精确值。
- 未接入的模态/字段匹配方式返回 ``unsupported``，不返回空结果假装“没有记录”。
- 一个通道失败仍可返回其他通道，但 coverage 不能写完整。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from sentrix.domain.media.memory_refs import MemoryObjectRef


class SearchGranularity(StrEnum):
    EVENT = "event"
    ASSET = "asset"


class MatchMode(StrEnum):
    SEMANTIC = "semantic"
    EXACT = "exact"


class ConditionScope(StrEnum):
    SAME_ASSET = "same_asset"
    EVENT_MEMBERS = "event_members"
    SAME_SEGMENT = "same_segment"


class ChannelStatus(StrEnum):
    OK = "ok"
    DEGRADED = "degraded"
    ERROR = "error"
    UNSUPPORTED = "unsupported"
    NOT_RUN = "not_run"


SEARCH_PROTOCOL_VERSION = "image-search-v1"
DEFAULT_LIMIT = 20
MAX_LIMIT = 100
#: 本轮接入的模态。未列出的类型明确拒绝，不返回空。
SUPPORTED_MODALITIES = frozenset({"image"})
SUPPORTED_GRANULARITIES = frozenset({"event", "asset"})
SUPPORTED_MATCH = frozenset({"semantic", "exact"})
SUPPORTED_CONDITION_SCOPES = frozenset({"same_asset", "event_members"})


@dataclass(frozen=True, slots=True)
class SearchFilters:
    time: str = ""
    time_role: str = "capture"
    time_strict: bool = True
    place: str = ""
    place_strict: bool = True
    scene: str = ""
    person_ids: tuple[str, ...] = ()
    person_names: tuple[str, ...] = ()
    media_types: tuple[str, ...] = ()
    fields: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "time": self.time,
            "time_role": self.time_role,
            "time_strict": self.time_strict,
            "place": self.place,
            "place_strict": self.place_strict,
            "scene": self.scene,
            "person_ids": list(self.person_ids),
            "person_names": list(self.person_names),
            "media_types": list(self.media_types),
            "fields": list(self.fields),
        }

    @property
    def empty(self) -> bool:
        return not (
            self.time
            or self.place
            or self.scene
            or self.person_ids
            or self.person_names
            or self.media_types
            or self.fields
        )


@dataclass(frozen=True, slots=True)
class SearchRequest:
    query: str = ""
    granularity: SearchGranularity = SearchGranularity.EVENT
    modalities: tuple[str, ...] = ()
    content_sources: tuple[str, ...] = ()
    match: MatchMode = MatchMode.SEMANTIC
    filters: SearchFilters = field(default_factory=SearchFilters)
    condition_scope: ConditionScope = ConditionScope.SAME_ASSET
    limit: int = DEFAULT_LIMIT
    continuation: str = ""
    as_of_date: str = ""
    timezone: str = ""

    def __post_init__(self) -> None:
        if not self.query.strip() and self.filters.empty:
            raise ValueError("query 与所有筛选条件都为空")
        if not 1 <= self.limit <= MAX_LIMIT:
            raise ValueError(f"limit 需在 1-{MAX_LIMIT} 之间")
        object.__setattr__(self, "limit", int(self.limit))

    @property
    def effective_modalities(self) -> tuple[str, ...]:
        return self.modalities or ("image",)

    def unsupported(self) -> tuple[str, ...]:
        problems: list[str] = []
        if self.match.value not in SUPPORTED_MATCH:
            problems.append(f"unsupported_match:{self.match.value}")
        if self.condition_scope.value not in SUPPORTED_CONDITION_SCOPES:
            problems.append(f"unsupported_condition_scope:{self.condition_scope.value}")
        for modality in self.effective_modalities:
            if modality not in SUPPORTED_MODALITIES:
                problems.append(f"unsupported_modality:{modality}")
        if self.filters.time_role not in {"capture", "occurrence"}:
            problems.append(f"unsupported_time_role:{self.filters.time_role}")
        if self.match is MatchMode.EXACT and self.filters.fields:
            allowed = {"caption", "ocr", "source_text", "place", "activity", "object", "clothing", "person"}
            for item in self.filters.fields:
                if item not in allowed:
                    problems.append(f"unsupported_exact_field:{item}")
        return tuple(dict.fromkeys(problems))

    def normalized(self) -> dict[str, object]:
        """缓存键的一部分：不含 continuation，含 as_of 与粒度/条件角色。"""
        return {
            "query": self.query.strip(),
            "granularity": self.granularity.value,
            "modalities": list(self.effective_modalities),
            "content_sources": list(self.content_sources),
            "match": self.match.value,
            "filters": self.filters.as_dict(),
            "condition_scope": self.condition_scope.value,
            "limit": self.limit,
            "as_of_date": self.as_of_date,
            "timezone": self.timezone,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> SearchRequest:
        filters_payload = payload.get("filters") or {}
        if not isinstance(filters_payload, Mapping):
            filters_payload = {}
        filters = SearchFilters(
            time=str(filters_payload.get("time") or ""),
            time_role=str(filters_payload.get("time_role") or "capture"),
            time_strict=bool(filters_payload.get("time_strict", True)),
            place=str(filters_payload.get("place") or ""),
            place_strict=bool(filters_payload.get("place_strict", True)),
            scene=str(filters_payload.get("scene") or ""),
            person_ids=tuple(str(item) for item in filters_payload.get("person_ids") or ()),
            person_names=tuple(str(item) for item in filters_payload.get("person_names") or ()),
            media_types=tuple(str(item) for item in filters_payload.get("media_types") or ()),
            fields=tuple(str(item) for item in filters_payload.get("fields") or ()),
        )
        return cls(
            query=str(payload.get("query") or ""),
            granularity=SearchGranularity(str(payload.get("granularity") or "event")),
            modalities=tuple(str(item) for item in payload.get("modalities") or ()),
            content_sources=tuple(str(item) for item in payload.get("content_sources") or ()),
            match=MatchMode(str(payload.get("match") or "semantic")),
            filters=filters,
            condition_scope=ConditionScope(str(payload.get("condition_scope") or "same_asset")),
            limit=int(payload.get("limit") or DEFAULT_LIMIT),
            continuation=str(payload.get("continuation") or ""),
            as_of_date=str(payload.get("as_of_date") or ""),
            timezone=str(payload.get("timezone") or ""),
        )


@dataclass(frozen=True, slots=True)
class ChannelReport:
    channel: str
    status: ChannelStatus
    candidate_count: int = 0
    backend: str = ""
    reason: str = ""


@dataclass(frozen=True, slots=True)
class SearchHit:
    ref: MemoryObjectRef
    score: float = 0.0
    channels: Mapping[str, int] = field(default_factory=dict)
    matched_fields: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    content: Mapping[str, object] = field(default_factory=dict)
    related: tuple[MemoryObjectRef, ...] = ()


@dataclass(frozen=True, slots=True)
class SearchResult:
    request: SearchRequest
    hits: tuple[SearchHit, ...]
    channels: tuple[ChannelReport, ...] = ()
    unsupported: tuple[str, ...] = ()
    candidate_count: int = 0
    returned: int = 0
    has_more: bool = False
    continuation: Mapping[str, object] = field(default_factory=dict)
    coverage: Mapping[str, object] = field(default_factory=dict)
    protocol_version: str = SEARCH_PROTOCOL_VERSION

    @property
    def complete(self) -> bool:
        return bool(self.channels) and all(
            item.status is ChannelStatus.OK for item in self.channels
        )


def merge_unsupported(problems: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(item for item in problems if item))
