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

import base64
import binascii
import hashlib
import json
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

def _unique(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(item for item in values if item))


#: 公开 exact 能真正执行的图片字段 → ``observation_search_terms.field_type``。
#: 未列出的字段明确拒绝，不能「接受但执行时丢掉」。
EXACT_FIELD_TYPES: Mapping[str, tuple[str, ...]] = {
    "caption": ("caption",),
    "short_caption": ("short_caption",),
    "detail_caption": ("detail_caption",),
    "ocr": ("ocr",),
    "ocr_text": ("ocr",),
    "tags": ("tags",),
    "entities": ("entities",),
    "source_text": ("source_text",),
    "place": ("place", "geo"),
    "activity": ("activity",),
    "object": ("object",),
    "objects": ("object",),
    "clothing": ("clothing",),
    "person": ("person_bridge",),
    "people": ("person_bridge",),
}

#: 事件文档 exact 独有的字段。资产路径不认识它们，事件路径按文档正文/成员匹配。
EVENT_EXACT_FIELD_TYPES: frozenset[str] = frozenset(
    {"summary", "content", "participant", "physical_place", "member_text", "scene", "person"}
)

#: ``content_sources`` 只映射到真实存在的字段白名单；没有独立语义空间。
CONTENT_SOURCE_FIELDS: Mapping[str, tuple[str, ...]] = {
    "caption": ("caption",),
    "short_caption": ("short_caption",),
    "detail_caption": ("detail_caption",),
    "ocr": ("ocr", "ocr_text"),
    "tags": ("tags",),
    "entities": ("entities",),
    "metadata": ("place", "activity", "object", "clothing", "source_text"),
    "person_occurrence": ("person_bridge",),
    "person": ("person_bridge",),
    "all": _unique(
        tuple(field_type for values in EXACT_FIELD_TYPES.values() for field_type in values)
        + tuple(EVENT_EXACT_FIELD_TYPES)
    ),
}
#: 这些来源没有独立向量空间，semantic + 限定字段无法真正隔离执行。
ISOLATED_SEMANTIC_SOURCES = frozenset(
    {"ocr", "tags", "entities", "short_caption", "detail_caption", "person_occurrence", "person"}
)


@dataclass(frozen=True, slots=True)
class SearchFilters:
    time: str = ""
    #: 结构化 time_range 端点。'' 表示未给；日期型 end 由编译器按「包含当天」+1 天。
    time_start: str = ""
    time_end: str = ""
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
            "time_start": self.time_start,
            "time_end": self.time_end,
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
            or self.time_start
            or self.time_end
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
        for modality in (*self.effective_modalities, *self.filters.media_types):
            if modality not in SUPPORTED_MODALITIES:
                problems.append(f"unsupported_modality:{modality}")
        if self.filters.time_role not in {"capture", "occurrence"}:
            problems.append(f"unsupported_time_role:{self.filters.time_role}")
        if self.granularity is SearchGranularity.ASSET and self.filters.time_role == "occurrence":
            # 资产级没有明确发生时间字段，不能退回 captured_at 冒充。
            problems.append("unsupported_asset_occurrence_time")
        for item in self.filters.fields:
            if item not in EXACT_FIELD_TYPES and item not in EVENT_EXACT_FIELD_TYPES:
                problems.append(f"unsupported_field:{item}")
        for item in self.content_sources:
            if item not in CONTENT_SOURCE_FIELDS:
                problems.append(f"unsupported_content_source:{item}")
        if self.match is MatchMode.SEMANTIC and (self.content_sources or self.filters.fields):
            # 当前没有按字段隔离的语义向量空间；拿混合向量伪装 OCR/人物专搜是错的。
            problems.append("unsupported_semantic_field_space")
        return tuple(dict.fromkeys(problems))

    def exact_field_types(self) -> tuple[str, ...]:
        """公开 exact 真正要扫的 ``field_type`` 集合（fields ∩ content_sources）。"""
        groups: list[tuple[str, ...]] = []
        if self.filters.fields:
            groups.append(
                tuple(
                    field_type
                    for item in self.filters.fields
                    for field_type in (
                        EXACT_FIELD_TYPES.get(item)
                        or ((item,) if item in EVENT_EXACT_FIELD_TYPES else ())
                    )
                )
            )
        if self.content_sources:
            groups.append(
                tuple(
                    field_type
                    for item in self.content_sources
                    for field_type in CONTENT_SOURCE_FIELDS.get(item, ())
                )
            )
        if not groups:
            return _unique(tuple(field_type for values in EXACT_FIELD_TYPES.values() for field_type in values))
        if len(groups) == 1:
            return _unique(groups[0])
        allowed = set(groups[0]).intersection(*[set(group) for group in groups[1:]])
        return tuple(sorted(allowed))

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

    def query_hash(self) -> str:
        return hashlib.sha256(
            json.dumps(self.normalized(), ensure_ascii=False, sort_keys=True).encode()
        ).hexdigest()[:16]

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> SearchRequest:
        """严格解析：未知键、错误类型、未知枚举值都抛 ``ValueError``，不静默忽略。"""
        if not isinstance(payload, Mapping):
            raise ValueError("search request 必须是对象")
        allowed_top = {
            "query",
            "granularity",
            "modalities",
            "content_sources",
            "match",
            "filters",
            "condition_scope",
            "limit",
            "continuation",
            "as_of_date",
            "timezone",
        }
        unknown = sorted(set(payload) - allowed_top)
        if unknown:
            raise ValueError("unknown_request_keys:" + ",".join(unknown))
        filters_payload = payload.get("filters") or {}
        if not isinstance(filters_payload, Mapping):
            raise ValueError("filters 必须是对象")
        allowed_filters = {
            "time",
            "time_start",
            "time_end",
            "time_role",
            "time_strict",
            "place",
            "place_strict",
            "scene",
            "person_ids",
            "person_names",
            "media_types",
            "fields",
        }
        unknown_filters = sorted(set(filters_payload) - allowed_filters)
        if unknown_filters:
            raise ValueError("unknown_filter_keys:" + ",".join(unknown_filters))
        filters = SearchFilters(
            time=_request_text(filters_payload.get("time")),
            time_start=_request_text(filters_payload.get("time_start")),
            time_end=_request_text(filters_payload.get("time_end")),
            time_role=_request_text(filters_payload.get("time_role")) or "capture",
            time_strict=_request_bool(filters_payload.get("time_strict", True), "filters.time_strict"),
            place=_request_text(filters_payload.get("place")),
            place_strict=_request_bool(filters_payload.get("place_strict", True), "filters.place_strict"),
            scene=_request_text(filters_payload.get("scene")),
            person_ids=_request_list(filters_payload.get("person_ids"), "filters.person_ids"),
            person_names=_request_list(filters_payload.get("person_names"), "filters.person_names"),
            media_types=_request_list(filters_payload.get("media_types"), "filters.media_types"),
            fields=_request_list(filters_payload.get("fields"), "filters.fields"),
        )
        try:
            granularity = SearchGranularity(_request_text(payload.get("granularity")) or "event")
            match = MatchMode(_request_text(payload.get("match")) or "semantic")
            scope = ConditionScope(_request_text(payload.get("condition_scope")) or "same_asset")
        except ValueError as error:
            raise ValueError(f"unknown_enum_value:{error}") from error
        limit = payload.get("limit")
        if limit is None or limit == "":
            limit_value = DEFAULT_LIMIT
        else:
            if type(limit) is not int:
                raise ValueError("limit 必须是整数")
            limit_value = limit
        return cls(
            query=_request_text(payload.get("query")),
            granularity=granularity,
            modalities=_request_list(payload.get("modalities"), "modalities"),
            content_sources=_request_list(payload.get("content_sources"), "content_sources"),
            match=match,
            filters=filters,
            condition_scope=scope,
            limit=limit_value,
            continuation=_request_text(payload.get("continuation")),
            as_of_date=_request_text(payload.get("as_of_date")),
            timezone=_request_text(payload.get("timezone")),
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
    #: 不透明续页令牌（``encode_continuation``）。绑定查询指纹，坏/过期令牌明确拒绝。
    continuation: str = ""
    coverage: Mapping[str, object] = field(default_factory=dict)
    protocol_version: str = SEARCH_PROTOCOL_VERSION

    @property
    def complete(self) -> bool:
        return bool(self.channels) and all(
            item.status is ChannelStatus.OK for item in self.channels
        )


def merge_unsupported(problems: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(item for item in problems if item))


def _request_text(value: object) -> str:
    if value is None:
        return ""
    if not isinstance(value, (str, int, float)):
        raise ValueError("参数必须是字符串")
    return str(value).strip()


def _request_bool(value: object, name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"{name} 必须是布尔值")


def _request_list(value: object, name: str) -> tuple[str, ...]:
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        return (value.strip(),) if value.strip() else ()
    if isinstance(value, (list, tuple)):
        if any(not isinstance(item, (str, int, float)) for item in value):
            raise ValueError(f"{name} 必须是字符串数组")
        return tuple(str(item).strip() for item in value if str(item).strip())
    raise ValueError(f"{name} 必须是字符串数组")


# ---- 不透明续页令牌 --------------------------------------------------------------
#
# 旧实现把 ``{"offset": ...}`` 字典存进 SearchResult，再 ``str(dict)`` 传给下一页，
# 解析失败就静默回 0——同一页可以反复出现。令牌必须绑定查询指纹与候选池，
# 过期/坏令牌明确拒绝，不能悄悄回首页。

CONTINUATION_VERSION = "c1"


def encode_continuation(*, offset: int, query_hash: str, candidate_pool: int | None) -> str:
    payload = {
        "v": CONTINUATION_VERSION,
        "o": max(0, int(offset)),
        "q": query_hash,
        "n": int(candidate_pool) if candidate_pool is not None else None,
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode_continuation(
    token: str, *, query_hash: str
) -> tuple[int, int | None]:
    """→ ``(offset, candidate_pool)``。空令牌是首页；坏/过期令牌抛 ``ValueError``。"""
    text = str(token or "").strip()
    if not text:
        return 0, None
    try:
        padded = text + "=" * (-len(text) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode()).decode())
    except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError("stale_continuation:令牌无法解析") from error
    if not isinstance(payload, Mapping) or payload.get("v") != CONTINUATION_VERSION:
        raise ValueError("stale_continuation:令牌版本不匹配")
    if str(payload.get("q") or "") != query_hash:
        raise ValueError("stale_continuation:令牌属于另一组查询条件")
    offset = payload.get("o")
    pool = payload.get("n")
    if type(offset) is not int or offset < 0:
        raise ValueError("stale_continuation:偏移非法")
    if pool is not None and type(pool) is not int:
        raise ValueError("stale_continuation:候选池非法")
    if pool is not None and offset > pool:
        raise ValueError("stale_continuation:偏移超出候选池")
    return offset, pool
