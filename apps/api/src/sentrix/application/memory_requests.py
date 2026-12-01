"""Decode the established v1 spellings before calling a typed memory provider."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import cast

from sentrix.application.memory_api import (
    AggregateQuery,
    AggregateValue,
    EvidenceInput,
    EvidencePage,
    EvidenceRead,
    InspectInput,
    MemoryQueryAPI,
    MemoryReply,
    PersonProfile,
    PersonQuery,
    RejectedQuery,
    SearchMode,
    SearchQuery,
    SemanticPage,
    SemanticQuery,
)
from sentrix.domain.retrieval.fact_query import FactRejection, parse_fact_arguments
from sentrix.domain.retrieval.memory_search import (
    ConditionScope,
    MatchMode,
    SearchFilters,
    SearchGranularity,
    SearchRequest,
)

_TOP_LEVEL_KEYS = {
    "query",
    "granularity",
    "modalities",
    "content_sources",
    "match",
    "filters",
    "condition_scope",
    "limit",
    "continuation",
    # 结构化时间入口；统一交给编译器，不再按粒度粗化。
    "time_range",
    "date_range",
    "start_date",
    "end_date",
    "start_time",
    "end_time",
}
_FILTER_KEYS = {
    "time",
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


def _str_list(value: object, name: str) -> tuple[str, ...]:
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        return (value.strip(),) if value.strip() else ()
    if isinstance(value, (list, tuple)):
        if any(not isinstance(item, (str, int, float)) for item in value):
            raise ValueError(f"{name} 必须是字符串数组")
        return tuple(str(item).strip() for item in value if str(item).strip())
    raise ValueError(f"{name} 必须是字符串或字符串数组")


def _bool(value: object, default: bool, name: str) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    raise ValueError(f"{name} 必须是布尔值")


def _first_str(value: object) -> str:
    """模型偶尔把单值写成数组（object_handles / asset_ids）；取第一个作为引用。"""
    if isinstance(value, (list, tuple)):
        return str(value[0]).strip() if value else ""
    return str(value or "").strip()


def _limit(value: object, default: int = 20) -> int:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError("limit 必须是整数")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    raise ValueError("limit 必须是整数")


def _range_payload(arguments: Mapping[str, object]) -> tuple[str, str]:
    """``time_range`` / ``start_date`` 等 → ``(time_start, time_end)``。

    这里**只传递原始端点**，不做「同月扩月、同年扩年」的粗化——粗化会改变用户
    明确给出的区间，而结果看起来仍然正常。
    """
    raw = arguments.get("time_range") or arguments.get("date_range")
    start = _first_str(arguments.get("start_date") or arguments.get("start_time"))
    end = _first_str(arguments.get("end_date") or arguments.get("end_time"))
    if isinstance(raw, Mapping):
        start = start or _first_str(raw.get("start") or raw.get("from") or raw.get("begin"))
        end = end or _first_str(raw.get("end") or raw.get("to"))
    elif isinstance(raw, (list, tuple)) and len(raw) == 2:
        start = start or _first_str(raw[0])
        end = end or _first_str(raw[1])
    elif isinstance(raw, str) and raw.strip():
        # 字符串区间（``a 至 b`` / ``a/b``）由时间编译器拆，不在这里猜。
        if not start and not end:
            return raw.strip(), ""
        start = start or raw.strip()
    return start, end


def _search_request(arguments: Mapping[str, object], *, now: datetime) -> SearchRequest:
    unknown = sorted(set(arguments) - _TOP_LEVEL_KEYS - _FILTER_KEYS - {"filters"})
    if unknown:
        raise ValueError("unknown_request_keys:" + ",".join(unknown))
    raw_filters = arguments.get("filters") or {}
    if not isinstance(raw_filters, Mapping):
        raise ValueError("filters 必须是对象")
    unknown_filters = sorted(set(raw_filters) - _FILTER_KEYS)
    if unknown_filters:
        raise ValueError("unknown_filter_keys:" + ",".join(unknown_filters))
    filters_payload = dict(raw_filters)
    # 模型常把筛选条件平铺在顶层；同义字段归一到 filters 再校验。
    for key in _FILTER_KEYS:
        if key not in filters_payload and key in arguments:
            filters_payload[key] = arguments[key]

    time_start, time_end = _range_payload(arguments)
    if time_start:
        filters_payload["time_start"] = time_start
    if time_end:
        filters_payload["time_end"] = time_end

    filters = SearchFilters(
        time=str(filters_payload.get("time") or "").strip(),
        time_start=str(filters_payload.get("time_start") or "").strip(),
        time_end=str(filters_payload.get("time_end") or "").strip(),
        time_role=str(filters_payload.get("time_role") or "capture").strip(),
        time_strict=_bool(filters_payload.get("time_strict"), True, "filters.time_strict"),
        place=str(filters_payload.get("place") or "").strip(),
        place_strict=_bool(filters_payload.get("place_strict"), True, "filters.place_strict"),
        scene=str(filters_payload.get("scene") or "").strip(),
        person_ids=_str_list(filters_payload.get("person_ids"), "filters.person_ids"),
        person_names=_str_list(filters_payload.get("person_names"), "filters.person_names"),
        media_types=_str_list(filters_payload.get("media_types"), "filters.media_types"),
        fields=_str_list(filters_payload.get("fields"), "filters.fields"),
    )
    modalities = _str_list(arguments.get("modalities"), "modalities")
    default_level = "asset" if (modalities or filters.media_types) == ("text",) else "event"
    try:
        granularity = SearchGranularity(str(arguments.get("granularity") or default_level))
        match = MatchMode(str(arguments.get("match") or "semantic"))
        scope = ConditionScope(str(arguments.get("condition_scope") or "same_asset"))
    except ValueError as error:
        raise ValueError(f"unknown_enum_value:{error}") from error
    # 服务器/运行时用的 UTC 不是用户声明的查询时区。把 now.tzinfo 注入请求会让
    # 无时区的日历查询变成绝对时刻，而媒体 captured_at 多为当地墙上时间——那会把
    # 所有候选判成 unknown 后按硬条件删光。只有请求本身带 timezone 才按绝对边界。
    return SearchRequest(
        query=str(arguments.get("query") or "").strip(),
        granularity=granularity,
        modalities=modalities,
        content_sources=_str_list(arguments.get("content_sources"), "content_sources"),
        match=match,
        filters=filters,
        condition_scope=scope,
        limit=_limit(arguments.get("limit")),
        continuation=str(arguments.get("continuation") or "").strip(),
        as_of_date=now.date().isoformat(),
        timezone="",
    )


def parse_semantic(
    arguments: Mapping[str, object], now: datetime, targets: Sequence[str] = ()
) -> SemanticQuery:
    raw = dict(arguments)
    variants = raw.pop("queries", ())
    if (
        not isinstance(variants, (list, tuple))
        or len(variants) > 2
        or any(not isinstance(q, str) or not q.strip() for q in variants)
    ):
        raise ValueError("queries must contain at most two nonempty strings")
    return SemanticQuery(_search_request(raw, now=now), tuple(variants), tuple(targets))


def run_search(
    memory: MemoryQueryAPI,
    mode: SearchMode,
    arguments: Mapping[str, object],
    *,
    scope_id: str,
    now: datetime,
    targets: Sequence[str] = (),
    include_portrait: bool = False,
) -> MemoryReply[SemanticPage | PersonProfile | AggregateValue]:
    request: SearchQuery
    if mode == SearchMode.SEMANTIC:
        try:
            request = parse_semantic(arguments, now, targets)
        except ValueError as err:
            request = RejectedQuery(mode, "invalid_search_request", str(err))
    elif mode == SearchMode.ENTITY:
        request = PersonQuery(str(arguments.get("person") or "").strip(), include_portrait)
    elif mode == SearchMode.AGGREGATE:
        parsed = parse_fact_arguments(arguments)
        if isinstance(parsed, FactRejection):
            request = RejectedQuery(mode, parsed.reason, parsed.status)
        else:
            raw_filters = arguments.get("filters")
            requested = (
                {
                    str(k): str(v)
                    for k, v in raw_filters.items()
                    if k in {"time", "media", "person", "place"} and str(v or "").strip()
                }
                if isinstance(raw_filters, Mapping)
                else {}
            )
            request = AggregateQuery(parsed, requested)
    else:
        raise ValueError(f"Unknown memory search mode: {mode}")
    return memory.search(request, scope_id=scope_id, now=now)


def _reference(arguments: Mapping[str, object], *, published: bool) -> dict[str, object]:
    """Canonicalize accepted aliases; retain scoped versioned references for the store to verify."""
    raw_ref = arguments.get("ref") or arguments.get("object_ref")
    if published:
        if isinstance(raw_ref, Mapping):
            return {"ref": raw_ref}
        return {"ref_token": arguments.get("ref_token") or arguments.get("handle") or raw_ref}
    normalized = dict(arguments)
    for name in ("ref", "object_ref"):
        item = arguments.get(name)
        if isinstance(item, Mapping):
            normalized[name] = _first_str(item.get("object_id"))
            normalized["object_kind"] = normalized.get("object_kind") or item.get("object_kind") or ""
            break
    out = {}
    if isinstance(raw_ref, Mapping) and any(
        raw_ref.get(k) for k in ("authority_fingerprint", "read_fingerprint", "document_revision")
    ):
        out["ref"] = raw_ref
    for canonical, keys in (
        (
            "handle",
            (
                "handle",
                "ref_token",
                "ref",
                "object_ref",
                "object_refs",
                "object_handle",
                "object_handles",
                "handles",
            ),
        ),
        ("object_id", ("object_id", "object_ids", "asset_id", "asset_ids")),
        ("object_kind", ("object_kind", "object_type", "type")),
    ):
        value = next((normalized[k] for k in keys if normalized.get(k)), None)
        if value is not None:
            out[canonical] = _first_str(value)
    return out


def run_evidence(
    memory: MemoryQueryAPI,
    arguments: Mapping[str, object],
    *,
    scope_id: str,
    published: bool = False,
    source_text: bool = False,
) -> MemoryReply[EvidencePage]:
    if source_text:
        selection = {k: arguments[k] for k in ("result_set_id", "asset_handle", "offset") if k in arguments}
        request = EvidenceRead(cast(EvidenceInput, selection), "source_text")
    else:
        selection = _reference(arguments, published=published)
        selection.update(
            {k: arguments[k] for k in ("fields", "limit", "relation", "continuation") if k in arguments}
        )
        request = EvidenceRead(cast(EvidenceInput, selection), "published" if published else "turn")
    return memory.get_evidence(request, scope_id=scope_id)


def inspect_request(arguments: Mapping[str, object]) -> InspectInput:
    selection = _reference(arguments, published=False)
    selection["question"] = str(arguments.get("question") or arguments.get("query") or "").strip()
    return cast(InspectInput, selection)
