"""按引用读取事件/资产：Agent 的 ``read_memory`` 用例。

引用先由结果集/调用方解析成 ``MemoryObjectRef``，这里只做当前权威投影：

- 事件返回 active 文档正文、成员、人物、时地与覆盖；快照过期时给出 stale 原因，
  但仍返回逐条核对过成员与 revision 的有效条目。
- 资产返回当前有效观察的完整字段、人物出现、时地、关联事件引用。
- 关联读取只给引用与已有摘要，默认不展开两层正文；用户或 Agent 明确要求时再读。

不重新做语义检索，不调用模型，不写回记忆。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from sentrix.application.memories.read_memory_view import ReadMemoryViews
from sentrix.domain.media.memory_refs import MemoryObjectRef, ObjectKind


@dataclass(frozen=True, slots=True)
class ReadMemoryRequest:
    object_kind: ObjectKind
    object_id: str
    scope_id: str
    relation: str = "self"
    fields: tuple[str, ...] = ()
    limit: int = 20
    continuation: str = ""
    handle_ref: MemoryObjectRef | None = None


@dataclass(frozen=True, slots=True)
class ReadMemoryResult:
    ok: bool
    payload: Mapping[str, object] = field(default_factory=dict)
    reason: str = ""
    continuation: Mapping[str, object] = field(default_factory=dict)
    ref: MemoryObjectRef | None = None


def _iso(value: datetime | None) -> str:
    return value.isoformat() if value is not None else ""


class UnknownFields(ValueError):
    def __init__(self, fields: Sequence[str]) -> None:
        super().__init__("unknown_fields:" + ",".join(fields))
        self.fields = tuple(fields)


def _selected(payload: Mapping[str, object], fields: Sequence[str]) -> Mapping[str, object]:
    if not fields:
        return payload
    unknown = sorted(set(fields) - set(payload))
    if unknown:
        # 旧实现按交集投影，拼错字段名会静默返回空对象；调用方无法区分
        # 「字段确实是空」与「字段名不存在」。
        raise UnknownFields(unknown)
    return {key: value for key, value in payload.items() if key in fields}


class ReadMemory:
    def __init__(self, *, views: ReadMemoryViews) -> None:
        self._views = views

    def execute(self, request: ReadMemoryRequest) -> ReadMemoryResult:
        valid_relations = (
            {"self", "assets"}
            if request.object_kind is ObjectKind.EVENT
            else {"self", "events"}
        )
        if request.relation not in valid_relations:
            return ReadMemoryResult(ok=False, reason=f"unsupported_relation:{request.relation}")
        try:
            if request.object_kind is ObjectKind.EVENT:
                return self._event(request)
            return self._asset(request)
        except UnknownFields as error:
            return ReadMemoryResult(ok=False, reason=str(error))

    def _event(self, request: ReadMemoryRequest) -> ReadMemoryResult:
        view = self._views.event(request.object_id, scope_id=request.scope_id)
        if view is None or view.stale_reason in {
            "event_missing_or_cross_scope",
            "redirect_cycle",
            "redirect_limit",
        }:
            # 空壳视图不是「读取成功但字段为空」；它必须作为 missing 返回。
            return ReadMemoryResult(
                ok=False, reason=view.stale_reason if view is not None else "event_missing_or_cross_scope"
            )
        if request.relation == "assets":
            offset = self._offset(request.continuation)
            window = view.members[offset : offset + request.limit]
            return ReadMemoryResult(
                ok=True,
                ref=view.ref,
                payload=_selected(
                    {
                        "object_kind": "event",
                        "title": view.title,
                        "members": [
                            {
                                "ref": member.ref.as_dict(),
                                "media_type": member.media_type,
                                "captured_at": _iso(member.captured_at),
                                "text": member.text,
                                "place": member.place,
                                "file_name": member.file_name,
                            }
                            for member in window
                        ],
                        "total_members": len(view.members),
                        "stale_reason": view.stale_reason,
                    },
                    request.fields,
                ),
                continuation=(
                    {}
                    if offset + len(window) >= len(view.members)
                    else {"offset": offset + len(window)}
                ),
            )
        payload = {
            "object_kind": "event",
            "ref": view.ref.as_dict(),
            "view": view.stamp.as_dict(),
            "title": view.title,
            "event_type": view.event_type,
            "summary": view.summary,
            "short_summary": view.short_summary,
            "summary_source": view.summary_source,
            "summary_state": view.summary_state,
            "summary_usable": view.summary_usable,
            "stale_reason": view.stale_reason,
            "redirect_chain": list(view.redirect_chain),
            "content_items": [
                {
                    "text": item.text,
                    "observation_id": item.observation_id,
                    "asset_id": item.asset_id,
                    "observation_revision": item.observation_revision,
                    "evidence_refs": list(item.evidence_refs),
                }
                for item in view.content_items
            ],
            "members": [
                {
                    "ref": member.ref.as_dict(),
                    "media_type": member.media_type,
                    "captured_at": _iso(member.captured_at),
                    "text": member.text,
                    "place": member.place,
                    "file_name": member.file_name,
                }
                for member in view.members
            ],
            "people": [
                {
                    "person_id": person.person_id,
                    "label": person.label,
                    "name": person.name,
                    "identity_states": list(person.identity_states),
                    "descriptions": list(person.descriptions),
                    "occurrence_count": person.occurrence_count,
                    "pending": person.pending,
                    "source": person.source,
                }
                for person in view.people
            ],
            "time": {
                "capture_start": _iso(view.time.capture_start),
                "capture_end": _iso(view.time.capture_end),
                "precision": view.time.precision,
                "timezone_state": view.time.timezone_state,
                "comparable": view.time.comparable,
                "occurrence_time": _iso(view.time.occurrence_time),
                "occurrence_time_state": view.time.occurrence_time_state,
                "display_time": view.time.display_time,
            },
            "place": {
                "display_place": view.place.display_place,
                "physical_locations": list(view.place.physical_locations),
                "scene": list(view.place.scene),
                "admin_district": view.place.admin_district,
                "conflict": view.place.conflict,
            },
            "coverage": {
                "included_members": view.coverage.included_members,
                "excluded_members": view.coverage.excluded_members,
                "missing_description": view.coverage.missing_description,
                "missing_people": view.coverage.missing_people,
                "notes": list(view.coverage.notes),
            },
            "dependencies": dict(view.dependencies),
            "evidence_refs": list(view.evidence_refs),
        }
        return ReadMemoryResult(ok=True, ref=view.ref, payload=_selected(payload, request.fields))

    def _asset(self, request: ReadMemoryRequest) -> ReadMemoryResult:
        view = self._views.asset(request.object_id, scope_id=request.scope_id)
        if view is None:
            return ReadMemoryResult(ok=False, reason="asset_missing_or_cross_scope")
        if request.relation == "events":
            offset = self._offset(request.continuation)
            window = view.event_refs[offset : offset + request.limit]
            events = []
            for ref in window:
                event_view = self._views.event(ref.object_id, scope_id=request.scope_id)
                events.append(
                    {
                        "ref": ref.as_dict(),
                        "title": event_view.title if event_view is not None else "",
                        "summary": event_view.short_summary if event_view is not None else "",
                        "stale_reason": (
                            event_view.stale_reason if event_view is not None else ref.stale_reason
                        ),
                    }
                )
            return ReadMemoryResult(
                ok=True,
                ref=view.ref,
                payload=_selected(
                    {
                        "object_kind": "asset",
                        "file_name": view.file_name,
                        "events": events,
                        "total_events": len(view.event_refs),
                    },
                    request.fields,
                ),
                continuation=(
                    {}
                    if offset + len(window) >= len(view.event_refs)
                    else {"offset": offset + len(window)}
                ),
            )
        observation = view.selected
        payload = {
            "object_kind": "asset",
            "ref": view.ref.as_dict(),
            "view": view.stamp.as_dict(),
            "file_name": view.file_name,
            "media_type": view.media_type,
            "captured_at": _iso(view.captured_at),
            "captured_location": view.captured_location,
            "size_bytes": view.size_bytes,
            "stale_reason": view.stale_reason,
            "observation": (
                {
                    "id": observation.id,
                    "revision": observation.revision,
                    "active_build_id": observation.active_build_id,
                    "source_type": observation.source_type,
                    "caption": observation.caption,
                    "short_caption": observation.short_caption,
                    "detail_caption": observation.detail_caption,
                    "ocr_text": observation.ocr_text,
                    "tags": list(observation.tags),
                    "entities": [item.name for item in observation.entities],
                    "place": observation.place,
                    "activity": observation.activity,
                    "event_type": observation.event_type,
                    "field_states": dict(observation.field_states),
                }
                if observation is not None
                else None
            ),
            "observation_refs": [
                {
                    "observation_id": item.id,
                    "revision": item.revision,
                    "active_build_id": item.active_build_id,
                    "has_semantics": item.has_semantics,
                }
                for item in view.observations
            ],
            "place": (
                {
                    "display_place": view.place.display(),
                    "precise_address": view.place.precise_address,
                    "province": view.place.admin.province,
                    "city": view.place.admin.city,
                    "district": view.place.admin.district,
                    "township": view.place.nearest.township,
                    "locality": view.place.nearest.locality,
                    "distance_m": view.place.nearest.distance_m,
                    "precision": str(view.place.precision),
                }
                if view.place is not None
                else None
            ),
            "people": [
                {
                    "face_instance_id": item.face_instance_id,
                    "person_id": item.person_id,
                    "label": item.label,
                    "name": item.name,
                    "identity_state": item.identity_state,
                    "description": item.description,
                    "evidence_refs": list(item.evidence_refs),
                }
                for item in view.occurrences
            ],
            "events": [ref.as_dict() for ref in view.event_refs],
        }
        return ReadMemoryResult(ok=True, ref=view.ref, payload=_selected(payload, request.fields))

    @staticmethod
    def _offset(value: str) -> int:
        try:
            return max(0, int(str(value or "0")))
        except ValueError:
            return 0
