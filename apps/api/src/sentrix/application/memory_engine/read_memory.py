"""按引用读取事件/资产：Agent 的 ``read_memory`` 用例。

引用先由结果集/调用方解析成 ``MemoryObjectRef``，这里只做当前权威投影：

- 事件返回 active 文档正文、成员、人物、时地与覆盖；快照过期时给出 stale 原因，
  但仍返回逐条核对过成员与 revision 的有效条目。
- 资产返回当前有效观察的完整字段、人物出现、时地、关联事件引用。
- 关联读取只给引用与已有摘要，默认不展开两层正文；用户或 Agent 明确要求时再读。

不重新做语义检索，不调用模型，不写回记忆。
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from sentrix.application.memories.read_memory_view import (
    ReadMemoryViews,
    VideoAssetView,
    VideoFrameView,
    VideoGroupView,
    VideoSceneView,
)
from sentrix.domain.assistant.tools import SOURCE_TEXT_PAGE_CHARS
from sentrix.domain.media.memory_refs import (
    IMAGE_EVENT_DOCUMENT,
    VIDEO_ASSET,
    VIDEO_GROUP,
    VIDEO_KEYFRAME,
    VIDEO_SCENE,
    MemoryObjectRef,
    ObjectKind,
)


@dataclass(frozen=True, slots=True)
class ReadMemoryRequest:
    object_kind: ObjectKind
    object_id: str
    scope_id: str
    relation: str = "self"
    fields: tuple[str, ...] = ()
    limit: int = 20
    continuation: object = ""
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


#: 构建产物会把没有语义的场景标题/摘要写成这两种占位；read 不能把它们当内容。
_SCENE_PLACEHOLDER = re.compile(r"^\s*视频场景\s*\d*\s*(?:[·:：\-–—].*)?$")


def _is_scene_placeholder(value: object) -> bool:
    text = str(value or "").strip()
    return bool(text) and bool(_SCENE_PLACEHOLDER.match(text))


def _first_line(value: object) -> str:
    for line in str(value or "").splitlines():
        text = line.strip()
        if text:
            return text
    return ""


def _observation_text(observation: object) -> str:
    if observation is None:
        return ""
    text = getattr(observation, "text", "")
    if text:
        return str(text)
    return str(
        getattr(observation, "detail_caption", "")
        or getattr(observation, "short_caption", "")
        or getattr(observation, "caption", "")
        or ""
    )


def video_observation_payload(observation: object) -> dict[str, object] | None:
    """关键帧观察与图片资产 read 的 observation 同构。"""
    if observation is None:
        return None
    return {
        "id": getattr(observation, "id", ""),
        "revision": int(getattr(observation, "revision", 0) or 0),
        "active_build_id": getattr(observation, "active_build_id", ""),
        "source_type": getattr(observation, "source_type", ""),
        "caption": getattr(observation, "caption", ""),
        "short_caption": getattr(observation, "short_caption", ""),
        "detail_caption": getattr(observation, "detail_caption", ""),
        "ocr_text": getattr(observation, "ocr_text", ""),
        "tags": list(getattr(observation, "tags", ()) or ()),
        "entities": list(getattr(observation, "entities", ()) or ()),
        "place": getattr(observation, "place", ""),
        "activity": getattr(observation, "activity", ""),
        "event_type": getattr(observation, "event_type", ""),
        "field_states": dict(getattr(observation, "field_states", {}) or {}),
    }


def video_content_item_payload(item: object) -> dict[str, object]:
    return {
        "text": getattr(item, "text", ""),
        "observation_id": getattr(item, "observation_id", ""),
        "asset_id": getattr(item, "asset_id", ""),
        "observation_revision": int(getattr(item, "observation_revision", 0) or 0),
        "evidence_refs": list(getattr(item, "evidence_refs", ()) or ()),
        "group_id": getattr(item, "group_id", ""),
        "source": getattr(item, "source", ""),
    }


def video_group_caption_payload(item: object) -> dict[str, object]:
    return {
        "group_id": getattr(item, "group_id", ""),
        "group_index": getattr(item, "group_index", None),
        "caption": getattr(item, "caption", ""),
        "short_caption": getattr(item, "short_caption", ""),
        "ocr_text": getattr(item, "ocr_text", ""),
        "first_frame_sec": getattr(item, "first_frame_sec", None),
        "last_frame_sec": getattr(item, "last_frame_sec", None),
    }


def video_occurrence_payload(item: object) -> dict[str, object]:
    return {
        "face_instance_id": getattr(item, "face_instance_id", ""),
        "person_id": getattr(item, "person_id", ""),
        "label": getattr(item, "label", ""),
        "name": getattr(item, "name", ""),
        "identity_state": getattr(item, "identity_state", ""),
        "description": getattr(item, "description", ""),
        "evidence_refs": list(getattr(item, "evidence_refs", ()) or ()),
    }


def video_time_payload(time: object) -> dict[str, object]:
    captured_at = getattr(time, "captured_at", None)
    relative_start = getattr(time, "relative_start_sec", None)
    relative_end = getattr(time, "relative_end_sec", None)
    payload: dict[str, object] = {
        "captured_at": _iso(captured_at),
        "recorded_at": _iso(getattr(time, "recorded_at", None)),
        "relative_start_sec": relative_start,
        "relative_end_sec": relative_end,
        "event_time_start": _iso(getattr(time, "event_time_start", None)),
        "event_time_end": _iso(getattr(time, "event_time_end", None)),
        "basis": getattr(time, "basis", "source_video_seconds"),
    }
    # 源视频拍摄时间 + 片段起止秒数；缺失任一端时只报相对秒数，不编造绝对时间。
    if captured_at is not None:
        if relative_start is not None:
            payload["absolute_start"] = (captured_at + timedelta(seconds=float(relative_start))).isoformat()
        if relative_end is not None:
            payload["absolute_end"] = (captured_at + timedelta(seconds=float(relative_end))).isoformat()
    return payload


def video_place_payload(place: object) -> dict[str, object]:
    if place is None:
        return {}
    resolved = str(getattr(place, "resolved_place", "") or "")
    captured = str(getattr(place, "captured_location", "") or "")
    scene = str(getattr(place, "scene_place", "") or "")
    return {
        "display_place": resolved or captured or scene,
        "captured_location": captured,
        "resolved_place": resolved,
        "scene_place": scene,
        "precision": getattr(place, "precision", "unknown"),
        "inherited_gps": getattr(place, "inherited_gps", False),
    }


def _video_place_text(place: object) -> str:
    return str(
        getattr(place, "resolved_place", "")
        or getattr(place, "captured_location", "")
        or getattr(place, "scene_place", "")
        or ""
    )


def _video_root_ref(video_id: str) -> dict[str, object]:
    return {
        "object_kind": "asset",
        "object_id": video_id,
        "source_kind": "video_asset",
        "root_asset_id": video_id,
    }


def _video_member_payload(frame: VideoFrameView, *, captured_at: str, place: str) -> dict[str, object]:
    return {
        "ref": frame.ref.as_dict(),
        "media_type": frame.media_type or "image",
        "captured_at": captured_at,
        "text": _observation_text(getattr(frame, "observation", None)),
        "place": place,
        "file_name": frame.file_name,
        "timestamp_sec": frame.timestamp_sec,
        "valid": frame.valid,
        "stale_reason": frame.stale_reason,
    }


def _video_coverage(view: VideoGroupView | VideoSceneView) -> dict[str, object]:
    frames = view.frames
    missing_description = sum(
        1 for frame in frames if not _observation_text(getattr(frame, "observation", None))
    )
    excluded = sum(1 for frame in frames if not frame.valid)
    pending_people = sum(1 for item in view.occurrences if not getattr(item, "name", ""))
    notes: list[str] = []
    if missing_description:
        notes.append(f"{missing_description} 个关键帧没有观察描述")
    if excluded:
        notes.append(f"{excluded} 个关键帧当前不可用")
    if pending_people:
        notes.append(f"{pending_people} 个人物出现尚未确认姓名")
    return {
        "included_members": len(frames),
        "excluded_members": excluded,
        "missing_description": missing_description,
        "missing_people": pending_people,
        "notes": notes,
    }


def _video_source_refs(view: VideoGroupView | VideoSceneView) -> list[dict[str, object]]:
    refs: list[dict[str, object]] = [_video_root_ref(view.video_id), view.ref.as_dict()]
    refs.extend(frame.ref.as_dict() for frame in view.frames)
    deduped: list[dict[str, object]] = []
    seen: set[tuple[str, str, str]] = set()
    for ref in refs:
        key = (
            str(ref.get("object_kind") or ""),
            str(ref.get("object_id") or ""),
            str(ref.get("source_kind") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(ref)
    return deduped


def build_video_event_payload(view: VideoGroupView | VideoSceneView) -> dict[str, object]:
    """视频片段（组/场景）与图片事件同构的事件读取载荷。

    summary/short 只来自组 caption/short_caption；场景标题/摘要里的
    ``视频场景 N`` / ``视频场景 · start~end`` 占位不会被当成内容返回。
    """
    is_group = isinstance(view, VideoGroupView)
    frames = view.frames
    if is_group:
        title = view.short_caption or _first_line(view.caption)
        summary = view.caption or view.short_caption
        short_summary = view.short_caption or _first_line(view.caption)
    else:
        captions = [
            item.caption or item.short_caption
            for item in view.group_captions
            if not _is_scene_placeholder(item.caption) and (item.caption or item.short_caption)
        ]
        title = "" if _is_scene_placeholder(view.title) else view.title
        if not title and view.group_captions:
            first = view.group_captions[0]
            title = first.short_caption or _first_line(first.caption)
        summary = "\n".join(captions)
        if not summary and not _is_scene_placeholder(view.summary):
            summary = view.summary
        short_summary = next((item.short_caption for item in view.group_captions if item.short_caption), "")
        if not short_summary:
            short_summary = _first_line(summary)
    captured_at = _iso(getattr(view.time, "captured_at", None))
    place_text = _video_place_text(view.place)
    payload: dict[str, object] = {
        "object_kind": "event",
        "source_kind": view.ref.resolved_source_kind,
        "ref": view.ref.as_dict(),
        "video_id": view.video_id,
        "native": dict(view.native),
        "section": "self",
        "title": title,
        "short_summary": short_summary,
        "summary": summary,
        "captured_at": captured_at,
        "members": [
            _video_member_payload(frame, captured_at=captured_at, place=place_text) for frame in frames
        ],
        "participants": [video_occurrence_payload(item) for item in view.occurrences],
        # 与图片事件的 people 同键；candidate 仍不会被当成已确认姓名。
        "people": [video_occurrence_payload(item) for item in view.occurrences],
        "coverage": _video_coverage(view),
        "content_items": [video_content_item_payload(item) for item in view.content_items],
        "source_refs": _video_source_refs(view),
        "frames": [video_frame_summary_payload(frame) for frame in frames],
        "segments": [_segment_payload(segment) for segment in view.segments],
        "segment_ids": list(view.segment_ids),
        "occurrences": [video_occurrence_payload(item) for item in view.occurrences],
        "time": video_time_payload(view.time),
        "place": video_place_payload(view.place),
        "stale_reason": view.stale_reason,
    }
    if is_group:
        payload.update(
            {
                "group_id": view.group_id,
                "group_index": view.group_index,
                "selection_group": view.selection_group,
                "status": view.status,
                "caption": view.caption,
                "short_caption": view.short_caption,
                "ocr_text": view.ocr_text,
                "tags": list(view.tags),
                "entities": list(view.entities),
                "first_frame_sec": view.first_frame_sec,
                "last_frame_sec": view.last_frame_sec,
                "signature": [list(item) if isinstance(item, Sequence) else item for item in view.signature],
                "scene_ids": list(view.scene_ids),
            }
        )
    else:
        payload.update(
            {
                "scene_id": view.scene_id,
                "scene_index": view.scene_index,
                "event_type": view.event_type,
                "group_ids": list(view.group_ids),
                "group_captions": [video_group_caption_payload(item) for item in view.group_captions],
            }
        )
    return payload


def video_frame_summary_payload(frame: VideoFrameView) -> dict[str, object]:
    """帧列表中的一行；与图片资产 read 共享 root/source/observation 字段。"""
    return {
        "ref": frame.ref.as_dict(),
        "frame_id": frame.frame_id,
        "video_id": frame.video_id,
        "root_asset_id": frame.video_id,
        "timestamp_sec": frame.timestamp_sec,
        "source_start_sec": frame.timestamp_sec,
        "source_end_sec": frame.timestamp_sec,
        "file_name": frame.file_name,
        "path": frame.path,
        "media_type": frame.media_type,
        "status": frame.status,
        "content_sha256": frame.content_sha256,
        "scene_ids": list(frame.scene_ids),
        "group_ids": list(frame.group_ids),
        "observation": video_observation_payload(getattr(frame, "observation", None)),
        "valid": frame.valid,
        "stale_reason": frame.stale_reason,
    }


def build_video_frame_payload(
    view: VideoFrameView, *, asset_view: VideoAssetView | None = None
) -> dict[str, object]:
    time = getattr(asset_view, "time", None)
    place = getattr(asset_view, "place", None)
    return {
        "object_kind": "asset",
        "source_kind": view.ref.resolved_source_kind,
        "ref": view.ref.as_dict(),
        "video_id": view.video_id,
        "root_asset_id": view.video_id,
        "root_ref": (asset_view.ref.as_dict() if asset_view is not None else _video_root_ref(view.video_id)),
        "frame_id": view.frame_id,
        "timestamp_sec": view.timestamp_sec,
        "source_timestamp_sec": view.timestamp_sec,
        "source_start_sec": view.timestamp_sec,
        "source_end_sec": view.timestamp_sec,
        "file_name": view.file_name,
        "path": view.path,
        "media_type": view.media_type,
        "status": view.status,
        "content_sha256": view.content_sha256,
        "valid": view.valid,
        "captured_at": _iso(getattr(time, "captured_at", None)) if time is not None else "",
        "captured_location": getattr(place, "captured_location", "") if place is not None else "",
        "place": video_place_payload(place),
        "observation": video_observation_payload(getattr(view, "observation", None)),
        "section": "self",
        "groups": [_video_group_ref(group_id, view.video_id) for group_id in view.group_ids],
        "scenes": [_video_scene_ref(scene_id) for scene_id in view.scene_ids],
        "occurrences": [video_occurrence_payload(item) for item in view.occurrences],
        "people": [video_occurrence_payload(item) for item in view.occurrences],
        "stale_reason": view.stale_reason,
    }


def build_video_asset_payload(view: VideoAssetView) -> dict[str, object]:
    return {
        "object_kind": "asset",
        "source_kind": view.ref.resolved_source_kind,
        "ref": view.ref.as_dict(),
        "video_id": view.video_id,
        "root_asset_id": view.video_id,
        "native": dict(view.native),
        "file_name": str(view.native.get("source_file") or ""),
        "path": str(view.native.get("source_path") or ""),
        "captured_at": _iso(view.time.captured_at),
        "captured_location": view.place.captured_location,
        "status": view.status,
        "audio_status": view.audio_status,
        "processing_version": view.processing_version,
        "section": "self",
        "groups": [
            {
                "ref": group.ref.as_dict(),
                "group_id": group.group_id,
                "group_index": group.group_index,
                "status": group.status,
                "caption": group.caption,
                "short_caption": group.short_caption,
                "first_frame_sec": group.first_frame_sec,
                "last_frame_sec": group.last_frame_sec,
                "frame_ids": [frame.frame_id for frame in group.frames],
                "segment_ids": list(group.segment_ids),
                "scene_ids": list(group.scene_ids),
            }
            for group in view.groups
        ],
        "frames": [video_frame_summary_payload(frame) for frame in view.frames],
        "segments": [_segment_payload(segment) for segment in view.segments],
        "section_counts": {
            "groups": len(view.groups),
            "frames": len(view.frames),
            "segments": len(view.segments),
        },
        "scene_ids": list(view.scene_ids),
        "occurrences": [video_occurrence_payload(item) for item in view.occurrences],
        "people": [video_occurrence_payload(item) for item in view.occurrences],
        "time": video_time_payload(view.time),
        "place": video_place_payload(view.place),
        "stale_reason": view.stale_reason,
    }


def _video_group_ref(group_id: str, video_id: str = "") -> dict[str, object]:
    root = video_id
    if ":group:" in group_id:
        root = group_id.rsplit(":group:", 1)[0]
    return {
        "object_kind": "event",
        "object_id": group_id,
        "source_kind": "video_group",
        "root_asset_id": root,
    }


def _video_scene_ref(scene_id: str) -> dict[str, object]:
    return {"object_kind": "event", "object_id": scene_id, "source_kind": "video_scene"}


def _segment_payload(segment: object) -> dict[str, object]:
    return {
        "segment_id": getattr(segment, "segment_id", ""),
        "video_id": getattr(segment, "video_id", ""),
        "audio_id": getattr(segment, "audio_id", ""),
        "start_sec": getattr(segment, "start_sec", 0.0),
        "end_sec": getattr(segment, "end_sec", 0.0),
        "source_start_sec": getattr(segment, "source_start_sec", 0.0),
        "video_start_sec": getattr(segment, "video_start_sec", 0.0),
        "video_end_sec": getattr(segment, "video_end_sec", 0.0),
        "text": getattr(segment, "text", ""),
        "speaker_label": getattr(segment, "speaker_label", ""),
        "locator": dict(getattr(segment, "locator", {})),
    }


class ReadMemory:
    def __init__(self, *, views: ReadMemoryViews) -> None:
        self._views = views

    def execute(self, request: ReadMemoryRequest) -> ReadMemoryResult:
        valid_relations = (
            {"self", "assets"} if request.object_kind is ObjectKind.EVENT else {"self", "events"}
        )
        if request.relation not in valid_relations:
            return ReadMemoryResult(ok=False, reason=f"unsupported_relation:{request.relation}")
        try:
            if request.object_kind is ObjectKind.EVENT:
                kind = self._event_source_kind(request)
                if kind == VIDEO_GROUP:
                    return self._video_group(request)
                if kind == VIDEO_SCENE:
                    return self._video_scene(request)
                return self._event(request)
            kind = self._asset_source_kind(request)
            if kind == VIDEO_ASSET:
                return self._video_asset(request)
            if kind == VIDEO_KEYFRAME:
                return self._video_frame(request)
            return self._asset(request)
        except UnknownFields as error:
            return ReadMemoryResult(ok=False, reason=str(error))

    def _event_source_kind(self, request: ReadMemoryRequest) -> str:
        ref = request.handle_ref
        declared = ref.resolved_source_kind if ref is not None and ref.object_kind is ObjectKind.EVENT else ""
        if declared in {VIDEO_GROUP, VIDEO_SCENE}:
            return declared
        # 历史/错误引用可能把 video_scene 事件标成 image_event_document；以当前权威
        # 来源复核，不能因为 ref 自带 source_kind 就把它当图片事件文档读取。
        resolver = getattr(self._views, "event_source_kind", None)
        actual = resolver(request.object_id) if resolver is not None else declared
        if declared == "" and actual in {VIDEO_GROUP, VIDEO_SCENE, IMAGE_EVENT_DOCUMENT}:
            return actual
        if declared == IMAGE_EVENT_DOCUMENT and actual in {VIDEO_GROUP, VIDEO_SCENE}:
            return actual
        return declared or actual or IMAGE_EVENT_DOCUMENT

    def _asset_source_kind(self, request: ReadMemoryRequest) -> str:
        ref = request.handle_ref
        if ref is not None and ref.object_kind is ObjectKind.ASSET:
            return ref.resolved_source_kind
        return self._views.asset_source_kind(request.object_id)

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
            window_info = self._window(
                request, view.ref, view.stamp.content_generation, "members", len(view.members)
            )
            if window_info is None:
                return ReadMemoryResult(ok=False, reason="continuation_stale")
            offset, window = window_info
            selected = view.members[offset : offset + request.limit]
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
                            for member in selected
                        ],
                        "total_members": len(view.members),
                        "stale_reason": view.stale_reason,
                    },
                    request.fields,
                ),
                continuation=self._next_continuation(
                    view.ref,
                    view.stamp.content_generation,
                    "members",
                    offset + len(selected),
                    len(view.members),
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
            window_info = self._window(
                request, view.ref, view.stamp.content_generation, "events", len(view.event_refs)
            )
            if window_info is None:
                return ReadMemoryResult(ok=False, reason="continuation_stale")
            offset, window = window_info
            selected = view.event_refs[offset : offset + request.limit]
            events = []
            for ref in selected:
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
                continuation=self._next_continuation(
                    view.ref,
                    view.stamp.content_generation,
                    "events",
                    offset + len(selected),
                    len(view.event_refs),
                ),
            )
        if view.media_type == "text":
            if (
                request.handle_ref
                and request.handle_ref.read_fingerprint
                and (request.handle_ref.read_fingerprint != view.ref.read_fingerprint)
            ):
                return ReadMemoryResult(ok=False, reason="source_text_changed")
            original = view.selected.source_text if view.selected else ""
            if not original:
                return ReadMemoryResult(ok=False, reason="source_text_unavailable")
            window = self._window(
                request, view.ref, view.stamp.content_generation, "source_text", len(original)
            )
            if window is None or window[0] >= len(original):
                return ReadMemoryResult(ok=False, reason="continuation_stale")
            start = window[0]
            end = min(len(original), start + SOURCE_TEXT_PAGE_CHARS)
            payload = {
                "ref": view.ref.as_dict(),
                "object_kind": "asset",
                "media_type": "text",
                "file_name": view.file_name,
                "external_source_id": view.external_source_id,
                "document_type": view.source_metadata.document_type or "document",
                "title": view.source_metadata.title,
                "captured_at": _iso(view.captured_at),
                "offset": start,
                "end_offset": end,
                "total_chars": len(original),
                "text": original[start:end],
            }
            selected = dict(_selected(payload, request.fields))
            if "text" in selected:
                selected.update(
                    offset=start,
                    end_offset=end,
                    external_source_id=view.external_source_id,
                    media_type="text",
                )
            return ReadMemoryResult(
                ok=True,
                ref=view.ref,
                payload=selected,
                continuation=self._next_continuation(
                    view.ref, view.stamp.content_generation, "source_text", end, len(original)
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

    # ---- 视频读取 -------------------------------------------------------

    def _video_group(self, request: ReadMemoryRequest) -> ReadMemoryResult:
        view = self._views.video_group(request.object_id, scope_id=request.scope_id)
        if view is None:
            return ReadMemoryResult(ok=False, reason="video_group_missing_or_cross_scope")
        return self._video_event(request, view)

    def _video_scene(self, request: ReadMemoryRequest) -> ReadMemoryResult:
        view = self._views.video_scene(request.object_id, scope_id=request.scope_id)
        if view is None:
            return ReadMemoryResult(ok=False, reason="video_scene_missing_or_cross_scope")
        return self._video_event(request, view)

    def _video_event(
        self, request: ReadMemoryRequest, view: VideoGroupView | VideoSceneView
    ) -> ReadMemoryResult:
        if request.relation == "assets":
            items = self._video_event_assets(view, request.scope_id)
            window_info = self._window(
                request, view.ref, self._content_generation(request.scope_id), "assets", len(items)
            )
            if window_info is None:
                return ReadMemoryResult(ok=False, reason="continuation_stale")
            offset, _ = window_info
            selected = items[offset : offset + request.limit]
            return ReadMemoryResult(
                ok=True,
                ref=view.ref,
                payload=_selected(
                    {
                        "object_kind": "event",
                        "source_kind": view.ref.resolved_source_kind,
                        "video_id": view.video_id,
                        "section": "assets",
                        "assets": selected,
                        "total_assets": len(items),
                        "stale_reason": view.stale_reason,
                    },
                    request.fields,
                ),
                continuation=self._next_continuation(
                    view.ref,
                    self._content_generation(request.scope_id),
                    "assets",
                    offset + len(selected),
                    len(items),
                ),
            )
        return ReadMemoryResult(
            ok=True,
            ref=view.ref,
            payload=_selected(self._video_event_payload(view, request.scope_id), request.fields),
        )

    def _video_event_assets(
        self, view: VideoGroupView | VideoSceneView, scope_id: str
    ) -> list[dict[str, object]]:
        items: list[dict[str, object]] = []
        asset_view = self._views.video_asset(view.video_id, scope_id=scope_id)
        if asset_view is not None:
            items.append(
                {
                    "role": "source_video",
                    "ref": asset_view.ref.as_dict(),
                    "media_type": "video",
                    "file_name": str(asset_view.native.get("source_file") or ""),
                    "captured_at": _iso(asset_view.time.captured_at),
                    "root_asset_id": view.video_id,
                    "timestamp_sec": None,
                }
            )
        for frame in view.frames:
            items.append(
                {
                    "role": "evidence_frame",
                    "ref": frame.ref.as_dict(),
                    "media_type": frame.media_type,
                    "file_name": frame.file_name,
                    "path": frame.path,
                    "captured_at": _iso(view.time.captured_at),
                    "root_asset_id": view.video_id,
                    "timestamp_sec": frame.timestamp_sec,
                    "source_start_sec": frame.timestamp_sec,
                    "source_end_sec": frame.timestamp_sec,
                    "observation": video_observation_payload(getattr(frame, "observation", None)),
                    "scene_ids": list(frame.scene_ids),
                    "group_ids": list(frame.group_ids),
                    "valid": frame.valid,
                    "stale_reason": frame.stale_reason,
                }
            )
        return items

    def _video_event_payload(self, view: VideoGroupView | VideoSceneView, scope_id: str) -> dict[str, object]:
        return build_video_event_payload(view)

    def _video_asset(self, request: ReadMemoryRequest) -> ReadMemoryResult:
        view = self._views.video_asset(request.object_id, scope_id=request.scope_id)
        if view is None:
            return ReadMemoryResult(ok=False, reason="video_asset_missing_or_cross_scope")
        if request.relation == "events":
            items = self._video_asset_events(view, request.scope_id)
            window_info = self._window(
                request, view.ref, self._content_generation(request.scope_id), "events", len(items)
            )
            if window_info is None:
                return ReadMemoryResult(ok=False, reason="continuation_stale")
            offset, _ = window_info
            selected = items[offset : offset + request.limit]
            return ReadMemoryResult(
                ok=True,
                ref=view.ref,
                payload=_selected(
                    {
                        "object_kind": "asset",
                        "source_kind": view.ref.resolved_source_kind,
                        "video_id": view.video_id,
                        "section": "events",
                        "events": selected,
                        "total_events": len(items),
                        "stale_reason": view.stale_reason,
                    },
                    request.fields,
                ),
                continuation=self._next_continuation(
                    view.ref,
                    self._content_generation(request.scope_id),
                    "events",
                    offset + len(selected),
                    len(items),
                ),
            )
        payload = build_video_asset_payload(view)
        return ReadMemoryResult(ok=True, ref=view.ref, payload=_selected(payload, request.fields))

    def _video_asset_events(self, view: VideoAssetView, scope_id: str) -> list[dict[str, object]]:
        items: list[dict[str, object]] = []
        for group in view.groups:
            items.append(
                {
                    "role": "video_group",
                    "ref": group.ref.as_dict(),
                    "title": group.short_caption or group.caption,
                    "summary": group.caption,
                    "stale_reason": group.stale_reason,
                }
            )
        for scene_id in view.scene_ids:
            scene = self._views.video_scene(scene_id, scope_id=scope_id)
            if scene is None:
                continue
            items.append(
                {
                    "role": "video_scene",
                    "ref": scene.ref.as_dict(),
                    "title": scene.title,
                    "summary": scene.summary,
                    "stale_reason": scene.stale_reason,
                }
            )
        return items

    def _video_frame(self, request: ReadMemoryRequest) -> ReadMemoryResult:
        view = self._views.video_frame(request.object_id, scope_id=request.scope_id)
        if view is None:
            return ReadMemoryResult(ok=False, reason="video_frame_missing_or_cross_scope")
        if request.relation == "events":
            items = self._video_frame_events(view, request.scope_id)
            window_info = self._window(
                request, view.ref, self._content_generation(request.scope_id), "events", len(items)
            )
            if window_info is None:
                return ReadMemoryResult(ok=False, reason="continuation_stale")
            offset, _ = window_info
            selected = items[offset : offset + request.limit]
            return ReadMemoryResult(
                ok=True,
                ref=view.ref,
                payload=_selected(
                    {
                        "object_kind": "asset",
                        "source_kind": view.ref.resolved_source_kind,
                        "section": "events",
                        "events": selected,
                        "total_events": len(items),
                        "stale_reason": view.stale_reason,
                    },
                    request.fields,
                ),
                continuation=self._next_continuation(
                    view.ref,
                    self._content_generation(request.scope_id),
                    "events",
                    offset + len(selected),
                    len(items),
                ),
            )
        asset_view = self._views.video_asset(view.video_id, scope_id=request.scope_id)
        payload = build_video_frame_payload(view, asset_view=asset_view)
        return ReadMemoryResult(ok=True, ref=view.ref, payload=_selected(payload, request.fields))

    def _video_frame_events(self, view: VideoFrameView, scope_id: str) -> list[dict[str, object]]:
        items: list[dict[str, object]] = []
        for group_id in view.group_ids:
            group = self._views.video_group(group_id, scope_id=scope_id, video_id=view.video_id)
            items.append(
                {
                    "role": "video_group",
                    "ref": group.ref.as_dict() if group is not None else self._groups_ref(group_id),
                    "title": group.short_caption or group.caption if group is not None else "",
                    "summary": group.caption if group is not None else "",
                    "stale_reason": group.stale_reason if group is not None else "group_missing",
                }
            )
        for scene_id in view.scene_ids:
            scene = self._views.video_scene(scene_id, scope_id=scope_id)
            items.append(
                {
                    "role": "video_scene",
                    "ref": scene.ref.as_dict() if scene is not None else self._scene_ref(scene_id),
                    "title": scene.title if scene is not None else "",
                    "summary": scene.summary if scene is not None else "",
                    "stale_reason": scene.stale_reason if scene is not None else "scene_missing",
                }
            )
        return items

    @staticmethod
    def _groups_ref(group_id: str) -> dict[str, object]:
        return _video_group_ref(group_id)

    @staticmethod
    def _scene_ref(scene_id: str) -> dict[str, object]:
        return _video_scene_ref(scene_id)

    # ---- 续页 -----------------------------------------------------------

    def _content_generation(self, scope_id: str) -> int:
        try:
            return int(self._views.stamp(scope_id).content_generation or 0)
        except Exception:  # noqa: BLE001 - 读不到代际时退化为按对象指纹校验
            return 0

    @staticmethod
    def _parse_continuation(value: object) -> dict[str, object]:
        if value in (None, ""):
            return {}
        if isinstance(value, Mapping):
            return dict(value)
        text = str(value).strip()
        if not text:
            return {}
        if text.startswith("{"):
            for parser in (json.loads, ast.literal_eval):
                try:
                    parsed = parser(text)
                except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
                    continue
                if isinstance(parsed, Mapping):
                    return dict(parsed)
            return {}
        try:
            return {"offset": int(text)}
        except ValueError:
            return {}

    def _window(
        self,
        request: ReadMemoryRequest,
        ref: MemoryObjectRef,
        content_generation: int,
        section: str,
        total: int,
    ) -> tuple[int, tuple[object, ...]] | None:
        data = self._parse_continuation(request.continuation)
        if not data:
            return 0, ()
        # 历史续页只有 offset；新令牌才带 section/scope/指纹。
        if data.get("section") and str(data["section"]) != section:
            return None
        if data.get("object_kind") and str(data["object_kind"]) != ref.object_kind.value:
            return None
        if data.get("object_id") and str(data["object_id"]) != ref.object_id:
            return None
        if data.get("scope_id") and str(data["scope_id"]) != ref.scope_id:
            return None
        expected = str(data.get("read_fingerprint") or "")
        current = ref.read_fingerprint or ref.authority_fingerprint
        if expected and current and expected != current:
            return None
        generation = data.get("content_generation")
        if generation not in (None, "") and int(generation) != int(content_generation):
            return None
        try:
            offset = int(data.get("offset") or 0)
        except (TypeError, ValueError):
            return None
        if offset < 0 or offset > total:
            return None
        return offset, ()

    def _next_continuation(
        self,
        ref: MemoryObjectRef,
        content_generation: int,
        section: str,
        offset: int,
        total: int,
    ) -> Mapping[str, object]:
        if offset >= total:
            return {}
        data: dict[str, object] = {
            "offset": offset,
            "scope_id": ref.scope_id,
            "object_kind": ref.object_kind.value,
            "object_id": ref.object_id,
            "section": section,
            "read_fingerprint": ref.read_fingerprint or ref.authority_fingerprint,
            "content_generation": int(content_generation),
        }
        data["token"] = json.dumps(data, ensure_ascii=False, sort_keys=True)
        return data
