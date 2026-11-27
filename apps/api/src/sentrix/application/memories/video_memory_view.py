"""视频原生记忆的只读视图：source video / group / scene / frame / segment。

权威来源是 ``video_memory_records`` 的原生 JSON 与当前资产血缘：

- 组必须仍被当前 root（``record_id == video_id``）引用，旧组记录不能独立读取；
- 帧路径**只认当前 Asset.path**，JSON 里的 ``frame_path`` 只作为历史文本，不跨库读取；
- 帧的身份按 ``parent_asset_id + derived_kind + content_sha256`` 校验，并与组签名对照；
- 人物出现只来自真实帧资产上的 face occurrence，不把 speaker_label 或转写姓名当画面人物；
- 时地分角色返回：拍摄时间、事件记载时间、原片相对秒数、继承 GPS、真实地点、场景文本。

零模型调用、零写库。``read_native`` 实现 domain 的 ``NativeSourceReader`` 窄端口，
供 ``validate_native_source`` 校验视频组/帧的引用指纹。
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Protocol

from sentrix.domain.identity.identity_policy import occurrence_label, release_name
from sentrix.domain.identity.models import PersonOccurrenceRecord
from sentrix.domain.identity.ports import FaceRepository
from sentrix.domain.media.memory_refs import (
    VIDEO_ASSET,
    VIDEO_GROUP,
    VIDEO_KEYFRAME,
    VIDEO_SCENE,
    MemoryObjectRef,
    ObjectKind,
    fingerprint,
)
from sentrix.domain.media.models import Asset, MediaType
from sentrix.domain.media.ports import AssetRepository, ObservationRepository, VideoRepository
from sentrix.domain.media.scenes import KEYFRAME_DERIVED_KIND
from sentrix.domain.memories.events import EventRecord
from sentrix.domain.memories.ports import EventRepository
from sentrix.domain.places.ports import AssetPlaceRepository


class ScopeVersionLike(Protocol):
    content_generation: int
    index_generations: Mapping[str, int]


class ScopeVersionReader(Protocol):
    def get(self, scope_id: str) -> ScopeVersionLike: ...


@dataclass(frozen=True, slots=True)
class VideoOccurrenceView:
    face_instance_id: str
    person_id: str
    label: str
    name: str
    identity_state: str
    description: str
    evidence_refs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class VideoTimeView:
    captured_at: datetime | None
    recorded_at: datetime | None
    relative_start_sec: float | None
    relative_end_sec: float | None
    event_time_start: datetime | None = None
    event_time_end: datetime | None = None
    basis: str = "source_video_seconds"


@dataclass(frozen=True, slots=True)
class VideoPlaceView:
    captured_location: str = ""
    resolved_place: str = ""
    scene_place: str = ""
    precision: str = "unknown"
    inherited_gps: bool = False


@dataclass(frozen=True, slots=True)
class VideoSegmentView:
    segment_id: str
    video_id: str
    audio_id: str
    start_sec: float
    end_sec: float
    source_start_sec: float
    video_start_sec: float
    video_end_sec: float
    text: str
    speaker_label: str
    locator: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class VideoObservationView:
    """关键帧自己的观察结果；字段与图片资产 read 的 observation 对齐。"""

    id: str
    revision: int
    active_build_id: str
    source_type: str
    caption: str = ""
    short_caption: str = ""
    detail_caption: str = ""
    ocr_text: str = ""
    tags: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()
    place: str = ""
    activity: str = ""
    event_type: str = ""
    field_states: Mapping[str, str] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.detail_caption or self.short_caption or self.caption


@dataclass(frozen=True, slots=True)
class VideoContentItemView:
    """视频事件的内容条目：组 caption/OCR 或关键帧观察描述。

    ``asset_id``/``observation_id`` 为空表示来源是组级文本，而不是某张关键帧观察。
    """

    text: str
    observation_id: str = ""
    asset_id: str = ""
    observation_revision: int = 0
    evidence_refs: tuple[str, ...] = ()
    group_id: str = ""
    source: str = ""


@dataclass(frozen=True, slots=True)
class VideoGroupCaptionView:
    """场景按 group_ids 取到的组级文本，供场景 read 走组 caption 而不是占位摘要。"""

    group_id: str
    group_index: int | None
    caption: str
    short_caption: str
    ocr_text: str
    first_frame_sec: float | None
    last_frame_sec: float | None


@dataclass(frozen=True, slots=True)
class VideoFrameView:
    ref: MemoryObjectRef
    frame_id: str
    video_id: str
    timestamp_sec: float | None
    file_name: str
    path: str
    media_type: str
    status: str
    content_sha256: str
    source_frame_index: int | None
    scene_index: int | None
    scene_ids: tuple[str, ...]
    group_ids: tuple[str, ...]
    occurrences: tuple[VideoOccurrenceView, ...]
    observation: VideoObservationView | None = None
    valid: bool = True
    stale_reason: str = ""


@dataclass(frozen=True, slots=True)
class VideoGroupView:
    ref: MemoryObjectRef
    video_id: str
    group_id: str
    group_index: int | None
    selection_group: int | None
    status: str
    caption: str
    short_caption: str
    ocr_text: str
    tags: tuple[str, ...]
    entities: tuple[str, ...]
    first_frame_sec: float | None
    last_frame_sec: float | None
    signature: tuple[object, ...]
    frames: tuple[VideoFrameView, ...]
    scene_ids: tuple[str, ...]
    segment_ids: tuple[str, ...]
    segments: tuple[VideoSegmentView, ...]
    occurrences: tuple[VideoOccurrenceView, ...]
    native: Mapping[str, object]
    time: VideoTimeView
    place: VideoPlaceView
    read_fingerprint: str
    content_items: tuple[VideoContentItemView, ...] = ()
    stale_reason: str = ""


@dataclass(frozen=True, slots=True)
class VideoSceneView:
    ref: MemoryObjectRef
    video_id: str
    scene_id: str
    scene_index: int | None
    title: str
    summary: str
    event_type: str
    frames: tuple[VideoFrameView, ...]
    group_ids: tuple[str, ...]
    segment_ids: tuple[str, ...]
    segments: tuple[VideoSegmentView, ...]
    occurrences: tuple[VideoOccurrenceView, ...]
    native: Mapping[str, object]
    time: VideoTimeView
    place: VideoPlaceView
    read_fingerprint: str
    group_captions: tuple[VideoGroupCaptionView, ...] = ()
    content_items: tuple[VideoContentItemView, ...] = ()
    stale_reason: str = ""


@dataclass(frozen=True, slots=True)
class VideoAssetView:
    ref: MemoryObjectRef
    video_id: str
    native: Mapping[str, object]
    status: str
    audio_status: str
    processing_version: str
    groups: tuple[VideoGroupView, ...]
    frames: tuple[VideoFrameView, ...]
    segments: tuple[VideoSegmentView, ...]
    scene_ids: tuple[str, ...]
    occurrences: tuple[VideoOccurrenceView, ...]
    time: VideoTimeView
    place: VideoPlaceView
    read_fingerprint: str
    stale_reason: str = ""


def _float(value: object) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _int(value: object) -> int | None:
    try:
        return int(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _strings(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value.strip() else ()
    if isinstance(value, Sequence):
        return tuple(dict.fromkeys(str(item) for item in value if str(item).strip()))
    return ()


def _split_group_id(group_id: str) -> tuple[str, int | None]:
    if ":group:" not in group_id:
        return "", None
    video_id, suffix = group_id.rsplit(":group:", 1)
    return video_id, _int(suffix)


def _root_group_ids(root: Mapping[str, object]) -> tuple[str, ...]:
    ids: list[str] = []
    groups = root.get("groups")
    if isinstance(groups, Sequence):
        for group in groups:
            if isinstance(group, Mapping) and group.get("group_id"):
                ids.append(str(group["group_id"]))
    source_ids = root.get("source_group_ids")
    if isinstance(source_ids, Sequence):
        ids.extend(str(item) for item in source_ids if str(item))
    return tuple(dict.fromkeys(ids))


def _root_segments(root: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    segments = root.get("segments")
    if not isinstance(segments, Sequence):
        return ()
    return tuple(segment for segment in segments if isinstance(segment, Mapping))


class VideoMemoryViews:
    def __init__(
        self,
        *,
        assets: AssetRepository,
        video: VideoRepository,
        events: EventRepository,
        faces: FaceRepository,
        places: AssetPlaceRepository,
        versions: ScopeVersionReader | None = None,
        observations: ObservationRepository | None = None,
    ) -> None:
        self._assets = assets
        self._video = video
        self._events = events
        self._faces = faces
        self._places = places
        self._versions = versions
        # 关键帧观察和图片资产 read 走同一份权威观察；未装配时字段保持为空，
        # 不影响既有视频组/场景/帧的身份校验。
        self._observations = observations

    # ---- 校验与通用读取 -------------------------------------------------

    def _video_asset(self, video_id: str, scope_id: str) -> Asset | None:
        asset = self._assets.get(video_id)
        if asset is None or asset.media_type is not MediaType.VIDEO:
            return None
        if scope_id and asset.scope_id != scope_id:
            return None
        return asset

    def _frame_asset(self, frame_id: str, scope_id: str) -> Asset | None:
        asset = self._assets.get(frame_id)
        if asset is None or asset.media_type is not MediaType.IMAGE:
            return None
        if scope_id and asset.scope_id != scope_id:
            return None
        if not asset.parent_asset_id or asset.derived_kind != KEYFRAME_DERIVED_KIND:
            return None
        return asset

    def _scope(self, asset: Asset, scope_id: str) -> str:
        return scope_id or asset.scope_id

    def _occurrences(
        self, scope_id: str, asset_ids: Sequence[str]
    ) -> tuple[VideoOccurrenceView, ...]:
        seen: set[str] = set()
        views: list[VideoOccurrenceView] = []
        for asset_id in dict.fromkeys(asset_ids):
            for record in self._faces.list_occurrences(
                scope_id=scope_id, asset_id=asset_id, limit=200
            ):
                if record.face_instance_id in seen:
                    continue
                seen.add(record.face_instance_id)
                views.append(self._occurrence(record))
        return tuple(views)

    @staticmethod
    def _occurrence(record: PersonOccurrenceRecord) -> VideoOccurrenceView:
        return VideoOccurrenceView(
            face_instance_id=record.face_instance_id,
            person_id=record.person_id or "",
            label=occurrence_label(record),
            name=release_name(record.identity_state, record.display_label),
            identity_state=record.identity_state,
            description=record.description,
            evidence_refs=record.evidence_refs,
        )

    def _observation(self, frame_id: str) -> VideoObservationView | None:
        if not frame_id or self._observations is None:
            return None
        observations = list(self._observations.list_by_asset(frame_id))
        if not observations:
            return None
        active = [item for item in observations if item.active_build_id]
        selected = max(active or observations, key=lambda item: (item.revision, item.updated_at))
        return VideoObservationView(
            id=selected.id,
            revision=selected.revision,
            active_build_id=selected.active_build_id,
            source_type=selected.source_type,
            caption=selected.caption,
            short_caption=selected.short_caption,
            detail_caption=selected.detail_caption,
            ocr_text=selected.ocr_text,
            tags=tuple(selected.tags),
            entities=tuple(item.name for item in selected.entities),
            place=selected.place,
            activity=selected.activity,
            event_type=selected.event_type,
            field_states=dict(selected.field_states),
        )

    def _place(self, video: Asset, *, scene_place: str = "") -> VideoPlaceView:
        place = self._places.get(video.id)
        captured = video.captured_location.as_text() if video.captured_location else ""
        return VideoPlaceView(
            captured_location=captured,
            resolved_place=place.display() if place is not None else "",
            scene_place=scene_place,
            precision=str(place.precision) if place is not None else "unknown",
            inherited_gps=bool(captured),
        )

    def _segment(self, record: Mapping[str, object], video_id: str) -> VideoSegmentView:
        segment_id = str(record.get("segment_id") or "")
        audio_id = str(record.get("audio_id") or "")
        video_start = _float(record.get("video_start_sec"))
        video_end = _float(record.get("video_end_sec"))
        return VideoSegmentView(
            segment_id=segment_id,
            video_id=video_id,
            audio_id=audio_id,
            start_sec=_float(record.get("start_sec")) or 0.0,
            end_sec=_float(record.get("end_sec")) or 0.0,
            source_start_sec=_float(record.get("source_start_sec")) or 0.0,
            video_start_sec=video_start if video_start is not None else 0.0,
            video_end_sec=video_end if video_end is not None else 0.0,
            text=str(record.get("text") or ""),
            speaker_label=str(record.get("speaker_label") or ""),
            locator={
                "video_id": video_id,
                "audio_id": audio_id,
                "segment_id": segment_id,
                "timestamp_basis": "video_seconds",
                "video_start_sec": video_start,
                "video_end_sec": video_end,
            },
        )

    @staticmethod
    def _time(
        video: Asset,
        *,
        relative_start: float | None = None,
        relative_end: float | None = None,
        event_time_start: datetime | None = None,
        event_time_end: datetime | None = None,
    ) -> VideoTimeView:
        return VideoTimeView(
            captured_at=video.captured_at,
            recorded_at=video.created_at,
            relative_start_sec=relative_start,
            relative_end_sec=relative_end,
            event_time_start=event_time_start,
            event_time_end=event_time_end,
        )

    def _derived(self, video_id: str) -> dict[str, object]:
        return {item.id: item for item in self._video.list_derived(video_id)}

    def _scene_index_map(self, video_id: str) -> dict[int, str]:
        mapping: dict[int, str] = {}
        for event in self._events.list_video_scenes(video_id):
            if event.source_scene_index is not None:
                mapping[int(event.source_scene_index)] = event.id
        return mapping

    def _groups_for_frame(self, root: Mapping[str, object], frame_id: str) -> tuple[str, ...]:
        found: list[str] = []
        groups = root.get("groups")
        if isinstance(groups, Sequence):
            for group in groups:
                if not isinstance(group, Mapping):
                    continue
                frame_ids = group.get("frame_ids")
                if isinstance(frame_ids, Sequence) and frame_id in {str(item) for item in frame_ids}:
                    group_id = str(group.get("group_id") or "")
                    if group_id:
                        found.append(group_id)
        return tuple(dict.fromkeys(found))

    def _frame(
        self,
        *,
        video: Asset,
        record: Mapping[str, object],
        derived: Mapping[str, object],
        root: Mapping[str, object],
        scene_map: Mapping[int, str],
        signature: Mapping[str, tuple[str, float | None]],
    ) -> VideoFrameView:
        frame_id = str(record.get("frame_id") or "")
        asset = self._assets.get(frame_id) if frame_id else None
        derived_item = derived.get(frame_id)
        source_frame_index = getattr(derived_item, "source_frame_index", None)
        scene_index = getattr(derived_item, "source_scene_index", None)
        if scene_index is None:
            scene_index = _int(record.get("scene_index"))
        timestamp = _float(record.get("timestamp_sec"))
        if timestamp is None:
            timestamp = getattr(derived_item, "source_timestamp_sec", None)
        if timestamp is None and asset is not None:
            timestamp = asset.source_timestamp_sec
        reasons: list[str] = []
        content_sha = asset.content_sha256 if asset is not None else ""
        parent = asset.parent_asset_id if asset is not None else None
        kind = asset.derived_kind if asset is not None else None
        if asset is None:
            reasons.append("frame_missing")
        else:
            if parent != video.id:
                reasons.append("frame_root_mismatch")
            if kind != KEYFRAME_DERIVED_KIND:
                reasons.append("frame_kind_mismatch")
        expected = signature.get(frame_id)
        if expected is not None:
            expected_sha, expected_seconds = expected
            if content_sha and expected_sha and content_sha != expected_sha:
                reasons.append("frame_identity_changed")
            if (
                timestamp is not None
                and expected_seconds is not None
                and abs(float(timestamp) - float(expected_seconds)) > 0.5
            ):
                reasons.append("frame_time_changed")
        group_ids = self._groups_for_frame(root, frame_id)
        scene_ids = (scene_map[int(scene_index)],) if scene_index in scene_map else ()
        scope_id = asset.scope_id if asset is not None else video.scope_id
        locator = {
            "video_id": video.id,
            "frame_id": frame_id,
            "timestamp_sec": timestamp,
            "source_frame_index": source_frame_index,
            "source_scene_index": scene_index,
            "group_ids": list(group_ids),
            "scene_ids": list(scene_ids),
        }
        read_fingerprint = fingerprint(
            frame_native_payload(
                scope_id=scope_id,
                frame_id=frame_id,
                content_sha256=content_sha,
                status=asset.status.value if asset is not None else "missing",
                locator=locator,
            )
        )
        ref = MemoryObjectRef(
            object_kind=ObjectKind.ASSET,
            scope_id=scope_id,
            object_id=frame_id or f"{video.id}:missing-frame",
            content_sha256=content_sha,
            source_kind=VIDEO_KEYFRAME,
            root_asset_id=video.id,
            native_locator=locator,
            read_fingerprint=read_fingerprint,
            stale=bool(reasons),
            stale_reason=reasons[0] if reasons else "",
        )
        return VideoFrameView(
            ref=ref,
            frame_id=frame_id,
            video_id=video.id,
            timestamp_sec=timestamp,
            file_name=asset.file_name if asset is not None else "",
            path=asset.path if asset is not None else "",
            media_type=str(asset.media_type) if asset is not None else "",
            status=asset.status.value if asset is not None else "missing",
            content_sha256=content_sha,
            source_frame_index=source_frame_index,
            scene_index=scene_index,
            scene_ids=scene_ids,
            group_ids=group_ids,
            occurrences=self._occurrences(scope_id, [frame_id]) if frame_id else (),
            observation=self._observation(frame_id),
            valid=not reasons,
            stale_reason=reasons[0] if reasons else "",
        )

    @staticmethod
    def _signature(record: Mapping[str, object]) -> dict[str, tuple[str, float | None]]:
        signature: dict[str, tuple[str, float | None]] = {}
        value = record.get("signature")
        if not isinstance(value, Sequence):
            return signature
        for item in value:
            if isinstance(item, Sequence) and len(item) >= 3:
                signature[str(item[0])] = (str(item[1] or ""), _float(item[2]))
        return signature

    # ---- 对外读取 -------------------------------------------------------

    def source_asset(self, video_id: str, *, scope_id: str) -> VideoAssetView | None:
        video = self._video_asset(video_id, scope_id)
        if video is None:
            return None
        effective_scope = self._scope(video, scope_id)
        root = self._video.read_video_memory_record(video.id, video.id)
        reasons: list[str] = []
        native: Mapping[str, object] = {}
        if not isinstance(root, dict):
            reasons.append("video_memory_missing")
        else:
            native = root
            if str(root.get("id") or "") != video.id or str(root.get("type") or "") != "video":
                reasons.append("video_memory_root_mismatch")
                root = {}
        derived = self._derived(video.id)
        scene_map = self._scene_index_map(video.id)
        groups: list[VideoGroupView] = []
        if isinstance(root, dict) and root:
            for group_id in _root_group_ids(root):
                view = self._group_view(
                    video,
                    root,
                    group_id,
                    derived=derived,
                    scene_map=scene_map,
                )
                if view is not None:
                    groups.append(view)
        frames: list[VideoFrameView] = []
        seen_frames: set[str] = set()
        for group in groups:
            for frame in group.frames:
                if frame.frame_id and frame.frame_id not in seen_frames:
                    seen_frames.add(frame.frame_id)
                    frames.append(frame)
        scene_ids = tuple(scene_map[index] for index in sorted(scene_map))
        segments = tuple(
            self._segment(record, video.id) for record in _root_segments(root) if record.get("segment_id")
        )
        status = str(native.get("status") or ("missing" if not native else ""))
        read_fingerprint = fingerprint(
            asset_native_payload(
                scope_id=effective_scope,
                video_id=video.id,
                content_sha256=video.content_sha256,
                status=status,
                native=native,
                groups=groups,
                segments=segments,
                scene_ids=scene_ids,
            )
        )
        locator = {"video_id": video.id, "record_id": video.id}
        ref = MemoryObjectRef(
            object_kind=ObjectKind.ASSET,
            scope_id=effective_scope,
            object_id=video.id,
            content_sha256=video.content_sha256,
            source_kind=VIDEO_ASSET,
            root_asset_id=video.id,
            native_locator=locator,
            read_fingerprint=read_fingerprint,
            stale=bool(reasons),
            stale_reason=reasons[0] if reasons else "",
        )
        return VideoAssetView(
            ref=ref,
            video_id=video.id,
            native=native,
            status=status,
            audio_status=str(native.get("audio_status") or ""),
            processing_version=str(native.get("processing_version") or ""),
            groups=tuple(groups),
            frames=tuple(frames),
            segments=segments,
            scene_ids=scene_ids,
            occurrences=self._occurrences(effective_scope, [frame.frame_id for frame in frames]),
            time=self._time(video),
            place=self._place(video),
            read_fingerprint=read_fingerprint,
            stale_reason=reasons[0] if reasons else "",
        )

    def group(self, group_id: str, *, scope_id: str, video_id: str = "") -> VideoGroupView | None:
        parsed_video, _ = _split_group_id(group_id)
        target = video_id or parsed_video
        if not target:
            return None
        video = self._video_asset(target, scope_id)
        if video is None:
            return None
        root = self._video.read_video_memory_record(video.id, video.id)
        if not isinstance(root, dict):
            return None
        return self._group_view(
            video,
            root,
            group_id,
            derived=self._derived(video.id),
            scene_map=self._scene_index_map(video.id),
        )

    @staticmethod
    def _group_content_items(
        record: Mapping[str, object], frames: Sequence[VideoFrameView]
    ) -> tuple[VideoContentItemView, ...]:
        group_id = str(record.get("group_id") or "")
        caption = str(record.get("caption") or "")
        short_caption = str(record.get("short_caption") or "")
        ocr_text = str(record.get("ocr_text") or "")
        items: list[VideoContentItemView] = []
        if caption:
            items.append(VideoContentItemView(text=caption, group_id=group_id, source="group_caption"))
        if short_caption and short_caption != caption:
            items.append(
                VideoContentItemView(text=short_caption, group_id=group_id, source="group_short_caption")
            )
        if ocr_text:
            items.append(VideoContentItemView(text=ocr_text, group_id=group_id, source="group_ocr"))
        for frame in frames:
            observation = frame.observation
            if observation is None or not observation.text:
                continue
            items.append(
                VideoContentItemView(
                    text=observation.text,
                    observation_id=observation.id,
                    asset_id=frame.frame_id,
                    observation_revision=observation.revision,
                    group_id=group_id,
                    source="frame_observation",
                )
            )
        return tuple(items)

    def _group_view(
        self,
        video: Asset,
        root: Mapping[str, object],
        group_id: str,
        *,
        derived: Mapping[str, object],
        scene_map: Mapping[int, str],
    ) -> VideoGroupView | None:
        parsed_video, parsed_index = _split_group_id(group_id)
        if not parsed_video or parsed_video != video.id:
            return None
        record = self._video.read_video_memory_record(video.id, group_id)
        if not isinstance(record, dict):
            return None
        reasons: list[str] = []
        if str(record.get("video_id") or "") != video.id:
            reasons.append("group_root_mismatch")
        if str(record.get("group_id") or "") != group_id:
            reasons.append("group_identity_mismatch")
        record_index = _int(record.get("group_index"))
        if parsed_index is not None and record_index is not None and parsed_index != record_index:
            reasons.append("group_index_mismatch")
        if group_id not in set(_root_group_ids(root)):
            reasons.append("group_not_in_current_root")
        status = str(record.get("status") or "")
        if status and status != "complete":
            reasons.append(f"group_{status}")
        signature = self._signature(record)
        frame_records = record.get("frames")
        if not isinstance(frame_records, Sequence):
            frame_records = ()
        frames: list[VideoFrameView] = []
        seen: set[str] = set()
        for frame_record in frame_records:
            if not isinstance(frame_record, Mapping):
                continue
            view = self._frame(
                video=video,
                record=frame_record,
                derived=derived,
                root=root,
                scene_map=scene_map,
                signature=signature,
            )
            if view.frame_id and view.frame_id not in seen:
                seen.add(view.frame_id)
                frames.append(view)
        for frame in frames:
            if not frame.valid:
                reasons.append(frame.stale_reason)
        first = _float(record.get("first_frame_sec"))
        last = _float(record.get("last_frame_sec"))
        scene_ids = tuple(
            dict.fromkeys(
                scene_id for frame in frames for scene_id in frame.scene_ids
            )
        )
        scope_id = self._scope(video, "")
        segments = tuple(
            self._segment(item, video.id)
            for item in _root_segments(root)
            if item.get("segment_id") and _segment_in_span(item, first, last)
        )
        effective_scope = self._scope(video, root.get("scope_id") if isinstance(root.get("scope_id"), str) else "")
        group_identity = (
            video.id,
            group_id,
            record.get("group_index"),
            record.get("selection_group"),
            record.get("signature"),
            status,
        )
        occurrences = self._occurrences(effective_scope, [frame.frame_id for frame in frames])
        read_fingerprint = fingerprint(
            group_native_payload(
                scope_id=effective_scope,
                video_id=video.id,
                record=record,
                frames=frames,
                segments=segments,
                occurrences=occurrences,
            )
        )
        locator = {
            "video_id": video.id,
            "group_id": group_id,
            "group_index": record.get("group_index"),
            "selection_group": record.get("selection_group"),
            "first_frame_sec": first,
            "last_frame_sec": last,
            "timestamp_basis": "source_video_seconds",
            "segment_ids": [segment.segment_id for segment in segments],
            "scene_ids": list(scene_ids),
        }
        ref = MemoryObjectRef(
            object_kind=ObjectKind.EVENT,
            scope_id=effective_scope or scope_id,
            object_id=group_id,
            source_kind=VIDEO_GROUP,
            root_asset_id=video.id,
            native_locator=locator,
            read_fingerprint=read_fingerprint,
            stale=bool(reasons),
            stale_reason=reasons[0] if reasons else "",
        )
        return VideoGroupView(
            ref=ref,
            video_id=video.id,
            group_id=group_id,
            group_index=record_index,
            selection_group=_int(record.get("selection_group")),
            status=status,
            caption=str(record.get("caption") or ""),
            short_caption=str(record.get("short_caption") or ""),
            ocr_text=str(record.get("ocr_text") or ""),
            tags=_strings(record.get("tags")),
            entities=_strings(record.get("entities")),
            first_frame_sec=first,
            last_frame_sec=last,
            signature=tuple(tuple(item) if isinstance(item, Sequence) else item for item in (record.get("signature") or ())),
            frames=tuple(frames),
            scene_ids=scene_ids,
            segment_ids=tuple(segment.segment_id for segment in segments),
            segments=segments,
            occurrences=occurrences,
            native=record,
            time=self._time(video, relative_start=first, relative_end=last),
            place=self._place(video),
            read_fingerprint=read_fingerprint,
            content_items=self._group_content_items(record, frames),
            stale_reason=reasons[0] if reasons else "",
        )

    def _group_captions(
        self, video_id: str, group_ids: Sequence[str]
    ) -> tuple[VideoGroupCaptionView, ...]:
        """按 group_ids 直接读组级文本；不展开帧，也不伪造缺失组。"""
        captions: list[VideoGroupCaptionView] = []
        for group_id in group_ids:
            record = self._video.read_video_memory_record(video_id, group_id)
            if not isinstance(record, Mapping):
                continue
            captions.append(
                VideoGroupCaptionView(
                    group_id=group_id,
                    group_index=_int(record.get("group_index")),
                    caption=str(record.get("caption") or ""),
                    short_caption=str(record.get("short_caption") or ""),
                    ocr_text=str(record.get("ocr_text") or ""),
                    first_frame_sec=_float(record.get("first_frame_sec")),
                    last_frame_sec=_float(record.get("last_frame_sec")),
                )
            )
        return tuple(captions)

    @staticmethod
    def _scene_content_items(
        group_captions: Sequence[VideoGroupCaptionView],
    ) -> tuple[VideoContentItemView, ...]:
        items: list[VideoContentItemView] = []
        for group in group_captions:
            if group.caption:
                items.append(
                    VideoContentItemView(
                        text=group.caption, group_id=group.group_id, source="group_caption"
                    )
                )
            if group.short_caption and group.short_caption != group.caption:
                items.append(
                    VideoContentItemView(
                        text=group.short_caption,
                        group_id=group.group_id,
                        source="group_short_caption",
                    )
                )
            if group.ocr_text:
                items.append(
                    VideoContentItemView(
                        text=group.ocr_text, group_id=group.group_id, source="group_ocr"
                    )
                )
        return tuple(items)

    def scene(self, scene_id: str, *, scope_id: str) -> VideoSceneView | None:
        event = self._events.get(scene_id)
        if event is None or event.source_type != "video_scene":
            return None
        video = self._video_asset(event.source_asset_id, scope_id)
        if video is None:
            return None
        effective_scope = self._scope(video, scope_id)
        root = self._video.read_video_memory_record(video.id, video.id)
        reasons: list[str] = []
        if not isinstance(root, dict):
            reasons.append("video_memory_missing")
            root = {}
        derived = self._derived(video.id)
        scene_map = self._scene_index_map(video.id)
        signature = self._signature_for_video(root)
        frames: list[VideoFrameView] = []
        for item in derived.values():
            if getattr(item, "source_scene_index", None) != event.source_scene_index:
                continue
            record: dict[str, object] = {
                "frame_id": item.id,
                "timestamp_sec": item.source_timestamp_sec,
            }
            frames.append(
                self._frame(
                    video=video,
                    record=record,
                    derived=derived,
                    root=root,
                    scene_map=scene_map,
                    signature=signature,
                )
            )
        group_ids = tuple(
            dict.fromkeys(
                group_id
                for frame in frames
                for group_id in self._groups_for_frame(root, frame.frame_id)
            )
        )
        group_captions = self._group_captions(video.id, group_ids)
        content_items = self._scene_content_items(group_captions)
        segments = self._scene_segments(event, root)
        native = {
            "scene_id": event.id,
            "video_id": video.id,
            "title": event.title,
            "summary": event.summary,
            "event_type": event.event_type,
            "source_type": event.source_type,
            "source_scene_index": event.source_scene_index,
            "source_start_sec": event.source_start_sec,
            "source_end_sec": event.source_end_sec,
            "source_metadata": dict(event.source_metadata),
        }
        read_fingerprint = fingerprint(
            scene_native_payload(
                scope_id=effective_scope,
                video_id=video.id,
                native=native,
                revision=event.revision,
                frames=frames,
                segments=segments,
            )
        )
        locator = {
            "video_id": video.id,
            "scene_id": event.id,
            "revision": event.revision,
            "source_scene_index": event.source_scene_index,
            "source_start_sec": event.source_start_sec,
            "source_end_sec": event.source_end_sec,
            "timestamp_basis": "source_video_seconds",
            "group_ids": list(group_ids),
            "segment_ids": [segment.segment_id for segment in segments],
        }
        ref = MemoryObjectRef(
            object_kind=ObjectKind.EVENT,
            scope_id=effective_scope,
            object_id=event.id,
            source_kind=VIDEO_SCENE,
            root_asset_id=video.id,
            native_locator=locator,
            read_fingerprint=read_fingerprint,
            stale=bool(reasons),
            stale_reason=reasons[0] if reasons else "",
        )
        return VideoSceneView(
            ref=ref,
            video_id=video.id,
            scene_id=event.id,
            scene_index=event.source_scene_index,
            title=event.title,
            summary=event.summary,
            event_type=event.event_type,
            frames=tuple(frames),
            group_ids=group_ids,
            segment_ids=tuple(segment.segment_id for segment in segments),
            segments=segments,
            occurrences=self._occurrences(
                effective_scope, [frame.frame_id for frame in frames]
            ),
            native=native,
            time=self._time(
                video,
                relative_start=event.source_start_sec,
                relative_end=event.source_end_sec,
                event_time_start=event.time_start,
                event_time_end=event.time_end,
            ),
            place=self._place(video, scene_place=event.place),
            read_fingerprint=read_fingerprint,
            group_captions=group_captions,
            content_items=content_items,
            stale_reason=reasons[0] if reasons else "",
        )

    def _signature_for_video(
        self, root: Mapping[str, object]
    ) -> dict[str, tuple[str, float | None]]:
        signature: dict[str, tuple[str, float | None]] = {}
        groups = root.get("groups")
        if isinstance(groups, Sequence):
            for group in groups:
                if isinstance(group, Mapping):
                    signature.update(self._signature(group))
        return signature

    def _scene_segments(
        self, event: EventRecord, root: Mapping[str, object]
    ) -> tuple[VideoSegmentView, ...]:
        stored = event.source_metadata.get("speech_segments")
        if isinstance(stored, Sequence) and stored:
            return tuple(
                self._segment(segment, event.source_asset_id)
                for segment in stored
                if isinstance(segment, Mapping) and segment.get("segment_id")
            )
        return tuple(
            self._segment(segment, event.source_asset_id)
            for segment in _root_segments(root)
            if segment.get("segment_id")
            and _segment_in_span(segment, event.source_start_sec, event.source_end_sec)
        )

    def frame(self, frame_id: str, *, scope_id: str) -> VideoFrameView | None:
        asset = self._frame_asset(frame_id, scope_id)
        if asset is None or not asset.parent_asset_id:
            return None
        video = self._video_asset(asset.parent_asset_id, scope_id)
        if video is None:
            return None
        effective_scope = self._scope(video, scope_id)
        root = self._video.read_video_memory_record(video.id, video.id)
        if not isinstance(root, dict):
            # 帧资产仍在，但当前 root 已不在：返回可见的 stale 帧，不伪造组归属。
            record = {"frame_id": asset.id, "timestamp_sec": asset.source_timestamp_sec}
            view = self._frame(
                video=video,
                record=record,
                derived=self._derived(video.id),
                root={},
                scene_map=self._scene_index_map(video.id),
                signature={},
            )
            if view.stale_reason == "":
                # root 缺失单独标原因（_frame 只看资产身份）。
                return replace(view, valid=False, stale_reason="video_memory_missing")
            return view
        derived = self._derived(video.id)
        record = {"frame_id": asset.id, "timestamp_sec": asset.source_timestamp_sec}
        return self._frame(
            video=video,
            record=record,
            derived=derived,
            root=root,
            scene_map=self._scene_index_map(video.id),
            signature=self._signature_for_video(root),
        )

    def read_native(
        self, source_kind: str, object_id: str, root_asset_id: str
    ) -> Mapping[str, object] | None:
        """``NativeSourceReader``：返回与视图 ``read_fingerprint`` 同构的原生 payload。"""
        if source_kind == VIDEO_ASSET:
            view = self.source_asset(object_id, scope_id="")
            if view is None:
                return None
            return asset_native_payload(
                scope_id=view.ref.scope_id,
                video_id=view.video_id,
                content_sha256=view.ref.content_sha256,
                status=view.status,
                native=view.native,
                groups=view.groups,
                segments=view.segments,
                scene_ids=view.scene_ids,
            )
        if source_kind == VIDEO_GROUP:
            view = self.group(object_id, scope_id="", video_id=root_asset_id)
            if view is None:
                return None
            return group_native_payload(
                scope_id=view.ref.scope_id,
                video_id=view.video_id,
                record=view.native,
                frames=view.frames,
                segments=view.segments,
                occurrences=view.occurrences,
            )
        if source_kind == VIDEO_KEYFRAME:
            view = self.frame(object_id, scope_id="")
            if view is None:
                return None
            return frame_native_payload(
                scope_id=view.ref.scope_id,
                frame_id=view.frame_id,
                content_sha256=view.content_sha256,
                status=view.status,
                locator=view.ref.native_locator,
            )
        if source_kind == VIDEO_SCENE:
            view = self.scene(object_id, scope_id="")
            if view is None:
                return None
            return scene_native_payload(
                scope_id=view.ref.scope_id,
                video_id=view.video_id,
                native=view.native,
                revision=view.ref.native_locator.get("revision"),
                frames=view.frames,
                segments=view.segments,
            )
        return None

    # ---- 审计导出（只读，不影响图片导出） -------------------------------

    def audit_records(self, scope_id: str, *, limit: int = 100_000) -> tuple[dict[str, object], ...]:
        records: list[dict[str, object]] = []
        for asset in self._assets.list_by_scope(scope_id, limit):
            if asset.media_type is not MediaType.VIDEO or asset.parent_asset_id:
                continue
            view = self.source_asset(asset.id, scope_id=scope_id)
            if view is None:
                continue
            records.append(
                {
                    "kind": "video_memory",
                    "video_id": asset.id,
                    "native": dict(view.native),
                    "ref": view.ref.as_dict(),
                    "status": view.status,
                    "audio_status": view.audio_status,
                    "groups": [group.ref.as_dict() for group in view.groups],
                    "frames": [
                        {
                            "ref": frame.ref.as_dict(),
                            "path": frame.path,
                            "timestamp_sec": frame.timestamp_sec,
                            "valid": frame.valid,
                            "stale_reason": frame.stale_reason,
                        }
                        for frame in view.frames
                    ],
                    "segments": [
                        {
                            "segment_id": segment.segment_id,
                            "audio_id": segment.audio_id,
                            "video_start_sec": segment.video_start_sec,
                            "video_end_sec": segment.video_end_sec,
                            "text": segment.text,
                        }
                        for segment in view.segments
                    ],
                    "scenes": list(view.scene_ids),
                }
            )
        return tuple(records)

    def export_audit_jsonl(self, scope_id: str, *, limit: int = 100_000) -> str:
        """只读原生 JSONL；独立于 ExportImageMemories，不改变图片导出精度。"""
        lines = [
            json.dumps(record, ensure_ascii=False, sort_keys=True, default=str)
            for record in self.audit_records(scope_id, limit=limit)
        ]
        return "\n".join(lines) + ("\n" if lines else "")


def frame_native_payload(
    *,
    scope_id: str,
    frame_id: str,
    content_sha256: str,
    status: str,
    locator: Mapping[str, object],
) -> dict[str, object]:
    return {
        "scope_id": scope_id,
        "frame_id": frame_id,
        "content_sha256": content_sha256,
        "status": status,
        "locator": dict(locator),
    }


def group_native_payload(
    *,
    scope_id: str,
    video_id: str,
    record: Mapping[str, object],
    frames: Sequence[VideoFrameView],
    segments: Sequence[VideoSegmentView],
    occurrences: Sequence[VideoOccurrenceView],
) -> dict[str, object]:
    return {
        "scope_id": scope_id,
        "video_id": video_id,
        "record": dict(record),
        "frames": [
            [frame.frame_id, frame.content_sha256, frame.valid, frame.stale_reason]
            for frame in frames
        ],
        "segments": [segment.segment_id for segment in segments],
        "occurrences": [
            [item.face_instance_id, item.identity_state, item.person_id] for item in occurrences
        ],
    }


def asset_native_payload(
    *,
    scope_id: str,
    video_id: str,
    content_sha256: str,
    status: str,
    native: Mapping[str, object],
    groups: Sequence[VideoGroupView],
    segments: Sequence[VideoSegmentView],
    scene_ids: Sequence[str],
) -> dict[str, object]:
    return {
        "scope_id": scope_id,
        "video_id": video_id,
        "content_sha256": content_sha256,
        "status": status,
        "native": dict(native),
        "groups": [[group.group_id, group.status] for group in groups],
        "segments": [segment.segment_id for segment in segments],
        "scenes": list(scene_ids),
    }


def scene_native_payload(
    *,
    scope_id: str,
    video_id: str,
    native: Mapping[str, object],
    revision: object,
    frames: Sequence[VideoFrameView],
    segments: Sequence[VideoSegmentView],
) -> dict[str, object]:
    return {
        "scope_id": scope_id,
        "video_id": video_id,
        "native": dict(native),
        "revision": revision,
        "frames": [[frame.frame_id, frame.content_sha256, frame.valid] for frame in frames],
        "segments": [segment.segment_id for segment in segments],
    }


def _segment_in_span(
    segment: Mapping[str, object], start: float | None, end: float | None
) -> bool:
    """只按真实视频秒数判断是否落在组/场景的记录区间内，不做“最近一帧”推断。"""
    if start is None or end is None:
        return False
    seg_start = _float(segment.get("video_start_sec"))
    seg_end = _float(segment.get("video_end_sec"))
    if seg_start is None or seg_end is None:
        return False
    return seg_start >= float(start) - 0.001 and seg_end <= float(end) + 0.001
