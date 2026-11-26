"""把**已有字段**投影成可重建的跨来源检索记录（``memory_source_search``）。

零模型调用：

- 图片只读当前有效的观察/事件文档，不重跑图片构建，也不改原图 FTS/向量；
- 视频只读当前 root 引用的 group/segment/OCR 和已有元数据，不调用观察器；
- 用户修正后的值已经在权威表里，投影只落到被修正的那个原生目标，不向其他对象扩散。

写入口：
- ``rebuild_scope``：整 scope 重建；
- ``refresh_observation`` / ``refresh_event`` / ``refresh_video``：只重建一个目标。

原生内容没变（``source_fingerprint`` 相同）时，存储层返回 ``unchanged``，不重写行。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from sentrix.domain.media.memory_refs import fingerprint
from sentrix.domain.media.models import Asset, MediaType, Observation
from sentrix.domain.media.ports import AssetRepository, ObservationRepository, VideoRepository
from sentrix.domain.memories.events import EventDocument
from sentrix.domain.memories.ports import (
    EventDocumentRepository,
    EventRepository,
)

log = logging.getLogger("sentrix.retrieval.index_memory_sources")

INDEX_NAME = "memory_source_search"

# 图片：目标分别是原图资产与已发布图片事件。
IMAGE_FIELD_TYPES = (
    "image_caption",
    "image_short_caption",
    "image_detail_caption",
    "image_ocr",
    "image_place",
    "image_activity",
    "image_event_type",
    "image_tags",
    "image_entities",
    "image_people",
    "image_source_text",
    "image_facts",
)
EVENT_FIELD_TYPES = (
    "event_title",
    "event_short_summary",
    "event_summary",
    "event_place",
    "event_scene",
    "event_physical_locations",
    "event_member_caption",
    "event_member_short_caption",
    "event_member_detail_caption",
    "event_member_ocr",
    "event_member_place",
    "event_member_activity",
)
# 视频：group 描述 / OCR / 转写分别建 field_type；片段转写单独一类。
VIDEO_FIELD_TYPES = (
    "video_caption",
    "video_short_caption",
    "video_transcript",
    "video_ocr",
    "video_tags",
    "video_entities",
    "group_caption",
    "group_short_caption",
    "group_ocr",
    "group_transcript",
    "group_tags",
    "group_entities",
    "segment_transcript",
)


class MemorySourceStore(Protocol):
    """``SqliteMemorySourceSearchRepository`` 的窄写侧；SQL 不进 application。"""

    def reconcile_scope(
        self, scope_id: str, records: Sequence[Mapping[str, object]], *, content_generation: int = 0
    ) -> object: ...

    def reconcile_target(
        self,
        *,
        scope_id: str,
        object_kind: str,
        source_kind: str,
        object_id: str,
        records: Sequence[Mapping[str, object]],
        content_generation: int = 0,
    ) -> object: ...

    def reconcile_root(
        self, root_asset_id: str, records: Sequence[Mapping[str, object]], *, content_generation: int = 0
    ) -> object: ...

    def delete_target(
        self, *, scope_id: str, object_kind: str, source_kind: str, object_id: str
    ) -> int: ...

    def set_index_generation(self, scope_id: str, generation: int) -> None: ...


class ScopeVersionStore(Protocol):
    def get(self, scope_id: str) -> object: ...

    def bump_index(self, scope_id: str, index_name: str) -> int: ...


@dataclass(frozen=True, slots=True)
class SourceIndexOutcome:
    scope_id: str
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0
    content_generation: int = 0
    index_generation: int = 0
    skipped: tuple[str, ...] = field(default_factory=tuple)

    @property
    def changed(self) -> int:
        return self.inserted + self.updated + self.deleted


def _join(value: object) -> str:
    if isinstance(value, (list, tuple, set)):
        return " ".join(str(item).strip() for item in value if str(item).strip())
    return str(value or "").strip()


def _value_text(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return _join(value)
    if isinstance(value, Mapping):
        return _join([f"{key} {_value_text(val)}" for key, val in value.items()])
    return str(value or "").strip()


def _observation_fields(observation: Observation) -> dict[str, str]:
    facts = " ".join(
        f"{fact.subject} {fact.predicate} {fact.object}".strip() for fact in observation.facts
    )
    return {
        "image_caption": observation.caption,
        "image_short_caption": observation.short_caption,
        "image_detail_caption": observation.detail_caption,
        "image_ocr": observation.ocr_text,
        "image_place": observation.place,
        "image_activity": observation.activity,
        "image_event_type": observation.event_type,
        "image_tags": _join(observation.tags),
        "image_entities": _join([entity.name for entity in observation.entities]),
        "image_people": _join(observation.people),
        "image_source_text": observation.source_text,
        "image_facts": facts,
    }


def _event_member_fields(observation: Observation) -> dict[str, str]:
    return {
        "event_member_caption": observation.caption,
        "event_member_short_caption": observation.short_caption,
        "event_member_detail_caption": observation.detail_caption,
        "event_member_ocr": observation.ocr_text,
        "event_member_place": observation.place,
        "event_member_activity": observation.activity,
    }


def _row(
    *,
    scope_id: str,
    object_kind: str,
    source_kind: str,
    object_id: str,
    root_asset_id: str,
    source_ref: str,
    field_type: str,
    text: str,
    locator: Mapping[str, object],
    source_fingerprint: str,
) -> dict[str, object]:
    return {
        "scope_id": scope_id,
        "object_kind": object_kind,
        "source_kind": source_kind,
        "object_id": object_id,
        "root_asset_id": root_asset_id,
        "source_ref": source_ref,
        "field_type": field_type,
        "search_text": text,
        "locator": dict(locator),
        "source_fingerprint": source_fingerprint,
    }


def _rows_for_fields(
    *,
    scope_id: str,
    object_kind: str,
    source_kind: str,
    object_id: str,
    root_asset_id: str,
    source_ref: str,
    fields: Mapping[str, str],
    locator: Mapping[str, object],
    native_identity: object,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for field_type, text in fields.items():
        text = _value_text(text)
        if not text:
            continue
        rows.append(
            _row(
                scope_id=scope_id,
                object_kind=object_kind,
                source_kind=source_kind,
                object_id=object_id,
                root_asset_id=root_asset_id,
                source_ref=source_ref,
                field_type=field_type,
                text=text,
                locator=locator,
                source_fingerprint=fingerprint(
                    {"native": native_identity, "field": field_type, "value": text}
                ),
            )
        )
    return rows


class IndexMemorySources:
    def __init__(
        self,
        *,
        assets: AssetRepository,
        observations: ObservationRepository,
        events: EventRepository,
        documents: EventDocumentRepository,
        video: VideoRepository,
        store: MemorySourceStore,
        versions: ScopeVersionStore | None = None,
    ) -> None:
        self._assets = assets
        self._observations = observations
        self._events = events
        self._documents = documents
        self._video = video
        self._store = store
        self._versions = versions

    # ---- 对外写入口 -----------------------------------------------------

    def rebuild_scope(self, scope_id: str, *, limit: int = 100_000) -> SourceIndexOutcome:
        content_generation = self._content_generation(scope_id)
        rows, skipped = self._scope_rows(scope_id, limit=limit)
        outcome = self._store.reconcile_scope(
            scope_id, rows, content_generation=content_generation
        )
        return self._finish(scope_id, outcome, content_generation, skipped)

    def refresh_observation(self, observation_id: str) -> SourceIndexOutcome:
        observation = self._observations.get(observation_id)
        if observation is None:
            return SourceIndexOutcome(scope_id="", skipped=("observation_missing",))
        asset = self._assets.get(observation.asset_id)
        if asset is None:
            return SourceIndexOutcome(scope_id=observation.scope_id, skipped=("asset_missing",))
        if asset.media_type is not MediaType.IMAGE or asset.parent_asset_id or asset.derived_kind:
            # 视频源与关键帧的语义来自视频原生记录，不允许再从帧观察另建一套。
            return SourceIndexOutcome(
                scope_id=observation.scope_id, skipped=("not_plain_image",)
            )
        scope_id = observation.scope_id
        content_generation = self._content_generation(scope_id)
        rows = self._observation_rows(observation, asset)
        outcome = self._store.reconcile_target(
            scope_id=scope_id,
            object_kind="asset",
            source_kind="image_asset",
            object_id=asset.id,
            records=rows,
            content_generation=content_generation,
        )
        event_ids = self._events.events_for_observations([observation.id]).get(observation.id, ())
        totals = _outcome_counts(outcome)
        for event_id in dict.fromkeys(event_ids):
            totals = _add_counts(
                totals, _outcome_counts(self._refresh_event_rows(event_id, content_generation))
            )
        if _changed_counts(totals):
            return self._bump(scope_id, content_generation, **totals)
        return SourceIndexOutcome(
            scope_id=scope_id, unchanged=totals["unchanged"], content_generation=content_generation
        )

    def refresh_event(self, event_id: str) -> SourceIndexOutcome:
        event = self._events.get(event_id)
        if event is None:
            return SourceIndexOutcome(scope_id="", skipped=("event_missing",))
        if event.source_type == "video_scene":
            # 视频场景正文来自视频原生记录；图片事件投影不能覆盖它。
            return SourceIndexOutcome(scope_id=event.scope_id, skipped=("video_scene",))
        scope_id = event.scope_id
        content_generation = self._content_generation(scope_id)
        counts = _outcome_counts(self._refresh_event_rows(event_id, content_generation))
        if not _changed_counts(counts):
            return SourceIndexOutcome(
                scope_id=scope_id, unchanged=counts["unchanged"], content_generation=content_generation
            )
        return self._bump(scope_id, content_generation, **counts)

    def refresh_video(self, video_id: str) -> SourceIndexOutcome:
        asset = self._assets.get(video_id)
        if asset is None:
            return SourceIndexOutcome(scope_id="", skipped=("asset_missing",))
        if asset.media_type is not MediaType.VIDEO:
            return SourceIndexOutcome(scope_id=asset.scope_id, skipped=("not_video",))
        scope_id = asset.scope_id
        content_generation = self._content_generation(scope_id)
        rows = self._video_rows(asset)
        # 没有当前 native root 时也走 reconcile：把旧的视频影子清掉，但不制造空行。
        counts = _outcome_counts(
            self._store.reconcile_root(
                video_id, rows, content_generation=content_generation
            )
        )
        if not _changed_counts(counts):
            return SourceIndexOutcome(
                scope_id=scope_id, unchanged=counts["unchanged"], content_generation=content_generation
            )
        return self._bump(scope_id, content_generation, **counts)

    # ---- 图片 -----------------------------------------------------------

    def _scope_rows(
        self, scope_id: str, *, limit: int
    ) -> tuple[list[dict[str, object]], tuple[str, ...]]:
        rows: list[dict[str, object]] = []
        skipped: list[str] = []
        for observation in self._observations.list_scope(scope_id, limit=limit):
            asset = self._assets.get(observation.asset_id)
            if asset is None:
                skipped.append(f"observation:{observation.id}:asset_missing")
                continue
            if asset.media_type is not MediaType.IMAGE or asset.parent_asset_id or asset.derived_kind:
                continue
            rows.extend(self._observation_rows(observation, asset))
        for document in self._documents.list_active(scope_id, limit=limit):
            event = self._events.get(document.event_id)
            if event is None:
                skipped.append(f"document:{document.id}:event_missing")
                continue
            if event.source_type == "video_scene":
                continue
            rows.extend(self._event_rows(document, event.scope_id))
        for asset in self._assets.list_by_scope(scope_id, limit):
            if asset.media_type is MediaType.VIDEO and not asset.parent_asset_id:
                rows.extend(self._video_rows(asset))
        return rows, tuple(skipped)

    def _observation_rows(self, observation: Observation, asset: Asset) -> list[dict[str, object]]:
        return _rows_for_fields(
            scope_id=observation.scope_id,
            object_kind="asset",
            source_kind="image_asset",
            object_id=asset.id,
            root_asset_id=asset.id,
            source_ref=f"observation:{observation.id}",
            fields=_observation_fields(observation),
            locator={
                "observation_id": observation.id,
                "revision": observation.revision,
                "asset_id": asset.id,
            },
            native_identity=(
                observation.id,
                observation.revision,
                observation.updated_at.isoformat(),
            ),
        )

    def _event_rows(self, document: EventDocument, scope_id: str) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        doc_identity = (document.id, document.revision, document.input_hash)
        doc_locator = {"document_id": document.id, "document_revision": document.revision}
        doc_fields = {
            "event_title": document.title,
            "event_short_summary": document.short_summary,
            "event_summary": document.summary,
            "event_place": document.place.display_place,
            "event_scene": _join(document.place.scene),
            "event_physical_locations": _join(document.place.physical_locations),
        }
        rows.extend(
            _rows_for_fields(
                scope_id=scope_id,
                object_kind="event",
                source_kind="image_event_document",
                object_id=document.event_id,
                root_asset_id="",
                source_ref=f"document:{document.id}",
                fields=doc_fields,
                locator=doc_locator,
                native_identity=doc_identity,
            )
        )
        member_ids = [member.observation_id for member in document.members]
        observations = self._observations.get_many(member_ids)
        for member in document.members:
            observation = observations.get(member.observation_id)
            if observation is None:
                continue
            rows.extend(
                _rows_for_fields(
                    scope_id=scope_id,
                    object_kind="event",
                    source_kind="image_event_document",
                    object_id=document.event_id,
                    root_asset_id="",
                    source_ref=f"observation:{observation.id}",
                    fields=_event_member_fields(observation),
                    locator={
                        **doc_locator,
                        "observation_id": observation.id,
                        "revision": observation.revision,
                        "asset_id": observation.asset_id,
                    },
                    native_identity=(
                        *doc_identity,
                        observation.id,
                        observation.revision,
                        observation.updated_at.isoformat(),
                    ),
                )
            )
        return rows

    def _refresh_event_rows(self, event_id: str, content_generation: int) -> object:
        event = self._events.get(event_id)
        if event is None:
            return {"inserted": 0, "updated": 0, "unchanged": 0, "deleted": 0}
        document = self._documents.active_for_event(event_id)
        if document is None:
            deleted = self._store.delete_target(
                scope_id=event.scope_id,
                object_kind="event",
                source_kind="image_event_document",
                object_id=event_id,
            )
            return {"inserted": 0, "updated": 0, "unchanged": 0, "deleted": deleted}
        return self._store.reconcile_target(
            scope_id=event.scope_id,
            object_kind="event",
            source_kind="image_event_document",
            object_id=event_id,
            records=self._event_rows(document, event.scope_id),
            content_generation=content_generation,
        )

    # ---- 视频 -----------------------------------------------------------

    def _video_rows(self, video: Asset) -> list[dict[str, object]]:
        root = self._video.read_video_memory_record(video.id, video.id)
        if not isinstance(root, dict):
            return []
        if str(root.get("id") or "") != video.id or str(root.get("type") or "") != "video":
            return []
        scope_id = video.scope_id
        root_identity = (
            video.id,
            root.get("processing_version"),
            root.get("status"),
            root.get("audio_status"),
        )
        rows = _rows_for_fields(
            scope_id=scope_id,
            object_kind="asset",
            source_kind="video_asset",
            object_id=video.id,
            root_asset_id=video.id,
            source_ref=video.id,
            fields={
                "video_caption": _value_text(root.get("caption")),
                "video_short_caption": _value_text(root.get("short_caption")),
                "video_transcript": _value_text(root.get("transcript")),
                "video_ocr": _value_text(root.get("ocr_text")),
                "video_tags": _join(root.get("tags")),
                "video_entities": _join(root.get("entities")),
            },
            locator={"video_id": video.id, "record_id": video.id},
            native_identity=root_identity,
        )
        for group in _current_groups(root):
            group_id = str(group.get("group_id") or "")
            if not group_id:
                continue
            record = self._video.read_video_memory_record(video.id, group_id)
            if not isinstance(record, dict):
                # root 里引用了但原生组记录已不在：旧引用不能独立进入搜索。
                continue
            if str(record.get("video_id") or "") != video.id:
                continue
            if str(record.get("group_id") or "") != group_id:
                continue
            group_identity = (
                video.id,
                group_id,
                record.get("group_index"),
                record.get("selection_group"),
                record.get("signature"),
                record.get("status"),
            )
            rows.extend(
                _rows_for_fields(
                    scope_id=scope_id,
                    object_kind="event",
                    source_kind="video_group",
                    object_id=group_id,
                    root_asset_id=video.id,
                    source_ref=group_id,
                    fields={
                        "group_caption": _value_text(record.get("caption")),
                        "group_short_caption": _value_text(record.get("short_caption")),
                        "group_ocr": _value_text(record.get("ocr_text")),
                        "group_transcript": _value_text(record.get("transcript")),
                        "group_tags": _join(record.get("tags")),
                        "group_entities": _join(record.get("entities")),
                    },
                    locator={
                        "video_id": video.id,
                        "group_id": group_id,
                        "group_index": record.get("group_index"),
                        "selection_group": record.get("selection_group"),
                        "first_frame_sec": record.get("first_frame_sec"),
                        "last_frame_sec": record.get("last_frame_sec"),
                    },
                    native_identity=group_identity,
                )
            )
        for segment in _segments(root):
            text = str(segment.get("text") or "").strip()
            if not text:
                continue
            segment_id = str(segment.get("segment_id") or "")
            if not segment_id:
                continue
            rows.extend(
                _rows_for_fields(
                    scope_id=scope_id,
                    object_kind="asset",
                    source_kind="video_asset",
                    object_id=video.id,
                    root_asset_id=video.id,
                    source_ref=segment_id,
                    fields={"segment_transcript": text},
                    locator={
                        "video_id": video.id,
                        "segment_id": segment_id,
                        "audio_id": segment.get("audio_id"),
                        "start_sec": segment.get("start_sec"),
                        "end_sec": segment.get("end_sec"),
                        "video_start_sec": segment.get("video_start_sec"),
                        "video_end_sec": segment.get("video_end_sec"),
                        "speaker_label": segment.get("speaker_label"),
                    },
                    native_identity=(
                        video.id,
                        segment_id,
                        segment.get("video_start_sec"),
                        segment.get("video_end_sec"),
                        text,
                    ),
                )
            )
        return rows

    # ---- 代际 -----------------------------------------------------------

    def _content_generation(self, scope_id: str) -> int:
        if self._versions is None:
            return 0
        try:
            return int(getattr(self._versions.get(scope_id), "content_generation", 0) or 0)
        except Exception:  # noqa: BLE001 - 读版本失败不能阻断零模型投影
            return 0

    def _bump(
        self,
        scope_id: str,
        content_generation: int,
        *,
        inserted: int = 0,
        updated: int = 0,
        unchanged: int = 0,
        deleted: int = 0,
    ) -> SourceIndexOutcome:
        generation = 0
        if self._versions is not None:
            generation = self._versions.bump_index(scope_id, INDEX_NAME)
            self._store.set_index_generation(scope_id, generation)
        return SourceIndexOutcome(
            scope_id=scope_id,
            inserted=inserted,
            updated=updated,
            unchanged=unchanged,
            deleted=deleted,
            content_generation=content_generation,
            index_generation=generation,
        )

    def _finish(
        self,
        scope_id: str,
        outcome: object,
        content_generation: int,
        skipped: Sequence[str],
    ) -> SourceIndexOutcome:
        counts = _outcome_counts(outcome)
        if counts["inserted"] + counts["updated"] + counts["deleted"] == 0:
            return SourceIndexOutcome(
                scope_id=scope_id,
                unchanged=counts["unchanged"],
                content_generation=content_generation,
                skipped=tuple(skipped),
            )
        bumped = self._bump(scope_id, content_generation)
        return SourceIndexOutcome(
            scope_id=scope_id,
            inserted=counts["inserted"],
            updated=counts["updated"],
            unchanged=counts["unchanged"],
            deleted=counts["deleted"],
            content_generation=content_generation,
            index_generation=bumped.index_generation,
            skipped=tuple(skipped),
        )


def _current_groups(root: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
    groups = root.get("groups")
    if not isinstance(groups, Sequence):
        return ()
    return tuple(group for group in groups if isinstance(group, Mapping))


def _segments(root: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
    segments = root.get("segments")
    if not isinstance(segments, Sequence):
        return ()
    return tuple(segment for segment in segments if isinstance(segment, Mapping))


def _outcome_counts(outcome: object) -> dict[str, int]:
    if isinstance(outcome, Mapping):
        return {
            key: int(outcome.get(key) or 0)
            for key in ("inserted", "updated", "unchanged", "deleted")
        }
    return {
        key: int(getattr(outcome, key, 0) or 0)
        for key in ("inserted", "updated", "unchanged", "deleted")
    }


def _outcome_changed(outcome: object) -> int:
    return _changed_counts(_outcome_counts(outcome))


def _changed_counts(counts: Mapping[str, int]) -> int:
    return int(counts.get("inserted", 0)) + int(counts.get("updated", 0)) + int(
        counts.get("deleted", 0)
    )


def _add_counts(left: Mapping[str, int], right: Mapping[str, int]) -> dict[str, int]:
    return {
        key: int(left.get(key, 0)) + int(right.get(key, 0))
        for key in ("inserted", "updated", "unchanged", "deleted")
    }
