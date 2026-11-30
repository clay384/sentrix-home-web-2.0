"""ADR-001 的统一读取视图：timeline / search / Agent read_memory 共用。

职责只有一件事：把“发布快照”和“当前权威状态”拼成一个可解释的视图。

- 发布文档的 ``summary`` / ``content_items`` 是不可变快照；只有依赖版本仍与当前成员
  一致时才可作为当前内容。
- 资产存活、事件成员、face 归属与 ``identity_state``、用户修正、时地原始字段以权威表
  当前值为准。
- 快照过期时返回 ``stale_reason``，并用当前合法成员/实时结构化字段兜底；不重算、
  不发布新文档、不回退旧摘要。

这里只做短只读事务内的拼装，不调用模型、不写库。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from sentrix.application.memories.video_memory_view import (
    VideoAssetView,
    VideoFrameView,
    VideoGroupView,
    VideoMemoryViews,
    VideoSceneView,
)
from sentrix.domain.identity.identity_policy import occurrence_label, release_name
from sentrix.domain.identity.models import PersonOccurrenceRecord
from sentrix.domain.identity.ports import FaceRepository
from sentrix.domain.media.memory_refs import (
    IMAGE_ASSET,
    IMAGE_EVENT_DOCUMENT,
    MAX_REDIRECT_HOPS,
    TEXT_ASSET,
    VIDEO_ASSET,
    VIDEO_GROUP,
    VIDEO_KEYFRAME,
    VIDEO_SCENE,
    VIEW_POLICY_VERSION,
    MemoryObjectRef,
    ObjectKind,
    ReadViewStamp,
    fingerprint,
    stable_person_label,
)
from sentrix.domain.media.models import Asset, MediaType, Observation
from sentrix.domain.media.ports import AssetRepository, ObservationRepository
from sentrix.domain.media.scenes import KEYFRAME_DERIVED_KIND
from sentrix.domain.media.source_metadata import SourceMetadata
from sentrix.domain.memories.events import (
    EventContentItem,
    EventCoverage,
    EventDocument,
    EventParticipantRecord,
    EventPlaceProjection,
    EventRecord,
    EventTimeProjection,
)
from sentrix.domain.memories.ports import (
    EventDocumentRepository,
    EventParticipantRepository,
    EventRepository,
)
from sentrix.domain.places.models import Place
from sentrix.domain.places.ports import AssetPlaceRepository
from sentrix.infrastructure.persistence.repositories.scope_versions import SqliteScopeVersions


@dataclass(frozen=True, slots=True)
class EventMemberView:
    ref: MemoryObjectRef
    media_type: str
    captured_at: datetime | None
    text: str
    #: 成员资产自己的地点（含 precise_address）。事件级 place 是事件投影；
    #: 用户问「这是哪里」时，答案常在成员资产的地址上。
    place: str = ""
    #: 用户要「找照片/列出照片」时，答案正文要写出真实文件名（ATM list 按文件名词表打分）。
    file_name: str = ""
    person_labels: tuple[str, ...] = ()
    valid: bool = True


@dataclass(frozen=True, slots=True)
class EventPersonView:
    person_id: str
    label: str
    name: str
    identity_states: tuple[str, ...]
    descriptions: tuple[str, ...]
    occurrence_count: int
    pending: bool
    source: str = "occurrence"


@dataclass(frozen=True, slots=True)
class EventReadView:
    ref: MemoryObjectRef
    stamp: ReadViewStamp
    title: str
    event_type: str
    summary: str
    short_summary: str
    content_items: tuple[EventContentItem, ...]
    members: tuple[EventMemberView, ...]
    people: tuple[EventPersonView, ...]
    time: EventTimeProjection
    place: EventPlaceProjection
    coverage: EventCoverage
    dependencies: Mapping[str, str]
    evidence_refs: tuple[str, ...]
    published_document_id: str = ""
    published_revision: int = 0
    summary_source: str = ""
    summary_state: str = ""
    stale_reason: str = ""
    redirect_chain: tuple[str, ...] = ()

    @property
    def summary_usable(self) -> bool:
        return bool(self.summary) and not self.stale_reason


@dataclass(frozen=True, slots=True)
class PersonOccurrenceView:
    face_instance_id: str
    person_id: str
    label: str
    name: str
    identity_state: str
    description: str
    bbox: tuple[float, ...] = ()
    evidence_refs: tuple[str, ...] = ()

    @property
    def pending(self) -> bool:
        return not self.name


@dataclass(frozen=True, slots=True)
class AssetReadView:
    ref: MemoryObjectRef
    stamp: ReadViewStamp
    file_name: str
    media_type: str
    captured_at: datetime | None
    captured_location: str
    size_bytes: int
    observations: tuple[Observation, ...]
    selected: Observation | None
    place: Place | None
    occurrences: tuple[PersonOccurrenceView, ...]
    event_refs: tuple[MemoryObjectRef, ...] = ()
    stale_reason: str = ""
    external_source_id: str = ""
    source_metadata: SourceMetadata = field(default_factory=SourceMetadata)


def _member_current(observation: Observation) -> tuple[str, int, str]:
    return (observation.id, observation.revision, observation.asset_id)


def _document_members_match(
    document: EventDocument,
    observations: Mapping[str, Observation],
    assets: Mapping[str, Asset],
) -> bool:
    if not document.members:
        return False
    if len(observations) != len(document.members):
        return False
    for member in document.members:
        observer = observations.get(member.observation_id)
        if observer is None or member.asset_id not in assets:
            return False
        if member.observation_revision > 0 and observer.revision != member.observation_revision:
            return False
    return True


def _content_refs(
    items: Sequence[EventContentItem], observations: Mapping[str, Observation]
) -> tuple[str, ...]:
    refs: list[str] = []
    for item in items:
        observer = observations.get(item.observation_id)
        if observer is None or observer.asset_id != item.asset_id:
            continue
        refs.append(f"observation:{item.observation_id}@{observer.revision}")
    return tuple(dict.fromkeys(refs))


class ReadMemoryViews:
    def __init__(
        self,
        *,
        assets: AssetRepository,
        observations: ObservationRepository,
        events: EventRepository,
        documents: EventDocumentRepository,
        participants: EventParticipantRepository,
        faces: FaceRepository,
        places: AssetPlaceRepository,
        versions: SqliteScopeVersions,
        video: VideoMemoryViews | None = None,
    ) -> None:
        self._assets = assets
        self._observations = observations
        self._events = events
        self._documents = documents
        self._participants = participants
        self._faces = faces
        self._places = places
        self._versions = versions
        self._video = video

    def stamp(self, scope_id: str) -> ReadViewStamp:
        version = self._versions.get(scope_id)
        return ReadViewStamp(
            view_version=f"{VIEW_POLICY_VERSION}:{version.content_generation or 0}",
            authority_fingerprint="",
            content_generation=version.content_generation,
            index_generations=dict(version.index_generations),
        )

    # ---- 视频来源判别（读取前先确认来源，不把视频组当图片事件） ----------

    def event_source_kind(self, event_id: str) -> str:
        if ":group:" in event_id:
            return VIDEO_GROUP
        event = self._events.get(event_id)
        if event is not None and event.source_type == "video_scene":
            return VIDEO_SCENE
        return IMAGE_EVENT_DOCUMENT

    def asset_source_kind(self, asset_id: str) -> str:
        asset = self._assets.get(asset_id)
        if asset is None:
            return IMAGE_ASSET
        if asset.parent_asset_id and asset.derived_kind == KEYFRAME_DERIVED_KIND:
            return VIDEO_KEYFRAME
        if asset.media_type is MediaType.TEXT:
            return TEXT_ASSET
        if asset.media_type is MediaType.VIDEO:
            return VIDEO_ASSET
        return IMAGE_ASSET

    def video_group(self, group_id: str, *, scope_id: str, video_id: str = "") -> VideoGroupView | None:
        return self._video.group(group_id, scope_id=scope_id, video_id=video_id) if self._video else None

    def video_scene(self, scene_id: str, *, scope_id: str) -> VideoSceneView | None:
        return self._video.scene(scene_id, scope_id=scope_id) if self._video else None

    def video_asset(self, video_id: str, *, scope_id: str) -> VideoAssetView | None:
        return self._video.source_asset(video_id, scope_id=scope_id) if self._video else None

    def video_frame(self, frame_id: str, *, scope_id: str) -> VideoFrameView | None:
        return self._video.frame(frame_id, scope_id=scope_id) if self._video else None

    # ---- 事件 -----------------------------------------------------------

    def event(self, event_id: str, *, scope_id: str) -> EventReadView | None:
        chain: list[str] = []
        current_id = event_id
        seen: set[str] = set()
        for _ in range(MAX_REDIRECT_HOPS + 1):
            if current_id in seen:
                return self._stale_event(scope_id, event_id, chain, "redirect_cycle")
            seen.add(current_id)
            target = self._documents.redirect_target(current_id)
            if not target:
                break
            chain.append(target)
            current_id = target
        else:
            return self._stale_event(scope_id, event_id, chain, "redirect_limit")

        event = self._events.get(current_id)
        if event is None or (scope_id and event.scope_id != scope_id):
            return self._stale_event(scope_id, event_id, chain, "event_missing_or_cross_scope")
        # 空 scope 表示全部相册；引用仍用对象真实 scope，授权与关联读取都按它。
        effective_scope = scope_id or event.scope_id

        observation_ids = tuple(self._events.observation_ids(current_id))
        observations = {
            observation.id: observation
            for observation in self._observations.get_many(observation_ids).values()
        }
        asset_ids = tuple(dict.fromkeys(observation.asset_id for observation in observations.values()))
        assets = {asset.id: asset for asset in self._assets.get_many(asset_ids).values()}
        document = self._documents.active_for_event(current_id)
        participants = tuple(self._participants.list_participants(current_id))
        stamp = self.stamp(effective_scope)

        reasons: list[str] = []
        if document is None:
            reasons.append("event_document_not_ready")
            document = None
        elif not _document_members_match(document, observations, assets):
            reasons.append("document_members_changed")

        members = self._members(observations, assets)
        people = self._people(effective_scope, observations, participants)
        title = event.title or (document.title if document is not None else "")
        event_type = event.event_type or ""
        summary = document.summary if document is not None and not reasons else ""
        short_summary = document.short_summary if document is not None and not reasons else ""
        # 正文条目逐条核对成员与 observation_revision；过期只影响 summary，
        # 仍有效的条目照常返回，不能把整篇正文一起丢掉。
        content_items = (
            tuple(
                item
                for item in document.content_items
                if item.observation_id in observations
                and item.asset_id in assets
                and (
                    item.observation_revision <= 0
                    or observations[item.observation_id].revision == item.observation_revision
                )
            )
            if document is not None
            else ()
        )
        time = document.time if document is not None else self._event_time(event)
        place = document.place if document is not None else EventPlaceProjection(display_place=event.place)
        coverage = document.coverage if document is not None else EventCoverage(
            included_members=len(members), excluded_members=0
        )
        dependencies = dict(document.dependencies) if document is not None else {}
        evidence_refs = (
            tuple(document.time.evidence_refs) + tuple(document.place.evidence_refs)
            if document is not None
            else ()
        )
        evidence_refs = tuple(dict.fromkeys(evidence_refs)) + _content_refs(content_items, observations)

        ref = MemoryObjectRef(
            object_kind=ObjectKind.EVENT,
            scope_id=effective_scope,
            object_id=current_id,
            document_id=document.id if document is not None else "",
            document_revision=document.revision if document is not None else 0,
            view_version=stamp.view_version,
            authority_fingerprint="",
            redirect_chain=tuple(chain),
            stale=bool(reasons),
            stale_reason=reasons[0] if reasons else "",
        )
        authority = fingerprint(
            {
                "event": (
                    event.id,
                    event.title,
                    event.event_type,
                    event.time_start,
                    event.time_end,
                    event.place,
                ),
                "members": sorted(_member_current(observation) for observation in observations.values()),
                "document": (ref.document_id, ref.document_revision),
                "participants": [
                    (item.person_id, item.person_status, item.person_name)
                    for item in participants
                ],
                # 人脸归属/描述也是投影依赖：只靠 document_id 不能证明人物没变。
                "people": [
                    (
                        person.person_id,
                        tuple(person.identity_states),
                        tuple(person.descriptions),
                        person.name,
                    )
                    for person in people
                ],
                "stale": reasons,
            }
        )
        ref = MemoryObjectRef(
            object_kind=ObjectKind.EVENT,
            scope_id=effective_scope,
            object_id=current_id,
            document_id=document.id if document is not None else "",
            document_revision=document.revision if document is not None else 0,
            view_version=stamp.view_version,
            authority_fingerprint=authority,
            redirect_chain=tuple(chain),
            stale=bool(reasons),
            stale_reason=ref.stale_reason,
        )
        return EventReadView(
            ref=ref,
            stamp=ReadViewStamp(
                view_version=stamp.view_version,
                authority_fingerprint=authority,
                content_generation=stamp.content_generation,
                index_generations=stamp.index_generations,
            ),
            title=title,
            event_type=event_type,
            summary=summary,
            short_summary=short_summary,
            content_items=content_items,
            members=members,
            people=people,
            time=time,
            place=place,
            coverage=coverage,
            dependencies=dependencies,
            evidence_refs=evidence_refs,
            published_document_id=ref.document_id,
            published_revision=ref.document_revision,
            summary_source=document.summary_source if document is not None else "",
            summary_state=document.summary_state if document is not None else "",
            stale_reason=reasons[0] if reasons else "",
            redirect_chain=tuple(chain),
        )

    def _stale_event(
        self, scope_id: str, event_id: str, chain: Sequence[str], reason: str
    ) -> EventReadView:
        stamp = self.stamp(scope_id)
        ref = MemoryObjectRef(
            object_kind=ObjectKind.EVENT,
            scope_id=scope_id,
            object_id=event_id,
            view_version=stamp.view_version,
            redirect_chain=tuple(chain),
            stale=True,
            stale_reason=reason,
        )
        return EventReadView(
            ref=ref,
            stamp=stamp,
            title="",
            event_type="",
            summary="",
            short_summary="",
            content_items=(),
            members=(),
            people=(),
            time=EventTimeProjection(),
            place=EventPlaceProjection(),
            coverage=EventCoverage(),
            dependencies={},
            evidence_refs=(),
            stale_reason=reason,
            redirect_chain=tuple(chain),
        )

    @staticmethod
    def _event_time(event: EventRecord) -> EventTimeProjection:
        return EventTimeProjection(
            capture_start=event.time_start,
            capture_end=event.time_end,
            precision="unknown",
            comparable=event.time_start is not None and event.time_end is not None,
        )

    def _members(
        self, observations: Mapping[str, Observation], assets: Mapping[str, Asset]
    ) -> tuple[EventMemberView, ...]:
        rows: list[EventMemberView] = []
        asset_ids = [item.asset_id for item in observations.values()]
        places: dict[str, object] = {}
        # SQLite 变量上限是 999；大事件（相册里上千张）必须分块查地址。
        for start in range(0, len(asset_ids), 500):
            places.update(self._places.get_many(asset_ids[start : start + 500]))
        for observation in observations.values():
            asset = assets.get(observation.asset_id)
            if asset is None:
                continue
            text = observation.detail_caption or observation.short_caption or observation.caption
            rows.append(
                EventMemberView(
                    ref=MemoryObjectRef(
                        object_kind=ObjectKind.ASSET,
                        scope_id=asset.scope_id,
                        object_id=asset.id,
                        content_sha256=asset.content_sha256,
                        observation_id=observation.id,
                        observation_revision=observation.revision,
                        active_build_id=observation.active_build_id,
                    ),
                    media_type=str(asset.media_type),
                    captured_at=asset.captured_at,
                    text=text,
                    place=(
                        places[observation.asset_id].display()
                        if observation.asset_id in places
                        else ""
                    ),
                    file_name=asset.file_name,
                )
            )
        rows.sort(key=lambda item: (item.captured_at is None, item.captured_at, item.ref.object_id))
        return tuple(rows)

    def _people(
        self,
        scope_id: str,
        observations: Mapping[str, Observation],
        participants: Sequence[EventParticipantRecord],
    ) -> tuple[EventPersonView, ...]:
        """人物姓名只按当前 face_instance 重新验证，不沿用发布快照的聚合姓名。"""
        grouped: dict[str, dict[str, object]] = {}
        seen_faces: set[str] = set()
        for asset_id in dict.fromkeys(item.asset_id for item in observations.values()):
            for record in self._faces.list_occurrences(
                scope_id=scope_id, asset_id=asset_id, limit=200
            ):
                if not record.person_id or record.face_instance_id in seen_faces:
                    continue
                seen_faces.add(record.face_instance_id)
                group = grouped.setdefault(
                    record.person_id,
                    {"states": set(), "descriptions": [], "count": 0, "name": ""},
                )
                states = group["states"]
                assert isinstance(states, set)
                states.add(record.identity_state)
                descriptions = group["descriptions"]
                assert isinstance(descriptions, list)
                if record.description and record.description not in descriptions:
                    descriptions.append(record.description)
                group["count"] = int(group["count"]) + 1  # type: ignore[arg-type]
                name = release_name(record.identity_state, record.display_label)
                if name and not group["name"]:
                    group["name"] = name  # type: ignore[index]
        views: list[EventPersonView] = []
        for person_id, group in grouped.items():
            states = tuple(sorted(str(item) for item in group["states"]))  # type: ignore[union-attr]
            name = str(group["name"] or "")
            views.append(
                EventPersonView(
                    person_id=person_id,
                    label=name or stable_person_label(person_id),
                    name=name,
                    identity_states=states,
                    descriptions=tuple(str(item) for item in group["descriptions"]),  # type: ignore[union-attr]
                    occurrence_count=int(group["count"]),  # type: ignore[arg-type]
                    pending=not bool(name),
                    source="occurrence",
                )
            )
        for participant in participants:
            if participant.person_id in grouped:
                # 有同人 face 时，confirmed participant 不能覆盖出现状态；
                # 这里不把姓名扩散到 candidate。
                continue
            name = (
                participant.person_name
                if participant.person_status == "confirmed" and participant.person_name
                else ""
            )
            views.append(
                EventPersonView(
                    person_id=participant.person_id,
                    label=name or stable_person_label(participant.person_id),
                    name=name,
                    identity_states=(),
                    descriptions=(),
                    occurrence_count=0,
                    pending=not bool(name),
                    source="event_participant",
                )
            )
        return tuple(
            sorted(
                views,
                key=lambda item: (not bool(item.name), item.pending, item.person_id, item.label),
            )
        )

    # ---- 资产 -----------------------------------------------------------

    def asset(self, asset_id: str, *, scope_id: str) -> AssetReadView | None:
        asset = self._assets.get(asset_id)
        if asset is None or (scope_id and asset.scope_id != scope_id):
            return None
        effective_scope = scope_id or asset.scope_id
        observations = tuple(
            sorted(
                self._observations.list_by_asset(asset_id),
                key=lambda item: (item.revision, item.updated_at),
                reverse=True,
            )
        )
        active = tuple(item for item in observations if item.active_build_id)
        selected = active[0] if active else (observations[0] if observations else None)
        reasons: list[str] = []
        if not observations:
            reasons.append("observation_missing")
        elif asset.media_type is MediaType.TEXT:
            if not selected.source_text:
                reasons.append("source_text_missing")
        elif not active:
            reasons.append("observation_not_active")
        occurrences = tuple(
            self._occurrences(
                self._faces.list_occurrences(
                    scope_id=effective_scope,
                    asset_id=asset_id,
                    limit=200,
                )
            )
        )
        event_ids: list[str] = []
        # 只把**当前有效观察**映射回事件；旧 observation 不能再把当前资产串到旧事件上。
        effective_observations = active or observations
        if effective_observations:
            mapping = self._events.events_for_observations(
                [item.id for item in effective_observations]
            )
            for ids in mapping.values():
                event_ids.extend(ids)
        unique_events = tuple(dict.fromkeys(event_ids))
        documents = self._documents.active_for_events(unique_events) if unique_events else {}
        event_refs = tuple(
            MemoryObjectRef(
                object_kind=ObjectKind.EVENT,
                scope_id=effective_scope,
                object_id=event_id,
                document_id=documents[event_id].id if event_id in documents else "",
                document_revision=documents[event_id].revision if event_id in documents else 0,
                stale=event_id not in documents,
                stale_reason="" if event_id in documents else "event_document_not_ready",
            )
            for event_id in unique_events
        )
        place = self._places.get(asset_id)
        stamp = self.stamp(effective_scope)
        authority = fingerprint(
            {
                "asset": (asset.id, asset.content_sha256, asset.captured_at, asset.status, asset.media_type),
                "observations": [
                    (item.id, item.revision, item.active_build_id, item.updated_at)
                    for item in observations
                ],
                "place": (
                    place.admin.province,
                    place.admin.city,
                    place.admin.district,
                    place.nearest.township,
                    place.nearest.locality,
                )
                if place is not None
                else (),
                "occurrences": [
                    (item.face_instance_id, item.identity_state, item.person_id)
                    for item in occurrences
                ],
                "events": [(item.object_id, item.document_id, item.document_revision) for item in event_refs],
            }
        )
        ref = MemoryObjectRef(
            object_kind=ObjectKind.ASSET,
            scope_id=effective_scope,
            object_id=asset.id,
            source_kind=TEXT_ASSET if asset.media_type is MediaType.TEXT else "",
            root_asset_id=asset.id if asset.media_type is MediaType.TEXT else "",
            native_locator={"external_source_id": asset.external_source_id or asset.id}
            if asset.media_type is MediaType.TEXT else {},
            read_fingerprint=asset.content_sha256 if asset.media_type is MediaType.TEXT else "",
            content_sha256=asset.content_sha256,
            observation_id=selected.id if selected is not None else "",
            observation_revision=selected.revision if selected is not None else 0,
            active_build_id=selected.active_build_id if selected is not None else "",
            view_version=stamp.view_version,
            authority_fingerprint=authority,
            stale=bool(reasons),
            stale_reason=reasons[0] if reasons else "",
        )
        return AssetReadView(
            ref=ref,
            stamp=ReadViewStamp(
                view_version=stamp.view_version,
                authority_fingerprint=authority,
                content_generation=stamp.content_generation,
                index_generations=stamp.index_generations,
            ),
            file_name=asset.file_name,
            external_source_id=asset.external_source_id or asset.id,
            source_metadata=asset.source_metadata,
            media_type=str(asset.media_type),
            captured_at=asset.captured_at,
            captured_location=asset.captured_location.as_text() if asset.captured_location else "",
            size_bytes=asset.size_bytes,
            observations=observations,
            selected=selected,
            place=place,
            occurrences=occurrences,
            event_refs=event_refs,
            stale_reason=reasons[0] if reasons else "",
        )

    @staticmethod
    def _occurrences(records: Sequence[PersonOccurrenceRecord]) -> tuple[PersonOccurrenceView, ...]:
        return tuple(
            PersonOccurrenceView(
                face_instance_id=record.face_instance_id,
                person_id=record.person_id or "",
                label=occurrence_label(record),
                name=release_name(record.identity_state, record.display_label),
                identity_state=record.identity_state,
                description=record.description,
                bbox=record.bbox,
                evidence_refs=record.evidence_refs,
            )
            for record in records
        )
