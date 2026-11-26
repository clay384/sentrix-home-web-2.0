"""一次查询的编译：把 SearchRequest 变成「可执行资格 + 明确拒绝」。

这一层只做三件事，不建通用查询 DSL：

1. **能力核对**：未接入的字段/来源/模态明确 rejected，不静默丢；
2. **时间一次编译**：结构化 time_range 与 filters.time 走同一个编译器，非法/反向/
   缺参考日期直接 invalid（调用方不得撤掉过滤继续查）；
3. **候选资格先于 top-k**：按硬条件在仓储侧算出可访问资产/事件集合，通道只在资格内
   排名。事件按 witness 判：``event_members`` 允许不同成员分别满足，``same_asset``
   要求同一条成员支持全部成员级条件；事件自身字段只作事件级证据。

纯规则之外只调用仓储读取，不调用模型、不写库。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from sentrix.domain.assistant.models import AmbiguousPersonName
from sentrix.domain.assistant.ports import PersonDirectory
from sentrix.domain.identity.ports import FaceRepository
from sentrix.domain.media.capture_time import within_time_bounds
from sentrix.domain.media.models import MediaType, Observation
from sentrix.domain.media.ports import AssetRepository, ObservationRepository, VideoRepository
from sentrix.domain.memories.events import EventDocument
from sentrix.domain.memories.ports import EventDocumentRepository
from sentrix.domain.places.aliases import PlaceAliases
from sentrix.domain.places.matching import place_admin_matches
from sentrix.domain.places.ports import AssetPlaceRepository
from sentrix.domain.retrieval.lexical import normalize_text
from sentrix.domain.retrieval.memory_search import (
    EVENT_EXACT_FIELD_TYPES,
    ConditionScope,
    SearchGranularity,
    SearchRequest,
)
from sentrix.domain.retrieval.time_expression import TimeCompilation, compile_time_expression

#: 一次资格扫描的上限。与 metadata 通道的 ``ASSET_SCAN_LIMIT`` 同一口径：它是
#: 「一次扫完」的上界，不是有语义的配额。
ELIGIBILITY_SCAN_LIMIT = 100_000
EVENT_SCAN_LIMIT = 100_000

#: 事件文档里可以被公开 exact 真正匹配的字段组。
EVENT_EXACT_FIELDS = EVENT_EXACT_FIELD_TYPES | frozenset(
    {
        "place",
        "caption",
        "short_caption",
        "detail_caption",
        "ocr",
        "tags",
        "entities",
        "source_text",
        "activity",
        "object",
        "clothing",
    }
)

#: occurrence_time_state 里可以当作「明确发生时间」的状态。
EXPLICIT_OCCURRENCE_STATES = frozenset({"explicit", "provided", "declared", "known", "inferred"})


@dataclass(frozen=True, slots=True)
class EventWitness:
    """一条事件通过资格判定的依据；用于 matched_fields / witness_refs。"""

    member_asset_id: str
    member_observation_id: str
    fields: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CompiledQuery:
    request: SearchRequest
    query: str = ""
    has_content: bool = False
    media: tuple[MediaType, ...] = ()
    time: TimeCompilation | None = None
    time_role: str = "capture"
    person_sets: tuple[frozenset[str], ...] = ()
    linked_person_assets: frozenset[str] | None = None
    eligible_assets: frozenset[str] | None = None
    eligible_events: frozenset[str] | None = None
    event_witnesses: Mapping[str, tuple[EventWitness, ...]] = field(default_factory=dict)
    #: 可访问的源视频（root）与当前 root 引用的组。视频组/场景/帧不能脱离 root 解释。
    video_roots: frozenset[str] | None = None
    video_groups: frozenset[str] | None = None
    #: ``same_segment`` 的真实片段 witness：group_id → 落在该组记录区间内的 segment_id。
    segment_witnesses: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    scene: str = ""
    exactly: bool = False
    exact_field_types: tuple[str, ...] = ()
    applied_filters: tuple[str, ...] = ()
    unsupported: tuple[str, ...] = ()
    invalid_reason: str = ""
    coverage: Mapping[str, object] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.unsupported and not self.invalid_reason

    @property
    def bounds(self) -> tuple[datetime, datetime] | None:
        return self.time.bounds if self.time is not None else None

    @property
    def time_strict(self) -> bool:
        return bool(self.request.filters.time_strict)


class MemoryQueryCompiler:
    def __init__(
        self,
        *,
        assets: AssetRepository,
        observations: ObservationRepository,
        events: EventDocumentRepository,
        places: AssetPlaceRepository,
        aliases: PlaceAliases,
        people: PersonDirectory,
        faces: FaceRepository,
        video: VideoRepository | None = None,
    ) -> None:
        self._assets = assets
        self._observations = observations
        self._events = events
        self._places = places
        self._aliases = aliases
        self._people = people
        self._faces = faces
        self._video = video

    @property
    def aliases(self) -> PlaceAliases:
        return self._aliases

    def scope_assets(self, scope_id: str):
        return self._assets.list_by_scope(scope_id or None, ELIGIBILITY_SCAN_LIMIT)

    def scope_events(self, scope_id: str):
        return self._events.list_active(scope_id or None, limit=EVENT_SCAN_LIMIT)

    def compile(self, request: SearchRequest, *, scope_id: str) -> CompiledQuery:
        problems = request.unsupported()
        if request.match.value == "exact":
            for item in request.filters.fields:
                if (
                    request.granularity is SearchGranularity.EVENT
                    and item not in EVENT_EXACT_FIELDS
                ):
                    problems = (*problems, f"unsupported_event_exact_field:{item}")
                elif (
                    request.granularity is SearchGranularity.ASSET
                    and item in EVENT_EXACT_FIELD_TYPES
                ):
                    problems = (*problems, f"unsupported_asset_exact_field:{item}")
        if request.match.value == "exact" and not request.exact_field_types():
            problems = (*problems, "empty_exact_field_space")
        if problems:
            return CompiledQuery(
                request=request,
                query=request.query.strip(),
                exact_field_types=request.exact_field_types() if request.match.value == "exact" else (),
                unsupported=tuple(dict.fromkeys(problems)),
                coverage={"execution_complete": False, "invalid_request": True},
            )

        time = self._compile_time(request)
        if time is not None and not time.ok:
            return CompiledQuery(
                request=request,
                query=request.query.strip(),
                time=time,
                time_role=request.filters.time_role,
                invalid_reason=time.invalid_reason or "invalid_time_expression",
                coverage={
                    "execution_complete": False,
                    "invalid_request": True,
                    "invalid_time_expression": time.invalid_reason,
                },
            )

        media = self._media_types(request)
        if isinstance(media, str):
            return CompiledQuery(
                request=request,
                query=request.query.strip(),
                invalid_reason=media,
                coverage={"execution_complete": False, "invalid_request": True},
            )

        person_sets, linked, person_error = self._person_sets(request, scope_id)
        if person_error:
            return CompiledQuery(
                request=request,
                query=request.query.strip(),
                media=media,
                time=time,
                person_sets=person_sets,
                time_role=request.filters.time_role,
                invalid_reason=person_error,
                coverage={"execution_complete": False, "invalid_request": True},
            )

        if not request.query.strip() and not (
            time is not None
            or request.filters.place
            or request.filters.scene
            or person_sets
            or request.modalities
            or request.filters.media_types
        ):
            # 只有 fields/content_sources（或全部为空之外的空壳）不构成有效查询。
            return CompiledQuery(
                request=request,
                query="",
                time=time,
                person_sets=person_sets,
                invalid_reason="no_query_or_conditions",
                coverage={"execution_complete": False, "invalid_request": True},
            )

        applied: list[str] = ["media"]
        if time is not None:
            applied.append("time")
        if request.filters.time_role == "occurrence":
            applied.append("occurrence_time")
        if request.filters.place:
            applied.append("place")
        if request.filters.scene:
            applied.append("scene")
        if person_sets:
            applied.append("person")
        if request.condition_scope is ConditionScope.EVENT_MEMBERS:
            applied.append("event_members")

        exact = request.match.value == "exact"
        compiled = CompiledQuery(
            request=request,
            query=request.query.strip(),
            has_content=bool(request.query.strip()),
            media=media,
            time=time,
            time_role=request.filters.time_role,
            person_sets=person_sets,
            linked_person_assets=linked,
            scene=request.filters.scene.strip(),
            exactly=exact,
            exact_field_types=request.exact_field_types() if exact else (),
            applied_filters=tuple(applied),
        )

        has_video = MediaType.VIDEO in set(media)
        has_image = MediaType.IMAGE in set(media)
        video_roots, video_groups, segment_witnesses = (
            self._video_eligibility(compiled, scope_id=scope_id) if has_video else (None, None, {})
        )
        compiled = self._replace(
            compiled,
            video_roots=video_roots,
            video_groups=video_groups,
            segment_witnesses=segment_witnesses,
        )

        if request.granularity is SearchGranularity.ASSET:
            eligible = self._asset_eligibility(compiled, scope_id=scope_id) if has_image else frozenset()
            return self._replace(compiled, eligible_assets=eligible)
        # 视频组是事件级来源；image-only 才走图片事件文档资格。
        if has_image:
            if request.filters.time_role == "occurrence":
                eligible = self._event_eligibility(compiled, scope_id=scope_id)
                return self._replace(
                    compiled,
                    eligible_events=frozenset(eligible[0]),
                    event_witnesses=eligible[1],
                )
            eligible_events, witnesses = self._event_eligibility(compiled, scope_id=scope_id)
            return self._replace(
                compiled,
                eligible_events=frozenset(eligible_events),
                event_witnesses=witnesses,
            )
        return self._replace(compiled, eligible_events=frozenset())

    # ---- 时间 -----------------------------------------------------------

    def _compile_time(self, request: SearchRequest) -> TimeCompilation | None:
        if request.as_of_date.strip():
            try:
                datetime.fromisoformat(request.as_of_date.strip())
            except ValueError:
                return TimeCompilation(
                    original=request.as_of_date, invalid_reason="invalid_as_of_date"
                )
        start = request.filters.time_start.strip()
        end = request.filters.time_end.strip()
        raw = request.filters.time.strip()
        expression = ""
        if raw and (start or end):
            structured = f"{start} 至 {end}" if start and end else (start or end)
            compiled_raw = compile_time_expression(
                raw, as_of=self._as_of(request), timezone=request.timezone
            )
            compiled_structured = compile_time_expression(
                structured, as_of=self._as_of(request), timezone=request.timezone
            )
            if not compiled_raw.ok or not compiled_structured.ok:
                return compiled_raw if not compiled_raw.ok else compiled_structured
            if compiled_raw.bounds != compiled_structured.bounds:
                return TimeCompilation(
                    original=raw, invalid_reason="conflicting_time_filters"
                )
            return compiled_raw
        if start or end:
            expression = f"{start} 至 {end}" if start and end else (start or end)
        elif raw:
            expression = raw
        if not expression:
            return None
        return compile_time_expression(
            expression, as_of=self._as_of(request), timezone=request.timezone
        )

    @staticmethod
    def _as_of(request: SearchRequest) -> datetime | None:
        if not request.as_of_date.strip():
            return None
        try:
            return datetime.fromisoformat(request.as_of_date.strip())
        except ValueError:
            return None

    def _media_types(self, request: SearchRequest) -> tuple[MediaType, ...] | str:
        def parse(items: Sequence[str]) -> list[MediaType] | str:
            parsed: list[MediaType] = []
            for item in items:
                try:
                    parsed.append(MediaType(str(item)))
                except ValueError:
                    return f"unsupported_modality:{item}"
            return parsed

        modalities = parse(request.modalities)
        if isinstance(modalities, str):
            return modalities
        filter_types = parse(request.filters.media_types)
        if isinstance(filter_types, str):
            return filter_types
        if modalities and filter_types:
            allowed = set(filter_types)
            unique = tuple(dict.fromkeys(item for item in modalities if item in allowed))
            if not unique:
                return "conflicting_media_filters"
            return unique
        unique = tuple(dict.fromkeys([*modalities, *filter_types]))
        # 两者都省略：按本轮已接入的 image/video 执行；text/audio 仍由 unsupported 拒绝。
        return unique or (MediaType.IMAGE, MediaType.VIDEO)

    # ---- 人物与资格 ------------------------------------------------------

    def _person_sets(
        self, request: SearchRequest, scope_id: str
    ) -> tuple[tuple[frozenset[str], ...], frozenset[str] | None, str]:
        sets: list[frozenset[str]] = []
        for name in request.filters.person_names:
            try:
                profile = self._people.lookup(name, scope_id)
            except AmbiguousPersonName:
                return (), None, f"ambiguous_person:{name}"
            if profile is None or not profile.confirmed:
                return (), None, f"unresolved_person:{name}"
            sets.append(frozenset(self._people.asset_ids(profile)))
        for person_id in request.filters.person_ids:
            sets.append(
                frozenset(self._faces.asset_ids_for_person(person_id, scope_id=scope_id))
            )
        if not sets:
            return (), None, ""
        if request.granularity is SearchGranularity.ASSET:
            linked = frozenset().union(*sets)
            for item in sets[1:]:
                linked &= item
            return tuple(sets), linked, ""
        return tuple(sets), None, ""

    def _asset_eligibility(
        self, compiled: CompiledQuery, *, scope_id: str
    ) -> frozenset[str] | None:
        request = compiled.request
        explicit_media = bool(request.modalities or request.filters.media_types)
        restrictive = bool(
            compiled.person_sets
            or (compiled.time is not None and request.filters.time_strict)
            or (request.filters.place and request.filters.place_strict)
            or explicit_media
        )
        if not restrictive:
            return None
        if compiled.linked_person_assets is not None:
            candidates = self._assets.get_many(sorted(compiled.linked_person_assets)).values()
        else:
            candidates = self._assets.list_by_scope(scope_id or None, ELIGIBILITY_SCAN_LIMIT)
        allowed_media = set(compiled.media)
        places = self._places.get_many([asset.id for asset in candidates])
        eligible: set[str] = set()
        for asset in candidates:
            if scope_id and asset.scope_id != scope_id:
                continue
            # image 表示原始图片来源，不含派生视频帧；关键帧不是独立资产候选。
            if asset.parent_asset_id or asset.derived_kind:
                continue
            if asset.media_type not in allowed_media:
                continue
            if compiled.time is not None and request.filters.time_strict:
                if within_time_bounds(compiled.time.bounds, asset.captured_at) is not True:  # type: ignore[arg-type]
                    continue
            if request.filters.place and request.filters.place_strict:
                resolved = places.get(asset.id)
                if resolved is None or not place_admin_matches(
                    request.filters.place, resolved, self._aliases
                ):
                    continue
            eligible.add(asset.id)
        return frozenset(eligible)

    def _event_eligibility(
        self, compiled: CompiledQuery, *, scope_id: str
    ) -> tuple[set[str], dict[str, tuple[EventWitness, ...]]]:
        request = compiled.request
        restrictive = bool(
            compiled.person_sets
            or compiled.time is not None
            or request.filters.time_role == "occurrence"
            or request.filters.place
            or compiled.scene
        )
        documents = list(self._events.list_active(scope_id or None, limit=EVENT_SCAN_LIMIT))
        if not restrictive:
            return {document.event_id for document in documents}, {}
        observation_ids = [
            member.observation_id
            for document in documents
            for member in document.members
            if member.observation_id
        ]
        observations = self._observations.get_many(observation_ids) if observation_ids else {}
        eligible: set[str] = set()
        witnesses: dict[str, tuple[EventWitness, ...]] = {}
        for document in documents:
            matched, rows = self._event_matches(
                document,
                compiled,
                observations=observations,
            )
            if matched:
                eligible.add(document.event_id)
                witnesses[document.event_id] = rows
        return eligible, witnesses

    def _video_eligibility(
        self, compiled: CompiledQuery, *, scope_id: str
    ) -> tuple[frozenset[str] | None, frozenset[str] | None, Mapping[str, tuple[str, ...]]]:
        """源视频/当前组资格；``same_segment`` 必须由真实定位区间内的片段支持。"""
        if self._video is None:
            return frozenset(), frozenset(), {}
        request = compiled.request
        roots: set[str] = set()
        groups: set[str] = set()
        witnesses: dict[str, tuple[str, ...]] = {}
        for asset in self._assets.list_by_scope(scope_id or None, ELIGIBILITY_SCAN_LIMIT):
            if asset.media_type is not MediaType.VIDEO or asset.parent_asset_id:
                continue
            if scope_id and asset.scope_id != scope_id:
                continue
            if compiled.time is not None and request.filters.time_strict:
                if within_time_bounds(compiled.time.bounds, asset.captured_at) is not True:  # type: ignore[arg-type]
                    continue
            if request.filters.place and request.filters.place_strict:
                resolved = self._places.get(asset.id)
                if resolved is None or not place_admin_matches(
                    request.filters.place, resolved, self._aliases
                ):
                    continue
            roots.add(asset.id)
            root = self._video.read_video_memory_record(asset.id, asset.id)
            if not isinstance(root, Mapping):
                continue
            for group in root.get("groups") or ():
                if not isinstance(group, Mapping):
                    continue
                group_id = str(group.get("group_id") or "")
                if not group_id:
                    continue
                if request.condition_scope is ConditionScope.SAME_SEGMENT:
                    # 只有真实落在该组记录区间内的片段才算 witness；不按“最近一帧”补。
                    rows = _segments_in_group_span(root, group)
                    if not rows:
                        continue
                    witnesses[group_id] = rows
                groups.add(group_id)
        return frozenset(roots), frozenset(groups), witnesses

    def _event_matches(
        self,
        document: EventDocument,
        compiled: CompiledQuery,
        *,
        observations: Mapping[str, Observation],
    ) -> tuple[bool, tuple[EventWitness, ...]]:
        request = compiled.request
        members = [
            member
            for member in document.members
            if self._effective_member(member.observation_id, member.observation_revision, observations)
        ]
        if members and not any(_member_media_ok(member.media_type, compiled.media) for member in members):
            return False, ()
        rows: list[EventWitness] = []

        def witness(member) -> None:
            rows.append(
                EventWitness(
                    member_asset_id=member.asset_id,
                    member_observation_id=member.observation_id,
                )
            )

        # 时间：capture 以成员时间为主要 witness；成员时间全缺时，只有事件自身的
        # 有效拍摄依据才可 fallback（并标明来源），绝不用摘要里的日期。
        if request.filters.time_role == "occurrence":
            occurrence = document.time.occurrence_time
            state = document.time.occurrence_time_state
            if occurrence is None or state not in EXPLICIT_OCCURRENCE_STATES:
                return False, ()
            if compiled.bounds is not None and within_time_bounds(compiled.bounds, occurrence) is not True:
                return False, ()
        elif compiled.bounds is not None:
            dated = [
                member
                for member in members
                if member.captured_at is not None
                and within_time_bounds(compiled.bounds, member.captured_at) is True
            ]
            if not dated:
                if any(member.captured_at is not None for member in members):
                    return False, ()
                if not self._event_time_supports(document, compiled.bounds):
                    return False, ()
            for member in dated:
                witness(member)

        # 地点：只用真实地点/行政区；scene 与「附近」展示串不算。
        if request.filters.place:
            place_rows = [
                member
                for member in members
                if _member_place_matches(request.filters.place, member)
            ]
            if not place_rows and not _document_place_matches(request.filters.place, document):
                return False, ()
            for member in place_rows:
                witness(member)

        if compiled.scene:
            if not _document_scene_matches(compiled.scene, document):
                return False, ()

        if compiled.person_sets:
            if request.condition_scope is ConditionScope.EVENT_MEMBERS:
                for person_set in compiled.person_sets:
                    supporters = [member for member in members if member.asset_id in person_set]
                    if not supporters:
                        return False, ()
                    for member in supporters:
                        witness(member)
            else:
                # same_asset：所有成员级硬条件必须由**同一条**成员支持。
                member_conditions = bool(compiled.bounds is not None or request.filters.place)
                if not member_conditions:
                    supporting = [
                        member
                        for member in members
                        if all(member.asset_id in person_set for person_set in compiled.person_sets)
                    ]
                    if not supporting:
                        return False, ()
                    for member in supporting:
                        witness(member)
                else:
                    supported = False
                    for member in members:
                        if not _member_supports_all(compiled, member):
                            continue
                        supported = True
                        witness(member)
                    if not supported:
                        return False, ()

        if not rows and request.condition_scope is ConditionScope.EVENT_MEMBERS:
            rows = [
                EventWitness(member.asset_id, member.observation_id)
                for member in members
            ]
        unique = tuple(
            dict.fromkeys(
                (row.member_asset_id, row.member_observation_id) for row in rows
            )
        )
        return True, tuple(
            EventWitness(asset_id, observation_id) for asset_id, observation_id in unique
        )

    @staticmethod
    def _effective_member(
        observation_id: str, revision: int, observations: Mapping[str, Observation]
    ) -> bool:
        if not observation_id:
            return False
        observation = observations.get(observation_id)
        if observation is None:
            return False
        return revision <= 0 or observation.revision == revision

    @staticmethod
    def _event_time_supports(
        document: EventDocument, bounds: tuple[datetime, datetime]
    ) -> bool:
        start = document.time.capture_start
        end = document.time.capture_end
        if start is None or document.time.precision in {"", "unknown"}:
            return False
        left = within_time_bounds(bounds, start)
        right = within_time_bounds(bounds, end) if end is not None else left
        # min/max 只能当必要预筛：事件跨度与查询区间有交集才可能由成员支持该范围。
        if left is True or right is True:
            return True
        if start.utcoffset() == bounds[0].utcoffset() and end is not None:
            return start < bounds[1] and end >= bounds[0]
        return False

    @staticmethod
    def _replace(compiled: CompiledQuery, **changes: object) -> CompiledQuery:
        from dataclasses import replace

        return replace(compiled, **changes)


def _as_float(value: object) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _segments_in_group_span(
    root: Mapping[str, object], group: Mapping[str, object]
) -> tuple[str, ...]:
    """只按真实视频秒数判断片段是否落在组记录区间内，不做“最近一帧”推断。"""
    first = _as_float(group.get("first_frame_sec"))
    last = _as_float(group.get("last_frame_sec"))
    if first is None or last is None:
        return ()
    rows: list[str] = []
    segments = root.get("segments")
    if not isinstance(segments, Sequence):
        return ()
    for segment in segments:
        if not isinstance(segment, Mapping):
            continue
        start = _as_float(segment.get("video_start_sec"))
        end = _as_float(segment.get("video_end_sec"))
        if start is None or end is None:
            continue
        if start >= first - 0.001 and end <= last + 0.001:
            segment_id = str(segment.get("segment_id") or "")
            if segment_id:
                rows.append(segment_id)
    return tuple(dict.fromkeys(rows))


def _member_media_ok(media_type: str, allowed: Sequence[MediaType]) -> bool:
    try:
        return MediaType(str(media_type)) in set(allowed)
    except ValueError:
        return False


def _member_place_matches(place: str, member) -> bool:
    wanted = normalize_text(place)
    values = [normalize_text(member.admin_district), normalize_text(member.physical_place)]
    return bool(wanted) and any(wanted in value for value in values if value)


def _document_place_matches(place: str, document: EventDocument) -> bool:
    wanted = normalize_text(place)
    if not wanted:
        return False
    values = [normalize_text(document.place.admin_district)]
    values.extend(normalize_text(item) for item in document.place.physical_locations)
    return any(wanted in value for value in values if value)


def _document_scene_matches(scene: str, document: EventDocument) -> bool:
    wanted = normalize_text(scene)
    if not wanted:
        return False
    values = [normalize_text(item) for item in document.place.scene]
    values.extend(normalize_text(member.scene) for member in document.members)
    return any(wanted in value for value in values if value)


def _member_supports_all(compiled: CompiledQuery, member) -> bool:
    """same_asset 的成员级条件：时间、地点、人物都必须由这条成员支持。"""
    request = compiled.request
    if compiled.bounds is not None and within_time_bounds(compiled.bounds, member.captured_at) is not True:
        return False
    if request.filters.place and not _member_place_matches(request.filters.place, member):
        return False
    if compiled.person_sets and not all(member.asset_id in item for item in compiled.person_sets):
        return False
    return True


__all__ = [
    "CompiledQuery",
    "ELIGIBILITY_SCAN_LIMIT",
    "EVENT_EXACT_FIELDS",
    "EventWitness",
    "MemoryQueryCompiler",
]
