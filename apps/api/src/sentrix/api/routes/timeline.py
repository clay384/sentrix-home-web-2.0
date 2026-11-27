"""时间线端点。只做 HTTP 映射：读取在 ``application/memories/read_timeline.py``，
批量导入在 ``application/media/import_album.py``。"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict
from datetime import UTC, date, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from sentrix.api.deps import get_container
from sentrix.api.routes.family import TRIGGER_INGEST, run_family_graph_for_scope
from sentrix.api.routes.identity import _confirmed_person_events
from sentrix.api.routes.insights import run_insights_for_scope
from sentrix.api.schemas.family import FamilyRunResponse
from sentrix.api.schemas.operations import OperationCancellationResponse
from sentrix.api.schemas.timeline import (
    AssetImportBatchResponse,
    AssetImportRequest,
    CalendarDay,
    CalendarMonth,
    CalendarYear,
    EventSearchHit,
    EventSearchMember,
    EventSearchResponse,
    ImportBatchRequest,
    ImportBatchResponse,
    ImportFailure,
    ImportProgressResponse,
    InsightCounts,
    MemoryGraphBuildResponse,
    PipelineProcessRequest,
    PipelineProcessResponse,
    PipelineStageSpan,
    TimelineCalendarResponse,
    TimelineDay,
    TimelineDocument,
    TimelineDocumentContentItem,
    TimelineDocumentParticipant,
    TimelineEvent,
    TimelineEventSummary,
    TimelinePhoto,
    TimelineResponse,
)
from sentrix.application.media.import_album import (
    AlbumImportRequest,
    AlbumProcessRequest,
    ImportAlbum,
    ProcessAlbumPipeline,
)
from sentrix.application.media.stage_timing import StageTimings
from sentrix.application.media.track_import import TrackImport
from sentrix.application.memories.read_timeline import (
    DEFAULT_LIMIT,
    MAX_LIMIT,
    ReadTimeline,
    TimelineDocumentProjection,
    _document_projection,
)
from sentrix.application.memories.read_timeline import (
    TimelineEvent as TimelineEventResult,
)
from sentrix.application.memories.read_timeline import (
    TimelineEventSummary as TimelineEventSummaryResult,
)
from sentrix.application.memories.search_events import SearchEventDocuments
from sentrix.application.memories.summarize_event import SummarizeEvent
from sentrix.bootstrap.container import Container
from sentrix.bootstrap.import_wiring import (
    _event_document_publisher,
    build_import_assets,
    refresh_memory_graph,
)
from sentrix.domain.media.progress import OperationCancelled

log = logging.getLogger("sentrix.api.timeline")

router = APIRouter(tags=["timeline"])


def _string_list(value: object) -> list[str]:
    return [str(item) for item in value] if isinstance(value, (list, tuple)) else []


def _int_value(value: object) -> int:
    if isinstance(value, (int, float, str)):
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0
    return 0


def _document_payload(
    document: TimelineDocumentProjection | None,
) -> TimelineDocument | None:
    if document is None:
        return None
    return TimelineDocument(
        document_id=document.document_id,
        revision=document.revision,
        doc_version=document.doc_version,
        title=document.title,
        short_summary=document.short_summary,
        summary_source=document.summary_source,
        summary_state=document.summary_state,
        source_modalities=list(document.source_modalities),
        time_basis=document.time_basis,
        display_time=document.display_time,
        capture_start=document.capture_start.isoformat() if document.capture_start else None,
        capture_end=document.capture_end.isoformat() if document.capture_end else None,
        precision=document.precision,
        timezone_state=document.timezone_state,
        member_dates=list(document.member_dates),
        occurrence_time=document.occurrence_time.isoformat() if document.occurrence_time else None,
        occurrence_time_state=document.occurrence_time_state,
        scene=list(document.scene),
        physical_locations=list(document.physical_locations),
        display_place=document.display_place,
        place_conflict=document.place_conflict,
        participants=[
            TimelineDocumentParticipant(
                person_id=str(item.get("person_id") or ""),
                display_label=str(item.get("display_label") or ""),
                verified_name=str(item.get("verified_name") or ""),
                pending=bool(item.get("pending", True)),
                identity_states=_string_list(item.get("identity_states")),
                descriptions=_string_list(item.get("descriptions")),
                face_instance_ids=_string_list(item.get("face_instance_ids")),
            )
            for item in document.participants
        ],
        content_items=[
            TimelineDocumentContentItem(
                item_id=str(item.get("item_id") or ""),
                text=str(item.get("text") or ""),
                observation_id=str(item.get("observation_id") or ""),
                asset_id=str(item.get("asset_id") or ""),
                observation_revision=_int_value(item.get("observation_revision")),
                source=str(item.get("source") or "observation"),
                state=str(item.get("state") or "effective"),
                evidence_refs=_string_list(item.get("evidence_refs")),
            )
            for item in document.content_items
        ],
        coverage=dict(document.coverage),
        evidence_refs=list(document.evidence_refs),
    )


def _event_payload(event: TimelineEventResult) -> TimelineEvent:
    return TimelineEvent(
        id=event.id,
        title=event.title,
        event_type=event.event_type,
        time_start=event.time_start.isoformat() if event.time_start else None,
        time_end=event.time_end.isoformat() if event.time_end else None,
        admin_district=event.admin_district,
        place=event.place,
        activity=event.activity,
        summary=event.summary,
        confidence=event.confidence,
        photos=[
            TimelinePhoto(
                asset_id=photo.asset_id,
                file_name=photo.file_name,
                captured_at=photo.captured_at.isoformat() if photo.captured_at else None,
                place=photo.place,
            )
            for photo in event.photos
        ],
        timeline_date=event.timeline_date,
        scope_id=event.scope_id,
        document=_document_payload(event.document),
    )


def _summary_payload(event: TimelineEventSummaryResult) -> TimelineEventSummary:
    return TimelineEventSummary(
        id=event.id,
        title=event.title,
        time_start=event.time_start.isoformat() if event.time_start else None,
        time_end=event.time_end.isoformat() if event.time_end else None,
        place=event.place,
        admin_district=event.admin_district,
        summary=event.summary,
        representative_asset_id=event.representative_asset_id,
        representative_media_type=event.representative_media_type,
        asset_count=event.asset_count,
        document=_document_payload(event.document),
    )


def _validate_date(value: str) -> str:
    # ``unknown`` 是没有拍摄时间的事件桶，与 YYYY-MM-DD 一样是服务端的合法筛选值。
    if value in {"", "unknown"}:
        return value
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        raise HTTPException(status_code=422, detail="date must be YYYY-MM-DD") from None
    if parsed.isoformat() != value:
        raise HTTPException(status_code=422, detail="date must be YYYY-MM-DD")
    return value


def _read_timeline(container: Container) -> ReadTimeline:
    return ReadTimeline(
        events=container.event_repository,
        observations=container.observation_repository,
        assets=container.asset_repository,
        places=container.asset_place_repository,
        documents=container.event_documents,
    )


def _summarize_event(container: Container) -> SummarizeEvent:
    """整册导入的批末收尾用的总结器。

    ``model`` 传的是 ``container.chat_model``——它是 **8100 上的文本模型**，
    不是 8101 的嵌入器。``SummarizeEvent`` 拿不到模型或模型报错时都会退回
    ``fallback_projection``（确定性摘要），所以端点不可用不会让批末卡住或让事件
    重新变回占位值。``model is None`` 才是「接了也白接」的那条早退，这里不会发生。
    """
    return SummarizeEvent(
        events=container.event_repository,
        observations=container.observation_repository,
        assets=container.asset_repository,
        # 已确认的人物档案：摘要里能写出「王建国和张晓莉」，而不是「一名男子」。
        participants=container.event_participant_repository,
        model=container.chat_model,
        documents=_event_document_publisher(container),
    )


@router.get("/timeline")
def read_timeline(
    # 空串与不传都表示**全部相册**（1.0 的 `if scope_id:`）。默认值从 "home-default"
    # 改成 "" 是行为修正：原来不传会去查一个叫 home-default 的空间，而它不存在。
    scope_id: str = "",
    limit: int = Query(DEFAULT_LIMIT, ge=1, le=MAX_LIMIT),
    offset: int = Query(0, ge=0),
    place: str = Query("", max_length=60, description="真实地点筛选（默认 physical_location）"),
    scene: str = Query("", max_length=60, description="画面场景筛选，与真实地点分开"),
    has_place: bool = False,
    date_value: str = Query("", alias="date", pattern=r"^$|^unknown$|^\d{4}-\d{2}-\d{2}$"),
    date_filter_mode: str = Query("any_capture", pattern=r"^(any_capture|first_capture)$"),
    container: Container = Depends(get_container),
) -> TimelineResponse:
    result = _read_timeline(container).execute(
        scope_id=scope_id or None,
        limit=limit,
        offset=offset,
        place=place.strip(),
        scene=scene.strip(),
        has_place=has_place,
        date=_validate_date(date_value),
        date_filter_mode=date_filter_mode,
    )
    return TimelineResponse(
        scope_id=result.scope_id,
        total=result.total,
        offset=result.offset,
        limit=result.limit,
        days=[
            TimelineDay(date=day.date, events=[_summary_payload(item) for item in day.events])
            for day in result.days
        ],
    )


@router.get("/timeline/calendar")
def timeline_calendar(
    scope_id: str = "",
    place: str = Query("", max_length=60),
    scene: str = Query("", max_length=60),
    has_place: bool = False,
    date_filter_mode: str = Query("any_capture", pattern=r"^(any_capture|first_capture)$"),
    container: Container = Depends(get_container),
) -> TimelineCalendarResponse:
    index = _read_timeline(container).calendar(
        scope_id or None,
        place=place.strip(),
        scene=scene.strip(),
        has_place=has_place,
        date_filter_mode=date_filter_mode,
    )
    years = index.years
    return TimelineCalendarResponse(
        scope_id=scope_id,
        unknown_count=index.unknown_count,
        years=[
            CalendarYear(
                year=year.year,
                count=year.count,
                months=[
                    CalendarMonth(
                        month=month.month,
                        count=month.count,
                        days=[CalendarDay(date=day.date, count=day.count) for day in month.days],
                    )
                    for month in year.months
                ],
            )
            for year in years
        ],
    )


@router.get("/events/search", response_model=EventSearchResponse)
def search_events(
    q: str = Query(..., min_length=1, max_length=200),
    scope_id: str = "",
    limit: int = Query(20, ge=1, le=100),
    container: Container = Depends(get_container),
) -> EventSearchResponse:
    """事件文档搜索；静态路径必须注册在 ``/events/{event_id}`` 之前。"""
    results = SearchEventDocuments(
        documents=container.event_documents,
        embedder=container.text_embedder,
        index=container.vector_index,
        vectors=container.vector_repository,
        events=container.event_repository,
    ).execute(query=q, scope_id=scope_id, limit=limit)
    items: list[EventSearchHit] = []
    for result in results:
        document = _document_payload(_document_projection(result.document))
        if document is None:
            continue
        matched = set(result.matched_observation_ids)
        items.append(
            EventSearchHit(
                event_id=result.event_id,
                document=document,
                matched_fields=list(result.matched_fields),
                evidence_refs=list(result.evidence_refs),
                channels=list(result.channels),
                score=result.score,
                matched_observation_ids=list(result.matched_observation_ids),
                members=[
                    EventSearchMember(
                        observation_id=member.observation_id,
                        asset_id=member.asset_id,
                        media_type=member.media_type,
                        captured_at=member.captured_at.isoformat() if member.captured_at else None,
                        matched=member.observation_id in matched,
                    )
                    for member in result.all_members
                ],
            )
        )
    return EventSearchResponse(query=q, scope_id=scope_id, items=items)


@router.get("/events/{event_id}")
def get_event(event_id: str, container: Container = Depends(get_container)) -> TimelineEvent:
    event = _read_timeline(container).get_event(event_id)
    if event is None:
        raise HTTPException(status_code=404, detail="event not found")
    return _event_payload(event)


@router.post("/imports", status_code=201)
def import_album(
    request: ImportBatchRequest,
    container: Container = Depends(get_container),
) -> ImportBatchResponse:
    """整册导入 + **批末自动跑一趟人物画像**（裁决④）。**同步执行**：2.0 没有任务队列，
    装作异步只会把「跑到哪了」藏起来。

    整册导入要串行走模型调用，本切片又在这个请求的末尾加了一整趟画像流水线（每个核心
    人物至少一次模型调用，加上 moments 阶段每人每资产一次），所以这个请求会跑很久——
    客户端的超时必须自己调大，这一点写在 ``docs/runbooks/geonames-data.md`` 的相邻章节
    （导入一节）。**这是裁决④ 明确接受的代价**，记账在
    ``docs/refactor/2026-09-24-s5c-implementation-plan.md`` 第 0 节。

    **画像那一趟抛出来会让整个请求 500，而照片其实已经入库了。** 不吞是有意的：吞掉
    之后「画像从来没生成过」会变成一个没人看得见的状态，而重跑一次导入的代价由去重
    兜住（``deduplicated`` 那一列）。判据与 ``RunInsights`` 自己的 docstring 一致。
    """
    tracker = None
    operation_id = request.operation_id
    operation = "import:" + operation_id if operation_id else None
    if operation:
        try:
            container.operation_control.start(operation)
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except OverflowError as error:
            raise HTTPException(status_code=429, detail=str(error)) from error
    if request.operation_id is not None:
        try:
            tracker = TrackImport(container.import_progress, request.operation_id, request.scope_id)
        except (ValueError, OverflowError) as error:
            if operation:
                container.operation_control.finish(operation)
            raise HTTPException(
                status_code=409 if isinstance(error, ValueError) else 429, detail=str(error)
            ) from error
    try:
        return _execute_import(request, container, tracker)
    except OperationCancelled:
        if tracker:
            tracker.update(status="cancelled", stage="cancelled", error="cancelled by caller")
        raise HTTPException(status_code=409, detail="import cancelled; partial data retained") from None
    except Exception as error:
        if tracker:
            tracker.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if operation:
            container.operation_control.finish(operation)


@router.get("/imports/{operation_id}/progress")
async def get_import_progress(
    operation_id: str,
    request: Request,
) -> ImportProgressResponse:
    # In-memory bounded lookup; independent of sync import workers and model inference.
    progress = get_container(request).import_progress.get(operation_id)
    if progress is None:
        raise HTTPException(status_code=404, detail="import progress unavailable in this process")
    return ImportProgressResponse(**asdict(progress), observed_at=datetime.now(UTC).isoformat())


def _execute_import(
    request: ImportBatchRequest,
    container: Container,
    tracker: TrackImport | None,
) -> ImportBatchResponse:
    operation_id = request.operation_id
    album = ImportAlbum(
        importer=build_import_assets(container, observe=True),
        summarize_event=_summarize_event(container).execute,
        workers=container.settings.album_workers,
        progress=tracker.update if tracker else None,
        cancel_check=(lambda: container.operation_control.check("import:" + operation_id))
        if operation_id
        else None,
    )
    try:
        result = album.execute(
            AlbumImportRequest(scope_id=request.scope_id, directory=request.directory, limit=request.limit)
        )
    except NotADirectoryError:
        raise HTTPException(status_code=400, detail="directory not found") from None
    # **批末把已确认人物的提及刷新成事件参与者。** 播种（identity_seed）只写人脸绑定，
    # 参与者投影的写入者原本只有「用户在簇审阅里确认」这一条路——于是一整册导入之后
    # ``event_participants`` 仍是 0 条，事件摘要也就写不出「王建国、张晓莉」。
    # 刷新会顺带按参与者重写摘要（``participant_summary``），人名因此进入事件。
    # **ImportAlbum 的 timings 只覆盖导入本身。** 这三步是路由层在它之后同步跑的，
    # 原先不计时，于是 362 张的整册导入里约 1.2h 落在 ``total_seconds`` 与
    # ``timings.total`` 的差里，看起来像「导入本体很慢」。分开计时才能判断哪一步值得动。
    post_started = time.perf_counter()
    if tracker:
        container.operation_control.check("import:" + tracker.operation_id)
        tracker.update(stage="participant_refresh")
    refresh_started = time.perf_counter()
    observations = container.observation_repository.list_scope(request.scope_id, limit=100000)
    _confirmed_person_events(container).refresh_participants([item.id for item in observations])
    refresh_seconds = time.perf_counter() - refresh_started
    memory_graph_started = time.perf_counter()
    refresh_memory_graph(container, request.scope_id)
    memory_graph_seconds = time.perf_counter() - memory_graph_started
    # **顺序照 1.0**：``pipeline.py:733-734`` 是先 family 后 person-insights。
    if tracker:
        container.operation_control.check("import:" + tracker.operation_id)
        tracker.update(stage="family_graph")
    family_started = time.perf_counter()
    family_graph = _maybe_run_family_graph(container, request.scope_id)
    family_seconds = time.perf_counter() - family_started
    if tracker:
        container.operation_control.check("import:" + tracker.operation_id)
        tracker.update(stage="person_insights")
    insights_started = time.perf_counter()
    insights = _maybe_run_insights(container, request.scope_id, result.imported)
    insights_seconds = time.perf_counter() - insights_started
    result.timings.update(
        {
            "participant_refresh": round(refresh_seconds, 2),
            "memory_graph": round(memory_graph_seconds, 2),
            "family_graph": round(family_seconds, 2),
            "person_insights": round(insights_seconds, 2),
            "post_total": round(time.perf_counter() - post_started, 2),
        }
    )
    response = ImportBatchResponse(
        scope_id=result.scope_id,
        directory=result.directory,
        imported=result.imported,
        deduplicated=result.deduplicated,
        events=result.events,
        lexical_terms=result.lexical_terms,
        summarized=result.summarized,
        timings=dict(result.timings),
        failures=[ImportFailure(file_name=item.file_name, reason=item.reason) for item in result.failures],
        insights=insights,
        family_graph=family_graph,
    )

    if tracker:
        tracker.update(status="completed", stage="completed", current_file=None)
    return response


@router.post("/imports/assets", status_code=201)
def import_album_assets(
    request: AssetImportRequest,
    container: Container = Depends(get_container),
) -> AssetImportBatchResponse:
    """仅导入媒体资产；重活统一留给 ``POST /pipeline/process``。

    这是新增兼容接口，既有 ``POST /imports`` 仍保留完整同步链，避免破坏产品端调用方。
    """
    album = ImportAlbum(importer=build_import_assets(container, observe=True))
    try:
        result = album.stage_only(
            AlbumImportRequest(scope_id=request.scope_id, directory=request.directory, limit=request.limit)
        )
    except NotADirectoryError:
        raise HTTPException(status_code=400, detail="directory not found") from None
    return AssetImportBatchResponse(
        scope_id=result.scope_id,
        directory=result.directory,
        imported=result.imported,
        deduplicated=result.deduplicated,
        asset_ids=list(result.asset_ids),
        timings=dict(result.timings),
        failures=[ImportFailure(file_name=item.file_name, reason=item.reason) for item in result.failures],
    )


@router.post("/pipeline/process")
def process_album_pipeline(
    request: PipelineProcessRequest,
    container: Container = Depends(get_container),
) -> PipelineProcessResponse:
    return _tracked_pipeline(request, container, finalize_only=False)


@router.post("/pipeline/finalize")
def finalize_album_pipeline(
    request: PipelineProcessRequest,
    container: Container = Depends(get_container),
) -> PipelineProcessResponse:
    """Explicit recovery after the original request has stopped; source inference is never repeated."""
    return _tracked_pipeline(request, container, finalize_only=True)


@router.post("/pipeline/recover")
def recover_album_pipeline(
    request: PipelineProcessRequest,
    container: Container = Depends(get_container),
) -> PipelineProcessResponse:
    """Explicit recovery after the owning product process has stopped; preserve completed sources."""
    return _tracked_pipeline(request, container, finalize_only=False, resume_interrupted=True)


@router.get("/pipeline/operations/{operation_id}")
def pipeline_receipt(operation_id: str, container: Container = Depends(get_container)) -> dict[str, Any]:
    receipt = container.pipeline_tracker.get(operation_id)
    if receipt is None:
        raise HTTPException(status_code=404, detail="pipeline receipt not found")
    return receipt


def _tracked_pipeline(
    request: PipelineProcessRequest,
    container: Container,
    *,
    finalize_only: bool,
    resume_interrupted: bool = False,
) -> PipelineProcessResponse:
    operation_id = request.operation_id or uuid.uuid4().hex
    request = request.model_copy(update={"operation_id": operation_id})
    try:
        result = container.pipeline_tracker.execute(
            operation_id,
            request.scope_id,
            request.asset_ids,
            "recover" if resume_interrupted else "finalize" if finalize_only else "process",
            lambda: _execute_pipeline(
                request,
                container,
                finalize_only=finalize_only,
                resume_interrupted=resume_interrupted,
            ).model_dump(),
        )
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return PipelineProcessResponse.model_validate(result)


def _execute_pipeline(
    request: PipelineProcessRequest,
    container: Container,
    *,
    finalize_only: bool,
    resume_interrupted: bool = False,
) -> PipelineProcessResponse:
    """同步执行关键帧、记忆构建和图构建，并返回逐阶段耗时。"""
    total_started = time.perf_counter()
    pipeline = ProcessAlbumPipeline(
        importer=build_import_assets(container, observe=True),
        assets=container.asset_repository,
        summarize_event=_summarize_event(container).execute,
        workers=container.settings.album_workers,
    )
    existing_event_ids = (
        tuple(
            event.id
            for event in container.event_repository.list_by_scope(
                request.scope_id, limit=container.event_repository.count_by_scope(request.scope_id)
            )
        )
        if finalize_only or resume_interrupted
        else ()
    )
    stage_timings = StageTimings()
    with stage_timings.activate(), stage_timings.measure("pipeline_total"):
        result = pipeline.execute(
            AlbumProcessRequest(
                scope_id=request.scope_id,
                asset_ids=tuple(request.asset_ids),
                finalize_only=finalize_only,
                resume_interrupted=resume_interrupted,
                existing_event_ids=existing_event_ids,
            )
        )
        if finalize_only and result.failures:
            raise ValueError("source validation failed during pipeline finalization")
        if finalize_only and result.summarized != len(set(existing_event_ids)):
            raise ValueError("some event summaries failed during pipeline finalization")
        timings = dict(result.timings)

        if request.skip_scope_projections:
            # 逐视频构建只对视频自身的记录负责；这些 scope 级投影不能按视频重复跑。
            graph = None
            family_graph = None
            insights = None
            for key in (
                "finalize",
                "participant_projection",
                "memory_graph",
                "causal_graph",
                "family_graph",
                "person_insights",
            ):
                timings[key] = 0.0
        else:
            with stage_timings.measure("finalize"):
                participant_started = time.perf_counter()
                with stage_timings.measure("participant_projection"):
                    observations = container.observation_repository.list_scope(request.scope_id, limit=100000)
                    _confirmed_person_events(container).refresh_participants([item.id for item in observations])
                timings["participant_projection"] = round(time.perf_counter() - participant_started, 3)

                graph_started = time.perf_counter()
                with stage_timings.measure("memory_graph"):
                    graph = refresh_memory_graph(container, request.scope_id) if request.graph_enabled else None
                timings["memory_graph"] = round(time.perf_counter() - graph_started, 3)
                timings["causal_graph"] = graph.causal_seconds if graph is not None else 0.0

                family_started = time.perf_counter()
                with stage_timings.measure("family_graph"):
                    family_graph = _maybe_run_family_graph(container, request.scope_id)
                timings["family_graph"] = round(time.perf_counter() - family_started, 3)

                insights_started = time.perf_counter()
                with stage_timings.measure("person_insights"):
                    insights = _maybe_run_insights(
                        container,
                        request.scope_id,
                        len(request.asset_ids) if finalize_only or resume_interrupted else result.processed,
                    )
                timings["person_insights"] = round(time.perf_counter() - insights_started, 3)
        timings["total"] = round(time.perf_counter() - total_started, 3)

    timings.update(stage_timings.walls())
    return PipelineProcessResponse(
        operation_id=request.operation_id,
        resumed_asset_ids=list(result.resumed_asset_ids),
        scope_id=result.scope_id,
        processed=result.processed,
        skipped=result.skipped,
        events=result.events,
        lexical_terms=result.lexical_terms,
        video_scenes=result.video_scenes,
        summarized=result.summarized,
        timings=timings,
        timing_spans=[PipelineStageSpan(**span) for span in stage_timings.spans()],
        failures=[ImportFailure(file_name=item.file_name, reason=item.reason) for item in result.failures],
        memory_graph=(
            MemoryGraphBuildResponse(
                scope_id=graph.scope_id,
                node_count=graph.node_count,
                edge_count=graph.edge_count,
                graph_structure_seconds=timings["memory_graph"],
                causal_candidate_pairs=graph.causal_candidate_pairs,
                causal_edges=graph.causal_edges,
                causal_status=graph.causal_status,
                causal_seconds=graph.causal_seconds,
                keyframe_count=graph.keyframe_count,
                keyframe_temporal_edges=graph.keyframe_temporal_edges,
                keyframe_object_edges=graph.keyframe_object_edges,
                keyframe_relation_edges=graph.keyframe_relation_edges,
                keyframe_visual_edges=graph.keyframe_visual_edges,
                keyframe_visual_status=graph.keyframe_visual_status,
            )
            if graph is not None
            else None
        ),
        insights=insights,
        family_graph=family_graph,
    )


def _watermark(stats: Mapping[str, object]) -> int:
    """``stats['event_watermark']``。1.0 是裸 ``int(...)``——缺键当 0；
    值不是数字（老库、手工改过）时也当 0，那样下一趟会重跑而不是崩。"""
    value = stats.get("event_watermark", 0)
    return int(value) if isinstance(value, (int, float, str)) else 0


def _maybe_run_family_graph(container: Container, scope_id: str) -> FamilyRunResponse | None:
    """批末跑一趟家庭图谱推断。**没有新事件就不跑。**

    判据是 **event watermark**（1.0 ``pipeline.py:746-749``）：拿本 scope 当前的事件数，
    与最近一次 run 写进 ``stats['event_watermark']`` 的那个数比——**没涨就不跑**。

    与 ``_maybe_run_insights`` 的判据（``imported > 0``）**不同，而且这次是刻意的**：
    insights 没有 run 表，只能用「这次真导入进了照片」表达同一意图；家庭图谱有
    ``family_analysis_runs``，所以能用 1.0 那个判据。**两者不可互换**——按 ``imported``
    判的话，「导入的全是重复照片、但事件早就变了」这种情况会漏跑。

    **失败时 ``stats`` 保持空 → watermark 缺失 → 下次一定重跑**（T312 钉过）。

    **单张导入不触发**：``POST /media/import`` 走 ``ImportAssets.execute``，那里没有
    「一批结束」这个概念——裁决④取的是「贴 1.0」（1.0 也是按批次收尾）。

    **为什么这里必须接住异常。** 1.0 的触发跑在 ``threading.Thread(daemon=True)`` 里
    （``pipeline.py:762``），**它的失败根本传不到导入响应上**；2.0 裁决成同步之后，
    异常会顺着 ``POST /imports`` 冒出去变成 500。要让导入的行为与 1.0 一致，
    就得在这里接住——**家庭图谱是导入的副作用，不是它的前置**。

    这条不是纸上推演：实测撞到过。``family_analysis_runs.scope_id`` 有指向
    ``memory_spaces(id)`` 的外键，而契约测试里那个 scope 不是真的 memory_space
    （``POST /imports`` 本身不要求它是），于是 ``create_run`` 抛 ``IntegrityError``，
    把整个导入请求带崩了。
    """
    try:
        repository = container.family_graph_repository
        latest = repository.latest_run(scope_id)
        event_count = container.event_repository.count_by_scope(scope_id)
        watermark = _watermark(latest.stats if latest is not None else {})
        if latest is not None and event_count <= watermark:
            return None
        return run_family_graph_for_scope(container, scope_id, trigger_type=TRIGGER_INGEST)
    except Exception as error:  # noqa: BLE001 —— 见下面那段「为什么这里必须接住」
        log.warning("批末触发家庭图谱推断失败（scope=%s）: %s", scope_id, error)
        return None


def _maybe_run_insights(container: Container, scope_id: str, imported: int) -> InsightCounts | None:
    """批末跑一趟画像。**没有新照片就不跑。**

    1.0 有这道闸，只是它挂在两道更前面的闸后面、从来没机会执行
    （``pipeline.py:758-771``）：::

        allowlist = {SENTRIX_PERSON_INSIGHT_SCOPES}   # 默认空
        if scope_id not in allowlist: return None     # <- 永远在这里返回
        ...
        if latest is not None and event_count <= watermark: return None   # 没有新事件就不跑

    第一道（allowlist）被裁决④ 判掉——它正是「画像在 1.0 里从没自动触发过」的原因。
    **第二道是 1.0 真实的设计意图**：没有新内容就别重跑，因为一趟画像最多几十次模型
    调用。2.0 没有 run 表、也就没有那个 ``event_watermark``，所以这里用**这次真的新导
    进了照片**（``imported > 0``）表达同一个意图。

    判据取 ``imported`` 而不是 ``events``：新照片可能落在既有事件里（那时 ``events``
    照样计到），也可能还没形成事件（那时 ``events`` 是 0，但人可能是新的）。去重掉的
    那一批（``imported == 0``）才是唯一能确定「什么新东西都没有」的情形。
    """
    if imported <= 0:
        return None
    counts = run_insights_for_scope(container, scope_id)
    return InsightCounts(**counts)


@router.post("/imports/{operation_id}/cancel", status_code=202)
async def cancel_import(operation_id: str, request: Request) -> OperationCancellationResponse:
    try:
        result = get_container(request).operation_control.request_cancel("import:" + operation_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="import not owned by this process") from None
    return OperationCancellationResponse.model_validate({**result, "operation_id": operation_id})
