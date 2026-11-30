"""导入流水线的装配根。

单张上传、整册导入、视频关键帧与持久作业执行器共用这一处接线。放在 bootstrap
（组合根）而不是 api 路由里：执行器在进程内，不应该为了拿一个 ImportAssets 而
反向依赖 HTTP 层。
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from sentrix.application.identity.appearance_sampling import AppearanceSamplingExecutor
from sentrix.application.identity.enroll_face import EnrollFace, EnrollFaces
from sentrix.application.identity.extract_moments import ExtractMoments
from sentrix.application.identity.family_graph_service import FamilyGraphService
from sentrix.application.identity.observe_appearance import ObserveAppearance
from sentrix.application.identity.run_insights import RunInsights
from sentrix.application.media.extract_video_scenes import ExtractVideoScenes, VideoSceneExtraction
from sentrix.application.media.import_assets import ImportAssets, ImportResult, StagedImport
from sentrix.application.media.index_place import IndexAssetPlace
from sentrix.application.media.maintain_entities import MaintainObservationEntities
from sentrix.application.media.model_call_ledger import ModelCallLedger
from sentrix.application.media.observe_asset import ObserveAsset
from sentrix.application.memories.assign_events import (
    AssignEvents,
    ConfirmedPersonEvents,
    EventVisualSimilarity,
)
from sentrix.application.memories.build_graph import BuildMemoryGraph
from sentrix.application.memories.index_event_document import IndexEventDocument
from sentrix.application.memories.maintain_facts import MaintainFacts
from sentrix.application.memories.publish_event_document import PublishEventDocument
from sentrix.application.memories.summarize_event import SummarizeEvent
from sentrix.application.memories.sync_corrections import ReindexCorrectedMemories, SyncCorrections
from sentrix.application.retrieval.index_observation_text import IndexObservationText
from sentrix.application.retrieval.index_visual import IndexAssetVisual
from sentrix.bootstrap.memory_wiring import embedding_identity
from sentrix.domain.media.import_jobs import ImportJob
from sentrix.domain.media.memory_refs import fingerprint
from sentrix.domain.media.models import Asset, AssetStatus, MediaType, Observation
from sentrix.domain.memories.graph import GraphBuildStats
from sentrix.infrastructure.media.source_address import read_source_address
from sentrix.infrastructure.media.text_chunks import document_chunks
from sentrix.runtime.work import import_work

if TYPE_CHECKING:
    from sentrix.bootstrap.container import Container

log = logging.getLogger("sentrix.bootstrap.import_wiring")


def build_memory_graph(container: Container) -> BuildMemoryGraph:
    """把 2.0 标准记忆端口接到独立图投影用例。"""
    memory = container.model_profile.memory if container.model_profile is not None else {}
    causal_batch_size = memory.get("causal_batch_size", 12)
    if causal_batch_size is not None:
        causal_batch_size = int(causal_batch_size)
    return BuildMemoryGraph(
        assets=container.asset_repository,
        observations=container.observation_repository,
        events=container.event_repository,
        participants=container.event_participant_repository,
        entities=container.entity_repository,
        facts=container.fact_repository,
        relationships=container.relationship_repository,
        graph=container.memory_graph,
        causal_judge=container.causal_judge,
        vectors=container.vector_repository,
        causal_batch_size=causal_batch_size,
        build_lock=lambda: container.database.advisory_lock("graph-build"),
    )


def build_correction_sync(container: Container) -> SyncCorrections:
    reindex = ReindexCorrectedMemories(
        container.observation_repository,
        container.event_repository,
        container.lexical_index,
        container.text_embedder,
        container.text_vector_repository,
        container.memory_corrections,
        faces=container.face_repository,
        event_publisher=_event_document_publisher(container),
        source_projection=container.index_memory_sources.refresh_observation,
    ).reindex

    def graph(scope: str) -> None:
        stats = build_memory_graph(container).execute(scope)
        if stats.causal_status == "degraded":
            raise RuntimeError("因果边同步降级，请重试")

    return SyncCorrections(
        container.memory_corrections,
        reindex,
        graph,
        refresh_people=container.memory_corrections.refresh_people,
        source_projection=container.index_memory_sources.refresh_observation,
    )


def build_appearance_sampling(container: Container) -> AppearanceSamplingExecutor:
    """确认 / 合并之后的外观取样：后台线程逐人调视觉模型（请求里只入队）。"""
    observe = ObserveAppearance(
        faces=container.face_repository,
        entities=container.entity_repository,
        observations=container.observation_repository,
        appearances=container.appearance_repository,
        crops=container.person_crop_renderer,
        vision=container.person_vision,
    )
    return AppearanceSamplingExecutor(
        jobs=container.person_appearance_jobs,
        entities=container.entity_repository,
        observe=observe,
    )


def refresh_memory_graph(container: Container, scope_id: str) -> GraphBuildStats | None:
    """在写入链路结束后重建派生图；图失败不阻断权威记忆写入。"""
    try:
        return build_memory_graph(container).execute(scope_id)
    except Exception as error:  # noqa: BLE001 - 派生投影必须可降级
        log.warning("记忆图重建失败（scope=%s），保留主链路结果: %s", scope_id, error)
        return None


def build_import_assets(container: Container, *, observe: bool) -> ImportAssets:
    """把导入用例的协作者接起来。**只在这里接一次**。"""
    keyframe_importer = _build_importer(container, observe=False)
    extractor = _build_video_scenes(container, keyframe_importer)
    return _build_importer(
        container,
        observe=observe,
        video_scene_extractor=extractor.execute,
    )


def build_media_postprocess(container: Container) -> Callable[[str, int], list[str]]:
    """一个相册代际的批末后处理：参与者 → 记忆图 → 事件总结 → 家族图 → 画像。

    返回未完成的阶段名。局部失败不阻断其他阶段，也不回滚已提交的资产；
    执行器据此把作业标为 ``partial`` 并保留具体阶段。阶段与事件进度写进
    ``scope_postprocess``，用户页据此展示第二段进度。
    """

    def run(scope_id: str, generation: int) -> list[str]:
        # 整段后处理都是“建库”工作，模型调用必须按 import 准入；否则事件总结会
        # 被当成问答占满槽位，用户提问反而要排队。
        with import_work():
            return _run(scope_id, generation)

    def _stage(scope_id: str, generation: int, stage: str, total: int = 0) -> None:
        container.import_jobs.begin_postprocess_stage(
            scope_id,
            generation,
            stage,
            events_total=total,
            now=datetime.now(UTC),
        )

    def _progress(scope_id: str, generation: int, done: int, total: int) -> None:
        container.import_jobs.update_postprocess_progress(
            scope_id,
            generation,
            done=done,
            total=total,
            now=datetime.now(UTC),
        )

    def _run(scope_id: str, generation: int) -> list[str]:
        failures: list[str] = []
        _stage(scope_id, generation, "participants")
        observations = container.observation_repository.list_scope(scope_id, limit=100000)
        try:
            _confirmed_person_events(container).refresh_participants([item.id for item in observations])
        except Exception as error:  # noqa: BLE001 - 单个后处理阶段失败不阻断其他阶段
            log.warning("参与者刷新失败（scope=%s）: %s", scope_id, error)
            failures.append("participants")
        _stage(scope_id, generation, "memory_graph")
        try:
            graph = refresh_memory_graph(container, scope_id)
            if graph is None or graph.causal_status == "degraded":
                failures.append("memory_graph")
        except Exception as error:  # noqa: BLE001
            log.warning("记忆图刷新失败（scope=%s）: %s", scope_id, error)
            failures.append("memory_graph")
        summarizer = SummarizeEvent(
            events=container.event_repository,
            observations=container.observation_repository,
            assets=container.asset_repository,
            participants=container.event_participant_repository,
            model=container.chat_model,
            documents=_event_document_publisher(container),
        )
        # 事件之间彼此独立，模型调用可以并行；数据库写入由 30s busy_timeout + WAL 串行化。
        pending = [
            event
            for event in container.event_repository.list_by_scope(scope_id, limit=10000)
            # 视频场景事件已由分组观察写好摘要，标题是「视频场景 N」而不是占位标题；
            # 不要把视频标题送进全文总结，也不因增量视频重跑原图的事件总结。
            if event.source_type != "video_scene"
            # 事件归属会先写一句初步摘要，但标题仍是“待总结事件”；只按 summary
            # 判断会把这些事件永久跳过，时间线就一直是占位标题。
            and not (event.summary.strip() and event.title.strip() not in {"", "待总结事件"})
        ]
        total = len(pending)
        _stage(scope_id, generation, "event_summary", total=total)

        def summarize(event_id: str) -> None:
            # ThreadPoolExecutor 不继承 contextvars，必须在这里显式标成导入工作。
            with import_work():
                summarizer.execute(event_id)

        summary_failed = False
        done = 0
        workers = max(1, min(4, int(getattr(container.settings, "import_workers", 4))))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="sentrix-summary") as pool:
            futures = {pool.submit(summarize, event.id): event for event in pending}
            for future in as_completed(futures):
                done += 1
                try:
                    future.result()
                except Exception as error:  # noqa: BLE001 - 单个事件失败不阻断整代
                    log.warning("事件总结失败（event=%s）: %s", futures[future].id, error)
                    summary_failed = True
                if done == total or done % 5 == 0:
                    _progress(scope_id, generation, done, total)
        if summary_failed:
            failures.append("event_summary")
        _stage(scope_id, generation, "family_graph")
        if not _run_family_graph(container, scope_id):
            failures.append("family_graph")
        _stage(scope_id, generation, "insights")
        try:
            _run_insights(container)(scope_id)
        except Exception as error:  # noqa: BLE001
            log.warning("画像刷新失败（scope=%s）: %s", scope_id, error)
            failures.append("insights")
        return failures

    return run


def _confirmed_person_events(container: Container) -> ConfirmedPersonEvents:
    return ConfirmedPersonEvents(
        events=container.event_repository,
        participants=container.event_participant_repository,
        observations=container.observation_repository,
        assets=container.asset_repository,
        entities=container.entity_repository,
        relationships=container.relationship_repository,
        visual_similarity=EventVisualSimilarity(
            vectors=container.vector_repository,
            observations=container.observation_repository,
            assets=container.asset_repository,
        ),
        confirmed_people=container.entity_repository.confirmed_people_for_observation,
        confirmed_event_people=container.entity_repository.confirmed_people_for_event,
        after_event_update=_event_document_publisher(container),
    )


def _event_document_publisher(container: Container) -> Callable[..., object]:
    use_case = PublishEventDocument(
        events=container.event_repository,
        observations=container.observation_repository,
        assets=container.asset_repository,
        places=container.asset_place_repository,
        faces=container.face_repository,
        participants=container.event_participant_repository,
        evidence=container.memory_evidence,
        documents=container.event_documents,
    )
    indexer = IndexEventDocument(
        embedder=container.text_embedder,
        vectors=container.vector_repository,
        index=container.vector_index,
        observations=container.observation_repository,
        text_vectors=container.text_vector_repository,
        source_projection=container.index_memory_sources.refresh_event,
    )

    def run(event_id: str, *, summary_source: str = "auto", summary_state: str = "") -> object:
        document = use_case.execute(event_id, summary_source=summary_source, summary_state=summary_state)
        if document is not None:
            try:
                indexer.execute(document)
            except Exception as error:  # noqa: BLE001 - 索引失败不阻断文档与时间线
                log.warning("事件文档索引失败（event=%s）: %s", event_id, error)
        return document

    return run


def _run_family_graph(container: Container, scope_id: str) -> bool:
    """批末家族图推断；已有 queued/running 的 run 或失败都不阻断其他后处理。"""
    try:
        repository = container.family_graph_repository
        latest = repository.latest_run(scope_id)
        if latest is not None and latest.status in {"queued", "running"}:
            return True
        run = repository.create_run(scope_id, {"trigger_type": "ingest", "input_mode": "semantic_text_only"})
        memory = container.model_profile.memory if container.model_profile is not None else {}

        def cap(key: str, default: int | None) -> int | None:
            if key not in memory:
                return default
            value = memory[key]
            return None if value is None else int(value)

        service = FamilyGraphService(
            family=repository,
            events=container.event_repository,
            entities=container.entity_repository,
            model=container.chat_model,
            people_limit=cap("family_people_limit", 8),
            observations_per_person=cap("family_observations_per_person", 6),
            descriptions_per_person=cap("family_descriptions_per_person", 2),
            description_chars=cap("family_description_chars", 300),
            cooccurrences_limit=cap("family_cooccurrences_limit", 30),
            evidence_descriptions_per_person=cap("family_evidence_descriptions", 20),
            evidence_cooccurrence_observations=cap("family_evidence_cooccurrences", 8),
        )
        service.run(run.id, scope_id)
        return True
    except Exception as error:  # noqa: BLE001 - 家族图是导入副作用
        log.warning("家族图推断失败（scope=%s）: %s", scope_id, error)
        return False


def _run_insights(container: Container) -> RunInsights:
    return RunInsights(
        faces=container.face_repository,
        entities=container.entity_repository,
        moments=container.moment_repository,
        relationships=container.relationship_repository,
        portraits=container.portrait_repository,
        extract_moments=ExtractMoments(
            assets=container.asset_repository,
            faces=container.face_repository,
            entities=container.entity_repository,
            moments=container.moment_repository,
            previews=container.person_preview_renderer,
            vision=container.person_vision,
            workers=container.settings.album_workers,
        ),
        vision=container.person_vision,
    )


def build_video_call_ledger(container: Container) -> ModelCallLedger:
    """视频处理/索引链路的模型调用账本；读取与清理不会写这里。"""
    return ModelCallLedger(container.settings.data_dir / "model-call-ledger.jsonl")


def build_video_scenes(
    container: Container,
    *,
    checkpoint: Callable[[str, int, int, int], None] | None = None,
    resume_event_completed: int = 0,
) -> ExtractVideoScenes:
    """独立的抽取链，给重跑与执行器共用。"""
    return _build_video_scenes(
        container,
        _build_importer(container, observe=False),
        checkpoint=checkpoint,
        resume_event_completed=resume_event_completed,
    )


def build_video_job_processor(
    container: Container,
) -> Callable[[ImportJob, StagedImport], ImportResult]:
    """让普通网页上传的视频也走 durable ``video_jobs``。

    导入执行器仍保留 ``import_jobs`` 作为上传/UI 的作业壳；视频的探测、ASR、抽帧、
    场景、事件与记忆阶段交给 ``video_job_stages``。执行器线程在这里等待视频作业跑完，
    所以上传后看到的仍是同一个导入作业，但断点粒度从“整条作业”细化到八个阶段。

    单视频作业池只有一个 worker（抽帧/ASR 是重活）；等待期间导入作业的心跳由
    执行器自己的 ``_Heartbeat`` 续租，不会因为等待而丢 lease。
    """
    timeout_s = 6 * 3600

    def process(job: ImportJob, staged: StagedImport) -> ImportResult:
        asset = staged.asset
        repository = container.video_repository
        existing = repository.get_job_for_asset(asset.id)
        if existing is None:
            from sentrix.api.routes.media import _video_config_hash

            existing = repository.create_job(
                asset.id,
                asset.content_sha256 or "",
                f"vjob_{uuid.uuid4().hex[:16]}",
                _video_config_hash(container),
            )
        video_job_id = str(existing["job_id"])
        from sentrix.api.routes.media import resume_video_job

        resume_video_job(container, video_job_id)

        deadline = time.monotonic() + timeout_s
        while True:
            current = repository.get_job(video_job_id)
            if current is None:
                raise RuntimeError(f"video job disappeared: {video_job_id}")
            status = str(current.get("status") or "")
            if status in {"COMPLETED", "DEGRADED"}:
                break
            if status in {"FAILED", "CANCELLED"}:
                detail = str(current.get("error_message") or current.get("error_code") or status)
                raise RuntimeError(f"video job {status}: {detail}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"video job timeout: {video_job_id}")
            time.sleep(1.0)

        scenes = len(repository.list_derived(asset.id))
        return ImportResult(
            asset_id=asset.id,
            observation_id=None,
            media_type=MediaType.VIDEO,
            status=AssetStatus.PROCESSED,
            deduplicated=False,
            video_probed=True,
            video_scenes=scenes,
        )

    return process


def _build_video_scenes(
    container: Container,
    importer: ImportAssets,
    *,
    checkpoint: Callable[[str, int, int, int], None] | None = None,
    resume_event_completed: int = 0,
) -> ExtractVideoScenes:
    ledger = build_video_call_ledger(container)

    def index_video_memory(asset: Asset, memory: dict[str, object]) -> int:
        # 文本嵌入只在 `_index_text` 真正写向量时算一次模型调用；复用已有 hash 时 rows=0。
        with ledger.measured(
            kind="video_text_embedding",
            stage="SOURCE_MEMORY",
            model=str(getattr(container.text_embedder, "model_id", "")),
            scope_id=asset.scope_id,
            asset_id=asset.id,
            video_id=asset.id,
            input_signature=fingerprint(
                {"asset_id": asset.id, "caption": memory.get("caption"), "transcript": memory.get("transcript")}
            ),
        ) as call:
            rows = importer.index_video_memory(asset, memory)
            call["counts"] = {"vector_rows": rows}
            if rows == 0:
                # 文本 hash 未变或没有文本输入：没有新增嵌入调用。
                call["status"] = "skipped"
            return rows

    return ExtractVideoScenes(
        assets=container.asset_repository,
        events=container.event_repository,
        places=container.asset_place_repository,
        video_repository=container.video_repository,
        keyframes=container.video_keyframe_extractor,
        observations=container.observation_repository,
        process_image=lambda asset, event_id: importer.process_image(asset, forced_event_id=event_id),
        group_observer=container.vlm_observer,
        index_video_memory=index_video_memory,
        process_group_frame=importer.process_group_frame,
        scene_planner=container.video_scene_planner,
        transcriber=container.audio_transcriber,
        cross_modal_embedder=container.cross_modal_embedder,
        has_memory=lambda asset: bool(container.observation_repository.list_by_asset(asset.id)),
        checkpoint=checkpoint,
        resume_event_completed=resume_event_completed,
        ledger=ledger,
    )


def _build_importer(
    container: Container,
    *,
    observe: bool,
    video_scene_extractor: Callable[[str], VideoSceneExtraction | int] | None = None,
) -> ImportAssets:
    """``ImportAssets`` 的装配本体。两个调用方共用：导入本身，以及关键帧那条流水线。"""
    assigner = AssignEvents(
        events=container.event_repository,
        observations=container.observation_repository,
        assets=container.asset_repository,
        places=container.asset_place_repository,
        visual_similarity=EventVisualSimilarity(
            vectors=container.vector_repository,
            observations=container.observation_repository,
            assets=container.asset_repository,
        ),
        confirmed_people=container.entity_repository.confirmed_people_for_observation,
        confirmed_event_people=container.entity_repository.confirmed_people_for_event,
    )
    identity = embedding_identity(container)
    return ImportAssets(
        verify_scope_embedding=lambda scope: container.import_jobs.prepare_scope_embedding(scope, identity),
        assets=container.asset_repository,
        observations=container.observation_repository,
        storage=container.media_storage,
        metadata=container.metadata_reader,
        resolve_capture_time=container.capture_time_resolver,
        details_reader=container.detailed_metadata_reader,
        address_reader=read_source_address,
        visual_indexer=IndexAssetVisual(
            embedder=container.visual_embedder,
            vectors=container.vector_repository,
            index=container.vector_index,
        ),
        place_indexer=IndexAssetPlace(
            resolver=container.place_resolver, places=container.asset_place_repository
        ),
        observer=ObserveAsset(
            observer=container.vlm_observer if observe else None,
            observations=container.observation_repository,
            storage=container.media_storage,
            builds=container.memory_builds,
            evidence=container.memory_evidence,
        ),
        event_assigner=lambda observation: _event_id(assigner, observation),
        event_attacher=lambda event_id, observation: container.event_repository.attach(
            event_id, observation.id
        ),
        observation_event=lambda observation_id: _observation_event(container, observation_id),
        face_manifest=container.face_repository.list_face_manifest,
        face_enroller=_face_enroller(container),
        face_repository=container.face_repository,
        appearance_repository=container.appearance_repository,
        occurrence_index=container.person_occurrence_index,
        evidence_repository=container.memory_evidence,
        event_document_publisher=_event_document_publisher(container),
        fact_maintainer=_fact_maintainer(container),
        text_indexer=_text_indexer(container),
        entity_extractor=_entity_extractor(container),
        lexical_index=container.lexical_index,
        spaces=container.spaces,
        video_metadata=container.video_metadata_reader,
        video_transcoder=container.video_transcoder,
        video_repository=container.video_repository,
        audio_metadata=container.audio_metadata_reader,
        audio_repository=container.audio_repository,
        video_scene_extractor=video_scene_extractor,
    )


def _face_enroller(container: Container) -> EnrollFaces:
    return EnrollFaces(
        detector=container.face_detector,
        enroll=EnrollFace(
            faces=container.face_repository,
            entities=container.entity_repository,
            vectors=container.vector_repository,
            assets=container.asset_repository,
        ),
    )


def _text_indexer(container: Container) -> Callable[[Observation, str | None], int]:
    index = IndexObservationText(
        embedder=container.text_embedder,
        vectors=container.text_vector_repository,
        source_projection=container.index_memory_sources.refresh_observation,
    )

    def run(observation: Observation, event_id: str | None) -> int:
        if observation.source_text:
            legacy = container.settings.embedding_scheme == "legacy"
            chunks = document_chunks(
                observation.source_text,
                observation.caption,
                tokenizer_path=container.settings.document_tokenizer_path,
                endpoint=container.settings.text_embedder_url if legacy else container.settings.wemm_url,
                token_budget=min(container.settings.document_chunk_tokens, 512)
                if legacy
                else container.settings.document_chunk_tokens,
            )
            return index.index_document(observation, chunks).rows
        person_text = "\n".join(container.face_repository.occurrence_descriptions(observation.id))
        return index.index(observation, event_id, person_text=person_text).rows

    return run


def _entity_extractor(container: Container) -> Callable[[Observation, str], tuple[str, ...]]:
    maintain = MaintainObservationEntities(
        entities=container.entity_repository,
        events=container.event_participant_repository,
        assets=container.asset_repository,
        relationships=container.relationship_repository,
    )

    def run(observation: Observation, event_id: str) -> tuple[str, ...]:
        return tuple(entity.id for entity in maintain.execute(observation, event_id=event_id).entities)

    return run


def _fact_maintainer(container: Container) -> Callable[[Observation], tuple[str, ...]]:
    maintain = MaintainFacts(
        facts=container.fact_repository,
        candidates=lambda observation: observation.facts,
        confirmed_people=container.entity_repository.confirmed_person_names,
    )
    return maintain.maintain


def _event_id(assigner: AssignEvents, observation: Observation) -> str:
    return assigner.execute(observation).event.id


def _observation_event(container: Container, observation_id: str) -> str | None:
    """该观察已经挂到的事件（取第一个）。重放时直接复用，不再跑候选打分。"""
    mapping = container.event_repository.events_for_observations([observation_id])
    event_ids = mapping.get(observation_id, ())
    return event_ids[0] if event_ids else None
