"""媒体导入与交付。只做 HTTP 映射，业务在 application 层。"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from starlette.concurrency import run_in_threadpool

from sentrix.api.deps import get_container
from sentrix.api.errors import ConflictError, NotFoundError
from sentrix.api.schemas.import_jobs import UploadAcceptedResponse
from sentrix.api.schemas.media import (
    AssetListResponse,
    AssetPlaceProjection,
    AssetSummary,
    AssetTimePlaceResponse,
    AssetTimeProjection,
    DeleteAssetResponse,
    ImportResponse,
    MediaCleanupRetryResponse,
    MediaDeletionHistoryResponse,
    MediaDeletionRecordResponse,
    SourceEvidencePayload,
)
from sentrix.api.schemas.memory_api import MemoryAccepted, MemoryHTTPError
from sentrix.application.media.build_video_memory import PROCESSING_VERSION
from sentrix.application.media.delete_asset import DeleteAsset
from sentrix.application.media.documents import parse_document_package
from sentrix.application.media.import_assets import ImportRequest, StagedImport
from sentrix.application.media.model_call_ledger import ModelCallLedger
from sentrix.bootstrap.container import Container
from sentrix.bootstrap.import_wiring import (
    build_import_assets,
    build_video_call_ledger,
    build_video_scenes,
    refresh_memory_graph,
)
from sentrix.bootstrap.memory_wiring import build_memory_writer
from sentrix.domain.media.import_jobs import (
    IdempotencyConflict,
    ImportJob,
    ScopeEmbeddingConflict,
    UploadBusy,
    UploadQuotaExceeded,
)
from sentrix.domain.media.models import Asset, AssetStatus, MediaType
from sentrix.domain.media.ports import TranscriptionSegment
from sentrix.domain.media.scenes import SceneWindow
from sentrix.domain.media.source_metadata import SourceMetadata

router = APIRouter(tags=["media"])
log = logging.getLogger("sentrix.api.media")
_video_workers = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sentrix-video")
_active_video_jobs: set[str] = set()
_active_video_jobs_lock = threading.Lock()
MAX_VIDEO_ATTEMPTS = 3
VIDEO_RETRY_DELAY_SECONDS = 2.0

PREVIEW_MAX_DIMENSION = 1600
PREVIEW_QUALITY = 85
THUMBNAIL_MAX_DIMENSION = 480
THUMBNAIL_QUALITY = 78
IMAGE_CACHE_CONTROL = "private, max-age=86400"


def _cached_image_response(
    asset: Asset,
    container: Container,
    *,
    max_dimension: int,
    quality: int,
) -> Response:
    """按资产 id + 尺寸落盘缓存一张 JPEG；页面反复打开时不再重复解码原图。"""
    source = Path(asset.path)
    if not source.is_file():
        raise HTTPException(status_code=404, detail="media file missing on disk")
    cache_dir = container.settings.preview_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{asset.id}-{max_dimension}.jpg"
    try:
        if target.is_file() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
            return FileResponse(
                target,
                media_type="image/jpeg",
                headers={"Cache-Control": IMAGE_CACHE_CONTROL},
            )
    except OSError:
        pass
    payload = container.preview_encoder.encode_jpeg(source, max_dimension=max_dimension, quality=quality)
    try:
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_bytes(payload)
        os.replace(temporary, target)
    except OSError:
        # 缓存写失败不影响本次返回。
        pass
    return Response(
        content=payload,
        media_type="image/jpeg",
        headers={"Cache-Control": IMAGE_CACHE_CONTROL},
    )


def to_summary(asset: Asset, place: str = "") -> AssetSummary:
    return AssetSummary(
        id=asset.id,
        file_name=asset.file_name,
        media_type=asset.media_type.value,
        mime_type=asset.mime_type,
        size_bytes=asset.size_bytes,
        status=asset.status.value,
        captured_at=asset.captured_at.isoformat() if asset.captured_at else None,
        place=place,
        gps=(
            {"latitude": asset.captured_location.latitude, "longitude": asset.captured_location.longitude}
            if asset.captured_location
            else None
        ),
        # 关键帧血缘原样带出：普通照片是 None，派生帧是迁移 0010 那三列。1.0 的
        # ``SELECT *`` 顺带回了它们（``db.py:1505``），2.0 的窄投影不能少。
        derived_kind=asset.derived_kind,
        parent_asset_id=asset.parent_asset_id,
        source_timestamp_sec=asset.source_timestamp_sec,
        external_source_id=asset.external_source_id,
        source_metadata=asset.source_metadata.to_dict(),
    )


@router.post("/documents/import")
async def import_documents(
    file: UploadFile = File(...),
    scope_id: str = Form("home-default"),
    format: str = Form("auto"),
    validate_only: bool = Form(False),
    container: Container = Depends(get_container),
) -> dict[str, Any]:
    content = await file.read()
    if format not in {"auto", "standard", "atm_email"}:
        raise HTTPException(400, "format 需为 auto、standard 或 atm_email")
    try:
        records = parse_document_package(content, file.filename or "documents.json", format)
    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(400, str(error)) from error
    package_sha = hashlib.sha256(content).hexdigest()
    if validate_only:
        return {"valid": True, "total": len(records), "package_sha256": package_sha}
    # 原始包按内容保存一次，不进入记忆索引。
    package_root = container.settings.media_dir / "document-packages"
    package_root.mkdir(parents=True, exist_ok=True)
    package_path = package_root / (package_sha + ".json")
    if not package_path.exists():
        package_path.write_bytes(content)
    importer = build_import_assets(container, observe=False)
    items = []
    for record in records:
        try:
            result = await run_in_threadpool(importer.execute, record.import_request(scope_id))
            items.append(
                {
                    "external_source_id": record.external_source_id,
                    "asset_id": result.asset_id,
                    "status": "reused" if result.deduplicated else "imported",
                    "indexed": result.indexed,
                }
            )
        except Exception as error:
            items.append(
                {"external_source_id": record.external_source_id, "status": "failed", "error": str(error)}
            )
    receipt = {
        "scope_id": scope_id,
        "package_sha256": package_sha,
        "total": len(records),
        "failed": sum(item["status"] == "failed" for item in items),
        "items": items,
    }
    (
        package_root
        / (package_sha + "." + hashlib.sha256(scope_id.encode()).hexdigest()[:16] + ".receipt.json")
    ).write_text(json.dumps(receipt, ensure_ascii=False), encoding="utf-8")
    return receipt


@router.post("/media/import", status_code=201)
async def import_media(
    file: UploadFile = File(...),
    scope_id: str = Form("home-default"),
    external_source_id: str | None = Form(None, description="文本来源在当前 scope 内的稳定 ID"),
    source_timestamp: str | None = Form(None, description="文本来源的 ISO 8601 日期时间，可带偏移"),
    source_metadata: str = Form("{}", description="文档信息或来源精确地址 JSON"),
    container: Container = Depends(get_container),
) -> ImportResponse:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="empty file")

    try:
        source = SourceMetadata.from_dict(json.loads(source_metadata))
    except (ValueError, TypeError, AttributeError) as error:
        raise HTTPException(400, "无效 source_metadata") from error
    request = ImportRequest(
        scope_id=scope_id,
        file_name=file.filename or "unnamed",
        content_type=file.content_type,
        content=content,
        defer_processing=False,
        external_source_id=external_source_id,
        source_timestamp=source_timestamp,
        source_metadata=source,
    )
    media_type = MediaType.from_upload(request.content_type, request.file_name)
    if media_type is MediaType.VIDEO:
        staged = build_import_assets(container, observe=False).stage(replace(request, defer_processing=True))
        asset = (
            staged.asset
            if isinstance(staged, StagedImport)
            else container.asset_repository.get(staged.asset_id)
        )
        if asset is None:
            raise HTTPException(status_code=500, detail="video asset could not be loaded")
        video_hash = asset.content_sha256 or ""
        job = container.video_repository.create_job(
            asset.id,
            video_hash,
            f"vjob_{uuid.uuid4().hex[:16]}",
            _video_config_hash(container),
        )
        job_id = str(job["job_id"])
        upload_stage = container.video_repository.stage(job_id, "UPLOAD")
        if upload_stage and upload_stage.get("status") != "SUCCEEDED":
            container.video_repository.update_stage(
                job_id,
                "UPLOAD",
                status="SUCCEEDED",
                progress=1.0,
                input_hash=video_hash,
                output_artifact=asset.path,
                finished_at=datetime.now(UTC).isoformat(),
            )
        probe = container.video_repository.probe(asset.id)
        probe_stage = container.video_repository.stage(job_id, "VIDEO_PROBE")
        if probe_stage and probe_stage.get("status") != "SUCCEEDED":
            probe_ready = probe is not None and probe.metadata is not None
            container.video_repository.update_stage(
                job_id,
                "VIDEO_PROBE",
                status="SUCCEEDED" if probe_ready else "FAILED",
                progress=1.0 if probe_ready else 0.0,
                input_hash=video_hash,
                output_artifact="assets.metadata_json.video_metadata" if probe_ready else "",
                error_code=None if probe_ready else "VIDEO-DECODE-001",
                error_message=None if probe_ready else "ffprobe did not return video metadata",
                finished_at=datetime.now(UTC).isoformat() if probe_ready else None,
            )
        schedule_video_job(container, job_id)
        return ImportResponse(
            asset_id=asset.id,
            observation_id=None,
            media_type="video",
            status="queued",
            deduplicated=not isinstance(staged, StagedImport),
            indexed=False,
            video_probed=probe is not None and probe.metadata is not None,
            job_id=job_id,
            job_status=str(job["status"]),
        )

    use_case = build_import_assets(container, observe=False)
    if media_type is MediaType.TEXT:
        result = await run_in_threadpool(use_case.execute, request)
    else:
        result = use_case.execute(request)
        refresh_memory_graph(container, scope_id)
    return ImportResponse(
        asset_id=result.asset_id,
        observation_id=result.observation_id,
        media_type=result.media_type.value,
        status=result.status.value,
        deduplicated=result.deduplicated,
        indexed=result.indexed,
        placed=result.placed,
        event_id=result.event_id,
        video_probed=result.video_probed,
        video_scenes=result.video_scenes,
        audio_probed=result.audio_probed,
    )


_UPLOAD_CHUNK = 1024 * 1024
_SCOPE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _sniff_media_type(head: bytes) -> MediaType | None:
    """按文件头判定类型；文件名与上传方 content-type 只作提示。"""
    if head.startswith(b"\xff\xd8\xff") or head.startswith(b"\x89PNG\r\n\x1a\n"):
        return MediaType.IMAGE
    if head[:6] in {b"GIF87a", b"GIF89a"}:
        return MediaType.IMAGE
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return MediaType.IMAGE
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return MediaType.VIDEO
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return MediaType.AUDIO
    if len(head) >= 12 and head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in {b"heic", b"heix", b"hevc", b"mif1", b"msf1", b"avif"}:
            return MediaType.IMAGE
        if brand in {b"M4A ", b"M4B "}:
            return MediaType.AUDIO
        return MediaType.VIDEO
    if head.startswith(b"ID3") or head[:2] in {b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"}:
        return MediaType.AUDIO
    if head.startswith((b"OggS", b"fLaC")):
        return MediaType.AUDIO
    return None


def _upload_limit(media: MediaType, container: Container) -> int:
    if media is MediaType.IMAGE:
        return container.settings.upload_photo_max_bytes
    return container.settings.upload_video_max_bytes


@router.post("/media/uploads", status_code=202)
async def upload_media(
    request: Request,
    file: UploadFile = File(...),
    scope_id: str = Form("home-default"),
    container: Container = Depends(get_container),
) -> UploadAcceptedResponse:
    """流式接收一个文件。只有原件落盘且作业入库后才返回 202。"""
    return await _receive_upload(
        file,
        scope_id,
        container,
        idempotency_key=request.headers.get("idempotency-key", "").strip(),
        content_length=request.headers.get("content-length", "0"),
    )


@router.post(
    "/memory/add",
    status_code=202,
    response_model=MemoryAccepted,
    responses={
        409: {"model": MemoryHTTPError, "description": "Source identity conflict or incompatible scope."}
    },
)
async def add_memory(
    request: Request,
    file: UploadFile = File(...),
    scope_id: str = Form(...),
    external_source_id: str = Form(...),
    source_timestamp: str = Form(""),
    source_metadata: str = Form("{}"),
    content_sha256: str = Form(""),
    container: Container = Depends(get_container),
) -> dict[str, str]:
    """Durably accept a versioned source. The same source key can be safely replayed."""
    if (
        not _SCOPE_PATTERN.fullmatch(scope_id)
        or not external_source_id.strip()
        or len(external_source_id) > 200
        or any(c in external_source_id for c in "\0\r\n")
    ):
        raise HTTPException(422, "invalid scope or external source ID")
    try:
        raw = json.loads(source_metadata)
        if not isinstance(raw, dict):
            raise ValueError("source_metadata must be an object")
        if raw.get("source_type") == "email":
            raw.setdefault("document_type", "email")
        metadata = SourceMetadata.from_dict(raw)
        if source_timestamp:
            datetime.fromisoformat(source_timestamp)
            if len(source_timestamp) <= 10:
                raise ValueError("source_timestamp requires an ISO datetime")
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from exc
    if content_sha256 and not re.fullmatch(r"[0-9A-Fa-f]{64}", content_sha256):
        raise HTTPException(422, "invalid content SHA-256")
    identity = hashlib.sha256((scope_id + "\0" + external_source_id).encode()).hexdigest()
    receipt = await _receive_upload(
        file,
        scope_id,
        container,
        idempotency_key="memory-v1-" + identity,
        content_length=request.headers.get("content-length", "0"),
        external_source_id=external_source_id,
        expected_sha256=content_sha256.lower(),
        source_timestamp=source_timestamp,
        source_metadata=metadata,
    )
    return {
        "operation_id": receipt.job_id,
        "asset_id": receipt.asset_id,
        "status": receipt.status,
        "external_source_id": external_source_id,
    }


async def _receive_upload(
    file: UploadFile,
    scope_id: str,
    container: Container,
    *,
    idempotency_key: str,
    content_length: str,
    external_source_id: str = "",
    expected_sha256: str = "",
    source_timestamp: str = "",
    source_metadata: SourceMetadata | None = None,
) -> UploadAcceptedResponse:
    settings = container.settings
    if not idempotency_key or len(idempotency_key) > 200:
        raise HTTPException(status_code=400, detail="Idempotency-Key 缺失或过长")
    # 上传必须落到一个具体相册；“全部相册”是读侧筛选，不适用于写入。
    scope_id = (scope_id or "").strip() or "home-default"
    if not _SCOPE_PATTERN.fullmatch(scope_id):
        raise HTTPException(status_code=400, detail="scope_id 不合法")
    file_name = file.filename or "unnamed"
    declared = MediaType.from_upload(file.content_type, file_name)
    try:
        declared_size = int(content_length)
    except ValueError:
        declared_size = 0
    if declared_size > settings.upload_video_max_bytes:
        raise HTTPException(status_code=413, detail="文件超过单文件上限")

    expected = declared_size or settings.upload_video_max_bytes
    try:
        free_bytes = shutil.disk_usage(settings.data_dir).free
    except OSError:
        free_bytes = 0
    try:
        reservation = await run_in_threadpool(
            container.import_jobs.reserve_upload,
            expected,
            quota_bytes=settings.upload_quota_bytes,
            max_inflight=settings.upload_max_inflight,
            free_bytes=free_bytes,
            min_free_bytes=settings.upload_min_free_bytes,
        )
    except UploadBusy as error:
        raise HTTPException(status_code=429, detail="同时上传的文件已达到上限，请稍后重试") from error
    except UploadQuotaExceeded as error:
        raise HTTPException(status_code=507, detail="存储配额或磁盘空间不足，暂停接收新上传") from error

    staging_path = container.media_storage.staging_dir / f"{reservation}.part"
    final_path: Path | None = None
    accepted = False
    digest = hashlib.sha256()
    size = 0
    media: MediaType | None = None
    try:
        with staging_path.open("wb") as handle:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK)
                if not chunk:
                    break
                if media is None:
                    media = _sniff_media_type(chunk) or declared
                if media is MediaType.TEXT and not external_source_id:
                    raise HTTPException(status_code=415, detail="仅支持照片、视频和音频")
                size += len(chunk)
                if size > _upload_limit(media, container):
                    raise HTTPException(status_code=413, detail="文件超过该媒体类型的大小上限")
                digest.update(chunk)
                handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        if size == 0:
            raise HTTPException(status_code=400, detail="空文件")
        if media is None:
            media = declared
        if expected_sha256 and digest.hexdigest() != expected_sha256:
            raise HTTPException(422, "source content SHA-256 mismatch")

        asset_id = f"asset_{uuid.uuid4().hex[:12]}"
        final_path = await run_in_threadpool(
            container.media_storage.move_from_path, asset_id, file_name, staging_path
        )
        now = datetime.now(UTC)
        job = ImportJob(
            id=f"job_{uuid.uuid4().hex[:16]}",
            asset_id=asset_id,
            scope_id=scope_id,
            # 真实接收序号在 accept() 的写锁事务里分配。
            receive_seq=0,
            file_name=file_name,
            media_type=media.value,
            content_sha256=digest.hexdigest(),
            size_bytes=size,
            status="accepted",
            stage="accepted",
            attempts=0,
            error_category="",
            error_message="",
            idempotency_key=idempotency_key,
            accepted_at=now,
            updated_at=now,
            original_path=str(final_path),
            external_source_id=external_source_id,
            source_timestamp=source_timestamp,
            source_metadata=source_metadata or SourceMetadata(),
        )
        try:
            stored, created = await run_in_threadpool(
                build_memory_writer(container).add, job, reservation_id=reservation,
            )
        except ScopeEmbeddingConflict as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except IdempotencyConflict as error:
            raise HTTPException(status_code=409, detail="同一幂等键已用于不同内容") from error
        except UploadQuotaExceeded as error:
            raise HTTPException(status_code=507, detail="存储配额不足，暂停接收新上传") from error
        accepted = True
        if not created and stored.asset_id != asset_id:
            # 重试的新副本不是权威原件，删掉；返回第一次接收的作业。
            await run_in_threadpool(container.media_storage.delete_assets, (), (str(final_path),))
        return UploadAcceptedResponse(job_id=stored.id, asset_id=stored.asset_id, status="accepted")
    finally:
        if not accepted:
            await run_in_threadpool(container.import_jobs.release_upload, reservation)
            staging_path.unlink(missing_ok=True)
            if final_path is not None:
                await run_in_threadpool(container.media_storage.delete_assets, (), (str(final_path),))


def schedule_video_job(container: Container, job_id: str) -> None:
    """Submit once per process; the repository claim is the cross-request/worker guard."""
    with _active_video_jobs_lock:
        if job_id in _active_video_jobs:
            return
        _active_video_jobs.add(job_id)
    _video_workers.submit(_run_video_job, container, job_id)


def resume_video_job(container: Container, job_id: str) -> dict[str, object]:
    job = container.video_repository.get_job(job_id)
    if job is None:
        raise KeyError(job_id)
    if job.get("status") in {"PROCESSING", "COMPLETED", "CANCELLED"}:
        return job
    for stage in container.video_repository.list_stages(job_id):
        if stage.get("status") in {"FAILED", "RUNNING", "RETRY_WAIT"}:
            container.video_repository.update_stage(
                job_id, str(stage["stage"]), status="RETRY_WAIT", error_code=None, error_message=None
            )
    container.video_repository.update_job(
        job_id, status="RETRY_WAIT", error_code=None, error_message=None, worker_id=None
    )
    schedule_video_job(container, job_id)
    refreshed = container.video_repository.get_job(job_id)
    return refreshed or job


def reprocess_video_job(container: Container, job_id: str, *, force: bool = False) -> dict[str, object]:
    """显式重处理：``force`` 时先清派生数据与旧投影，再按真实阶段重新入队。

    默认路径仍复用成功阶段（相同输入不重复成功组模型）；只有配置/模型身份变化或用户
    明确要求重建时才清场。清理本身不调用任何模型。
    """
    job = container.video_repository.get_job(job_id)
    if job is None:
        raise KeyError(job_id)
    asset_id = str(job["asset_id"])
    if force:
        container.video_repository.cleanup_derivatives(asset_id)
        # 清场后立即重建投影（零模型）；失败时投影为空而非旧值，读取会拒绝旧组。
        refresh_video_indexes(container, asset_id)
        for stage in container.video_repository.list_stages(job_id):
            container.video_repository.update_stage(
                job_id,
                str(stage["stage"]),
                status="RETRY_WAIT",
                progress=0.0,
                error_code=None,
                error_message=None,
                output_artifact="",
            )
        # COMPLETED 的作业默认 resume 会直接返回；显式重处理必须先退回可领取状态。
        container.video_repository.update_job(
            job_id, status="RETRY_WAIT", worker_id=None, error_code=None, error_message=None
        )
    return resume_video_job(container, job_id)


def recover_video_jobs(container: Container) -> None:
    """Reclaim expired leases and jobs owned by a process that no longer exists."""
    stale_before = (datetime.now(UTC) - timedelta(seconds=60)).isoformat()
    recovered = container.video_repository.recover_stale_jobs(stale_before)
    for job in container.video_repository.list_jobs():
        if job.get("status") != "PROCESSING":
            continue
        worker_id = str(job.get("worker_id") or "")
        try:
            owner_pid = int(worker_id.split(":", maxsplit=1)[0])
        except ValueError:
            continue
        if _process_is_alive(owner_pid):
            continue
        job_id = str(job["job_id"])
        for stage in container.video_repository.list_stages(job_id):
            if stage.get("status") == "RUNNING":
                container.video_repository.update_stage(job_id, str(stage["stage"]), status="RETRY_WAIT")
        container.video_repository.update_job(
            job_id,
            status="RETRY_WAIT",
            worker_id=None,
            error_code="VIDEO-WORKER-001",
            error_message="服务重启后从已保存的处理进度恢复",
        )
        recovered += 1
    if recovered:
        log.warning("video jobs recovered after process restart count=%d", recovered)
    for job in container.video_repository.list_jobs():
        if job.get("status") in {"QUEUED", "RETRY_WAIT"}:
            schedule_video_job(container, str(job["job_id"]))


def _process_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _video_config_hash(container: Container) -> str:
    """视频作业可复用性指纹：协议、模型身份与输入配置。

    原生 ``group.signature`` 只含帧 ID/哈希/时间，换模型后仍然相同，不足以证明
    「认证复用」成立；作业级 config_hash 必须把这些维度一起钉住，不一致时阻挡复用。
    """
    settings = container.settings
    config = {
        "pipeline_version": "video-memory-v2",
        "group_prompt_protocol": PROCESSING_VERSION,
        "qwen_asr_base_url": settings.qwen_asr_base_url,
        "embedding_scheme": settings.embedding_scheme,
        "cross_modal_attention_enabled": settings.cross_modal_attention_enabled,
        "qwen_asr_model": settings.qwen_asr_model,
        "vlm_base_url": settings.vlm_base_url,
        "vlm_model": settings.vlm_model,
        "legacy_clip_url": settings.legacy_clip_url,
    }
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()


def refresh_video_indexes(container: Container, asset_id: str) -> object | None:
    """零模型重建一部视频的共同词法投影；失败只降级，不回滚权威原生记录。"""
    asset = container.asset_repository.get(asset_id)
    if asset is None:
        return None
    ledger = build_video_call_ledger(container)
    try:
        outcome = container.index_memory_sources.refresh_video(asset_id)
    except Exception as error:  # noqa: BLE001 - 索引是可重建投影，失败可重试
        log.warning("视频来源投影重建失败 video_id=%s: %s", asset_id, error)
        ledger.record(
            kind="video_index_rebuild",
            stage="KEYFRAME_MEMORY",
            status="error",
            scope_id=asset.scope_id,
            asset_id=asset_id,
            video_id=asset_id,
            metadata={"error": f"{type(error).__name__}: {error}"},
        )
        return None
    changed = int(getattr(outcome, "changed", 0) or 0)
    if changed:
        # 视频索引和共同词法投影是两套成功令牌；只有真正写入后才递增。
        container.scope_versions.bump_index(asset.scope_id, "video_memory")
    ledger.record(
        kind="video_index_rebuild",
        stage="KEYFRAME_MEMORY",
        scope_id=asset.scope_id,
        asset_id=asset_id,
        video_id=asset_id,
        counts={
            "inserted": int(getattr(outcome, "inserted", 0) or 0),
            "updated": int(getattr(outcome, "updated", 0) or 0),
            "unchanged": int(getattr(outcome, "unchanged", 0) or 0),
            "deleted": int(getattr(outcome, "deleted", 0) or 0),
            "projection_rows": container.memory_source_search.count_for_root(asset_id),
        },
        metadata={"index_generation": int(getattr(outcome, "index_generation", 0) or 0)},
    )
    return outcome


def record_video_inventory(
    container: Container, asset_id: str, job_id: str, ledger: ModelCallLedger | None = None
) -> None:
    """记录视频/组/帧/片段数量、索引大小与临时文件生命周期（零模型调用）。"""
    record_ledger = ledger or build_video_call_ledger(container)
    asset = container.asset_repository.get(asset_id)
    if asset is None:
        return
    root = container.video_repository.read_video_memory_record(asset_id, asset_id) or {}
    groups = root.get("groups") if isinstance(root.get("groups"), list) else []
    segments = root.get("segments") if isinstance(root.get("segments"), list) else []
    temporary = container.settings.data_dir / "video-jobs" / job_id
    temporary_files = (
        sorted(path.name for path in temporary.iterdir() if path.is_file())
        if temporary.is_dir()
        else []
    )
    record_ledger.record(
        kind="video_inventory",
        stage="COMPLETED",
        scope_id=asset.scope_id,
        asset_id=asset_id,
        video_id=asset_id,
        counts={
            "videos": 1,
            "groups": len(groups),
            "frames": len(container.video_repository.list_derived(asset_id)),
            "segments": len(segments),
            "projection_rows": container.memory_source_search.count_for_root(asset_id),
            "native_record_bytes": len(json.dumps(root, ensure_ascii=False, default=str)) if root else 0,
        },
        metadata={
            "job_id": job_id,
            "status": str(root.get("status") or ""),
            "audio_status": str(root.get("audio_status") or ""),
            "temp_dir": str(temporary),
            "temp_files": temporary_files,
            "temp_lifecycle": "retained_for_resume_until_job_history_removed",
        },
    )


def _run_video_job(container: Container, job_id: str) -> None:
    worker_id = f"{os.getpid()}:{threading.get_ident()}"
    try:
        if not container.video_repository.claim_job(job_id, worker_id):
            return
        job_started = time.perf_counter()
        stop = threading.Event()

        def heartbeat() -> None:
            while not stop.wait(10):
                try:
                    container.video_repository.update_job(job_id, heartbeat_at=datetime.now(UTC).isoformat())
                except Exception:  # noqa: BLE001 — worker reports its main error path
                    log.exception("video job heartbeat failed job_id=%s", job_id)

        heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
        heartbeat_thread.start()
        try:
            job = container.video_repository.get_job(job_id)
            if job is None:
                raise KeyError(job_id)
            stored_config = str(job.get("config_hash") or "")
            current_config = _video_config_hash(container)
            if stored_config != current_config:
                # 模型身份/组提示词协议/输入配置不一致，或旧记录无法证明一致（空指纹）：
                # 明确阻止“认证复用”，不暗中再次发模型。由显式重处理决定。
                raise RuntimeError(
                    "video memory config changed; explicit reprocess required "
                    f"(stored={stored_config[:12] or 'none'} current={current_config[:12]})"
                )
            asset_id = str(job["asset_id"])
            asset = container.asset_repository.get(asset_id)
            if asset is None or not Path(asset.path).is_file():
                raise FileNotFoundError(f"source video artifact missing: {asset_id}")
            container.asset_repository.update_status(asset_id, AssetStatus.PROCESSING)

            def mark(
                stage: str, *, artifact: str, progress: float = 1.0, input_hash: str | None = None
            ) -> None:
                stage_fields: dict[str, object] = {
                    "status": "SUCCEEDED",
                    "progress": progress,
                    "output_artifact": artifact,
                    "finished_at": datetime.now(UTC).isoformat(),
                    "error_code": None,
                    "error_message": None,
                }
                if input_hash is not None:
                    stage_fields["input_hash"] = input_hash
                container.video_repository.update_stage(
                    job_id,
                    stage,
                    **stage_fields,
                )
                container.video_repository.update_job(
                    job_id,
                    current_stage=stage,
                    overall_progress=_job_progress(container, job_id),
                    heartbeat_at=datetime.now(UTC).isoformat(),
                )

            upload_stage = container.video_repository.stage(job_id, "UPLOAD") or {}
            if upload_stage.get("status") != "SUCCEEDED":
                mark("UPLOAD", artifact=asset.path)
            probe_stage = container.video_repository.stage(job_id, "VIDEO_PROBE") or {}
            if probe_stage.get("status") != "SUCCEEDED":
                container.video_repository.update_job(job_id, current_stage="VIDEO_PROBE")
                probe = container.video_repository.probe(asset_id)
                if probe is None or probe.metadata is None:
                    raise RuntimeError("video probe artifact missing")
                mark("VIDEO_PROBE", artifact="assets.metadata_json.video_metadata")

            video_probe = container.video_repository.probe(asset_id)
            metadata = video_probe.metadata if video_probe else None
            no_audio = metadata is not None and metadata.audio_probed and metadata.audio_stream_index is None
            audio_status = (
                "no_audio" if no_audio else "disabled" if container.audio_transcriber is None else "success"
            )

            source_stage = container.video_repository.stage(job_id, "SOURCE_MEMORY") or {}
            source_memory_exists = bool(container.observation_repository.list_by_asset(asset_id))
            if source_stage.get("status") != "SUCCEEDED" or not source_memory_exists:
                container.video_repository.update_job(job_id, current_stage="SOURCE_MEMORY")
                container.video_repository.update_stage(
                    job_id,
                    "SOURCE_MEMORY",
                    status="RUNNING",
                    started_at=datetime.now(UTC).isoformat(),
                    attempt=int(str(source_stage.get("attempt", 0))) + 1,
                )
                if not container.observation_repository.list_by_asset(asset_id):
                    importer = build_import_assets(container, observe=False)
                    importer.resume(asset)
                    importer.commit_image(asset, importer.prepare_image(asset))
                container.asset_repository.update_status(asset_id, AssetStatus.PROCESSED)
                mark("SOURCE_MEMORY", artifact=f"sqlite:observations(asset_id={asset_id})")

            degraded = False
            speech_path = container.settings.data_dir / "video-jobs" / job_id / "speech.json"
            speech_stage = container.video_repository.stage(job_id, "SPEECH_TRANSCRIPTION") or {}
            if speech_stage.get("status") not in {"SUCCEEDED", "SKIPPED"}:
                container.video_repository.update_job(job_id, current_stage="SPEECH_TRANSCRIPTION")
                container.video_repository.update_stage(
                    job_id,
                    "SPEECH_TRANSCRIPTION",
                    status="RUNNING",
                    started_at=datetime.now(UTC).isoformat(),
                    attempt=int(str(speech_stage.get("attempt", 0))) + 1,
                )
                speech_path.parent.mkdir(parents=True, exist_ok=True)
                ledger = build_video_call_ledger(container)
                asr_signature = hashlib.sha256(
                    f"{asset.id}\x1f{asset.content_sha256}\x1f{asset.path}".encode()
                ).hexdigest()[:32]
                try:
                    with ledger.measured(
                        kind="video_asr",
                        stage="SPEECH_TRANSCRIPTION",
                        model=str(container.settings.qwen_asr_model),
                        scope_id=asset.scope_id,
                        asset_id=asset_id,
                        video_id=asset_id,
                        input_signature=asr_signature,
                    ) as asr_call:
                        segments = tuple(
                            container.audio_transcriber.transcribe_video(Path(asset.path))
                            if container.audio_transcriber is not None and not no_audio
                            else ()
                        )
                        if container.audio_transcriber is None or no_audio:
                            asr_call["status"] = "skipped"
                        asr_call["counts"] = {"segments": len(segments)}
                    payload = [
                        {
                            "start_sec": item.start_sec,
                            "end_sec": item.end_sec,
                            "text": item.text,
                            "speaker": item.speaker,
                        }
                        for item in segments
                    ]
                    speech_tmp = speech_path.with_suffix(".json.tmp")
                    with speech_tmp.open("w", encoding="utf-8") as output:
                        json.dump(payload, output, ensure_ascii=False)
                        output.flush()
                        os.fsync(output.fileno())
                    os.replace(speech_tmp, speech_path)
                    speech_digest = hashlib.sha256(speech_path.read_bytes()).hexdigest()
                    mark("SPEECH_TRANSCRIPTION", artifact=str(speech_path), input_hash=speech_digest)
                except Exception as error:  # noqa: BLE001 — speech is an optional evidence channel
                    log.warning("video ASR degraded job_id=%s video_id=%s: %s", job_id, asset_id, error)
                    speech_tmp = speech_path.with_suffix(".json.tmp")
                    speech_tmp.write_text("[]", encoding="utf-8")
                    os.replace(speech_tmp, speech_path)
                    speech_digest = hashlib.sha256(speech_path.read_bytes()).hexdigest()
                    container.video_repository.update_stage(
                        job_id,
                        "SPEECH_TRANSCRIPTION",
                        status="SKIPPED",
                        progress=1.0,
                        output_artifact=str(speech_path),
                        input_hash=speech_digest,
                        error_code="VIDEO-ASR-001",
                        error_message=f"{type(error).__name__}: {error}",
                        finished_at=datetime.now(UTC).isoformat(),
                    )
                    segments = ()
                    degraded = True
            else:
                try:
                    speech_payload = json.loads(speech_path.read_text(encoding="utf-8"))
                    speech_digest = hashlib.sha256(speech_path.read_bytes()).hexdigest()
                    if speech_stage.get("input_hash") != speech_digest:
                        raise ValueError("speech artifact hash mismatch")
                    if not isinstance(speech_payload, list):
                        raise ValueError("speech artifact must be a list")
                    segments = tuple(
                        TranscriptionSegment(
                            start_sec=float(item["start_sec"]),
                            end_sec=float(item["end_sec"]),
                            text=str(item["text"]),
                            speaker=str(item.get("speaker", "")),
                        )
                        for item in speech_payload
                        if isinstance(item, dict)
                    )
                except Exception as error:  # noqa: BLE001 — invalid cache is rebuilt as the smallest stage
                    log.warning("speech checkpoint invalid; rerunning ASR job_id=%s: %s", job_id, error)
                    container.video_repository.update_stage(
                        job_id,
                        "SPEECH_TRANSCRIPTION",
                        status="RETRY_WAIT",
                        output_artifact="",
                        error_code="VIDEO-ASR-ARTIFACT-001",
                        error_message=str(error),
                    )
                    raise RuntimeError("speech checkpoint is missing or corrupt") from error
            if degraded or speech_stage.get("status") == "SKIPPED":
                audio_status = "failed"
                degraded = True

            for stage_name in ("FRAME_SAMPLE_VSD", "EVENT_BUILD", "KEYFRAME_MEMORY"):
                current = container.video_repository.stage(job_id, stage_name) or {}
                if current.get("status") != "SUCCEEDED":
                    container.video_repository.update_stage(
                        job_id,
                        stage_name,
                        status="RUNNING",
                        started_at=datetime.now(UTC).isoformat(),
                        attempt=int(str(current.get("attempt", 0))) + 1,
                    )
            container.video_repository.update_job(job_id, current_stage="FRAME_SAMPLE_VSD")
            derived_frames = container.video_repository.list_derived(asset_id)
            frame_artifacts_valid = bool(derived_frames)
            for frame in derived_frames:
                frame_asset = container.asset_repository.get(frame.id)
                if frame_asset is None:
                    frame_artifacts_valid = False
                    break
                frame_path = Path(frame_asset.path)
                if not frame_path.is_file():
                    frame_artifacts_valid = False
                    break
                if frame_asset.content_sha256:
                    digest = hashlib.sha256(frame_path.read_bytes()).hexdigest()
                    if digest != frame_asset.content_sha256:
                        frame_artifacts_valid = False
                        break
            scene_artifacts_valid = (
                frame_artifacts_valid
                and len(container.event_repository.list_video_scenes(asset_id)) == len(derived_frames)
                and all(container.observation_repository.list_by_asset(frame.id) for frame in derived_frames)
            )
            video_memory = container.video_repository.read_video_memory_record(asset_id, asset_id)
            stage_artifacts_complete = (
                bool(
                    video_memory
                    and video_memory.get("processing_version") == "video-memory-v2"
                    and video_memory["status"] == "complete"
                )
                and scene_artifacts_valid
                and all(
                    (container.video_repository.stage(job_id, stage_name) or {}).get("status") == "SUCCEEDED"
                    for stage_name in ("FRAME_SAMPLE_VSD", "EVENT_BUILD", "KEYFRAME_MEMORY")
                )
            )
            if not stage_artifacts_complete:
                for stage_name in ("FRAME_SAMPLE_VSD", "EVENT_BUILD", "KEYFRAME_MEMORY"):
                    current = container.video_repository.stage(job_id, stage_name) or {}
                    if current.get("status") == "SUCCEEDED":
                        container.video_repository.update_stage(
                            job_id,
                            stage_name,
                            status="RUNNING",
                            started_at=datetime.now(UTC).isoformat(),
                            attempt=int(str(current.get("attempt", 0))) + 1,
                        )

            def checkpoint(stage: str, completed: int, total: int, scene_index: int) -> None:
                current = container.video_repository.stage(job_id, stage) or {}
                if current.get("status") == "SUCCEEDED":
                    return
                progress = completed / total if total else 1.0
                container.video_repository.update_stage(
                    job_id,
                    stage,
                    status="RUNNING",
                    progress=progress,
                    output_artifact=json.dumps(
                        {"completed": completed, "total": total, "last_scene_index": scene_index},
                        ensure_ascii=False,
                    ),
                )
                container.video_repository.update_job(
                    job_id,
                    current_stage=stage,
                    overall_progress=_job_progress(container, job_id),
                    heartbeat_at=datetime.now(UTC).isoformat(),
                )
                log.info(
                    "video job checkpoint job_id=%s video_id=%s stage=%s completed=%d total=%d scene=%d",
                    job_id,
                    asset_id,
                    stage,
                    completed,
                    total,
                    scene_index,
                )

            plan_path = container.settings.data_dir / "video-jobs" / job_id / "scene_windows.json"
            frame_stage = container.video_repository.stage(job_id, "FRAME_SAMPLE_VSD") or {}
            planned_windows: tuple[SceneWindow, ...] | None = None
            if plan_path.is_file():
                try:
                    plan_payload = plan_path.read_bytes()
                    plan_digest = hashlib.sha256(plan_payload).hexdigest()
                    if frame_stage.get("input_hash") == plan_digest:
                        raw_windows = json.loads(plan_payload)
                        planned_windows = (
                            tuple(
                                SceneWindow(
                                    index=int(item["index"]),
                                    start_sec=float(item["start_sec"]),
                                    end_sec=float(item["end_sec"]),
                                    selected_timestamp_sec=float(item["selected_timestamp_sec"]),
                                    selection_group=item.get("selection_group"),
                                )
                                for item in raw_windows
                            )
                            if all("selection_group" in item for item in raw_windows)
                            else None
                        )
                except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                    planned_windows = None

            event_stage = container.video_repository.stage(job_id, "EVENT_BUILD") or {}
            resume_event_completed = 0
            if event_stage.get("status") != "SUCCEEDED":
                try:
                    checkpoint_payload = json.loads(str(event_stage.get("output_artifact", "{}")))
                    resume_event_completed = int(checkpoint_payload.get("completed", 0))
                except (ValueError, TypeError, json.JSONDecodeError):
                    resume_event_completed = 0

            def save_scene_plan(windows: Sequence[SceneWindow]) -> None:
                plan_path.parent.mkdir(parents=True, exist_ok=True)
                payload = json.dumps(
                    [
                        {
                            "index": window.index,
                            "start_sec": window.start_sec,
                            "end_sec": window.end_sec,
                            "selected_timestamp_sec": window.keyframe_timestamp_sec,
                            "selection_group": window.selection_group,
                        }
                        for window in windows
                    ],
                    ensure_ascii=False,
                ).encode("utf-8")
                temporary = plan_path.with_suffix(".json.tmp")
                with temporary.open("wb") as output:
                    output.write(payload)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(temporary, plan_path)
                container.video_repository.update_stage(
                    job_id,
                    "FRAME_SAMPLE_VSD",
                    input_hash=hashlib.sha256(payload).hexdigest(),
                    output_artifact=str(plan_path),
                )

            if not stage_artifacts_complete:
                extraction = build_video_scenes(
                    container,
                    checkpoint=checkpoint,
                    resume_event_completed=resume_event_completed,
                ).execute(
                    asset_id,
                    transcription_segments=segments,
                    audio_status=audio_status,
                    planned_windows=planned_windows,
                    on_scene_plan=save_scene_plan,
                )
                if extraction.reason:
                    raise RuntimeError(f"video scene processing did not complete: {extraction.reason}")
                degraded = degraded or extraction.memory_partial
                container.video_repository.save_processing_timings(asset_id, extraction.timings)
                mark("FRAME_SAMPLE_VSD", artifact=f"sqlite:video_keyframes(parent_asset_id={asset_id})")
                mark("EVENT_BUILD", artifact=f"sqlite:events(source_asset_id={asset_id})")
                mark("KEYFRAME_MEMORY", artifact=f"sqlite:observations(video_keyframes={asset_id})")

            # 原生记录已经写完：共同词法投影必须与当前 root 对齐，旧组不能继续被扫回。
            if refresh_video_indexes(container, asset_id) is None:
                degraded = True
            record_video_inventory(container, asset_id, job_id)

            graph_stage = container.video_repository.stage(job_id, "MEMORY_GRAPH") or {}
            if graph_stage.get("status") != "SUCCEEDED":
                container.video_repository.update_job(job_id, current_stage="MEMORY_GRAPH")
                container.video_repository.update_stage(
                    job_id,
                    "MEMORY_GRAPH",
                    status="RUNNING",
                    started_at=datetime.now(UTC).isoformat(),
                    attempt=int(str(graph_stage.get("attempt", 0))) + 1,
                )
                graph_stats = refresh_memory_graph(container, asset.scope_id)
                if graph_stats is None:
                    degraded = True
                    container.video_repository.update_stage(
                        job_id,
                        "MEMORY_GRAPH",
                        status="SKIPPED",
                        progress=1.0,
                        error_code="VIDEO-MEMORY-GRAPH-001",
                        error_message="记忆图更新暂不可用，基础视频记忆已保留",
                        finished_at=datetime.now(UTC).isoformat(),
                    )
                else:
                    mark("MEMORY_GRAPH", artifact=f"sqlite:memory_graph(scope_id={asset.scope_id})")
            container.video_repository.update_job(
                job_id,
                status="DEGRADED" if degraded else "COMPLETED",
                current_stage="DEGRADED" if degraded else "COMPLETED",
                overall_progress=1.0,
                worker_id=None,
                heartbeat_at=datetime.now(UTC).isoformat(),
                error_code=None,
                error_message=None,
            )
            container.video_repository.save_processing_seconds(
                asset_id, round(time.perf_counter() - job_started, 3)
            )
            container.asset_repository.update_status(asset_id, AssetStatus.PROCESSED)
            log.info("video job completed job_id=%s video_id=%s", job_id, asset_id)
        finally:
            stop.set()
            heartbeat_thread.join(timeout=1)
    except Exception as error:  # noqa: BLE001 — persist a user-safe error and retain artifacts
        job = container.video_repository.get_job(job_id)
        current_stage = str(job.get("current_stage", "UNKNOWN")) if job else "UNKNOWN"
        error_codes = {
            "UPLOAD": "VIDEO-UPLOAD-001",
            "VIDEO_PROBE": "VIDEO-DECODE-001",
            "SOURCE_MEMORY": "VIDEO-MEMORY-001",
            "SPEECH_TRANSCRIPTION": "VIDEO-ASR-001",
            "FRAME_SAMPLE_VSD": "VIDEO-FRAME-001",
            "EVENT_BUILD": "VIDEO-EVENT-001",
            "KEYFRAME_MEMORY": "VIDEO-MEMORY-001",
            "MEMORY_GRAPH": "VIDEO-INDEX-001",
        }
        error_code = error_codes.get(current_stage, "VIDEO-PROCESS-001")
        log.exception("video job failed job_id=%s stage=%s error_code=%s", job_id, current_stage, error_code)
        if job:
            build_video_call_ledger(container).record(
                kind="video_job",
                stage=current_stage,
                status="error",
                scope_id="",
                asset_id=str(job["asset_id"]),
                video_id=str(job["asset_id"]),
                metadata={"job_id": job_id, "error_code": error_code, "retryable": True},
            )
        if job:
            container.asset_repository.update_status(str(job["asset_id"]), AssetStatus.FAILED)
        stage = container.video_repository.stage(job_id, current_stage)
        if stage and stage.get("status") == "RUNNING":
            container.video_repository.update_stage(
                job_id,
                current_stage,
                status="FAILED",
                error_code=error_code,
                error_message=f"{type(error).__name__}: {error}",
            )
        attempts = int(str(job.get("retry_count", 0))) if job else MAX_VIDEO_ATTEMPTS
        will_retry = attempts < MAX_VIDEO_ATTEMPTS
        container.video_repository.update_job(
            job_id,
            status="RETRY_WAIT" if will_retry else "FAILED",
            error_code=error_code,
            error_message=(
                "处理遇到暂时问题，系统正在重试；已完成步骤会保留。"
                if will_retry
                else "视频处理暂时中断，已完成步骤不会丢失。"
            ),
            worker_id=None,
            heartbeat_at=datetime.now(UTC).isoformat(),
        )
        if will_retry:
            log.warning(
                "video job retry scheduled job_id=%s stage=%s attempt=%d delay_seconds=%.1f",
                job_id,
                current_stage,
                attempts,
                VIDEO_RETRY_DELAY_SECONDS,
            )
            timer = threading.Timer(
                VIDEO_RETRY_DELAY_SECONDS,
                schedule_video_job,
                args=(container, job_id),
            )
            timer.daemon = True
            timer.start()
    finally:
        with _active_video_jobs_lock:
            _active_video_jobs.discard(job_id)


def _job_progress(container: Container, job_id: str) -> float:
    weights = {
        "UPLOAD": 0.05,
        "VIDEO_PROBE": 0.05,
        "SOURCE_MEMORY": 0.15,
        "SPEECH_TRANSCRIPTION": 0.08,
        "FRAME_SAMPLE_VSD": 0.25,
        "EVENT_BUILD": 0.2,
        "KEYFRAME_MEMORY": 0.25,
        "MEMORY_GRAPH": 0.05,
    }
    weighted_progress = sum(
        weights.get(str(row["stage"]), 0) * float(str(row["progress"]))
        for row in container.video_repository.list_stages(job_id)
    )
    return round(weighted_progress / sum(weights.values()), 4)


@router.get("/assets")
def list_assets(
    # 默认与空串都表示**全部相册**：1.0 的 `list_assets(scope_id=None)` 是 `if scope_id:`
    # 才加过滤，而前端用 `""` 表达「全部」（`src/app.js` 的约定）。
    scope_id: str = "",
    limit: int = 200,
    offset: int = 0,
    media_type: str = "",
    sort: str = "captured",
    order: str = "desc",
    container: Container = Depends(get_container),
) -> AssetListResponse:
    if media_type not in {"", "image", "video", "audio", "text"}:
        raise HTTPException(status_code=422, detail="unsupported media_type")
    if sort not in {"captured", "created"}:
        raise HTTPException(status_code=422, detail="unsupported sort key")
    if order not in {"asc", "desc"}:
        raise HTTPException(status_code=422, detail="unsupported sort order")
    size = max(1, min(limit, 500))
    assets, total, counts = container.asset_repository.list_page(
        scope_id or None,
        media_type=media_type or None,
        sort=sort,
        order=order,
        offset=max(0, offset),
        limit=size,
    )
    places = container.asset_place_repository.get_many([asset.id for asset in assets])
    return AssetListResponse(
        items=[
            to_summary(asset, places[asset.id].display() if asset.id in places else "") for asset in assets
        ],
        total=total,
        offset=max(0, offset),
        limit=size,
        counts=counts,
    )


@router.get("/assets/deletions", response_model=MediaDeletionHistoryResponse)
def list_media_deletions(
    scope_id: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    container: Container = Depends(get_container),
) -> MediaDeletionHistoryResponse:
    records = DeleteAsset(
        container.media_deletion, container.media_storage, container.vector_index
    ).list_records(scope_id=scope_id or None, limit=limit)
    return MediaDeletionHistoryResponse(
        items=[MediaDeletionRecordResponse.model_validate(item, from_attributes=True) for item in records]
    )


@router.get("/assets/{asset_id}")
def get_asset(asset_id: str, container: Container = Depends(get_container)) -> AssetSummary:
    asset = container.asset_repository.get(asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail="asset not found")
    place = container.asset_place_repository.get(asset_id)
    return to_summary(asset, place.display() if place else "")


@router.get("/assets/{asset_id}/time-place", response_model=AssetTimePlaceResponse)
def get_asset_time_place(
    asset_id: str, container: Container = Depends(get_container)
) -> AssetTimePlaceResponse:
    """时间/地点的展示投影与候选证据；冲突不在这里裁决。"""
    asset = container.asset_repository.get(asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail="asset not found")
    place = container.asset_place_repository.get(asset_id)
    evidence = container.memory_evidence.list_for_owner(
        scope_id=asset.scope_id,
        owner_kind="asset",
        owner_id=asset.id,
    )
    time_refs = [item.id for item in evidence if item.field_path == "asset.capture_time"]
    place_refs = [item.id for item in evidence if item.field_path.startswith("asset.place")]
    conflicts = [item.field_path for item in evidence if item.status == "conflict"]
    provenance = asset.capture_time
    return AssetTimePlaceResponse(
        asset_id=asset.id,
        scope_id=asset.scope_id,
        time=AssetTimeProjection(
            captured_at=asset.captured_at.isoformat() if asset.captured_at else None,
            precision=provenance.precision,
            timezone_state=provenance.status,
            timezone_source=provenance.timezone_source,
            source=provenance.source,
            raw=provenance.raw,
            evidence_refs=time_refs,
        ),
        place=AssetPlaceProjection(
            latitude=asset.captured_location.latitude if asset.captured_location else None,
            longitude=asset.captured_location.longitude if asset.captured_location else None,
            precise_address=place.precise_address if place is not None else "",
            admin_province=place.admin.province if place is not None else "",
            admin_city=place.admin.city if place is not None else "",
            admin_district=place.admin.district if place is not None else "",
            nearest_township=place.nearest.township if place is not None else "",
            nearest_locality=place.nearest.locality if place is not None else "",
            precision=place.precision.value if place is not None else "unknown",
            source=place.source.value if place is not None else "",
            evidence_refs=place_refs,
        ),
        conflict=bool(conflicts),
        conflicts=conflicts,
        evidence=[
            SourceEvidencePayload(
                id=item.id,
                field_path=item.field_path,
                role=item.role,
                source_kind=item.source_kind,
                source_channel=item.source_channel,
                status=item.status,
                value=item.value,
            )
            for item in evidence
        ],
    )


@router.get("/assets/{asset_id}/poster")
def asset_poster(asset_id: str, container: Container = Depends(get_container)) -> Response:
    """视频封面：优先复用已抽取的关键帧，没有就抽第一帧；图片直接给预览。"""
    asset = container.asset_repository.get(asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail="asset not found")
    if asset.media_type is not MediaType.VIDEO:
        return deliver_asset(asset_id, original=False, container=container)

    cache = {"Cache-Control": "private, max-age=86400"}
    for derived in container.video_repository.list_derived(asset.id):
        derived_asset = container.asset_repository.get(derived.id)
        if derived_asset is None:
            continue
        path = Path(derived_asset.path)
        if path.is_file():
            return FileResponse(path, media_type="image/jpeg", headers=cache)
    try:
        path = container.video_keyframe_extractor.extract(Path(asset.path), asset.id, 0, 0.0)
    except Exception as error:  # noqa: BLE001 - 取不到封面就明确 404
        raise HTTPException(status_code=404, detail="video poster unavailable") from error
    if not path.is_file():
        raise HTTPException(status_code=404, detail="video poster unavailable")
    return FileResponse(path, media_type="image/jpeg", headers=cache)


def deliver_asset(asset_id: str, *, original: bool, container: Container) -> Response:
    """按 ``original`` 交付一张资产：``True`` 原文件，``False`` 服务端转码的 JPEG 预览。

    抽出来是因为两条路由共用同一份「怎么把一张已授权的图交出去」：``/assets/{id}/file``
    与助手侧的 ``/assistant/result-sets/{id}/photo``——1.0 的 ``asset_file``
    （``app.py:2450``）也是被这两处共用的。转码参数只留一份。
    """
    asset = container.asset_repository.get(asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail="asset not found")
    path = Path(asset.path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="media file missing on disk")
    if asset.media_type is MediaType.TEXT:
        if not original:
            raise HTTPException(status_code=404, detail="image preview is not available for text sources")
        return FileResponse(
            path,
            media_type=asset.mime_type or "application/octet-stream",
            filename=asset.file_name,
            headers={"X-Content-Type-Options": "nosniff"},
        )
    if original:
        return FileResponse(path, media_type=asset.mime_type or "application/octet-stream")
    return _cached_image_response(
        asset,
        container,
        max_dimension=PREVIEW_MAX_DIMENSION,
        quality=PREVIEW_QUALITY,
    )


def deliver_media(asset: Asset, container: Container) -> Response:
    """视频/音频的浏览器交付：**视频能转就交转码件，转不了与原片一律回落原文件**。

    1.0 ``app.py:2452-2458`` 的分流只有一句判据（``media_type == 'video' and not original
    and preview_path.is_file()``），其余一律回落原片。2.0 照搬，但把「转码件在哪」
    的读法收在 ``VideoRepository.probe`` 上——它与写入侧成对，是唯一知道
    ``metadata_json`` 里怎么放的地方。

    **音频走这里是因为它也没有服务端预览件**（S8c T521）：不转码（用户裁决②），
    交付的就是原文件，而 ``probe`` 对音频恒为 ``None``，所以自然落到最后的原片分支。
    把音频挂在这条路上，修掉的是与视频同一个 500——原先 ``/preview`` 无条件走
    ``PillowPreviewEncoder``，而 PIL 既打不开视频也打不开录音。

    **原片分支补了 ``path.exists()`` 检查**（``deliver_asset`` 一直有）：两条路
    交付同一个文件时，缺失文件应当是同一个 404。少了它，音频 ``/file``（走的正是这条
    路）会把「文件不在磁盘上」变成一个 500。
    """
    probe = container.video_repository.probe(asset.id)
    preview_path = Path(probe.browser_preview_path) if probe and probe.browser_preview_path else None
    if preview_path is not None and preview_path.is_file():
        return FileResponse(
            preview_path,
            media_type="video/mp4",
            filename=f"{Path(asset.file_name).stem}-preview.mp4",
            headers={"Cache-Control": "private, max-age=86400", "X-Sentrix-Source": "browser-preview"},
        )
    # 没有转码件（H.264 不用转 / 转码失败 / 还没探测过 / 音频）一律交原片：
    # 浏览器放不放得了是它的事，服务端不做第二次判断。
    path = Path(asset.path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="media file missing on disk")
    return FileResponse(
        path,
        media_type=asset.mime_type or "application/octet-stream",
        filename=asset.file_name,
    )


def _self_served_or_none(asset_id: str, container: Container) -> Asset | None:
    """交付物**就是文件本身**的资产：视频（有转码件时给转码件）与音频（永远给原片）。

    图片不在内——它有服务端渲染的 JPEG 预览，走 ``PillowPreviewEncoder``。
    """
    asset = container.asset_repository.get(asset_id)
    if asset is None or asset.media_type not in (MediaType.VIDEO, MediaType.AUDIO):
        return None
    return asset


@router.get("/assets/{asset_id}/thumbnail")
def asset_thumbnail(asset_id: str, container: Container = Depends(get_container)) -> Response:
    """列表缩略图。480px 足够 4 列网格，避免把原图整张传给浏览器。"""
    asset = container.asset_repository.get(asset_id)
    if asset is None:
        raise HTTPException(status_code=404, detail="asset not found")
    if asset.media_type is not MediaType.IMAGE:
        raise HTTPException(status_code=404, detail="thumbnail available for images only")
    return _cached_image_response(
        asset,
        container,
        max_dimension=THUMBNAIL_MAX_DIMENSION,
        quality=THUMBNAIL_QUALITY,
    )


@router.get("/assets/{asset_id}/file")
def get_asset_file(
    asset_id: str,
    original: bool = False,
    container: Container = Depends(get_container),
) -> Response:
    """``?original=1`` 拿原片；不传时**视频**给浏览器预览件（1.0 ``app.py:2448-2478``）。

    音频与图片这条路上 ``original`` 是空操作：音频本来就只有原片可交
    （``deliver_media`` 对音频恒回落原文件），图片的 ``/file`` 一直是原文件
    （契约测试钉着「交出去的字节与传上来的一模一样」），预览在 ``/preview``。
    不为了对称去改图片——改了会让 HEIC 从「原图直出」变成「转码件直出」，那是另一个决定。
    """
    asset = _self_served_or_none(asset_id, container)
    if asset is not None and not original:
        return deliver_media(asset, container)
    return deliver_asset(asset_id, original=True, container=container)


@router.get("/assets/{asset_id}/preview")
def get_asset_preview(asset_id: str, container: Container = Depends(get_container)) -> Response:
    asset = _self_served_or_none(asset_id, container)
    if asset is not None:
        return deliver_media(asset, container)
    return deliver_asset(asset_id, original=False, container=container)


@router.delete("/assets/{asset_id}", response_model=DeleteAssetResponse)
def delete_asset(asset_id: str, container: Container = Depends(get_container)) -> DeleteAssetResponse:
    use_case = DeleteAsset(container.media_deletion, container.media_storage, container.vector_index)
    try:
        result = use_case.execute(asset_id)
    except ValueError as error:
        raise ConflictError(str(error)) from error
    if result is None:
        raise NotFoundError("asset not found")
    return DeleteAssetResponse(
        asset_id=result.asset_id, deleted=result.deleted, warnings=list(result.warnings)
    )


@router.post("/assets/deletion-cleanup/retry", response_model=MediaCleanupRetryResponse)
def retry_media_cleanup(container: Container = Depends(get_container)) -> MediaCleanupRetryResponse:
    warnings = DeleteAsset(container.media_deletion, container.media_storage, container.vector_index).retry()
    return MediaCleanupRetryResponse(warnings=list(warnings))
