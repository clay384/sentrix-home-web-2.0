"""Report capability readiness from durable import stages and native video facts."""

from __future__ import annotations

from sentrix.application.memory_api import OperationReceipt, OperationStatus
from sentrix.domain.media.import_jobs import ImportJob


def operation_view(
    job: ImportJob, *, stages, album, asset, observations, video_job, video_stages, audio_status
) -> OperationReceipt:
    stages_by_name = {row.stage: row for row in stages}
    capabilities = {row.stage: row.status for row in stages}
    error = job.error_message
    status: OperationStatus
    if job.status in {"cancelled", "needs_attention"}:
        status = "failed"
    elif job.status == "partial":
        status = "partial"
    elif job.status == "completed":
        status = "ready"
    else:
        status = "accepted" if job.status in {"accepted", "queued"} else "processing"

    dirty = int((album or {}).get("dirty_generation") or 0)
    processed = int((album or {}).get("processed_generation") or 0)
    post = "ready" if dirty and processed >= dirty else "pending"
    if (album or {}).get("next_attempt_at"):
        post = "partial"
    capabilities["album_postprocess"] = post
    if job.media_type == "video":
        capabilities["audio_status"] = audio_status or "pending"
        capabilities["video"] = str((video_job or {}).get("status") or "pending").lower()
        capabilities["video_stages"] = {str(row["stage"]): str(row["status"]).lower() for row in video_stages}
    if job.media_type == "audio":
        capabilities["standalone_audio_memory"] = "unsupported"
        if status == "ready":
            status, error = "partial", "standalone_audio_memory_unavailable"
    if asset is not None:
        capabilities["source"] = "available"
    elif status in {"ready", "partial"}:
        status, error = "failed", "source_withdrawn"
        capabilities["source"] = "withdrawn"
    if status == "ready":
        missing = []
        if job.media_type == "text" and not any(item.source_text for item in observations):
            missing.append("source_text")
        if job.media_type == "image" and not observations:
            missing.append("image_observation")
        # A deduplication receipt inherits the authoritative asset's published memory.
        checks = {
            "text": ("lexical_indexed", "text_indexed"),
            "image": ("visual_indexed", "lexical_indexed"),
            "video": ("video_scenes_done",),
        }
        for name in checks.get(job.media_type, ()):
            stage = stages_by_name.get(name)
            if stage is None or (stage.status != "done" and stage.reason != "deduplicated"):
                missing.append(name)
        if job.media_type == "video" and str((video_job or {}).get("status")) != "COMPLETED":
            missing.append("video")
        if job.media_type == "video" and audio_status not in {"success", "no_audio", "no_speech"}:
            missing.append("audio_status:" + (audio_status or "unavailable"))
        if post == "partial":
            missing.append("album_postprocess")
        if missing:
            status, error = "partial", ",".join(missing)
        elif post == "pending" and dirty > processed:
            status = "processing"
    return {
        "api_version": "1.0",
        "operation_id": job.id,
        "external_source_id": job.external_source_id,
        "asset_id": job.asset_id,
        "scope_id": job.scope_id,
        "status": status,
        "stage": job.stage,
        "capabilities": capabilities,
        "error": error,
    }


class NativeMemoryBuilds:
    """Write/read boundary over the same durable work queue used by product uploads."""

    def __init__(self, *, jobs, assets, observations, videos, quota_bytes: int, embedding_identity: str):
        self.jobs = jobs
        self.assets = assets
        self.observations = observations
        self.videos = videos
        self.quota_bytes = quota_bytes
        self.embedding_identity = embedding_identity

    def add(self, job: ImportJob, *, reservation_id: str) -> tuple[ImportJob, bool]:
        return self.jobs.accept(
            job,
            reservation_id=reservation_id,
            quota_bytes=self.quota_bytes,
            embedding_identity=self.embedding_identity,
        )

    def get_operation(self, operation_id: str, scope_id: str) -> OperationReceipt | None:
        job = self.jobs.get(operation_id)
        if job is None or job.scope_id != scope_id:
            return None
        asset = self.assets.get(job.asset_id)
        if asset is not None and asset.scope_id != scope_id:
            return None
        video = self.videos.get_job_for_asset(job.asset_id) if job.media_type == "video" and asset else None
        observations = (
            self.observations.list_by_asset(job.asset_id) if asset and job.status == "completed" else ()
        )
        native = self.videos.read_video_memory_record(job.asset_id, job.asset_id) if video else None
        return operation_view(
            job,
            stages=self.jobs.stage_rows(job.id),
            album=self.jobs.postprocess_view(scope_id),
            asset=asset,
            observations=observations,
            video_job=video,
            audio_status=(native or {}).get("audio_status"),
            video_stages=self.videos.list_stages(str(video["job_id"])) if video else (),
        )
