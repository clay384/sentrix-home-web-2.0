"""视频抽帧与场景成型（S8b · T511–T513）。

一条链三件事，顺序是硬约束：

    切窗（domain 规则）→ 每个窗中点取一帧（端口 → ffmpeg）→ 派生帧落库为 image 资产
    → **送进现有图片流水线**（``process_image``，带 forced_event_id 挂到场景事件上）

1. **派生帧就是 ``media_type='image'`` 的普通 Asset**（1.0 ``video/processor.py:188``，
   用户裁决④）。这是整条设计里最省力的一环：关键帧因此白得 observation、wemm 向量、
   人脸、事件归并，而这一层一行语义代码都不用写——它只把资产建出来，然后交给流水线。
2. **每个场景一条 ``source_type='video_scene'`` 的事件**（1.0
   ``db.py:2397`` 的 ``create_video_scene_event``），区间写 ``source_start_sec`` /
   ``source_end_sec``。事件建在前、帧挂上去在后：``process_image`` 的
   ``forced_event_id`` 要的就是那条事件。
3. **幂等靠唯一血缘索引**（迁移 0010 的 ``(parent_asset_id, source_frame_index)``）：
   已有同一帧号就跳过该帧，已有同一场景序号就复用事件（``create_video_scene`` 自己
   先查后插）。**不要改成按 timestamp 判重**——REAL 的秒数在同一场景里可能重复，
   迁移表头写了理由。这里再加一层应用侧的前置检查，是因为流水线不能对一行不存在的
   资产开观察（外键）；DB 索引仍然是最后一道。

**不做双算法并存**（用户裁决⑧）：``derived_kind`` 只有一个取值
（``KEYFRAME_DERIVED_KIND``），没有 legacy/现用之分。
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sentrix.application.media.build_video_memory import build_video_memory
from sentrix.application.media.cross_modal_attention import (
    attended_speech_indices,
    bidirectional_cross_modal_attention,
)
from sentrix.application.media.model_call_ledger import ModelCallLedger
from sentrix.application.media.stage_spans import StageSpans
from sentrix.application.media.stage_timing import stage_span
from sentrix.domain.media.capture_time import offset_capture
from sentrix.domain.media.memory_refs import fingerprint
from sentrix.domain.media.models import Asset, AssetStatus, MediaType
from sentrix.domain.media.ports import (
    AssetRepository,
    AudioTranscriber,
    ObservationRepository,
    ObservationSemantics,
    TranscriptionSegment,
    VideoGroupObserver,
    VideoKeyframeExtractor,
    VideoRepository,
    VideoScenePlanner,
)
from sentrix.domain.media.scenes import KEYFRAME_DERIVED_KIND, SceneWindow, plan_scenes
from sentrix.domain.memories.events import EventRecord
from sentrix.domain.memories.ports import EventRepository
from sentrix.domain.places.ports import AssetPlaceRepository
from sentrix.domain.retrieval.ports import VisualEmbedder
from sentrix.runtime.work import import_task

# 1.0 建场景事件时的占位地点（``db.py:2407`` 的 ``data.get("place") or "其他或不确定"``）。
# 地点解析不出结果时事件不该是一行空字符串——那是「不知道」冒充「没有地点」。
UNKNOWN_PLACE = "其他或不确定"

# 1.0 的 ``video/processor.py:203``：场景标题是「视频场景 N」（N 从 1 起），
# 摘要带区间。两者都写死在事件上，后续的 ``refresh_event_summary`` 会按参与者重写。
SCENE_TITLE_PREFIX = "视频场景"
log = logging.getLogger("sentrix.application.media.extract_video_scenes")


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class VideoSceneExtraction:
    """一次抽取的结果。三个计数分开，是因为它们回答的是三个不同的问题：

    - ``scene_count``：这次**确保存在**的场景事件数（幂等复用的也算）；
    - ``keyframe_count``：这次**新建**的派生帧数；
    - ``reused``：命中原有帧、跳过的场景数（幂等的可观测面）。
    """

    scene_count: int = 0
    keyframe_count: int = 0
    reused: int = 0
    reason: str = ""
    # 各阶段墙钟耗时（秒）。关键帧提取与关键帧记忆构建必须分开：前者是 ffmpeg I/O，
    # 后者才会调用视觉/VLM/人脸/实体/事实流水线，把两者揉成一个数无法判断瓶颈。
    timings: dict[str, float] = field(default_factory=dict)
    timing_spans: dict[str, tuple[float, float]] = field(default_factory=dict)
    memory_partial: bool = False


class ExtractVideoScenes:
    def __init__(
        self,
        *,
        assets: AssetRepository,
        events: EventRepository,
        places: AssetPlaceRepository,
        video_repository: VideoRepository,
        keyframes: VideoKeyframeExtractor,
        # 关键帧走的那条图片流水线。**传可调用对象而不是 ImportAssets 实例**：
        # 这一层要的是「把一张已落库的图片走完整条链」，不是导入用例本身
        # （它还要负责去重、落盘、探测）。第二参是 ``forced_event_id``。
        process_image: Callable[[Asset, str], object],
        observations: ObservationRepository | None = None,
        group_observer: VideoGroupObserver | None = None,
        index_video_memory: Callable[[Asset, dict[str, object]], int] | None = None,
        process_group_frame: Callable[[Asset, str, ObservationSemantics | None], object] | None = None,
        scene_planner: VideoScenePlanner | None = None,
        transcriber: AudioTranscriber | None = None,
        cross_modal_embedder: VisualEmbedder | None = None,
        has_memory: Callable[[Asset], bool] | None = None,
        checkpoint: Callable[[str, int, int, int], None] | None = None,
        resume_event_completed: int = 0,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        ledger: ModelCallLedger | None = None,
    ) -> None:
        self._assets = assets
        self._events = events
        self._places = places
        self._video_repository = video_repository
        self._keyframes = keyframes
        self._process_image = process_image
        self._observations = observations
        self._group_observer = group_observer
        self._index_video_memory = index_video_memory
        self._process_group_frame = process_group_frame
        self._scene_planner = scene_planner
        self._transcriber = transcriber
        self._cross_modal_embedder = cross_modal_embedder
        self._has_memory = has_memory
        self._checkpoint = checkpoint
        self._resume_event_completed = max(0, resume_event_completed)
        self._clock = clock
        self._ledger = ledger

    @import_task
    def execute(
        self,
        source_asset_id: str,
        *,
        transcription_segments: Sequence[TranscriptionSegment] | None = None,
        audio_status: str | None = None,
        planned_windows: Sequence[SceneWindow] | None = None,
        on_scene_plan: Callable[[Sequence[SceneWindow]], None] | None = None,
    ) -> VideoSceneExtraction:
        total_started = time.perf_counter()
        spans = StageSpans()
        asset = self._assets.get(source_asset_id)
        if asset is None or asset.media_type is not MediaType.VIDEO:
            return VideoSceneExtraction(
                reason="not_a_video", timings={"total": round(time.perf_counter() - total_started, 3)}
            )

        probe = self._video_repository.probe(source_asset_id)
        metadata = probe.metadata if probe else None
        duration = metadata.duration_sec if metadata else 0.0
        no_audio = metadata is not None and metadata.audio_probed and metadata.audio_stream_index is None
        planning_started = time.perf_counter()
        with stage_span("video_scene_planning", asset.id):
            windows = planned_windows or (
                self._scene_planner(Path(asset.path), asset.id, duration)
                if self._scene_planner is not None
                else plan_scenes(duration)
            )
            if on_scene_plan is not None and planned_windows is None:
                on_scene_plan(windows)
        planning_finished = time.perf_counter()
        planning_seconds = planning_finished - planning_started
        planner_stage_timings: dict[str, float] = {}
        stage_timings = getattr(self._scene_planner, "stage_timings", None)
        if callable(stage_timings):
            try:
                planner_stage_timings = stage_timings(asset.id)
            except Exception:  # noqa: BLE001 — instrumentation must not break video import
                log.warning("读取视频抽帧计时失败 asset=%s", asset.id, exc_info=True)
        spans.include({"scene_planning": (planning_started, planning_finished)})
        if not windows:
            # 探测没读到时长（ffprobe 失败 / 还没探测过）。**不猜时长**：编一个只会
            # 得到「场景数量看着对、时间全是假的」，而那是没人能看出来的错误。
            return VideoSceneExtraction(
                reason="no_duration",
                timing_spans={**spans.intervals, "total": (total_started, time.perf_counter())},
                timings={
                    "scene_planning": round(planning_seconds, 3),
                    "total": round(time.perf_counter() - total_started, 3),
                },
            )

        transcription_started = time.perf_counter()
        segments: tuple[TranscriptionSegment, ...] = tuple(transcription_segments or ())
        if audio_status is None:
            audio_status = "no_audio" if no_audio else "disabled"
        if transcription_segments is None and self._transcriber is not None and not no_audio:
            try:
                segments = tuple(self._transcriber.transcribe_video(Path(asset.path)))
                audio_status = "success"
            except Exception as error:  # noqa: BLE001 — optional ASR must not block video import
                audio_status = "failed"
                log.warning("视频语音转写失败 asset=%s: %s", asset.id, error)
        transcription_seconds = time.perf_counter() - transcription_started
        construction_started = time.perf_counter()

        place = self._places.get(source_asset_id)
        place_text = place.display() if place else UNKNOWN_PLACE
        derived_by_scene = {
            item.source_scene_index: item
            for item in self._video_repository.list_derived(source_asset_id)
            if item.source_scene_index is not None
        }

        scene_count = keyframe_count = reused = 0
        scene_write_seconds = 0.0
        keyframe_extract_seconds = 0.0
        keyframe_asset_write_seconds = 0.0
        keyframe_memory_seconds = 0.0

        # Prepare the complete visual sequence first so reverse attention can
        # disambiguate audio across scene cuts.
        frame_records: list[tuple[SceneWindow, Asset, bool]] = []
        for position, window in enumerate(windows, start=1):
            existing_asset = derived_by_scene.get(window.index)
            if existing_asset is not None:
                derived = self._assets.get(existing_asset.id)
                if derived is not None:
                    frame_path = Path(derived.path)
                    intact = frame_path.is_file()
                    if intact and derived.content_sha256:
                        intact = _sha256(frame_path) == derived.content_sha256
                    if intact:
                        frame_records.append((window, derived, True))
                        if self._checkpoint is not None:
                            self._checkpoint("FRAME_SAMPLE_VSD", position, len(windows), window.index)
                        continue
                    log.warning(
                        "video keyframe artifact missing or corrupt asset=%s scene=%d; rebuilding",
                        asset.id,
                        window.index,
                    )
                    frame = self._keyframes.extract(
                        Path(asset.path), asset.id, window.index, window.keyframe_timestamp_sec
                    )
                    digest = _sha256(frame)
                    self._video_repository.refresh_derived_file(
                        derived.id, str(frame), frame.stat().st_size, digest
                    )
                    derived = replace(
                        derived,
                        path=str(frame),
                        size_bytes=frame.stat().st_size,
                        content_sha256=digest,
                        status=AssetStatus.QUEUED,
                    )
                    frame_records.append((window, derived, False))
                    if self._checkpoint is not None:
                        self._checkpoint("FRAME_SAMPLE_VSD", position, len(windows), window.index)
                    continue
            extract_started = time.perf_counter()
            with stage_span("video_keyframe_extraction", asset.id):
                frame = self._keyframes.extract(
                    Path(asset.path), asset.id, window.index, window.keyframe_timestamp_sec
                )
            finished = time.perf_counter()
            keyframe_extract_seconds += finished - extract_started
            spans.include({"keyframe_extraction": (extract_started, finished)})
            asset_write_started = time.perf_counter()
            with stage_span("video_keyframe_asset_write", asset.id):
                derived = self._derived_asset(asset, frame, window)
                self._video_repository.add_derived(
                    parent_asset_id=asset.id,
                    asset=derived,
                    derived_kind=KEYFRAME_DERIVED_KIND,
                    source_timestamp_sec=window.keyframe_timestamp_sec,
                    source_frame_index=window.index,
                    source_scene_index=window.index,
                )
            finished = time.perf_counter()
            keyframe_asset_write_seconds += finished - asset_write_started
            spans.include({"keyframe_asset_write": (asset_write_started, finished)})
            frame_records.append((window, derived, False))
            if self._checkpoint is not None:
                self._checkpoint("FRAME_SAMPLE_VSD", position, len(windows), window.index)

        memory_partial = False
        semantics_by_frame: dict[str, ObservationSemantics] = {}
        if self._group_observer is not None:
            observer = self._group_observer
            if self._ledger is not None:
                observer = _RecordingGroupObserver(observer, self._ledger, asset)
            memory = build_video_memory(
                asset,
                [
                    (
                        window.keyframe_timestamp_sec,
                        window.selection_group if window.selection_group is not None else window.index,
                        frame,
                    )
                    for window, frame, _ in frame_records
                ],
                segments,
                metadata,
                audio_status,
                observer,
                self._video_repository,
            )
            memory_partial = memory["status"] == "partial" or audio_status == "failed"
            semantics_by_frame = {
                group["frame_ids"][0]: ObservationSemantics(
                    caption=group["caption"],
                    ocr_text=group["ocr_text"],
                    objects=tuple(dict.fromkeys(group["tags"] + group["entities"])),
                    confidence=0.8,
                )
                for group in memory["groups"]
                if group["status"] == "complete"
            }
            if self._index_video_memory is not None:
                self._index_video_memory(asset, memory)

        audio_offset = (metadata.audio_source_start_sec if metadata else None) or 0.0
        if audio_offset:
            segments = tuple(
                replace(
                    segment,
                    start_sec=segment.start_sec + audio_offset,
                    end_sec=segment.end_sec + audio_offset,
                )
                for segment in segments
            )
        attended_by_scene: dict[int, tuple[str, tuple[dict[str, object], ...]]] = {}
        embedder = self._cross_modal_embedder
        if embedder is not None and segments and frame_records:
            measure = (
                self._ledger.measured(
                    kind="video_cross_modal_embedding",
                    stage="EVENT_BUILD",
                    model=str(getattr(embedder, "model_id", "")),
                    scope_id=asset.scope_id,
                    asset_id=asset.id,
                    video_id=asset.id,
                    input_signature=fingerprint(
                        {
                            "frames": [
                                [item.id, item.content_sha256] for _, item, _ in frame_records
                            ],
                            "segments": [item.text for item in segments],
                        }
                    ),
                )
                if self._ledger is not None
                else contextlib.nullcontext({})
            )
            with measure as call:
                try:
                    visual_features = [
                        list(embedder.embed_image(Path(item.path))) for _, item, _ in frame_records
                    ]
                    audio_features = [list(embedder.embed_query(item.text)) for item in segments]
                    call["counts"] = {
                        "image_embeddings": len(visual_features),
                        "text_embeddings": len(audio_features),
                    }
                    if all(visual_features) and all(audio_features):
                        result = bidirectional_cross_modal_attention(
                            visual_features,
                            audio_features,
                            [window.keyframe_timestamp_sec for window, _, _ in frame_records],
                            [(item.start_sec + item.end_sec) / 2 for item in segments],
                        )
                        for (window, _, _), selected in zip(
                            frame_records, attended_speech_indices(result), strict=True
                        ):
                            attended = tuple(
                                {
                                    "start_sec": segments[index].start_sec,
                                    "end_sec": segments[index].end_sec,
                                    "text": segments[index].text,
                                    "speaker": segments[index].speaker,
                                    "attention_weight": round(weight, 6),
                                }
                                for index, weight in selected
                            )
                            transcript = _format_scene_transcript(attended)
                            if transcript:
                                attended_by_scene[window.index] = (transcript, attended)
                except Exception as error:  # noqa: BLE001 — optional fusion must not block import
                    call["status"] = "error"
                    log.warning("跨模态注意力计算失败 asset=%s: %s", asset.id, error)

        memory_completed = 0
        existing_events = {
            event.source_scene_index: event
            for event in self._events.list_video_scenes(source_asset_id)
            if event.source_scene_index is not None
        }
        for position, (window, derived, was_existing) in enumerate(frame_records, start=1):
            if self._checkpoint is not None:
                self._checkpoint("EVENT_BUILD", position - 1, len(frame_records), window.index)
            scene_started = time.perf_counter()
            overlapping = _scene_segments(segments, window.start_sec, window.end_sec)
            transcript, event_segments = attended_by_scene.get(
                window.index,
                (_format_scene_transcript(overlapping), overlapping),
            )
            with stage_span("video_scene_write", asset.id):
                event = (
                    existing_events[window.index]
                    if position <= self._resume_event_completed and window.index in existing_events
                    else self._ensure_scene_event(asset, window, place_text, transcript, event_segments)
                )
            finished = time.perf_counter()
            scene_write_seconds += finished - scene_started
            spans.include({"scene_write": (scene_started, finished)})
            scene_count += 1
            if self._checkpoint is not None:
                self._checkpoint("EVENT_BUILD", position, len(frame_records), window.index)
            if self._has_memory is not None:
                has_memory = self._has_memory(derived)
            elif self._observations is not None:
                has_memory = self._frame_complete(derived)
            else:
                has_memory = was_existing
            if has_memory:
                reused += 1
                memory_completed += 1
                if self._checkpoint is not None:
                    self._checkpoint("KEYFRAME_MEMORY", memory_completed, len(frame_records), window.index)
                continue
            memory_started = time.perf_counter()
            if self._checkpoint is not None:
                self._checkpoint("KEYFRAME_MEMORY", memory_completed, len(frame_records), window.index)
            with stage_span("video_keyframe_memory", asset.id):
                if self._process_group_frame is None:
                    self._process_image(derived, event.id)
                else:
                    self._process_group_frame(derived, event.id, semantics_by_frame.get(derived.id))
            finished = time.perf_counter()
            keyframe_memory_seconds += finished - memory_started
            spans.include({"keyframe_memory": (memory_started, finished)})
            keyframe_count += 1
            memory_completed += 1
            if self._checkpoint is not None:
                self._checkpoint("KEYFRAME_MEMORY", memory_completed, len(frame_records), window.index)

        spans.include({"total": (total_started, time.perf_counter())})
        return VideoSceneExtraction(
            scene_count=scene_count,
            memory_partial=memory_partial,
            keyframe_count=keyframe_count,
            reused=reused,
            timing_spans=dict(spans.intervals),
            timings={
                "scene_planning": round(planning_seconds, 3),
                **planner_stage_timings,
                "speech_transcription": round(transcription_seconds, 3),
                # Includes selected-frame extraction, asset/event writes, cross-modal alignment,
                # and keyframe memory construction. ASR and planner stages are reported separately.
                "scene_construction_seconds": round(time.perf_counter() - construction_started, 3),
                "scene_write": round(scene_write_seconds, 3),
                "keyframe_extraction": round(keyframe_extract_seconds, 3),
                "keyframe_asset_write": round(keyframe_asset_write_seconds, 3),
                "keyframe_memory": round(keyframe_memory_seconds, 3),
                "total": round(time.perf_counter() - total_started, 3),
            },
        )

    # ---- 内部 ----------------------------------------------------------------

    def _frame_complete(self, asset: Asset) -> bool:
        """派生帧只有在观察已落库后才算完成；仅“资产行存在”会在崩溃后漏建记忆。"""
        if asset.status is not AssetStatus.PROCESSED:
            return False
        if self._observations is None:
            return True
        return bool(self._observations.list_by_asset(asset.id))

    def _ensure_scene_event(
        self,
        asset: Asset,
        window: SceneWindow,
        place_text: str,
        transcript: str = "",
        speech_segments: tuple[dict[str, object], ...] = (),
    ) -> EventRecord:
        """1.0 ``db.py:2397`` 的 ``create_video_scene_event``：同一 (源片, 场景序号) 只有一条。

        区间是**原片秒数**，与事件自身的 ``time_start`` / ``time_end``
        （拍摄时间加偏移）是两套坐标：前者给前端 seek，后者给时间线与事件归并。
        """
        start = window.start_sec
        end = window.end_sec
        return self._events.create_video_scene(
            event_id=_new_id("evt"),
            scope_id=asset.scope_id,
            title=f"{SCENE_TITLE_PREFIX} {window.index + 1}",
            summary=_scene_summary(start, end, transcript),
            place=place_text,
            time_start=_offset(asset.captured_at, start),
            time_end=_offset(asset.captured_at, end),
            source_asset_id=asset.id,
            source_scene_index=window.index,
            source_start_sec=start,
            source_end_sec=end,
            speech_transcript=transcript,
            speech_segments=speech_segments,
        )

    def _derived_asset(self, source: Asset, frame: Path, window: SceneWindow) -> Asset:
        """派生帧的 Asset。**血缘列不在这里**——它们由 ``add_derived`` 写进迁移 0010 的列。

        拍摄时间/GPS 继承源片（1.0 ``processor.py:186`` 的 ``frame_captured_at`` /
        ``captured_location``）：关键帧是原片在这一秒的一瞥，时间与地点跟原片同源，
        只是时刻往前挪了 ``source_timestamp_sec``。
        """
        now = self._clock()
        return Asset(
            id=_new_id("asset"),
            scope_id=source.scope_id,
            file_name=frame.name,
            media_type=MediaType.IMAGE,
            path=str(frame),
            mime_type="image/jpeg",
            size_bytes=frame.stat().st_size,
            status=AssetStatus.PROCESSED,
            content_sha256=_sha256(frame),
            captured_at=_offset(source.captured_at, window.keyframe_timestamp_sec),
            captured_location=source.captured_location,
            capture_time=source.capture_time,
            source_metadata=source.source_metadata,
            created_at=now,
            updated_at=now,
        )


class _RecordingGroupObserver:
    """把组 VLM 的 token/耗时写进账本，再从返回体里剥掉 —— 原生记录不存账本副本。"""

    def __init__(self, inner: VideoGroupObserver, ledger: ModelCallLedger, video: Asset) -> None:
        self._inner = inner
        self._ledger = ledger
        self._video = video

    def observe_group(self, frames: Sequence[tuple[Path, float]]) -> dict[str, Any] | None:
        signature = fingerprint(
            {
                "video_id": self._video.id,
                "frames": [[str(path.name), seconds] for path, seconds in frames],
            }
        )
        with self._ledger.measured(
            kind="video_group_vlm",
            stage="FRAME_SAMPLE_VSD",
            scope_id=self._video.scope_id,
            asset_id=self._video.id,
            video_id=self._video.id,
            input_signature=signature,
        ) as call:
            details = self._inner.observe_group(frames)
            if details is None:
                call["status"] = "error"
                return None
            calls = details.pop("model_calls", ())
            call["model"] = str(details.get("model_used") or "")
            call["counts"] = {"frames": len(frames), "model_calls": len(calls)}
            for index, fact in enumerate(calls):
                if not isinstance(fact, dict):
                    continue
                tokens = fact.get("diagnostics") or {}
                self._ledger.record(
                    kind="video_group_vlm_call",
                    stage="FRAME_SAMPLE_VSD",
                    status=str(fact.get("status") or "error"),
                    duration_ms=float(fact.get("duration_ms") or 0.0),
                    model=str(fact.get("model") or details.get("model_used") or ""),
                    scope_id=self._video.scope_id,
                    asset_id=self._video.id,
                    video_id=self._video.id,
                    input_signature=f"{signature}:{index}",
                    prompt_tokens=int(fact.get("prompt_tokens") or tokens.get("prompt_tokens") or 0),
                    completion_tokens=int(
                        fact.get("completion_tokens") or tokens.get("completion_tokens") or 0
                    ),
                    metadata={"call_id": fact.get("call_id", "")},
                )
            return details


def _offset(captured_at: datetime | None, seconds: float) -> datetime | None:
    """拍摄时间加原片内偏移。源片没有拍摄时间时返回 ``None``——不拿导入时刻冒充。"""
    if captured_at is None:
        return None
    return offset_capture(captured_at, float(seconds))


def _scene_transcript(segments: tuple[TranscriptionSegment, ...], start: float, end: float) -> str:
    """Select speech overlapping this scene, retaining chronology and removing repeated text."""
    return _format_scene_transcript(_scene_segments(segments, start, end))


def _scene_segments(
    segments: tuple[TranscriptionSegment, ...], start: float, end: float
) -> tuple[dict[str, object], ...]:
    selected: list[dict[str, object]] = []
    seen: set[str] = set()
    for segment in sorted(segments, key=lambda item: (item.start_sec, item.end_sec)):
        if segment.end_sec <= start or segment.start_sec >= end:
            continue
        text = " ".join(segment.text.split())
        if not text or text.casefold() in seen:
            continue
        seen.add(text.casefold())
        selected.append(
            {
                "start_sec": segment.start_sec,
                "end_sec": segment.end_sec,
                "text": text,
                "speaker": segment.speaker,
            }
        )
    return tuple(selected)


def _format_scene_transcript(segments: tuple[dict[str, object], ...]) -> str:
    selected: list[str] = []
    for segment in segments:
        speaker = f"{segment['speaker']}: " if segment.get("speaker") else ""
        selected.append(f"{speaker}{segment['text']}")
    return "；".join(selected)


def _scene_summary(start: float, end: float, transcript: str) -> str:
    summary = f"{SCENE_TITLE_PREFIX} · {start:.1f}s~{end:.1f}s"
    return f"{summary}；语音：{transcript}" if transcript else summary
