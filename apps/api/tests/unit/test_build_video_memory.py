"""``build_video_memory`` 的分组、缓存、音轨偏移与失败语义。

这些断言刻意只看**这一层**：组观察是否被调用、签名缓存是否命中、原生 JSON 的
时间坐标与失败状态是否正确。关键帧资产与场景事件由 ``test_video_scenes`` 覆盖。
"""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime

from sentrix.application.media.build_video_memory import PROCESSING_VERSION, build_video_memory
from sentrix.domain.media.models import Asset, AssetStatus, MediaType, VideoMetadata
from sentrix.domain.media.ports import TranscriptionSegment

NOW = datetime(2026, 11, 25, 12, 0, tzinfo=UTC)


def _asset(asset_id: str, *, seconds: float | None = None) -> Asset:
    return Asset(
        id=asset_id,
        scope_id="scope",
        file_name=f"{asset_id}.jpg",
        media_type=MediaType.IMAGE,
        path=f"/derived/{asset_id}.jpg",
        mime_type="image/jpeg",
        size_bytes=10,
        status=AssetStatus.PROCESSED,
        content_sha256=f"sha-{asset_id}",
        captured_at=NOW,
        captured_location=None,
        created_at=NOW,
        updated_at=NOW,
        source_timestamp_sec=seconds,
    )


def _video() -> Asset:
    return Asset(
        id="video-1",
        scope_id="scope",
        file_name="clip.mp4",
        media_type=MediaType.VIDEO,
        path="/media/clip.mp4",
        mime_type="video/mp4",
        size_bytes=100,
        status=AssetStatus.PROCESSED,
        content_sha256="video-sha",
        captured_at=NOW,
        captured_location=None,
        created_at=NOW,
        updated_at=NOW,
    )


class FakeVideoRepository:
    def __init__(self) -> None:
        self.records: dict[tuple[str, str], dict[str, object]] = {}

    def read_video_memory_record(self, video_id: str, record_id: str) -> dict[str, object] | None:
        payload = self.records.get((video_id, record_id))
        return deepcopy(payload) if payload is not None else None

    def save_video_memory_record(self, video_id: str, record_id: str, payload) -> None:
        self.records[(video_id, record_id)] = deepcopy(payload)


class RecordingObserver:
    def __init__(self, *, fail_group_ids: set[int] | None = None) -> None:
        self.calls: list[list[float]] = []
        self._fail = fail_group_ids or set()
        self._index = 0

    def observe_group(self, frames):
        self.calls.append([seconds for _, seconds in frames])
        index = self._index
        self._index += 1
        if index in self._fail:
            return None
        return {
            "model_used": "qwen-test",
            "short_caption": f"组{index}",
            "caption": f"组{index}画面",
            "ocr_text": "原文" if index == 0 else "",
            "tags": ["标签"],
            "entities": ["物件"],
        }


def _frames() -> list[tuple[float, int, Asset]]:
    # 时间顺序打乱传入：build_video_memory 必须自己排序。
    return [
        (8.0, 1, _asset("f8", seconds=8.0)),
        (1.0, 0, _asset("f1", seconds=1.0)),
        (3.0, 0, _asset("f3", seconds=3.0)),
    ]


def test_groups_follow_selection_group_and_native_time_order() -> None:
    repository = FakeVideoRepository()
    observer = RecordingObserver()

    memory = build_video_memory(
        _video(), _frames(), [], VideoMetadata(duration_sec=10.0), "no_audio", observer, repository
    )

    assert [group["selection_group"] for group in memory["groups"]] == [0, 1]
    assert memory["groups"][0]["frame_ids"] == ["f1", "f3"]
    assert memory["groups"][1]["frame_ids"] == ["f8"]
    assert observer.calls == [[1.0, 3.0], [8.0]]
    assert memory["status"] == "complete"
    assert memory["processing_version"] == PROCESSING_VERSION
    assert memory["source_group_ids"] == ["video-1:group:1", "video-1:group:2"]
    assert memory["audio_track"] is None
    assert repository.records[("video-1", "video-1")] == memory


def test_successful_groups_are_reused_without_calling_the_model_again() -> None:
    repository = FakeVideoRepository()
    observer = RecordingObserver()
    metadata = VideoMetadata(duration_sec=10.0)

    first = build_video_memory(_video(), _frames(), [], metadata, "no_audio", observer, repository)
    second = build_video_memory(_video(), _frames(), [], metadata, "no_audio", observer, repository)

    assert second == first
    assert len(observer.calls) == 2  # 首次两组的调用；复跑不再发模型


def test_a_changed_frame_signature_invalidates_only_that_group() -> None:
    repository = FakeVideoRepository()
    observer = RecordingObserver()
    metadata = VideoMetadata(duration_sec=10.0)

    build_video_memory(_video(), _frames(), [], metadata, "no_audio", observer, repository)
    changed = _frames()
    changed[0] = (8.0, 1, _asset("f8b", seconds=8.0))

    build_video_memory(_video(), changed, [], metadata, "no_audio", observer, repository)

    assert observer.calls == [[1.0, 3.0], [8.0], [8.0]]


def test_audio_offset_and_speaker_lineage_are_recorded() -> None:
    repository = FakeVideoRepository()
    observer = RecordingObserver()
    metadata = VideoMetadata(audio_stream_index=2, audio_source_start_sec=1.25, audio_duration_sec=9.0)
    segments = [TranscriptionSegment(2.0, 3.0, "测试语音", "speaker_1")]

    memory = build_video_memory(_video(), _frames(), segments, metadata, "success", observer, repository)

    audio = memory["audio_track"]
    assert audio is not None
    assert audio["audio_id"] == "video-1:audio:2"
    assert audio["source_start_sec"] == 1.25
    segment = memory["segments"][0]
    assert (segment["start_sec"], segment["end_sec"]) == (2.0, 3.0)
    assert (segment["video_start_sec"], segment["video_end_sec"]) == (3.25, 4.25)
    assert segment["speaker_label"] == "speaker_1"
    assert segment["audio_id"] == audio["audio_id"] == memory["source_segment_ids"][0].rsplit(":segment:", 1)[0]
    assert "语音转写：speaker_1：测试语音" in memory["caption"]
    assert memory["audio_status"] == "success"


def test_a_failed_group_makes_the_memory_partial_and_is_not_faked() -> None:
    repository = FakeVideoRepository()
    observer = RecordingObserver(fail_group_ids={1})

    memory = build_video_memory(
        _video(), _frames(), [], VideoMetadata(duration_sec=10.0), "no_audio", observer, repository
    )

    failed = memory["groups"][1]
    assert failed["status"] == "failed"
    assert "caption" not in failed
    assert memory["status"] == "partial"
    assert memory["source_group_ids"] == ["video-1:group:1"]
    # 失败组不应把描述塞进全片 caption。
    assert "组1画面" not in memory["caption"]


def test_model_used_is_preserved_on_complete_groups() -> None:
    repository = FakeVideoRepository()
    observer = RecordingObserver()

    memory = build_video_memory(
        _video(), _frames(), [], VideoMetadata(duration_sec=10.0), "no_audio", observer, repository
    )

    assert {group["model_used"] for group in memory["groups"]} == {"qwen-test"}
