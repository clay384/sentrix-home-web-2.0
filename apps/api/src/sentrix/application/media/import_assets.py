"""导入用例：把一次上传变成 Asset + 地点 + 视觉向量 + Observation + 事件 + 词法投影。

导入规则：
- 资产记录按 scope + SHA256 去重；不同相册分别建记录，原始媒体文件按内容共享
- 去重命中时不重复落盘
- 拍摄时间与 GPS 来自 EXIF，抽不到就留空，**不阻断导入**

S2 追加一条：**导入即向量化**（1.0 ``pipeline.py`` 的 ``_commit_fast_image`` 同样
时机）。``visual_indexer`` 是可选协作者——不传就退化成纯导入，这样单元测试与不关心
视觉记忆的调用方都不必构造嵌入器。

S5 追加一条：**导入即建记忆空间**。落点照 1.0 ``db.py:1462`` 的 ``create_asset``
——单张 ``/api/ingest`` 与批量 ``/api/import`` 都从它过，2.0 的同一个公共落点是这里
（``ImportAlbum`` 也走它，两条入口一次覆盖）。没有这一步，全新部署导入一整册之后
**审阅页的「待命名成员」列表恒空**：``FaceRepository.list_clusters`` **内连**
``memory_spaces``，而全仓没有第二个写入者（``s5-deviations`` 第 97 条；措辞由第 103 条
纠正——``EntityRepository.list_entities`` 用的是 ``scope_id NOT IN (SELECT ...)`` 子查询，
不受影响）。未预登记的空间默认创建为 ``household``，``name`` 与 ``id`` 同值；
已通过空间接口登记的用途与可见性保持原状，不根据 scope 名称猜测来源。

S4 追加一条**顺序是硬约束**（``s4-deviations.md`` §2.3）：

    存储 → EXIF/GPS → 地点解析 → 视觉向量 → 观察 → 语义富集 → 人脸登记 → 事件归属 → 事实写入 → 词法投影

- **视觉向量先于事件归属**：``score_event_candidate`` 的 ``visual_boost``（权重 0.05）
  与 ``split_guard`` 都读 ``memory_vectors`` 里 ``space='visual' & source_type='asset'``
  的向量。顺序写反**不报错**——``_event_visual_similarity`` 返回 ``(0.0, False)``，
  ``visual_boost`` 恒 0、``split_guard`` 因 ``not visual_available`` 更易命中，事件
  照分照建，只是分错了。1.0 在 ``pipeline.py:315-325`` 用注释钉过这件事，
  ``tests/integration/test_import_pipeline.py`` 用调用序断言钉住它。
- **地点解析先于事件归属**：事件的 ``place`` / ``admin_district`` 取的是 ``asset_places``
  那一行（``AssignEvents._create`` / ``_fold``），解析没做完时事件里就是空的。
- **词法投影挂在观察写入之后逐条写**：1.0 的 ``refresh_from_observation`` 存在但生产
  零调用，2.0 不做懒补建。
- **人脸登记先于事件归属**（S5 追加）。1.0 在 ``pipeline.py:316-320`` 用注释钉过这件事：
  与某个已确认的人相像的脸会在登记时写下 ``entity_mentions``，而事件归并读的正是它——
  ``_confirmed_entity_ids_for_observation`` 拿它算 ``person_score``。顺序写反**不报错**：
  提及是空的，``person_score`` 恒 0、``corroborated`` 更容易为假，事件照分照建，只是
  **分错了**（两张同一个人出现的照片会被拆成两个事件）。与「视觉向量先于事件归属」
  同一条纪律，由 ``tests/integration/test_import_identity.py`` 的对照用例钉住。
- **事实写入排在事件归属之后**：1.0 ``pipeline.process()`` 的顺序就是
  ``merge_observation_into_event`` → ``maintain_fact``（``pipeline.py:340-350``，
  计划 Task 52 的「52 在 51 之后」也是这个依据）。事实是**观察级**的：一条观察一组
  候选事实，逐条处理，不等批末。

协作者全是可选的：不传就退化成纯导入（本文件的既有调用方与单元测试不必构造整条链）。

S8a 追加一条：**视频不再静默空转**。原先只有 ``media_type is IMAGE`` 才读元数据
（本文件旧版 :179-180），视频拿 ``(None, None, None)`` 却照样入库，于是「收下了、
什么都没发生」——与 W1 那次同类：看着正常，实际什么都没有，而且不报错。现在视频会：

1. 走 ffprobe 读时长/编码/拍摄时间/GPS（``VideoMetadataReader``）；
2. 把拍摄时间与 GPS 接到与 EXIF 同一条路上（``captured_at`` / ``captured_location``）；
3. 需要时转码出浏览器预览（``VideoTranscoder``，非 H.264 才转）；
4. 把整包结果写进 ``assets.metadata_json``（``VideoRepository.save_probe``）。

**探测失败与转码失败都不阻断导入**（与「EXIF 读不出来不阻断」同一条既有口径），
但失败原因落在资产上（``video_probe_error`` / ``browser_preview_error``），
并且 ``ImportResult.video_probed`` 把「这次到底有没有探测」变成响应里看得见的一位数。
**它不建场景、不抽帧**——那是 S8b。

S8c 追加一条：**音频走同一条链，但不转码、不转写**（用户裁决②「音频只做入库与播放」）：

1. 走 ffprobe 读时长/编码/采样率/声道/码率（``AudioMetadataReader``）；
2. 把拍摄时间与 GPS 接到与 EXIF/视频同一条路上（``captured_at`` / ``captured_location``）；
3. 把结果写进 ``assets.metadata_json``（``AudioRepository.save_probe``）；
4. 交付的 content-type 由后端按后缀定（``audio_mime_type``），不照抄上传方给的
   ``application/octet-stream``——音频没有转码件这条退路，类型错了就没有第二次机会。

**独立音频资产不转写**：1.0 的 ``observations.transcript`` 与 ``compose_text`` 里的那一段都不搬
（``docs/refactor/s8-deviations.md`` §1.1），2.0 的 ``compose_text`` 保持七字段。视频场景
的可选 ASR 在 ``ExtractVideoScenes``，按原片时间戳给关键帧场景文本补充语音上下文。

**去重命中时只重跑幂等的那几步**（视觉向量 + 地点）。事件归属不重跑：它不是幂等的，
对同一条 Observation 再跑一次可能给它开出第二个事件。1.0 有过 223 张图没有任何视觉
向量却毫无征兆的记录，重新导入是使用者唯一能想到的补救动作，它必须真的有效——
但有效的那部分只包括「重算一遍属性」。
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from sentrix.application.media.extract_video_scenes import VideoSceneExtraction
from sentrix.application.media.stage_timing import stage_span
from sentrix.domain.errors import DomainError
from sentrix.domain.identity.models import FaceEnrollmentResult
from sentrix.domain.identity.ports import (
    AppearanceRepository,
    FaceEnroller,
    FaceRepository,
    PersonOccurrenceIndex,
    PreparedFaces,
)
from sentrix.domain.media.capture_time import CaptureTime
from sentrix.domain.media.models import (
    TEXT_IMPORT_SOURCE,
    Asset,
    AssetStatus,
    MediaDetails,
    MediaType,
    MemoryEvidence,
    Observation,
)
from sentrix.domain.media.ports import (
    AssetObserver,
    AssetRepository,
    AudioMetadataReader,
    AudioProbe,
    AudioRepository,
    CaptureTimeResolver,
    DetailedMetadataReader,
    MediaStorage,
    MemoryEvidenceRepository,
    MetadataReader,
    ObservationRepository,
    ObservationSemantics,
    VideoMetadataReader,
    VideoProbe,
    VideoRepository,
    VideoTranscoder,
    audio_mime_type,
)
from sentrix.domain.media.source_metadata import SourceMetadata
from sentrix.domain.places.ports import AssetPlaceIndex
from sentrix.domain.retrieval.ports import AssetVisualIndexer, LexicalIndex, PreparedVisual
from sentrix.domain.spaces.ports import SpaceRepository
from sentrix.runtime.work import import_task

log = logging.getLogger("sentrix.media.import_assets")


class InvalidTextSource(DomainError):
    code = "invalid_text_source"
    status_code = 400


class TextSourceConflict(DomainError):
    code = "text_source_conflict"
    status_code = 409


@dataclass(frozen=True, slots=True)
class ImportRequest:
    scope_id: str
    file_name: str
    content_type: str | None
    # 接收阶段已确认并持久化的类型；优先于扩展名/MIME 推断。
    media_type: MediaType | None = field(default=None, kw_only=True)
    content: bytes = b""
    # ``True`` 只完成资产落盘/登记，把关键帧与记忆构建留给显式流水线阶段。
    # 默认 False，保证既有单张导入与 ``POST /imports`` 的外部行为不变。
    defer_processing: bool = False
    # 已落盘的原件：上传走 move（原子改名），目录导入走 copy（不破坏用户原文件）。
    source_path: Path | None = None
    source_move: bool = False
    # 接收阶段已确定的稳定 ID 与哈希；缺失时才在 stage() 里计算。
    asset_id: str | None = None
    content_sha256: str | None = None
    # 可选资料来源身份与原始 ISO 8601 时间。普通媒体仍按内容哈希去重。
    external_source_id: str | None = None
    source_timestamp: str | None = None
    source_metadata: SourceMetadata = field(default_factory=SourceMetadata)
    # Capture date supplied by a registered source when the file has no embedded date.
    source_capture_time: str = ""


@dataclass(frozen=True, slots=True)
class ImportResult:
    asset_id: str
    observation_id: str | None
    media_type: MediaType
    status: AssetStatus
    deduplicated: bool
    indexed: bool = False
    placed: bool = False
    event_id: str | None = None
    lexical_terms: int = 0
    # 本次导入登记的人脸实例数。没有协作者时是 0——「没有人脸能力」与「这张图没有脸」
    # 是两件事，但要分开它们得先有个可观测面，这个计数就是。
    faces: int = 0
    # 1.0 把这份 id 表写进 ``assets.metadata_json["fact_ids"]``。2.0 不往 asset 上挂
    # JSON blob，但要留下同一个可观测面：调用方与测试都靠它区分「门禁关了」与「没接线」。
    fact_ids: tuple[str, ...] = ()
    # 本次写进去的文本向量行数（0 或 3）。与 ``faces`` 同一个理由：
    # 「这台机器没有文本能力」与「这段文本拼出来是空的」要能分开，
    # 而它们都表现为「没有文本向量」。
    text_rows: int = 0
    # 本次建/找到的非人物实体 id（S6 T127）。与 ``fact_ids`` 同一个理由：
    # 「没接这个协作者」与「这张图里没有地点/物件」都表现为「实体数没变」，
    # 要分开它们就得有个可观测面。**它在下游有用**：``retrieve_entity`` 的
    # ``person_bridge`` 与 ``entity_groups`` 都按实体 id 聚合。
    entity_ids: tuple[str, ...] = ()
    # 本次导入的视频有没有真的走过 ffprobe（S8a T505）。与 ``indexed`` / ``placed``
    # 同一条理由：1.0/2.0 原先「视频收下了但什么都没发生」在响应上完全不可见。
    # 视频以外一律 False（图片走 EXIF，不走这条路）。
    video_probed: bool = False
    # 本次导入**建起来**的视频场景数（S8b T512）。与 ``video_probed`` 同一条理由：
    # 「视频导入成功但一个场景都没有」必须在响应上看得见，否则又回到静默空转。
    # 非视频、或抽取链没接、或探测不到时长时都是 0。
    video_scenes: int = 0
    # 本次导入的音频有没有真的走过 ffprobe（S8c T521）。与 ``video_probed`` 同一条
    # 理由：「音频收下了但什么都没发生」必须在响应上看得见。音频以外一律 False。
    audio_probed: bool = False
    # 视频场景抽取失败时不是只写日志：执行器据此把作业标成需要关注/重试。
    video_scene_error: str = ""
    # 应用层内部的细分耗时；旧响应不读取它，新流水线端点会汇总后显式返回。
    timings: dict[str, float] = field(default_factory=dict)
    timing_spans: dict[str, tuple[float, float]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ProcessedAsset:
    """一张图片走完流水线之后各步的结果（``ImportAssets.process_image`` 的返回）。

    从 ``execute`` 里拆出来是因为**关键帧也要走这条链**（S8b T513）：视频的派生帧与
    上传的照片经历的是同一组步骤与同一套顺序，唯一差别是事件归属带了个
    ``forced_event_id``。字段与 ``ImportResult`` 的那几位一一对应，只是少了
    「导入本身」的几个（去重、探测、媒体类型）。
    """

    observation_id: str
    indexed: bool = False
    placed: bool = False
    event_id: str | None = None
    lexical_terms: int = 0
    faces: int = 0
    fact_ids: tuple[str, ...] = ()
    text_rows: int = 0
    entity_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class StagedImport:
    """``ImportAssets.stage`` 的产物：一张**已经落库**的资产，与后半段要的账。

    拆出这一层是为了让整册导入把 ``prepare_image`` 放进线程池：资产行必须先在
    串行侧写好（``commit_image`` 与 ``EnrollFaces`` 都要按 id 取它），而三段推理
    不需要。``stage`` → ``prepare_image`` → ``finish`` 与直接调 ``execute`` 逐字等价。
    """

    asset: Asset
    media_type: MediaType
    video_probe: VideoProbe | None = None
    audio_probe: AudioProbe | None = None
    video_started: datetime | None = None
    deduplicated: bool = False


@dataclass(frozen=True, slots=True)
class PreparedImage:
    """一张图的全部模型推理结果（``prepare_image`` 的产物、``commit_image`` 的输入）。

    **零写库。** 三段重活分别是视觉嵌入（8102）、语义观察（8100，最多 3 次调用）、
    人脸检测（本地 ONNX）。把它们挪到串行提交之外，是整册导入唯一的提速来源：
    写库与顺序约束一条都不在这里，全在 ``commit_image``。

    字段为 ``None`` 表示**该协作者没接线**，不是「算出来是空」——后者有自己的
    表示（``PreparedVisual.skip_reason`` / 空检测表）。合并了这两种，
    「这台机器没有嵌入能力」与「这张图是空的」就分不开了。
    """

    visual: PreparedVisual | None = None
    semantics: ObservationSemantics | None = None
    faces: PreparedFaces | None = None
    # 模型准备的 worker 墙钟。批量并发时这些数可重叠，因此汇总键会明确标成 worker 秒。
    inference_seconds: float = 0.0


def _new_id(prefix: str) -> str:
    import uuid

    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class ImportAssets:
    def __init__(
        self,
        *,
        assets: AssetRepository,
        observations: ObservationRepository,
        storage: MediaStorage,
        metadata: MetadataReader,
        details_reader: DetailedMetadataReader | None = None,
        address_reader: Callable[[Path], SourceMetadata] | None = None,
        resolve_capture_time: CaptureTimeResolver | None = None,
        visual_indexer: AssetVisualIndexer | None = None,
        place_indexer: AssetPlaceIndex | None = None,
        observer: AssetObserver | None = None,
        event_assigner: Callable[[Observation], str] | None = None,
        face_enroller: FaceEnroller | None = None,
        face_repository: FaceRepository | None = None,
        appearance_repository: AppearanceRepository | None = None,
        occurrence_index: PersonOccurrenceIndex | None = None,
        evidence_repository: MemoryEvidenceRepository | None = None,
        event_document_publisher: Callable[[str], object] | None = None,
        fact_maintainer: Callable[[Observation], tuple[str, ...]] | None = None,
        text_indexer: Callable[[Observation, str | None], int] | None = None,
        # 非人物实体抽取（S6 T127）。**入参带 event_id**：1.0 ``pipeline.py:336`` 在事件
        # 判定之后才调它，实体要挂到那个事件上（``event_entities``）。
        entity_extractor: Callable[[Observation, str], tuple[str, ...]] | None = None,
        lexical_index: LexicalIndex | None = None,
        spaces: SpaceRepository | None = None,
        # 视频三个协作者（S8a）。**成组出现**：只有 reader 没有 repository 时探测结果
        # 没有地方落，只有 repository 没有 reader 时没有东西可落——`_probe_video`
        # 因此要求前两个同时在，缺任一个就整条跳过（与其余可选协作者同一个形状）。
        video_metadata: VideoMetadataReader | None = None,
        video_transcoder: VideoTranscoder | None = None,
        video_repository: VideoRepository | None = None,
        # 音频两个协作者（S8c T521）。与视频那三个同形：**成组出现**，缺任一个就整条
        # 跳过。音频**不要转码器**——浏览器原生放得了 mp3/wav/m4a/aac/flac/ogg
        # （用户裁决②），照搬视频那套只会多一个恒不生效的协作者。
        audio_metadata: AudioMetadataReader | None = None,
        audio_repository: AudioRepository | None = None,
        # 关键帧挂到场景事件上的那条路（S8b T513）。**没有它就不能强制归属**：
        # 关键帧的观察属于它那一秒的源片场景，按 6 小时窗去折进某张照片的事件是错的。
        event_attacher: Callable[[str, Observation], None] | None = None,
        # 重放幂等：某条观察已经属于哪个事件；命中就直接复用，不再跑候选打分。
        observation_event: Callable[[str], str | None] | None = None,
        # 重放幂等：该资产已经登记过的人脸实例；非空就整段跳过登记。
        face_manifest: Callable[[str], Sequence[object]] | None = None,
        # 抽帧链（S8b T511–T513）。入参是源片 id，返回**建起来的场景数**。
        # 不传就退化成「只入库、不建场景」——正是 S8a 的行为，测试与不需要视频
        # 场景的调用方都不必构造它。
        video_scene_extractor: Callable[[str], VideoSceneExtraction | int] | None = None,
        verify_scope_embedding: Callable[[str], None] | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._verify_scope_embedding = verify_scope_embedding
        self._assets = assets
        self._observations = observations
        self._storage = storage
        self._metadata = metadata
        self._details_reader = details_reader
        self._resolve_capture_time = resolve_capture_time
        self._video_metadata = video_metadata
        self._video_transcoder = video_transcoder
        self._video_repository = video_repository
        self._address_reader = address_reader
        self._audio_metadata = audio_metadata
        self._audio_repository = audio_repository
        self._event_attacher = event_attacher
        self._observation_event = observation_event
        self._face_manifest = face_manifest
        self._video_scene_extractor = video_scene_extractor
        self._visual_indexer = visual_indexer
        self._place_indexer = place_indexer
        self._observer = observer
        self._event_assigner = event_assigner
        self._face_enroller = face_enroller
        self._face_repository = face_repository
        self._appearance_repository = appearance_repository
        self._occurrence_index = occurrence_index
        self._evidence_repository = evidence_repository
        self._event_document_publisher = event_document_publisher
        self._fact_maintainer = fact_maintainer
        self._text_indexer = text_indexer
        self._entity_extractor = entity_extractor
        self._lexical_index = lexical_index
        self._spaces = spaces
        self._clock = clock

    @import_task
    def execute(self, request: ImportRequest) -> ImportResult:
        """一次完整导入：落库 + 推理 + 写库。**行为与拆分前逐字一致。**

        单张上传走它。整册导入（``ImportAlbum``）把 ``stage`` / ``prepare_image`` /
        ``finish`` 分开调，好把中间那段推理放进线程池——见 ``StagedImport``。
        """
        staged = self.stage(request)
        if isinstance(staged, ImportResult):
            return staged
        return self.finish(staged, self.prepare_image(staged.asset))

    def stage(self, request: ImportRequest) -> StagedImport | ImportResult:
        """前半段（**串行、按序**）：去重 → 落盘 → 元数据探测 → 建资产行。

        去重命中时直接返回 ``ImportResult``——那条路只重跑幂等的那两步，没有可并行的
        一段。返回 ``StagedImport`` 时**资产行已经落库**：``finish`` 那半段（含
        ``EnrollFaces``）要按 id 取它，而 ``prepare_image`` 只用得到路径与 id。

        这一步留在主线程的理由与提交一样：它写库，而且「先到先落库」决定了
        ``find_by_hash`` 的去重结果。
        """
        if self._verify_scope_embedding:
            self._verify_scope_embedding(request.scope_id)
        media_type = request.media_type or MediaType.from_upload(request.content_type, request.file_name)
        source_time = self._text_source_time(request, media_type)

        # 空间行在落盘之前：簇列表内连它，没有它这次导入在审阅页上等于没发生。
        # 放在去重判断**之前**——去重命中同样是一条「这个 scope 被用到了」的证据。
        self._ensure_space(request.scope_id)

        source_size = (
            request.source_path.stat().st_size if request.source_path is not None else len(request.content)
        )
        content_sha256 = request.content_sha256 or (
            _sha256_file(request.source_path)
            if request.source_path is not None
            else hashlib.sha256(request.content).hexdigest()
        )
        if request.external_source_id is None:
            existing = self._assets.find_by_hash(request.scope_id, content_sha256)
            if existing is not None:
                # 上传件已在接收阶段落盘；去重命中后不再需要那份副本。
                if (
                    request.source_move
                    and request.source_path is not None
                    and request.source_path != Path(existing.path)
                ):
                    request.source_path.unlink(missing_ok=True)
                return self._deduplicate(existing, request, content_sha256)

        asset_id = request.asset_id or _new_id("asset")
        shared_file = self._assets.find_file_by_hash(content_sha256)
        if shared_file is not None and Path(shared_file).is_file():
            if _sha256_file(Path(shared_file)) != content_sha256:
                raise ValueError("stored media content does not match its SHA256")
            stored_path = self._storage.copy_from_path(asset_id, request.file_name, Path(shared_file))
            if request.source_move and request.source_path is not None and request.source_path != stored_path:
                self._storage.delete_assets((), (str(request.source_path),))
        elif request.source_path is None:
            stored_path = self._storage.store(asset_id, request.file_name, request.content)
        elif request.source_move:
            stored_path = self._storage.move_from_path(asset_id, request.file_name, request.source_path)
        else:
            stored_path = self._storage.copy_from_path(asset_id, request.file_name, request.source_path)

        captured_at, gps, device = (source_time, None, None)
        details = MediaDetails()
        if media_type is MediaType.IMAGE:
            if self._details_reader is not None:
                details = self._details_reader.read_details(stored_path)
                captured_at, gps, device = details.captured_at, details.gps, details.device
            else:
                captured_at, gps, device = self._metadata.read(stored_path)

        # 视频：探测 + 转码（S8a T505）。**排在这里、而不是排到资产落库之后**，
        # 因为拍摄时间/GPS 要跟 EXIF 一样在**建资产之前**拿到——否则视频的
        # captured_at 只能退回导入时刻，而导入时刻与拍摄时间不是一回事。
        video_probe: VideoProbe | None = None
        # 视频阶段的计时起点。**用注入的 ``self._clock()``（datetime），不用 ``time.perf_counter()``**
        # ——后者在测试里无法替换，计时就测不了。终点在场景抽取之后（见文件尾），与 1.0
        # ``video_processing_seconds`` 覆盖「整个视频处理阶段」对齐（``processor.py:205/420``）。
        video_started: datetime | None = None
        if (
            media_type is MediaType.VIDEO
            and self._video_metadata is not None
            and self._video_repository is not None
        ):
            video_started = self._clock()
            video_probe = self._probe_video(asset_id, stored_path)
            if video_probe.metadata is not None:
                captured_at = video_probe.metadata.captured_datetime() or captured_at
                gps = video_probe.metadata.gps() or gps
                device = video_probe.metadata.device or device

        # 音频：探测元数据（S8c T521）。**排在资产落库之前**，理由与视频同一条：
        # 拍摄时间/GPS 要跟 EXIF 一样在建资产之前拿到，否则 captured_at 只能退回导入时刻。
        audio_probe: AudioProbe | None = None
        if (
            media_type is MediaType.AUDIO
            and self._audio_metadata is not None
            and self._audio_repository is not None
        ):
            audio_probe = self._probe_audio(asset_id, stored_path)
            if audio_probe.metadata is not None:
                captured_at = audio_probe.metadata.captured_datetime() or captured_at
                gps = audio_probe.metadata.gps() or gps

        # 音频的交付类型由**后端按后缀**定（``audio_mime_type``），不照抄上传方的
        # content-type：上传方常常给不出具体类型（curl / 整册导入是
        # ``application/octet-stream``），而音频不转码、交出去的就是原文件，
        # 类型错了浏览器没有第二次机会。S8a 的验收在视频 ``?original=1`` 上见过同一现象。
        declared_mime = request.content_type
        if not declared_mime and request.file_name:
            import mimetypes

            declared_mime = mimetypes.guess_type(request.file_name)[0]
        mime_type = (
            audio_mime_type(request.file_name, request.content_type)
            if media_type is MediaType.AUDIO
            else declared_mime
        )

        source = "exif" if media_type is MediaType.IMAGE else "unknown"
        if source_time is not None:
            source = "text_source"
        if video_probe is not None and video_probe.metadata is not None:
            source = video_probe.metadata.creation_source or "video_metadata"
        if audio_probe is not None and audio_probe.metadata is not None:
            source = audio_probe.metadata.creation_source or "audio_metadata"
        if captured_at is None and request.source_capture_time:
            captured_at = datetime.fromisoformat(request.source_capture_time)
            source = "external_source"
        provenance = CaptureTime(
            raw=details.captured_at_raw
            or request.source_timestamp
            or (captured_at.isoformat() if captured_at else ""),
            source=source if captured_at else "unknown",
            status=("offset_only" if captured_at.utcoffset() is not None else "timezone_unknown")
            if captured_at
            else "unknown",
            precision=details.time_precision
            if details.time_precision != "unknown"
            else ("datetime" if captured_at else "unknown"),
            timezone_source=details.timezone_source,
        )
        if self._resolve_capture_time is not None and source_time is None:
            captured_at, provenance = self._resolve_capture_time(captured_at, gps, source)
        now = self._clock()
        # 拍摄时间读不出来就保持 None，不能拿导入时刻冒充。main 的
        # ``ResolveCaptureTime`` 已负责保留原始偏移/未知时区语义，这里不再二次归一化。
        source_metadata = request.source_metadata
        embedded = SourceMetadata()
        if media_type in {MediaType.IMAGE, MediaType.VIDEO} and self._address_reader is not None:
            embedded = self._address_reader(stored_path)
            # 地址冲突不再删文件/报错：合法资产照常入库，两个候选各自留证据，详情页待裁决。
            if not source_metadata.precise_address and embedded.precise_address:
                source_metadata = replace(source_metadata, precise_address=embedded.precise_address,
                                          address_source=embedded.address_source,
                                          address_source_sha256=embedded.address_source_sha256)
        asset = Asset(
            id=asset_id,
            scope_id=request.scope_id,
            file_name=request.file_name,
            media_type=media_type,
            path=str(stored_path),
            mime_type=mime_type,
            size_bytes=source_size,
            status=AssetStatus.QUEUED if request.defer_processing else AssetStatus.PROCESSED,
            content_sha256=content_sha256,
            captured_at=captured_at,
            capture_time=provenance,
            captured_location=gps,
            created_at=now,
            updated_at=now,
            external_source_id=request.external_source_id,
            source_metadata=source_metadata,
        )
        if media_type is MediaType.TEXT:
            try:
                registered, created = self._assets.get_or_add_text_source(asset)
            except Exception:
                self._storage.delete_assets((), (asset.path,))
                raise
            if not created:
                if registered.path != asset.path:
                    self._storage.delete_assets((), (asset.path,))
                return self._deduplicate(registered, request, content_sha256)
        else:
            self._assets.add(asset)
            self._record_asset_source_evidence(
                asset,
                details=details,
                provided=request.source_metadata,
                embedded=embedded,
            )

        # 探测结果落库**必须在资产行之后**：它写的是 ``assets.metadata_json``。
        if video_probe is not None and self._video_repository is not None:
            self._video_repository.save_probe(asset.id, video_probe)
        if audio_probe is not None and self._audio_repository is not None:
            self._audio_repository.save_probe(asset.id, audio_probe)

        return StagedImport(
            asset=asset,
            media_type=media_type,
            video_probe=video_probe,
            audio_probe=audio_probe,
            video_started=video_started,
        )

    @staticmethod
    def _text_source_time(request: ImportRequest, media_type: MediaType) -> datetime | None:
        source_id, timestamp = request.external_source_id, request.source_timestamp
        if media_type is not MediaType.TEXT and (source_id is not None or timestamp is not None):
            raise InvalidTextSource("来源身份和时间仅用于文本资料")
        if source_id is not None and (not source_id.strip() or len(source_id) > 200 or "\x00" in source_id):
            raise InvalidTextSource("external_source_id 必须是 1–200 个字符的非空来源 ID")
        if timestamp is None:
            return None
        try:
            if len(timestamp) <= 10:
                raise ValueError
            return datetime.fromisoformat(timestamp)
        except ValueError as error:
            raise InvalidTextSource("source_timestamp 必须是 ISO 8601 日期时间") from error

    def _deduplicate(
        self, asset: Asset, request: ImportRequest, content_sha256: str
    ) -> StagedImport | ImportResult:
        if request.external_source_id is not None and asset.content_sha256 != content_sha256:
            raise TextSourceConflict("同一范围内的 external_source_id 已对应不同的正文")
        if (
            request.external_source_id is not None or request.source_timestamp is not None
        ) and asset.capture_time.raw != (request.source_timestamp or ""):
            raise TextSourceConflict("重复导入的文本资料与已有来源时间不一致")
        if asset.media_type is MediaType.TEXT and asset.source_metadata != request.source_metadata:
            raise TextSourceConflict("来源元数据已变化，请显式使用新版本的 external_source_id")
        if asset.media_type is MediaType.TEXT and not request.defer_processing:
            # 原件登记后若曾中断，重放用同一资产和观察补齐索引。
            return StagedImport(asset=asset, media_type=asset.media_type, deduplicated=True)
        return ImportResult(
            asset_id=asset.id,
            observation_id=None,
            media_type=asset.media_type,
            status=asset.status,
            deduplicated=True,
            # 资产导入阶段不应偷偷执行向量/地点流水线。旧入口仍保留原有的幂等补建。
            indexed=False if request.defer_processing else self._reindex_visual(asset),
            placed=False if request.defer_processing else self._index_place(asset),
        )

    @import_task
    def finish(self, staged: StagedImport, prepared: PreparedImage) -> ImportResult:
        """后半段（**串行、且必须按整册的扫描顺序**）：图片流水线 → 抽帧 → 汇总。

        写库与全部顺序约束都在这里（``commit_image`` 的 docstring 列了每一条）。
        ``prepared`` 是 ``prepare_image(staged.asset)`` 的结果，可以来自别的线程——
        它只带推理产物，不带任何需要先落库的 id。
        """
        total_started = time.perf_counter()
        asset = staged.asset
        commit_started = time.perf_counter()
        with stage_span("source_memory_commit", asset.id):
            processed = self.commit_image(asset, prepared)
        memory_commit_seconds = time.perf_counter() - commit_started
        commit_finished = time.perf_counter()
        # 场景抽取排在图片流水线**之后**：它自己会再建一批资产与观察（关键帧），
        # 先跑会把派生物的数混进「这次导入」的结果里。
        if asset.media_type is MediaType.VIDEO:
            with stage_span("video_total", asset.id):
                video_scenes = self._extract_video_scenes(asset)
        else:
            video_scenes = self._extract_video_scenes(asset)
        if (
            staged.media_type is MediaType.VIDEO
            and video_scenes.timings
            and self._video_repository is not None
        ):
            self._video_repository.save_processing_timings(asset.id, video_scenes.timings)

        # 整个视频阶段的秒数落库**排在场景抽取之后**：1.0 的 ``video_processing_seconds``
        # 覆盖的是「探测 → 图片流水线 → 抽帧建场景」整段（``processor.py:205/420``），
        # 而场景抽取是最后一步，所以只能等它跑完再写。**探测失败也写**——那一段确实跑过了。
        if (
            staged.video_probe is not None
            and self._video_repository is not None
            and staged.video_started is not None
        ):
            self._video_repository.save_processing_seconds(
                asset.id, round((self._clock() - staged.video_started).total_seconds(), 3)
            )

        return ImportResult(
            asset_id=asset.id,
            observation_id=processed.observation_id,
            media_type=staged.media_type,
            status=asset.status,
            deduplicated=staged.deduplicated,
            indexed=processed.indexed,
            placed=processed.placed,
            event_id=processed.event_id,
            lexical_terms=processed.lexical_terms,
            entity_ids=processed.entity_ids,
            fact_ids=processed.fact_ids,
            faces=processed.faces,
            text_rows=processed.text_rows,
            video_probed=staged.video_probe is not None and staged.video_probe.metadata is not None,
            video_scenes=video_scenes.scene_count,
            video_scene_error=(
                video_scenes.reason
                if staged.media_type is MediaType.VIDEO and video_scenes.reason not in {"", "not_a_video"}
                else ""
            ),
            audio_probed=staged.audio_probe is not None and staged.audio_probe.metadata is not None,
            timings={
                "source_memory_prepare": round(prepared.inference_seconds, 3),
                "source_memory_commit": round(memory_commit_seconds, 3),
                **{f"video_{key}": value for key, value in video_scenes.timings.items()},
                "total": round(time.perf_counter() - total_started, 3),
            },
            timing_spans={
                "source_memory_commit": (commit_started, commit_finished),
                **{f"video_{key}": value for key, value in video_scenes.timing_spans.items()},
            },
        )

    @import_task
    def resume(self, asset: Asset) -> StagedImport:
        """把已由“仅导入资产”阶段登记的源资产恢复成可处理账本。

        这里只读取 stage 已保存的视频 probe，不重复 ffprobe/转码；因此显式流水线的
        关键帧、记忆构建阶段不会把资产导入耗时再算一遍。
        """
        if self._verify_scope_embedding:
            self._verify_scope_embedding(asset.scope_id)
        video_probe = (
            self._video_repository.probe(asset.id)
            if asset.media_type is MediaType.VIDEO and self._video_repository is not None
            else None
        )
        return StagedImport(
            asset=asset,
            media_type=asset.media_type,
            video_probe=video_probe,
            video_started=self._clock() if video_probe is not None else None,
        )

    @import_task
    def prepare_image(self, asset: Asset) -> PreparedImage:
        """跑完这张图需要的**全部模型推理**，**不碰任何仓储**。

        与 ``commit_image`` 的分界就是「写不写库」：这一段能离开串行侧，那一段不能。
        每一路推理各自的媒体类型闸门与早退结论由它自己的 ``prepare`` 负责
        （``IndexAssetVisual`` / ``ObserveAsset`` / ``EnrollFaces``），这里只把没接线
        的协作者留成 ``None``——「协作者没接」与「算出来是空」必须分得开。
        """
        if asset.media_type is MediaType.TEXT:
            semantics = self._observer.prepare(asset) if self._observer is not None else None
            return PreparedImage(semantics=semantics)
        if asset.media_type is MediaType.VIDEO:
            # 真正的媒体类型闸门：源视频只登记/复用观察桥，绝不把原视频文件交给
            # 图片人脸检测器、视觉索引或事件归并。关键帧是 IMAGE，不受此闸门影响。
            return PreparedImage()
        started = time.perf_counter()
        faces = self._face_enroller.prepare(asset.path) if self._face_enroller is not None else None
        semantics = None
        if self._observer is not None:
            prepare_with_faces = getattr(self._observer, "prepare_with_faces", None)
            if callable(prepare_with_faces):
                semantics = prepare_with_faces(asset, faces.detections if faces else None)
            else:
                semantics = self._observer.prepare(asset)
        prepared = PreparedImage(
            visual=self._visual_indexer.prepare(asset) if self._visual_indexer is not None else None,
            semantics=semantics,
            faces=faces,
        )
        return PreparedImage(
            visual=prepared.visual,
            semantics=prepared.semantics,
            faces=prepared.faces,
            inference_seconds=round(time.perf_counter() - started, 3),
        )

    def commit_image(
        self, asset: Asset, prepared: PreparedImage, *, forced_event_id: str | None = None
    ) -> ProcessedAsset:
        """把 ``prepare_image`` 的结果按**既有顺序**写进库，返回各步的结果。

        顺序是硬约束，逐条理由在模块注释里：地点 → 视觉向量 → 观察 → 语义富集 →
        人脸登记 → 事件归属 → 文本向量 → 实体 → 事实 → 词法投影。

        **这一段必须串行、且按整册的扫描顺序调用。** ``_assign_event`` 读的是同 scope
        的全部活动事件与它们的向量 / 提及，其中包含同批前几张照片刚写进去的那些；
        打乱顺序会改变「折进哪个事件」的结果，而它**不报错**。
        """
        if asset.media_type is MediaType.TEXT:
            return self._commit_text(asset, prepared)
        if asset.media_type is MediaType.VIDEO:
            # 源视频：只落一条观察供派生索引桥使用；不跑人脸、普通图片归并或图片文档发布。
            # 视频内容以原生 video/group JSON 为准（见 build_video_memory）。
            observation = self._import_observation(asset)
            return ProcessedAsset(observation_id=observation.id)

        placed = self._index_place(asset)
        indexed = self._index_visual(asset, prepared)
        observation = self._import_observation(asset)
        observation = self._observe(asset, observation, prepared) or observation
        enrollments = self._enroll_faces(asset, observation, prepared)
        self._bind_face_descriptions(observation, prepared, enrollments)
        event_id = self._assign_event(observation, forced_event_id)
        if event_id and self._event_document_publisher is not None:
            try:
                self._event_document_publisher(event_id)
            except Exception as error:  # noqa: BLE001 - 文档发布失败不阻断图片详情
                log.warning("事件文档发布失败（event=%s）: %s", event_id, error)
        # 文本向量**必须在事件归并之后**：1.0 ``pipeline.py:324`` 的注释
        # 「Update the same vector with its final event link after selection」。
        # 写在前面则 event_id 恒为空，而那条 metadata 只在召回时用得到——
        # 错了不报错，只是事件维度的扩展永远失效。
        text_rows = self._index_text(observation, event_id)
        entity_ids = self._extract_entities(observation, event_id)
        fact_ids = self._maintain_facts(observation)
        lexical_terms = self._project_lexical(observation)

        return ProcessedAsset(
            observation_id=observation.id,
            indexed=indexed,
            placed=placed,
            event_id=event_id,
            lexical_terms=lexical_terms,
            entity_ids=entity_ids,
            fact_ids=fact_ids,
            faces=len(enrollments),
            text_rows=text_rows,
        )

    def process_group_frame(
        self, asset: Asset, event_id: str, semantics: ObservationSemantics | None
    ) -> ProcessedAsset:
        """Index frame evidence, using the group observation on its representative frame."""
        prepared = self.prepare_image(asset)
        if semantics is not None:
            place = prepared.semantics.place if prepared.semantics is not None else ""
            prepared = replace(prepared, semantics=replace(semantics, place=place))
        return self.commit_image(asset, prepared, forced_event_id=event_id)

    def index_video_memory(self, asset: Asset, memory: dict[str, object]) -> int:
        """Refresh the existing source observation and its search projections.

        返回文本向量实际写入的行数；0 表示嵌入文本没变或没有文本输入，调用方据此
        记账而不是把「复用」记成一次模型调用。
        """
        observation = self._import_observation(asset)
        tags, entities = memory.get("tags"), memory.get("entities")
        objects = tuple(
            dict.fromkeys(
                str(item) for field in (tags, entities) if isinstance(field, list) for item in field
            )
        )
        observation = self._observations.enrich(
            observation.id,
            semantics=ObservationSemantics(
                caption=str(memory["caption"]),
                ocr_text=str(memory["ocr_text"]),
                objects=objects,
                place=observation.place,
                confidence=0.8 if memory["caption"] else 0.0,
            ),
        )
        rows = self._index_text(observation, None)
        self._project_lexical(observation)
        return rows

    def _import_observation(self, asset: Asset, *, source_text: str = "") -> Observation:
        # 重放复用最早的观察，避免重复创建向量、词项和事件归属。
        observations = self._observations.list_by_asset(asset.id)
        if observations:
            return min(observations, key=lambda item: (item.created_at, item.id))
        now = self._clock()
        is_text = asset.media_type is MediaType.TEXT
        observation = Observation(
            id=f"obs_text_{asset.id}" if is_text else _new_id("obs"),
            scope_id=asset.scope_id,
            asset_id=asset.id,
            source_type=TEXT_IMPORT_SOURCE if is_text else "import",
            captured_at=asset.captured_at,
            confidence=1.0 if source_text else 0.0,
            created_at=now,
            updated_at=now,
            source_text=source_text,
            caption="\n".join(
                part for part in (asset.source_metadata.title, asset.source_metadata.summary) if part
            )
            if is_text
            else "",
            # provided 地址不再覆盖视觉场景；它由 source_metadata/asset_places 单独承载。
            place="",
        )
        self._observations.add(observation)
        return observation

    def _commit_text(self, asset: Asset, prepared: PreparedImage) -> ProcessedAsset:
        source_text = prepared.semantics.source_text if prepared.semantics is not None else ""
        observation = self._import_observation(asset, source_text=source_text)
        if source_text and not observation.source_text:
            # 上游曾接收过文本文件但没有索引正文，重传时补上原文。
            observation = self._observe(asset, observation, prepared) or observation
        if not observation.source_text:
            return ProcessedAsset(observation_id=observation.id)

        lexical_terms = self._project_lexical(observation)
        text_rows = self._index_text(observation, None)
        return ProcessedAsset(
            observation_id=observation.id,
            indexed=bool(lexical_terms or text_rows),
            lexical_terms=lexical_terms,
            text_rows=text_rows,
        )

    def process_image(self, asset: Asset, *, forced_event_id: str | None = None) -> ProcessedAsset:
        """把一张**已经落库的图片资产**走完整条图片流水线：准备 + 提交。

        **为什么是公开方法。** 视频派生的关键帧走的就是这一条（S8b T513，对应 1.0
        ``video/processor.py:188`` 的 ``pipeline.process(keyframe_id, ...)``），所以它
        不能埋在 ``execute`` 里——那一半要负责去重、落盘、探测，关键帧三样都不需要。
        不另写一遍的理由是下面每一步的顺序都是硬约束（见模块注释里的顺序表）：
        两处各写一遍迟早有一处漏一步，而漏掉的那一步**不报错**，只是算错。

        单张上传与关键帧**各只有一张图**，没有可并行的一批，所以它们走这条一条龙的
        路（与拆分前逐字一致）；整册导入（``ImportAlbum``）分开调两半——把
        ``prepare_image`` 放进线程池，``commit_image`` 留在主线程按序执行。

        ``forced_event_id`` 不为空时**跳过事件候选打分**，把这条观察直接挂到那条事件上
        （1.0 ``pipeline.py:333`` 的 ``attach_observation_to_event``）。关键帧属于它那一
        秒的源片场景，让 6 小时窗去替它挑事件会把它折进某张同时段的照片——那是错的，
        而且不报错。
        """
        return self.commit_image(asset, self.prepare_image(asset), forced_event_id=forced_event_id)

    def _extract_video_scenes(self, asset: Asset) -> VideoSceneExtraction:
        """导入一个视频之后建场景（S8b T512），返回建起来的场景数。

        **不阻断导入**：与 ``_probe_video`` 同一条口径（探测/转码失败都只记下来）。
        差别是这里只留一条日志——把失败原因落到资产上要再开一个 ``metadata_json`` 键，
        本切片不做（登记在 ``s8-deviations.md`` §4）。协作链没接时静默跳过，与其余
        可选协作者同形。
        """
        if asset.media_type is not MediaType.VIDEO or self._video_scene_extractor is None:
            return VideoSceneExtraction(reason="not_a_video")
        try:
            result = self._video_scene_extractor(asset.id)
            # 保留既有可插拔接口：历史/第三方协作者只返回场景数，新协作者才返回细分耗时。
            return (
                result
                if isinstance(result, VideoSceneExtraction)
                else VideoSceneExtraction(scene_count=int(result))
            )
        except Exception as error:  # noqa: BLE001 —— 场景是增强，不该让整次导入 500
            log.warning("视频场景抽取失败 asset=%s: %s", asset.id, error)
            return VideoSceneExtraction(reason=f"{type(error).__name__}: {error}")

    def _probe_video(self, asset_id: str, path: Path) -> VideoProbe:
        """一次视频探测：ffprobe 元数据 + 必要时转码预览。

        与 ``PillowMetadataReader.read`` 同一条既有口径——**失败不阻断导入**：
        EXIF 读不出来降级成 ``(None, None, None)``，这里降级成「元数据为空 + 一条原因」。
        两者都只是记下来，资产照收；区别是这里**必须**把原因留在资产上，
        因为元数据本身就是这一路要交付的东西，没有它「收下了但什么都没发生」。
        """
        assert self._video_metadata is not None
        probe_error = ""
        metadata = None
        try:
            metadata = self._video_metadata.read(path)
        except Exception as error:  # noqa: BLE001 —— 坏文件不阻断导入，见 docstring
            probe_error = f"{type(error).__name__}: {error}"
            log.warning("视频元数据读取失败 asset=%s: %s", asset_id, probe_error)

        preview_path = ""
        preview_error = ""
        # 探测失败就不转码：连编码都不知道，转出来也没有判据说它该不该转。
        if metadata is not None and self._video_transcoder is not None:
            try:
                target = self._video_transcoder.browser_preview(asset_id, path, metadata.codec)
                preview_path = str(target) if target is not None else ""
            except Exception as error:  # noqa: BLE001 —— 预览是增强，回落原片（1.0 亦然）
                preview_error = f"{type(error).__name__}: {error}"
                log.warning("浏览器预览转码失败 asset=%s: %s", asset_id, preview_error)

        return VideoProbe(
            metadata=metadata,
            browser_preview_path=preview_path,
            browser_preview_error=preview_error,
            probe_error=probe_error,
        )

    def _probe_audio(self, asset_id: str, path: Path) -> AudioProbe:
        """一次音频探测：ffprobe 元数据。**没有转码那一步**——音频不转码。

        与 ``_probe_video`` / ``PillowMetadataReader.read`` 同一条既有口径：
        **失败不阻断导入**（EXIF 读不出来降级成 ``(None, None, None)``，这里降级成
        「元数据为空 + 一条原因」）。区别是这里**必须**把原因留在资产上：元数据本身就是
        这一路要交付的东西，没有它「收下了但什么都没发生」。
        """
        assert self._audio_metadata is not None
        try:
            return AudioProbe(metadata=self._audio_metadata.read(path))
        except Exception as error:  # noqa: BLE001 —— 坏文件不阻断导入，见 docstring
            probe_error = f"{type(error).__name__}: {error}"
            log.warning("音频元数据读取失败 asset=%s: %s", asset_id, probe_error)
            return AudioProbe(probe_error=probe_error)

    def _extract_entities(self, observation: Observation, event_id: str | None) -> tuple[str, ...]:
        """非人物实体抽取（S6 T127）。协作者缺失就静默跳过——与其余可选协作者同形。

        **排在事件判定之后**，与 1.0 ``pipeline.py:336`` 的位置一致：抽出来的地点/物件/
        时间要挂到那个事件上，事件还没定就挂不上去。
        """
        if self._entity_extractor is None:
            return ()
        return self._entity_extractor(observation, event_id or "")

    # ---- 可选协作者 ------------------------------------------------------------

    def _ensure_space(self, scope_id: str) -> None:
        """保证这个 scope 在 ``memory_spaces`` 里有一行。1.0 ``db.py:1462``。

        不传协作者就静默跳过——与其余可选协作者同一个形状。代价写在模块注释里：
        那条路径上人物页仍然是空的，用例把这两种情形分开钉住。
        """
        if self._spaces is None:
            return
        self._spaces.ensure(scope_id, scope_id)

    def _reindex_visual(self, asset: Asset) -> bool:
        """去重路径专用：整段跑一遍（``index`` = prepare + commit）。

        去重命中时只重跑幂等的那几步（视觉向量 + 地点），而且**只有一张图**，
        没有可并行的一批，所以这里不需要拆两半——直接走复合的那一个方法。
        """
        if self._visual_indexer is None:
            return False
        return self._visual_indexer.index(asset).indexed

    def _index_visual(self, asset: Asset, prepared: PreparedImage) -> bool:
        """写视觉向量。**必须排在事件归属之前**——归属要读它（模块注释第 1 条）。"""
        if self._visual_indexer is None or prepared.visual is None:
            return False
        return self._visual_indexer.commit(asset, prepared.visual).indexed

    def _index_text(self, observation: Observation, event_id: str | None) -> int:
        """写文本向量，返回写了几行。与 ``_index_visual`` / ``_index_place`` 同形：
        协作者缺失就静默跳过，成败在用例内部判定。

        失败原因（空文本 / 模型不可用 / 维度不符）**不在这里分流**——
        与上面两个索引器同一个缺口：``ImportResult`` 只有 ``indexed`` / ``placed``
        两个布尔，分不出「没有文本能力」与「这段文本拼出来是空的」。
        那是要在 ``ImportResult`` 上开字段的事，本任务不动它。
        """
        if self._text_indexer is None:
            return 0
        return self._text_indexer(observation, event_id)

    def _index_place(self, asset: Asset) -> bool:
        if self._place_indexer is None:
            return False
        return self._place_indexer.index(asset)

    def _observe(self, asset: Asset, observation: Observation, prepared: PreparedImage) -> Observation | None:
        """写回语义。**必须排在事件归属之前**——归属的锚点读 place/event_type/objects。"""
        if self._observer is None:
            return None
        return self._observer.commit(observation, prepared.semantics)

    def _enroll_faces(
        self, asset: Asset, observation: Observation, prepared: PreparedImage
    ) -> tuple[FaceEnrollmentResult, ...]:
        """登记这张图里检出的每一张脸。**必须排在事件归并之前**，理由见模块注释第 4 条。

        **匹配与建簇都在这一段**，不只是检测：它们读同 scope 的候选簇，而那些簇是
        同批前一张照片刚写进去的。能挪到并行侧的只有 ``prepare`` 里那一次 ``detect``。
        """
        if self._face_enroller is None or prepared.faces is None:
            return ()
        if self._face_manifest is not None and self._face_manifest(asset.id):
            # 已登记过：重放不重复建实例与提及。
            return ()
        detailed = getattr(self._face_enroller, "commit_details", None)
        if callable(detailed):
            return tuple(detailed(asset.id, observation.id, prepared.faces))
        self._face_enroller.commit(asset.id, observation.id, prepared.faces)
        return ()

    @staticmethod
    def _value_hash(value: object) -> str:
        payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def _record_asset_source_evidence(
        self,
        asset: Asset,
        *,
        details: MediaDetails,
        provided: SourceMetadata,
        embedded: SourceMetadata,
    ) -> None:
        """时/地候选各自留证据；冲突不阻断导入，也不在这里强选。

        ID 是确定性的，重试导入时按现有 owner 证据跳过，避免同一资产堆重复行。
        """
        if self._evidence_repository is None:
            return
        rows: list[MemoryEvidence] = []
        provenance = asset.capture_time
        if asset.captured_at is not None or provenance.raw.strip():
            value: dict[str, object] = {
                "captured_at": asset.captured_at.isoformat() if asset.captured_at else None,
                "raw": provenance.raw,
                "precision": provenance.precision,
                "timezone": provenance.timezone,
                "timezone_state": provenance.status,
                "timezone_source": provenance.timezone_source,
                "source": provenance.source,
                "exif": dict(details.exif),
            }
            rows.append(
                MemoryEvidence(
                    id=f"ev_time_{asset.id}",
                    scope_id=asset.scope_id,
                    owner_kind="asset",
                    owner_id=asset.id,
                    field_path="asset.capture_time",
                    role="capture_time",
                    value=value,
                    value_hash=self._value_hash(value),
                    source_kind="metadata",
                    source_modality="file",
                    source_channel=provenance.source,
                    status="effective",
                )
            )
        if asset.captured_location is not None:
            value = {
                "latitude": asset.captured_location.latitude,
                "longitude": asset.captured_location.longitude,
                "precision": "gps",
            }
            rows.append(
                MemoryEvidence(
                    id=f"ev_gps_{asset.id}",
                    scope_id=asset.scope_id,
                    owner_kind="asset",
                    owner_id=asset.id,
                    field_path="asset.place.coordinates",
                    role="coordinates",
                    value=value,
                    value_hash=self._value_hash(value),
                    source_kind="gps",
                    source_modality="file",
                    source_channel="exif_gps",
                )
            )
        conflict = bool(
            provided.precise_address.strip()
            and embedded.precise_address.strip()
            and provided.precise_address.strip() != embedded.precise_address.strip()
        )
        for kind, address, source in (
            ("provided", provided, "import_manifest"),
            ("embedded", embedded, "file_metadata"),
        ):
            if not address.precise_address.strip():
                continue
            value = {
                "address": address.precise_address.strip(),
                "precision": "address",
                "source": address.address_source,
            }
            rows.append(
                MemoryEvidence(
                    id=f"ev_addr_{kind}_{asset.id}",
                    scope_id=asset.scope_id,
                    owner_kind="asset",
                    owner_id=asset.id,
                    field_path="asset.place.address",
                    role="address",
                    value=value,
                    value_hash=self._value_hash(value),
                    source_kind=kind,
                    source_modality="file",
                    source_channel=source,
                    status="conflict" if kind == "embedded" and conflict else "effective",
                )
            )
        existing = {
            item.id
            for item in self._evidence_repository.list_for_owner(
                scope_id=asset.scope_id,
                owner_kind="asset",
                owner_id=asset.id,
            )
        }
        for row in rows:
            if row.id not in existing:
                self._evidence_repository.add(row)

    def _bind_face_descriptions(
        self,
        observation: Observation,
        prepared: PreparedImage,
        enrollments: tuple[FaceEnrollmentResult, ...],
    ) -> None:
        """把编号图里的 P 标签描述绑定到 face_instance；未归簇写 local evidence。"""
        semantics = prepared.semantics
        if semantics is None or not semantics.faces or not enrollments:
            return
        for face in semantics.faces:
            ref = face.detection_ref
            if ref is None or ref < 0 or ref >= len(enrollments):
                continue
            enrollment = enrollments[ref]
            entity_id = ""
            if enrollment.cluster_id and self._face_repository is not None:
                cluster = self._face_repository.get_cluster(enrollment.cluster_id)
                entity_id = (cluster.entity_id or "") if cluster is not None else ""
            if entity_id and self._appearance_repository is not None:
                try:
                    self._appearance_repository.record_description(
                        person_id=entity_id,
                        face_instance_id=enrollment.instance_id,
                        description=face.description,
                        source_build_id=observation.active_build_id,
                        input_kind="numbered_full_image",
                        source_revision=observation.revision,
                        model_name="vlm_face_description",
                    )
                    continue
                except ValueError:
                    log.warning(
                        "脸级描述归属校验失败，写入 local evidence: face=%s person=%s",
                        enrollment.instance_id,
                        entity_id,
                    )
            if self._evidence_repository is not None:
                self._evidence_repository.add(
                    MemoryEvidence(
                        id="",
                        scope_id=observation.scope_id,
                        owner_kind="face_instance",
                        owner_id=enrollment.instance_id,
                        field_path="face.description",
                        role="single_image_face",
                        value={"label": face.label, "description": face.description},
                        value_hash=hashlib.sha256(face.description.encode()).hexdigest()[:16],
                        source_kind="model",
                        source_modality="image",
                        source_channel="vlm_face_description",
                        locator={"label": face.label, "detection_ref": ref},
                        observation_revision=observation.revision,
                        build_id=observation.active_build_id,
                        status="effective",
                    )
                )
        if self._occurrence_index is not None:
            for enrollment in enrollments:
                self._occurrence_index.refresh(enrollment.instance_id)

    def _assign_event(self, observation: Observation, forced_event_id: str | None) -> str | None:
        if forced_event_id is not None:
            # 1.0 ``db.py:2371`` 的 ``attach_observation_to_event``：插入 event_observations，
            # 不做候选打分。``event_attacher`` 缺失是装配错误（调用方给了 forced_event_id
            # 却没接这条路），所以抛出来而不是静默退回候选打分——后者会把关键帧塞进一个
            # 不相干的事件，而且看起来一切正常。
            if self._event_attacher is None:
                raise RuntimeError("forced_event_id 需要 event_attacher 协作者")
            self._event_attacher(forced_event_id, observation)
            return forced_event_id
        if self._observation_event is not None:
            existing = self._observation_event(observation.id)
            if existing is not None:
                return existing
        if self._event_assigner is None:
            return None
        return self._event_assigner(observation)

    def _maintain_facts(self, observation: Observation) -> tuple[str, ...]:
        if self._fact_maintainer is None:
            return ()
        return self._fact_maintainer(observation)

    def _project_lexical(self, observation: Observation) -> int:
        if self._lexical_index is None:
            return 0
        return self._lexical_index.refresh_from_observation(observation)
