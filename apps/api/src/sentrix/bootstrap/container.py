"""The single wiring point.

Nothing else in the codebase constructs an adapter.  Domain and application code
receive ports; only this module knows which concrete class implements them.

字段一律按 **domain 端口** 声明。写在类型上的端口才是可替换性的凭证：只写在
``build()`` 里的替换能力，调用方看不见，于是很容易顺手用上协议之外的方法。
这条不变量由 ``apps/api/tests/unit/test_container_wiring.py`` 钉住。
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sentrix.infrastructure.assistant.turn_executor import TurnExecutor

from sentrix.application.identity.person_directory import EntityPersonDirectory
from sentrix.application.media.track_pipeline import TrackPipeline
from sentrix.application.memory_api import AssetAccessAPI, MemoryQueryAPI
from sentrix.bootstrap.model_roles import ModelProfile, load_model_profile
from sentrix.config import Settings
from sentrix.domain.assistant.ports import (
    ChatModel,
    ConversationRepository,
    GenerationHealthProbe,
    PersonDirectory,
    ResultSetRepository,
    SpeechRecognizer,
    TurnEventBroker,
    TurnRepository,
)
from sentrix.domain.identity.ports import (
    AppearanceRepository,
    EntityRepository,
    FaceDetector,
    FaceRepository,
    FamilyGraphRepository,
    MomentRepository,
    PersonAppearanceJobRepository,
    PersonCropRenderer,
    PersonMergeRepository,
    PersonMergeSuggestionRepository,
    PersonOccurrenceIndex,
    PersonPreviewRenderer,
    PersonVision,
    PortraitRepository,
    RelationshipRepository,
    SemanticRepository,
)
from sentrix.domain.media.import_jobs import ImportJobRepository
from sentrix.domain.media.ports import (
    AssetRepository,
    AudioMetadataReader,
    AudioRepository,
    AudioTranscriber,
    CaptureTimeResolver,
    DetailedMetadataReader,
    MediaDeletionRepository,
    MediaStorage,
    MediaVlmObserver,
    MemoryBuildRepository,
    MemoryBuildTaskRepository,
    MemoryEvidenceRepository,
    MemoryExportRepository,
    MemoryExportWriter,
    MetadataReader,
    ObservationRepository,
    OperationControl,
    PhotoInspector,
    PreviewEncoder,
    VideoKeyframeExtractor,
    VideoMetadataReader,
    VideoRepository,
    VideoScenePlanner,
    VideoTranscoder,
)
from sentrix.domain.media.progress import ImportProgressStore
from sentrix.domain.memories.ports import (
    CausalJudge,
    EventDocumentRepository,
    EventParticipantRepository,
    EventRepository,
    FactRepository,
    MemoryCorrectionRepository,
    MemoryGraphRepository,
)
from sentrix.domain.memories.rotation import RotationRepository
from sentrix.domain.places.aliases import PlaceAliases
from sentrix.domain.places.ports import AssetPlaceRepository, PlaceResolver
from sentrix.domain.retrieval.ports import (
    EmbeddingHealthProbe,
    LexicalIndex,
    LexicalSearch,
    Reranker,
    StructuredQueryRepository,
    TextEmbedder,
    VectorIndex,
    VectorRepository,
    VisualEmbedder,
    VisualEvidenceUtility,
)
from sentrix.domain.spaces.ports import SpaceRepository
from sentrix.infrastructure.assistant.chat_client import (
    MAX_ANSWER_TOKENS,
    REASONING_CONTEXT_TOKENS,
    ModelBudget,
    OpenAIChatModel,
)
from sentrix.infrastructure.assistant.events import InProcessTurnEventBroker
from sentrix.infrastructure.assistant.model_endpoint import (
    FixedModelName,
    ServedModel,
    probe_context_tokens,
)
from sentrix.infrastructure.build import read_build_revision
from sentrix.infrastructure.media.audio_metadata import FfprobeAudioMetadataReader
from sentrix.infrastructure.media.audio_transcription import QwenAudioTranscriber
from sentrix.infrastructure.media.capture_time import ResolveCaptureTime
from sentrix.infrastructure.media.export_writer import FileSystemMemoryExportWriter
from sentrix.infrastructure.media.image_io import PillowPreviewEncoder
from sentrix.infrastructure.media.import_progress import InProcessImportProgressStore
from sentrix.infrastructure.media.metadata import PillowMetadataReader
from sentrix.infrastructure.media.operations import InProcessOperationControl
from sentrix.infrastructure.media.person_vision import (
    PillowPersonCropRenderer,
    PillowPersonPreviewRenderer,
)
from sentrix.infrastructure.media.person_vision_model import OpenAIPersonVision
from sentrix.infrastructure.media.photo_inspector import OpenAIPhotoInspector
from sentrix.infrastructure.media.storage import FileSystemMediaStorage
from sentrix.infrastructure.media.video_keyframes import FfmpegVideoKeyframeExtractor
from sentrix.infrastructure.media.video_metadata import FfprobeVideoMetadataReader
from sentrix.infrastructure.media.video_transcode import FfmpegVideoTranscoder
from sentrix.infrastructure.media.vlm_observer import IMAGE_MAX_SIDE, OpenAIVlmObserver
from sentrix.infrastructure.memories.causal_judge import OpenAICausalJudge
from sentrix.infrastructure.models.face_adapter import FaceAdapter
from sentrix.infrastructure.models.face_detector import RetinaFaceTiledDetector
from sentrix.infrastructure.models.generation_health import ModelGenerationHealth
from sentrix.infrastructure.models.legacy import (
    BgeSidecarEmbedder,
    ChineseClipSidecarEmbedder,
    LegacyEmbeddingHealthProbe,
)
from sentrix.infrastructure.models.reranker import BgeSidecarReranker, QwenVLSidecarReranker
from sentrix.infrastructure.models.speech_http import HttpSpeechRecognizer
from sentrix.infrastructure.models.visual_utility import OpenAIVisualEvidenceUtility
from sentrix.infrastructure.models.wemm import WeMMSidecarEmbedder
from sentrix.infrastructure.persistence.database import Database
from sentrix.infrastructure.persistence.pipeline_receipts import SqlitePipelineReceipts
from sentrix.infrastructure.persistence.repositories.appearance import SqliteAppearanceRepository
from sentrix.infrastructure.persistence.repositories.appearance_jobs import SqlitePersonAppearanceJobs
from sentrix.infrastructure.persistence.repositories.asset_places import SqliteAssetPlaceRepository
from sentrix.infrastructure.persistence.repositories.assets import (
    SqliteAssetRepository,
    SqliteObservationRepository,
)
from sentrix.infrastructure.persistence.repositories.audio import SqliteAudioRepository
from sentrix.infrastructure.persistence.repositories.conversations import (
    SqliteConversationRepository,
)
from sentrix.infrastructure.persistence.repositories.corrections import SqliteMemoryCorrections
from sentrix.infrastructure.persistence.repositories.entities import SqliteEntityRepository
from sentrix.infrastructure.persistence.repositories.event_documents import (
    SqliteEventDocumentRepository,
)
from sentrix.infrastructure.persistence.repositories.events import SqliteEventRepository
from sentrix.infrastructure.persistence.repositories.faces import SqliteFaceRepository
from sentrix.infrastructure.persistence.repositories.facts import SqliteFactRepository
from sentrix.infrastructure.persistence.repositories.family import SqliteFamilyGraphRepository
from sentrix.infrastructure.persistence.repositories.import_jobs import SqliteImportJobRepository
from sentrix.infrastructure.persistence.repositories.media_deletion import SqliteMediaDeletionRepository
from sentrix.infrastructure.persistence.repositories.memory_builds import (
    SqliteMemoryBuildRepository,
    SqliteMemoryBuildTaskRepository,
)
from sentrix.infrastructure.persistence.repositories.memory_evidence import (
    SqliteMemoryEvidenceRepository,
)
from sentrix.infrastructure.persistence.repositories.memory_exports import (
    SqliteMemoryExportRepository,
)
from sentrix.infrastructure.persistence.repositories.memory_graph import SqliteMemoryGraphRepository
from sentrix.infrastructure.persistence.repositories.memory_rotation import SqliteRotationRepository
from sentrix.infrastructure.persistence.repositories.merge_suggestions import (
    SqlitePersonMergeSuggestionRepository,
)
from sentrix.infrastructure.persistence.repositories.moments import SqliteMomentRepository
from sentrix.infrastructure.persistence.repositories.occurrence_terms import (
    SqlitePersonOccurrenceIndex,
)
from sentrix.infrastructure.persistence.repositories.participants import (
    SqliteEventParticipantRepository,
)
from sentrix.infrastructure.persistence.repositories.person_merge import SqlitePersonMergeRepository
from sentrix.infrastructure.persistence.repositories.portraits import (
    SqlitePortraitRepository,
)
from sentrix.infrastructure.persistence.repositories.relationships import (
    SqliteRelationshipRepository,
)
from sentrix.infrastructure.persistence.repositories.result_sets import SqliteResultSetRepository
from sentrix.infrastructure.persistence.repositories.search_terms import SqliteLexicalIndex
from sentrix.infrastructure.persistence.repositories.semantic import (
    SqliteSemanticRepository,
)
from sentrix.infrastructure.persistence.repositories.spaces import SqliteSpaceRepository
from sentrix.infrastructure.persistence.repositories.structured import (
    SqliteStructuredQueryRepository,
)
from sentrix.infrastructure.persistence.repositories.text_vectors import SqliteTextVectorRepository
from sentrix.infrastructure.persistence.repositories.turns import SqliteTurnRepository
from sentrix.infrastructure.persistence.repositories.vectors import SqliteVectorRepository
from sentrix.infrastructure.persistence.repositories.video import SqliteVideoRepository
from sentrix.infrastructure.places.aliases import load_place_aliases
from sentrix.infrastructure.places.composite import OfflinePlaceResolver
from sentrix.infrastructure.places.geonames import GeoNamesNearestResolver
from sentrix.infrastructure.places.pygeocn import PyGeoCNAdminResolver
from sentrix.infrastructure.vector.qdrant_index import QdrantVectorIndex

log = logging.getLogger("sentrix.bootstrap.container")

MIGRATIONS_DIR = Path(__file__).resolve().parents[1] / "infrastructure" / "persistence" / "migrations"


class RecoveringEmbeddingHealth:
    """体验实例的嵌入健康投影：启动失败不锁死，后续按冷却时间自动重探。

    同一时刻只允许一个线程做真实 smoke_test；失败结果短期缓存，避免执行器每秒
    轮询时反复打侧车。成功后仍会按成功 TTL 复查，侧车之后再坏也能重新进入等待。
    """

    def __init__(
        self,
        wrapped: object,
        *,
        initially_available: bool,
        error: str,
        success_ttl_s: float = 30.0,
        failure_ttl_s: float = 5.0,
        clock=time.monotonic,
    ) -> None:
        self._wrapped = wrapped
        self._success_ttl_s = success_ttl_s
        self._failure_ttl_s = failure_ttl_s
        self._clock = clock
        self._lock = threading.Lock()
        self._available = initially_available
        self._error = "" if initially_available else error
        self._next_check = clock() + (success_ttl_s if initially_available else failure_ttl_s)

    def _refresh(self) -> None:
        with self._lock:
            now = self._clock()
            if now < self._next_check:
                return
            try:
                ok, error = self._wrapped.smoke_test()
            except Exception as exc:  # noqa: BLE001 - 探针失败只更新状态
                ok, error = False, f"{type(exc).__name__}: {exc}"
            self._available = ok
            self._error = "" if ok else (error or "embedding smoke test failed")
            self._next_check = now + (self._success_ttl_s if ok else self._failure_ttl_s)

    @property
    def available(self) -> bool:
        self._refresh()
        return self._available

    @property
    def load_error(self) -> str:
        return self._error

    def smoke_test(self) -> tuple[bool, str]:
        try:
            ok, error = self._wrapped.smoke_test()
        except Exception as exc:  # noqa: BLE001
            ok, error = False, f"{type(exc).__name__}: {exc}"
        now = self._clock()
        with self._lock:
            self._available = ok
            self._error = "" if ok else (error or "embedding smoke test failed")
            self._next_check = now + (self._success_ttl_s if ok else self._failure_ttl_s)
        return ok, self._error


@dataclass(frozen=True)
class Container:
    settings: Settings
    speech_recognizer: SpeechRecognizer

    # 例外：共享连接工厂，不是任何一个端口的实现（多个仓储共用同一个连接来源），
    # 且 database_healthy() 直接需要它。domain 里没有「数据库池」这个概念可依。
    database: Database

    spaces: SpaceRepository

    operation_control: OperationControl
    import_progress: ImportProgressStore
    pipeline_tracker: TrackPipeline
    asset_repository: AssetRepository
    observation_repository: ObservationRepository
    memory_builds: MemoryBuildRepository
    memory_evidence: MemoryEvidenceRepository
    memory_build_tasks: MemoryBuildTaskRepository
    memory_exports: MemoryExportRepository
    memory_export_writer: MemoryExportWriter
    media_storage: MediaStorage
    metadata_reader: MetadataReader
    detailed_metadata_reader: DetailedMetadataReader
    capture_time_resolver: CaptureTimeResolver
    preview_encoder: PreviewEncoder
    # 视频三件（S8a）：ffprobe 探测、浏览器预览转码、血缘仓储。三者都是端口声明——
    # 具体实现（子进程 / 子进程 / SQL）全在 infrastructure，见 pyproject 的两条 purity 契约。
    video_metadata_reader: VideoMetadataReader
    video_transcoder: VideoTranscoder
    # 关键帧抽取（S8b T511）：在给定的原片秒数上取一帧。切窗规则在 domain，解码在
    # 适配器里——子进程只能落 infrastructure（purity 契约）。
    video_keyframe_extractor: VideoKeyframeExtractor
    video_scene_planner: VideoScenePlanner | None
    video_repository: VideoRepository
    # 音频两件（S8c T521）：ffprobe 探测 + 探测结果落库。**没有转码器**——音频不转码
    # （用户裁决②），浏览器原生放 mp3/wav/m4a/aac/flac/ogg。
    audio_metadata_reader: AudioMetadataReader
    audio_transcriber: AudioTranscriber | None
    audio_repository: AudioRepository
    # 视觉/人脸向量（memory_vectors）与文本向量（text_vectors）分表，但共用端口。
    # 调用方按用途注入：视觉通道、导入即向量化用 ``vector_repository``；文本召回与
    # 观察文本索引用 ``text_vector_repository``。
    vector_repository: VectorRepository
    text_vector_repository: VectorRepository
    vector_index: VectorIndex
    visual_embedder: VisualEmbedder
    cross_modal_embedder: VisualEmbedder | None
    text_embedder: TextEmbedder
    # 重排是**可选增强**：``SENTRIX_RERANKER_URL`` 为空时它是 ``None``，检索走
    # 纯 RRF 顺序。声明成端口而不是具体类，与其余模型入口同一条口径。
    reranker: Reranker | None
    visual_evidence_utility: VisualEvidenceUtility | None
    # 嵌入能力的**可用性**（与上面两槽是同一个实例，但声明成另一个端口）。
    # 分开的理由写在 ``EmbeddingHealthProbe`` 上：能力回答「怎么嵌」，状态回答
    # 「此刻还嵌不嵌得动」——2026-10-10 那轮侧车全程不在，检索照常返回、静默降级，
    # ``/health`` 一路回 ok。没有这一格，降级在运维侧不可见。
    embedding_health: EmbeddingHealthProbe
    model_health: GenerationHealthProbe

    # 时间线（S4）。地点是纯离线的：区县走 PyGeoCN 的面，乡镇/村庄走 GeoNames 的
    # 最近邻点，运行时零网络依赖。
    place_resolver: PlaceResolver
    asset_place_repository: AssetPlaceRepository
    # 例外：`PlaceAliases` 是 domain 的数据，不是端口的实现——它由 infrastructure 从
    # 包内数据文件读进来（那是唯一的 IO 边界），而读文件这件事不能发生在 api 层。
    place_aliases: PlaceAliases
    event_repository: EventRepository
    event_documents: EventDocumentRepository
    # 事件参与者投影（S5b）。与 ``event_repository`` 分开的理由写在
    # ``domain/memories/ports.py``：写这张表的是身份侧的确认动作，不是事件本身。
    event_participant_repository: EventParticipantRepository
    fact_repository: FactRepository
    # 结构化记忆图是由标准记忆端口派生出的可重建投影。它与冻结的 adjacency
    # 通道分开，检索侧只通过 ``MemoryGraphRepository`` 做有限 hop 拓展。
    memory_graph: MemoryGraphRepository
    memory_corrections: MemoryCorrectionRepository
    media_deletion: MediaDeletionRepository
    causal_judge: CausalJudge
    # 词法投影的写侧与读侧由同一个 SQLite 适配器实现（它是同一张投影表的两个方向），
    # 这里按两个端口分别声明：调用方在类型上就看得出自己只需要其中一侧。
    lexical_index: LexicalIndex
    lexical_search: LexicalSearch
    # 结构化聚合（S6 T121b）。与上面两个词法端口分开：那两个是**投影**
    # （可重建的派生表），这个是对 assets / asset_places / entity_mentions
    # 直接做 SQL 聚合。
    structured_query_repository: StructuredQueryRepository

    # 身份层（S5a）。两个仓储分家的理由写在 domain/identity/ports.py 的模块注释里：
    # 人脸侧的写入者是在线匹配与簇审阅，实体侧的写入者是命名与属性维护。
    face_repository: FaceRepository
    person_occurrence_index: PersonOccurrenceIndex
    merge_suggestions: PersonMergeSuggestionRepository
    entity_repository: EntityRepository
    # 语义画像与声明（S6 T130）。这两张表从 T127 建起来后一直没有读者，是 T130
    # 给它们的第一个——**只读**：写入侧的人像流水线在 2.0 走的是
    # ``person_portrait_revisions``，与这两张表不是一套（S6 之前就有的分叉）。
    semantic_repository: SemanticRepository
    # 人脸检测与向量（S5b）。**构造它不建 session**：权重在第一次 detect 时才加载，
    # 所以容器构造期没有模型开销，缺权重的机器上它会自己退化成空表（``available``）。
    face_detector: FaceDetector

    # 外观证据与人物画像的三个模型入口（S5c）。与 ``vlm_observer`` 共用同一个端点与
    # 同一份 ``ServedModel`` 探测；**构造它不建连接**，模型不可用时各方法返回 ``None``。
    appearance_repository: AppearanceRepository
    # 确认 / 合并之后的外观取样任务：请求只入队，后台线程调模型（2026-11-20）。
    person_appearance_jobs: PersonAppearanceJobRepository
    person_vision: PersonVision
    # 头肩裁剪件（Task 85c）。按端口声明，不写具体类——装配点的可替换性只在类型上
    # 才算数（module-map 开头那条不变量）。
    person_crop_renderer: PersonCropRenderer
    # 带编号预览图（Task 86f）。与上面那个同为 PIL 边界，都是为了让 application
    # 不 import infrastructure。
    person_preview_renderer: PersonPreviewRenderer

    # 人物画像三件套（Task 86b）：瞬间 / 关系 / 画像修订。三者都只在画像流水线
    # （Task 86g）与其读侧路由（Task 86h）上出现。
    moment_repository: MomentRepository
    relationship_repository: RelationshipRepository
    family_graph_repository: FamilyGraphRepository
    # 人物级合并（名录里「这几个是同一个人」）。一次事务改挂全部派生行，见端口 docstring。
    person_merge_repository: PersonMergeRepository
    portrait_repository: PortraitRepository

    chat_model: ChatModel
    vlm_observer: MediaVlmObserver
    # 拿一个问题去问一张图（S6 的 T123/T124 共用的上游件）。与上面那个是**同一个端点的
    # 两种问法**，不是同一件事：``vlm_observer`` 的 schema 固定七个字段、不接问题。
    photo_inspector: PhotoInspector
    conversation_repository: ConversationRepository
    turn_repository: TurnRepository
    result_set_repository: ResultSetRepository
    # 持久导入作业（任务 4/5）。接收确认与离线阶段都记在用户自己的 SQLite 里。
    import_jobs: ImportJobRepository
    # 回忆首页序列与已看记录（任务 7）。
    memory_rotation: RotationRepository
    person_directory: PersonDirectory
    # 内存里的实时事件流。它没有持久化的一面——历史事件在 agent_turn_events 表里，
    # 两半合起来才构成完整的 SSE 语义（见 domain/assistant/ports.py 的 TurnEventBroker）。
    turn_event_broker: TurnEventBroker
    build_revision: str = "development"
    #: cloud profile 的角色/限制配置；local 为 None。
    model_profile: ModelProfile | None = None
    # Each request/turn gets its own provider context and evidence handles.
    memory_engine_factory: Callable[[], tuple[MemoryQueryAPI, AssetAccessAPI]] | None = None

    @classmethod
    def build(cls, settings: Settings) -> Container:
        # 默认走 SVD/Katna；体验实例也用它。部署可用 env 显式切回 window。
        video_algorithm = os.getenv("SENTRIX_VIDEO_KEYFRAME_ALGORITHM", "svd_katna").strip().lower()
        video_scene_planner: VideoScenePlanner | None = None
        if video_algorithm == "svd_katna":
            from sentrix.infrastructure.media.svd_katna_scene_planner import SVDKatnaScenePlanner

            video_scene_planner = SVDKatnaScenePlanner(settings.media_dir / "derived" / "svd_katna")
        elif video_algorithm == "svd_lowrank":
            from sentrix.infrastructure.media.svd_scene_planner import SVDLowRankScenePlanner

            video_scene_planner = SVDLowRankScenePlanner(settings.media_dir / "derived" / "svd")
        elif video_algorithm != "window":
            raise ValueError(f"Unsupported SENTRIX_VIDEO_KEYFRAME_ALGORITHM: {video_algorithm}")
        place_aliases = load_place_aliases()
        database = Database(settings.database_path, MIGRATIONS_DIR)
        observations = SqliteObservationRepository(database)
        assets = SqliteAssetRepository(database)
        memory_builds = SqliteMemoryBuildRepository(database)
        memory_evidence = SqliteMemoryEvidenceRepository(database)
        memory_build_tasks = SqliteMemoryBuildTaskRepository(database)
        entities = SqliteEntityRepository(database)
        asset_places = SqliteAssetPlaceRepository(database)
        # 词法投影的 geo/time/file 锚点取自 asset 与 asset_places（不是 observation），
        # 所以写侧要先把这两个仓储拿在手上。
        lexical = SqliteLexicalIndex(database, observations, assets=assets, places=asset_places)
        # 对话与视觉默认是**同一个端点**（8100）；cloud profile 下拆成两个角色。
        model_profile: ModelProfile | None = None
        chat_payload: dict[str, Any] = {
            "allow_id_slot": True,
            "allow_chat_template_kwargs": True,
            "supports_tools": True,
            "supports_json_schema": True,
            "supports_json_object": True,
        }
        vision_payload: dict[str, Any] = dict(chat_payload)
        chat_retry: dict[str, Any] = {}
        chat_api_key = ""
        vision_api_key = ""
        vision_max_side: int | None = IMAGE_MAX_SIDE
        vision_max_tokens = MAX_ANSWER_TOKENS
        vision_json_mode = settings.vlm_generation_profile == "qwen35_nonthinking"
        vision_generation: dict[str, Any] | None = None
        reasoning_context = settings.vlm_reasoning_context_tokens or REASONING_CONTEXT_TOKENS
        if settings.llm_profile == "cloud":
            assert settings.llm_config_path is not None
            model_profile = load_model_profile(
                settings.llm_config_path,
                default_base_url=settings.vlm_base_url,
                default_model=settings.vlm_model,
            )
            chat_role = model_profile.roles["chat"]
            vision_role = model_profile.roles["vision"]
            chat_base_url = chat_role.base_url
            vision_base_url = vision_role.base_url or chat_role.base_url
            chat_api_key = chat_role.api_key
            vision_api_key = vision_role.api_key
            chat_served: ServedModel | FixedModelName = FixedModelName(
                chat_base_url,
                chat_role.model,
                context_tokens=chat_role.context_tokens,
                generation_profile="cloud",
            )
            vision_served: ServedModel | FixedModelName = FixedModelName(
                vision_base_url,
                vision_role.model,
                context_tokens=vision_role.context_tokens,
                generation_profile="cloud",
            )
            chat_payload.update(dict(chat_role.payload))
            chat_payload.setdefault("allow_id_slot", False)
            chat_payload.setdefault("allow_chat_template_kwargs", False)
            vision_payload.update(dict(vision_role.payload))
            vision_payload.setdefault("allow_id_slot", False)
            vision_payload.setdefault("allow_chat_template_kwargs", False)
            chat_retry = {"max_attempts": 3, **dict(chat_role.retry)}
            if chat_retry.get("receipt_directory"):
                chat_retry["receipt_directory"] = str(settings.data_dir / str(chat_retry["receipt_directory"]))
            chat_timeout = chat_role.timeout_s
            vision_timeout = vision_role.timeout_s
            chat_budget = ModelBudget(
                context_tokens=chat_role.context_tokens,
                max_output_tokens=chat_role.max_output_tokens,
                safety_tokens=256,
                min_usable_output_tokens=256,
                compaction_ratio=0.95,
                tokens_per_char=0.68,
                tools_tokens_per_char=0.48,
                enforce_soft_limit=False,
            )
            raw_max_side = model_profile.vision.get("image_max_side", IMAGE_MAX_SIDE)
            vision_max_side = None if raw_max_side in (None, 0, "0", "") else int(raw_max_side)
            vision_max_tokens = vision_role.max_output_tokens
            vision_json_mode = bool(vision_payload.get("supports_json_object", True))
            vision_generation = {
                key: vision_payload[key]
                for key in (
                    "temperature",
                    "top_p",
                    "presence_penalty",
                    "frequency_penalty",
                    "thinking",
                )
                if key in vision_payload
            }
        else:
            chat_base_url = settings.vlm_base_url
            vision_base_url = settings.vlm_base_url
            if settings.vlm_model:
                served_model: ServedModel | FixedModelName = FixedModelName(
                    settings.vlm_base_url,
                    settings.vlm_model,
                    context_tokens=settings.vlm_context_tokens,
                    generation_profile=settings.vlm_generation_profile,
                )
            else:
                served_model = ServedModel(
                    settings.vlm_base_url,
                    # MLX media prefill can delay metadata on the same server. Discovery
                    # must honor the configured wait, while staying within both clients'
                    # deadlines because dialogue and vision share this resolver.
                    timeout_s=min(settings.chat_timeout_s, settings.vlm_timeout_s),
                    generation_profile=settings.vlm_generation_profile,
                    exact_output_budget=settings.vlm_exact_output_budget,
                    context_tokens=settings.vlm_context_tokens,
                )
            served_context = probe_context_tokens(settings.vlm_base_url)
            chat_served = served_model
            vision_served = served_model
            chat_timeout = settings.chat_timeout_s
            vision_timeout = settings.vlm_timeout_s
            chat_budget = ModelBudget(
                context_tokens=served_context or settings.vlm_context_tokens,
            )
            # 自报容量优先；未报容量的云端代理可以独立声明推理窗口。
            reasoning_context = min(
                reasoning_context,
                served_context or settings.vlm_reasoning_context_tokens or settings.vlm_context_tokens,
            )
        # **嵌入方案是整方案原子切换**（``scheme.SCHEMES``）。默认 wemm；legacy 是
        # 16 GB Mac mini 的回退（chinese-clip 768d + bge-m3 1024d）。两个分支都只
        # 构造 HTTP 客户端，API 进程不 import torch。
        visual_embedder: VisualEmbedder
        text_embedder: TextEmbedder
        embedding_health: EmbeddingHealthProbe
        if settings.embedding_scheme == "legacy":
            visual_embedder = ChineseClipSidecarEmbedder(
                settings.legacy_clip_url,
                timeout_s=settings.legacy_clip_timeout_s,
            )
            text_embedder = BgeSidecarEmbedder(
                settings.text_embedder_url,
                timeout_s=settings.text_embedder_timeout_s,
            )
            embedding_health = LegacyEmbeddingHealthProbe(visual_embedder, text_embedder)
        else:
            # 统一多模态嵌入侧车。**两个槽指向同一个实例**（W1 起方案是统一空间）：
            # 建两个实例会让侧车那侧显存翻倍，熔断计数也会各自漂移。
            wemm_embedder = (
                WeMMSidecarEmbedder.wemm9b(settings.wemm_url, timeout_s=settings.wemm9b_timeout_s)
                if settings.embedding_scheme == "wemm9b"
                else WeMMSidecarEmbedder(settings.wemm_url)
            )
            visual_embedder = wemm_embedder
            text_embedder = wemm_embedder
            embedding_health = wemm_embedder
        # **启动时推理测试**：2026-10-29 的教训——CLIP 侧车缺 `from PIL import Image`，
        # `/health` 返回 ok，但实际推理时 NameError。健康检查只验证服务活着，
        # 发现不了功能 broken。现在启动时做一次真实推理，确认端到端可用。
        # 失败则 API 启动失败，明确报错。
        if settings.experience_mode and settings.embedding_scheme != "legacy":
            raise RuntimeError(
                "体验实例必须固定 SENTRIX_EMBEDDING_SCHEME=legacy（BGE-M3 1024 + Chinese-CLIP 768）"
            )
        if settings.experience_mode and (visual_embedder.dimension != 768 or text_embedder.dimension != 1024):
            raise RuntimeError("体验实例嵌入维度不符：视觉必须是 768，文本必须是 1024")
        smoke_ok, smoke_error = embedding_health.smoke_test()
        if not smoke_ok and not settings.experience_mode:
            raise RuntimeError(
                f"嵌入方案启动测试失败（embedding_scheme={settings.embedding_scheme}）: "
                f"{smoke_error}。请检查嵌入侧车是否正常，代码是否有语法/import 错误。"
            )
        if settings.experience_mode:
            # 体验实例允许先起来；失败不再永久锁死，投影会按冷却时间重探。
            embedding_health = RecoveringEmbeddingHealth(
                embedding_health,
                initially_available=smoke_ok,
                error=smoke_error,
            )
            if not smoke_ok:
                log.warning("体验实例嵌入依赖暂不可用，将自动重试: %s", smoke_error)
        log.info("嵌入方案启动测试通过（%s）", settings.embedding_scheme)

        log.info(
            "嵌入方案=%s 视觉=%s/%sd 文本=%s/%sd",
            settings.embedding_scheme,
            visual_embedder.model_id,
            visual_embedder.dimension,
            text_embedder.model_id,
            text_embedder.dimension,
        )
        # 重排侧车同样只构造 HTTP 客户端。**空 URL 就是没有重排**，不是「默认去连
        # 某个地址」——没有侧车的部署不该在每次查询里先付一次连接失败。
        reranker_url = settings.reranker_url.strip()
        reranker: Reranker | None = None
        if settings.embedding_scheme == "wemm9b" and reranker_url:
            reranker = QwenVLSidecarReranker(reranker_url, timeout_s=settings.rerank_timeout_s)
        elif reranker_url:
            reranker = BgeSidecarReranker(reranker_url, timeout_s=settings.rerank_timeout_s)
        log.info(
            "重排=%s top_k=%d",
            f"{reranker.model_id} @ {reranker_url}" if reranker else "关闭",
            settings.rerank_top_k,
        )
        utility_url = settings.utility_vlm_base_url.strip()
        utility_model = (
            ServedModel(utility_url, timeout_s=settings.utility_vlm_timeout_s) if utility_url else None
        )
        utility = (
            OpenAIVisualEvidenceUtility(utility_url, utility_model, timeout_s=settings.utility_vlm_timeout_s)
            if utility_model is not None
            else None
        )
        # 家庭图谱仓储被两个消费方用：容器自己的字段，以及人物目录——目录要靠它回答
        # 「这个人的归属与关系」（S7c）。拿在手上传两次，而不是就地 new 两个实例。
        family = SqliteFamilyGraphRepository(database, entities)
        portraits = SqlitePortraitRepository(database)
        return cls(
            build_revision=read_build_revision(),
            model_profile=model_profile,
            settings=settings,
            speech_recognizer=HttpSpeechRecognizer(settings.speech_service_url),
            database=database,
            operation_control=InProcessOperationControl(),
            import_progress=InProcessImportProgressStore(),
            pipeline_tracker=TrackPipeline(SqlitePipelineReceipts(database)),
            spaces=SqliteSpaceRepository(database),
            asset_repository=assets,
            observation_repository=observations,
            memory_builds=memory_builds,
            memory_evidence=memory_evidence,
            memory_build_tasks=memory_build_tasks,
            memory_exports=SqliteMemoryExportRepository(database),
            memory_export_writer=FileSystemMemoryExportWriter(settings.data_dir / "exports"),
            media_storage=FileSystemMediaStorage(settings.media_dir),
            metadata_reader=PillowMetadataReader(),
            detailed_metadata_reader=PillowMetadataReader(),
            capture_time_resolver=ResolveCaptureTime(),
            preview_encoder=PillowPreviewEncoder(),
            video_metadata_reader=FfprobeVideoMetadataReader(),
            # 预览转码件落在 ``media_dir/derived/video`` 下：与其余媒体文件同一个根，
            # 换数据目录就整体换（与 ``Settings`` 里 preview_dir / qdrant_dir 同一条理由）。
            video_transcoder=FfmpegVideoTranscoder(settings.media_dir),
            video_keyframe_extractor=FfmpegVideoKeyframeExtractor(settings.media_dir),
            video_scene_planner=video_scene_planner,
            video_repository=SqliteVideoRepository(database),
            audio_metadata_reader=FfprobeAudioMetadataReader(),
            audio_transcriber=(
                QwenAudioTranscriber(
                    settings.qwen_asr_base_url,
                    settings.qwen_asr_model,
                    api_key=settings.qwen_asr_api_key,
                    timeout_s=settings.qwen_asr_timeout_s,
                    speaker_model_dir=settings.data_dir / "models" / "speaker-diarization",
                )
                if settings.qwen_asr_base_url.strip()
                else None
            ),
            audio_repository=SqliteAudioRepository(database),
            vector_repository=SqliteVectorRepository(database),
            text_vector_repository=SqliteTextVectorRepository(database),
            vector_index=QdrantVectorIndex(settings.qdrant_dir),
            visual_embedder=visual_embedder,
            cross_modal_embedder=(
                None
                if not settings.cross_modal_attention_enabled
                else (
                    visual_embedder
                    if settings.embedding_scheme == "legacy"
                    else ChineseClipSidecarEmbedder(
                        settings.legacy_clip_url,
                        timeout_s=settings.legacy_clip_timeout_s,
                    )
                )
            ),
            text_embedder=text_embedder,
            reranker=reranker,
            visual_evidence_utility=utility,
            embedding_health=embedding_health,
            model_health=ModelGenerationHealth(
                chat_base_url,
                chat_served.current,
                api_key=chat_api_key,
                max_tokens=8 if settings.llm_profile == "cloud" else 1,
            ),
            place_resolver=OfflinePlaceResolver(
                admin=PyGeoCNAdminResolver(),
                nearest=GeoNamesNearestResolver(settings.geo_dir),
            ),
            asset_place_repository=asset_places,
            place_aliases=place_aliases,
            event_repository=SqliteEventRepository(database),
            event_documents=SqliteEventDocumentRepository(database),
            event_participant_repository=SqliteEventParticipantRepository(database),
            fact_repository=SqliteFactRepository(database),
            memory_graph=SqliteMemoryGraphRepository(database),
            memory_corrections=SqliteMemoryCorrections(database, entities),
            media_deletion=SqliteMediaDeletionRepository(database),
            causal_judge=OpenAICausalJudge(
                chat_base_url,
                chat_served,
                timeout_s=chat_timeout,
                api_key=chat_api_key,
                max_tokens=int(model_profile.memory.get("causal_max_tokens", 768))
                if model_profile is not None
                else 768,
            ),
            lexical_index=lexical,
            lexical_search=lexical,
            structured_query_repository=SqliteStructuredQueryRepository(database, place_aliases),
            face_repository=SqliteFaceRepository(database),
            person_occurrence_index=SqlitePersonOccurrenceIndex(database),
            merge_suggestions=SqlitePersonMergeSuggestionRepository(database),
            entity_repository=entities,
            semantic_repository=SqliteSemanticRepository(database),
            face_detector=FaceAdapter(
                detector=RetinaFaceTiledDetector(providers=settings.retinaface_providers.split(",")),
                providers=settings.face_providers.split(","),
            ),
            appearance_repository=SqliteAppearanceRepository(database),
            person_appearance_jobs=SqlitePersonAppearanceJobs(database),
            person_vision=OpenAIPersonVision(
                vision_base_url,
                vision_served,
                timeout_s=vision_timeout,
                api_key=vision_api_key,
                max_side=vision_max_side,
                max_tokens=vision_max_tokens,
                json_mode=vision_json_mode,
                allow_id_slot=bool(vision_payload.get("allow_id_slot", True)),
                generation_parameters=vision_generation,
            ),
            person_crop_renderer=PillowPersonCropRenderer(),
            person_preview_renderer=PillowPersonPreviewRenderer(),
            moment_repository=SqliteMomentRepository(database),
            relationship_repository=SqliteRelationshipRepository(database),
            family_graph_repository=family,
            person_merge_repository=SqlitePersonMergeRepository(database),
            portrait_repository=portraits,
            chat_model=OpenAIChatModel(
                chat_base_url,
                chat_served,
                timeout_s=chat_timeout,
                # 端点自报的窗口优先；它没报（探测失败）才用配置值。
                context_tokens=chat_budget.context_tokens,
                api_key=chat_api_key,
                budget=chat_budget,
                payload_config=chat_payload,
                retry=chat_retry,
                reasoning_context_tokens=reasoning_context,
            ),
            vlm_observer=OpenAIVlmObserver(
                vision_base_url,
                vision_served,
                timeout_s=vision_timeout,
                api_key=vision_api_key,
                max_side=vision_max_side,
                max_tokens=vision_max_tokens,
                json_mode=vision_json_mode,
                allow_id_slot=bool(vision_payload.get("allow_id_slot", True)),
                generation_parameters=vision_generation,
            ),
            photo_inspector=OpenAIPhotoInspector(
                vision_base_url,
                vision_served,
                timeout_s=vision_timeout,
                api_key=vision_api_key,
                max_side=vision_max_side,
                max_tokens=vision_max_tokens,
                json_mode=vision_json_mode,
                allow_id_slot=bool(vision_payload.get("allow_id_slot", True)),
                generation_parameters=vision_generation,
            ),
            conversation_repository=SqliteConversationRepository(database),
            turn_repository=SqliteTurnRepository(database),
            result_set_repository=SqliteResultSetRepository(database),
            person_directory=EntityPersonDirectory(entities=entities, family=family, portraits=portraits),
            import_jobs=SqliteImportJobRepository(database),
            memory_rotation=SqliteRotationRepository(database),
            turn_event_broker=InProcessTurnEventBroker(),
        )

    @cached_property
    def scope_versions(self):
        """scope 内容/索引 epoch。写入口通过它递增，缓存/读取一致性也只看它。"""
        from sentrix.infrastructure.persistence.repositories.scope_versions import SqliteScopeVersions

        return SqliteScopeVersions(self.database)

    @cached_property
    def memory_source_search(self):
        """可重建的跨来源检索投影（迁移 0045）；不是记忆权威。"""
        from sentrix.infrastructure.persistence.repositories.memory_source_search import (
            SqliteMemorySourceSearchRepository,
        )

        return SqliteMemorySourceSearchRepository(self.database)

    @cached_property
    def index_memory_sources(self):
        """从已有图片事件/观察与视频原生记录重建共同词法投影；零模型调用。"""
        from sentrix.application.retrieval.index_memory_sources import IndexMemorySources

        return IndexMemorySources(
            assets=self.asset_repository,
            observations=self.observation_repository,
            events=self.event_repository,
            documents=self.event_documents,
            video=self.video_repository,
            store=self.memory_source_search,
            versions=self.scope_versions,
        )

    @cached_property
    def video_memory_views(self):
        from sentrix.application.memories.video_memory_view import VideoMemoryViews

        return VideoMemoryViews(
            assets=self.asset_repository,
            video=self.video_repository,
            events=self.event_repository,
            faces=self.face_repository,
            places=self.asset_place_repository,
            versions=self.scope_versions,
            # 关键帧 read 与图片资产 read 用同一份权威观察。
            observations=self.observation_repository,
        )

    @cached_property
    def read_memory_views(self):
        """ADR-001 共享读取视图：timeline / search / Agent read_memory 同一份投影。"""
        from sentrix.application.memories.read_memory_view import ReadMemoryViews

        return ReadMemoryViews(
            assets=self.asset_repository,
            observations=self.observation_repository,
            events=self.event_repository,
            documents=self.event_documents,
            participants=self.event_participant_repository,
            faces=self.face_repository,
            places=self.asset_place_repository,
            versions=self.scope_versions,
            video=self.video_memory_views,
        )

    def dependencies_ready(self) -> tuple[bool, str]:
        """执行器开始一条作业前的依赖门槛：嵌入可用且主模型可响应。"""
        if not self.embedding_health.available:
            return False, f"embedding_unavailable: {self.embedding_health.load_error}"
        ready, reason = self.model_health.check()
        if not ready:
            return False, f"model_unavailable: {reason}"
        return True, ""

    def build_turn_executor(self) -> TurnExecutor:
        """消费问答接口创建的持久回合，包括独立本地 API 实例。"""
        from sentrix.bootstrap.assistant_wiring import build_run_turn
        from sentrix.infrastructure.assistant.turn_executor import TurnExecutor

        workers = self.settings.agent_turn_workers
        if self.model_profile is not None and "turn_workers" in self.model_profile.agent:
            workers = int(self.model_profile.agent["turn_workers"])
        return TurnExecutor(
            turns=self.turn_repository,
            run_turn_factory=lambda reasoning: build_run_turn(self, reasoning=reasoning),
            broker=self.turn_event_broker,
            dependencies_ready=self.dependencies_ready,
            operation_control=self.operation_control,
            result_sets=self.result_set_repository,
            max_workers=workers,
        )

    def build_import_executor(self):
        """消费上传接口创建的持久作业，包括独立本地 API 实例。"""
        from sentrix.application.media.import_executor import ImportJobExecutor
        from sentrix.bootstrap.import_wiring import (
            build_import_assets,
            build_media_postprocess,
            build_video_job_processor,
        )

        return ImportJobExecutor(
            settings=self.settings,
            jobs=self.import_jobs,
            assets=self.asset_repository,
            importer_factory=lambda: build_import_assets(self, observe=True),
            dependencies_ready=self.dependencies_ready,
            postprocess=build_media_postprocess(self),
            video_processor=build_video_job_processor(self),
            workers=self.settings.import_workers,
        )

    def reconcile_uploads(self) -> dict[str, int]:
        """体验实例启动时先对账再清理；装配点之外不 import infrastructure。"""
        from sentrix.infrastructure.media.upload_cleanup import reconcile_uploads

        return reconcile_uploads(
            storage=self.media_storage,
            staging_dir=self.media_storage.staging_dir,
            jobs=self.import_jobs,
            grace_s=self.settings.upload_cleanup_grace_s,
        )

    def database_healthy(self) -> bool:
        try:
            with self.database.connect() as connection:
                connection.execute("SELECT 1 FROM schema_migrations LIMIT 1").fetchone()
        except sqlite3.Error:
            return False
        return True
