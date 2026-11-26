"""run-execution 主链：``BenchmarkRun.execute``（1.0 ``:2341``）在 2.0 的重建。

**交付点**（S9b-2）：能对一个跑着的 2.0 跑完一轮「建空间 → 种身份 → 导入 → 处理 →
问答」，把每题的问答与轨迹落进 run 目录。

**范围调整（2026-10-04，用户定的，理由是不做两遍）**：计划书原本把「对 2.0 的端点适配」
放在 S9c，但主链本来就要调主 API，先照 1.0 的端点写一遍再在 S9c 改一遍是白费。
所以这个文件**直接按 2.0 的接口写**，S9c 相应收窄为「两个死端点 + 换模型重启 + 收口」。

**与 1.0 的相位对照**（``execute`` 的 ``all_phases`` ``:2356``）：

========================  ==================================================================
相位                      2.0 的落地
========================  ==================================================================
``model_deploy``          保留。**这是 ``LifecycleProvider.start`` / ``.stop`` 的唯一生产
                          调用者**。管理器没配时记 ``not_applicable``——1.0 用
                          ``use_cloud_model`` 表达同一件事，2.0 没有云端模型这个概念，
                          判据换成「有没有 manager_url」。
``scope_setup``           导入前显式登记 benchmark 空间；reuse 只绑定既有空间。
``scope_attach``          删。它是 reuse 模式的入口，而 reuse 依赖写侧路由（S9b-3）。
``identity_seed``         逐个 ``POST /people/seed``（1.0 的 ``seed-batch`` 在 2.0 不存在）
                          + ``POST /relationships/batch``。
``photo_import``          按媒体目录逐个 ``POST /api/v1/imports/assets``，只做资产落盘、
                          元数据探测与 queued 登记；**目录是主 API 所在机器的路径**。
``pipeline_processing``   同步 ``POST /api/v1/pipeline/process`` 执行关键帧、记忆构建与
                          图构建；请求进行时旁路轮询 ``GET /assets`` 展示真实状态进度。
                          不支持新能力的第三方客户端仍走旧 `/imports` + 轮询兼容路径。
``qa_eval``               每题一个会话：``POST /assistant/conversations`` 建会话，
                          逐条消息 ``POST .../turns`` 再轮询到终态。**Agent 池与 Judge
                          池是两个池**（1.0 ``:3103``）：Agent 一完成就立刻排进 Judge 池。
``gpu_metrics``           ``GpuSampler.aggregate()`` 的曲线统计（1.0 ``:4568``）。
``aggregate``             汇总（1.0 ``:4580``），写入 ``state["summary"]``。
========================  ==================================================================

**judge（S9b-3 接上）**：``_judge_item``（``:3588``）在
``application.run_execution.judge.JudgeRunner`` 里；这里只负责把它排进第二个池。
没有 judge 配置时（用例里的默认）item 的三个 judge 字段保持
``pending_judge`` 占位（1.0 的同一位置也这么写，见 ``:3555-3557``）——读侧的
``domain.runs.analysis.effective_summary`` 要这三个键存在才能算出分布。
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import copy
import json
import os
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

from photobench.application.deploy.service import SentrixModelSwitch
from photobench.application.run_execution.gpu_sampler import PHASE_LABELS, GpuSampler
from photobench.application.run_execution.import_progress import import_with_progress
from photobench.application.run_execution.judge import InlineImages, JudgeRunner
from photobench.application.run_execution.profile_scoring import ProfileScoring, prepare_batches
from photobench.application.run_execution.state import RunState
from photobench.config import default_qa_concurrency
from photobench.domain.datasets.ports import AlbumSource
from photobench.domain.datasets.qa_taxonomy import qa_fingerprint
from photobench.domain.deploy.ports import (
    BENCHMARK_GATEWAY_TOKEN_ENV,
    BENCHMARK_GATEWAY_UPSTREAM_ENV,
    BENCHMARK_GATEWAY_URL_ENV,
)
from photobench.domain.errors import RequestOutcomeUnknownError
from photobench.domain.evaluation.contract import MEDIA_MAPPING_VERSION
from photobench.domain.evaluation.profiles import uses_readable_metadata
from photobench.domain.evaluation.prompts import evaluation_prompts
from photobench.domain.evaluation.sources import (
    resolve_sources,
    source_mapping_complete,
    source_metrics_for_record,
)
from photobench.domain.http.ports import JsonHttpClient
from photobench.domain.results.ports import RunResultWriter
from photobench.domain.runs.analysis import (
    apply_live_sample,
    derive_attribution,
    effective_summary,
    media_key,
    now_iso,
    ranking_metrics,
    retrieval_metric_projection,
)
from photobench.domain.runs.execution import (
    RunCancelledError,
    agent2_trace_from,
    album_media_entries,
    answer_references,
    debug_steps_from,
    event_member_expansion,
    import_directories,
    index_assets_by_name,
    media_mapping_complete,
    modality_metrics,
    normalize_media_refs,
    qa_completion_errors,
    resolve_gt_media,
    resolve_predicted_media,
    retrieved_candidate_asset_ids,
    retrieved_candidate_refs,
    retrieved_member_refs,
    safe_slug,
    selected_asset_ids,
    selected_media_refs,
    summarize_progress,
    traces_from_progress,
)
from photobench.domain.runtime.ports import (
    InferenceProvider,
    LifecycleProvider,
    RunRuntimeSnapshot,
    TelemetryProvider,
)
from photobench.domain.sentrix.ports import CancellableOperations, SentrixClient

#: 2.0 的 ``AssetStatus``（``domain/media/models.py:46``）只有四态，1.0 那张表里
#: 的 ``video-queued`` / ``semantic_enriching`` 等 2.0 一个都没有。**不照抄 1.0 的表**：
#: 一个不存在的状态留在「待处理」集合里，只会让轮询永远不收敛。
PIPELINE_PENDING_STATUSES = frozenset({"queued", "processing"})
PIPELINE_FAILED_STATUSES = frozenset({"failed"})

#: 2.0 的 ``TurnStatus``（``domain/assistant/models.py:40``）里非终态的两种。
TURN_PENDING_STATUSES = frozenset({"pending", "running"})
DEFAULT_TURN_TIMEOUT = 900
#: 推理模式的一小时执行预算，另留一分钟接收终态。
REASONING_TURN_TIMEOUT = 3660
#: 单次轮询请求的超时不能与整条回合等待上限混为一谈。Mac 上做视频视觉取证时，
#: Sentrix 的轮询端点偶尔会被同一进程里的重计算拖到 30 秒以上；原先沿用
#: ``SentrixClient.get_turn`` 的 30 秒默认值，会把一个随后已经落库的回合误记成
#: ``agent_error``。这里给轮询一个独立的网络预算，整条回合仍由 ``RunRequest.turn_timeout``
#: 控制。
TURN_POLL_HTTP_TIMEOUT_SECONDS = 60
#: 连接级短暂错误不应让已经在服务端运行的回合丢失。重试有上限且受同一个回合
#: deadline 约束；非瞬态错误（例如 404）仍然立即冒出。
TURN_POLL_RETRY_BACKOFF_SECONDS = (0.5, 1.0, 2.0, 4.0)
TRANSIENT_TURN_POLL_ERROR_MARKERS = (
    "timed out",
    "timeout",
    "bad file descriptor",
    "connection reset",
    "connection aborted",
    "server disconnected",
    "broken pipe",
    "temporarily unavailable",
)

#: 模型装载的参数。1.0 是写死的局部量（``:2557`` / ``:2568``），抽成模块常量只为
#: 让用例能 monkeypatch——**在用例里真睡 5 秒 + 30 秒退避是不可接受的**，而那两段
#: 睡眠与「start 被调了几次」这条断言毫无关系。
MODEL_COOLDOWN_SECONDS = 5.0
MODEL_START_BACKOFF_SECONDS = (10, 30, 60, 180)
#: 等模型就绪的上限（1.0 ``_wait_model_ready`` 的 ``ready_timeout=600`` 默认值）。
#: 同样抽成常量：那是一个**真实等待**的循环，用例里跑满它要十分钟。
MODEL_READY_TIMEOUT_SECONDS = 600

#: 管道轮询的间隔与停滞阈值（1.0 ``:2661`` 的 ``PHOTOBENCH_PIPELINE_STALL_TIMEOUT_SECONDS``）。
PIPELINE_POLL_SECONDS = 3.0
#: 整册导入本身是一个同步长请求；评测端把它放到一个线程里后，用资产列表做轻量
#: 旁路采样。间隔不能太小——导入线程已经在占用 API 的线程池，进度只需接近实时即可。
IMPORT_PROGRESS_POLL_SECONDS = max(
    0.5, float(os.environ.get("PHOTOBENCH_IMPORT_PROGRESS_POLL_SECONDS", "1.0"))
)
DEFAULT_STALL_TIMEOUT_SECONDS = 1200

#: 1.0 ``:213`` 的 ``LIVE_TELEMETRY_TAIL_POINTS``：run.json 里的实时曲线只留尾部
#: 若干个点。**权威来源是 gpu_samples.jsonl**（读侧从它重建完整曲线），这里是
#: 防「run.json 被一次次追加撑大」的那条闸门。
LIVE_TELEMETRY_TAIL_POINTS = max(0, int(os.environ.get("PHOTOBENCH_LIVE_TELEMETRY_TAIL_POINTS", "240")))
#: 1.0 ``:2222``：滚动聚合的发布节流。每来一条样本就重算一次聚合，在一个 0.5s 采样、
#: 跑一小时的 run 上是 7200 次全表扫描；GPU 卡片并不需要那个刷新率。
GPU_METRICS_PUBLISH_SECONDS = 2.0

#: 真正的 ``time.sleep``，**在导入时绑死**。``_cancel_wait`` 靠 ``self.sleep is`` 它
#: 来判断「调用方有没有注入假等待」。不能写成 ``self.sleep is time.sleep``：用例会把
#: 整个 ``service.time`` 换成假钟（``_TickingTime``），那个假钟根本没有 ``sleep``
#: 属性，于是这个判断本身会抛 ``AttributeError``——一次「为了可测试性」的比较把
#: 被测代码弄崩，而且崩在一个与断言无关的地方。
_DEFAULT_SLEEP = time.sleep

#: 顺带搬过来的 item 字段（1.0 ``:3379``）。这些是题库侧的标签，主链只负责带过去。
PASSTHROUGH_FIELDS = (
    "retrieval_source_refs",
    "answer_evidence_source_refs",
    "source_protocol",
    "evidence_v12",
    "keyframe_eval",
    "evaluation",
    "benchmark_id",
    "source_qa_id",
    "ability_taxonomy_version",
    "ability_family_ids",
    "ability_primary_ids",
    "ability_supporting_ids",
    "benchmark_group",
    "dialogue_management",
    "classification_content_sha256",
    "injection",
    "taxonomy_version",
    "dataset_version",
    "qa_schema_version",
    "task_type",
    "question_type",
    "tags",
    "angle",
    "difficulty",
    "answerability",
    "scope",
    "scope_anchor",
    "required_evidence_sources",
    "query_anchors",
    "expected_action",
    "answer_claims",
    "alternative_evidence_media_sets",
    "hallucination_category",
    "unknown_target",
    "diagnostic_locator_media_refs",
    "diagnostic_distractor_media_refs",
)


@dataclass(frozen=True)
class QaConcurrency:
    """QA 并发的三个数（1.0 ``:3663-3665`` 写进 state 的三个键）。

    **三个都要留着**，因为它们回答的是三个不同的问题：``requested`` 是调用方想跑几个、
    ``runtime_limit`` 是端点自己说能给几个、``effective`` 是这次真正用了几个。只有
    ``effective`` 的话，「跑得慢」与「端点只给得了这么多」在 run.json 上长得一样。
    """

    requested: int
    runtime_limit: int | None
    effective: int


@dataclass(frozen=True)
class RunRequest:
    """一次 run 的输入。对应 1.0 ``POST /api/runs`` 的请求体。

    S9b-3 加了 ``runtime_framework``（``detect_runtime_framework`` 的结果，决定
    ``select_runtime_providers`` 选哪一路遥测）与 judge 的四项覆盖（1.0 的
    ``start_suite`` 把它们从请求体透传给 ``BenchmarkRun``）。覆盖为空时用
    ``RunExecution.judge_settings``（配置里的默认值）。
    """

    album_id: str
    qa_set: str
    model_profile: str
    sentrix_url: str
    manager_url: str = ""
    model_base_url: str = ""
    #: ``__current__`` 是 UI 的选择占位符；保存真实端点模型名，供列表和报告展示。
    endpoint_model: str = ""
    run_id: str = ""
    #: ``full`` 或 ``reuse``。``reuse`` 时 ``scope_id`` 必须是**已存在**的空间，
    #: 且三个导入相位会被跳过（1.0 的 ``scope_attach`` 那条路）。
    mode: str = "full"
    scope_id: str = ""
    #: **resume 专用**：上一次已经跑完的结果，原样带进来与新跑的一起收尾。
    #: 1.0 的 ``resume_state``（``:7560-7564`` 把整份旧 state 塞进新 run），
    #: 2.0 只带 items 那一格——其余字段（相位、硬件快照）属于那一次运行，不该被覆盖。
    prior_items: tuple[Mapping[str, Any], ...] = ()
    repair_missing_judges: bool = False
    resume_context: Mapping[str, Any] | None = None
    retest_context: Mapping[str, Any] | None = None
    switch_model: bool = False
    frozen_qa_snapshot: Mapping[str, Any] | None = None
    import_timeout: int = 7200
    pipeline_timeout: int = 86400
    recover_pipeline: bool = False
    recovery_asset_ids: tuple[str, ...] = ()
    turn_timeout: int = REASONING_TURN_TIMEOUT
    qa_concurrency: int = 0
    #: 是否启用图记忆检索；关闭时仍保留同一相册和同一 QA 流程，用于最终媒体指标对照。
    graph_enabled: bool = True
    #: 推理模式开放全工具与调用次数；历史续跑需显式继承原值。
    reasoning: bool = True
    #: 有图 run 可填写对应的无图完整 run，用于配对最终媒体召回率。
    graph_baseline_run_id: str = ""
    judge_backpressure: bool = True
    runtime_framework: str = ""
    judge_url: str = ""
    judge_model: str = ""
    judge_api_key: str = ""
    judge_provider_id: str = ""
    scoring_configs: Mapping[str, Any] = field(default_factory=dict)
    prior_scoring: Mapping[str, Any] = field(default_factory=dict)
    evaluation_options: Mapping[str, Any] = field(default_factory=dict)
    evaluation_prompts: Mapping[str, str] = field(default_factory=evaluation_prompts)
    judge_prompts: Mapping[str, str | None] = field(default_factory=dict)
    evidence_judge_enabled: bool = False
    judge_use_gt_images: bool = False
    runtime_snapshot: RunRuntimeSnapshot | None = None
    snapshot_source: str = "creation_config"


def freeze_runtime_request(
    request: RunRequest, connection: Mapping[str, Any], revision: str = "development"
) -> RunRequest:
    """Freeze application inputs before a run can be queued; adapters only consume them."""
    if request.runtime_snapshot is not None:
        return request
    frozen = {
        key: connection.get(key)
        for key in (
            "sentrix_url",
            "model_base_url",
            "vllm_manager_url",
            "endpoint_model",
            "embedding",
            "product",
            "product_settings",
            "product_build_revision",
        )
    }
    if request.model_base_url and request.model_base_url.rstrip("/") != str(
        connection.get("model_base_url") or ""
    ).rstrip("/"):
        frozen["endpoint_model"] = None
    frozen.update(
        sentrix_url=request.sentrix_url,
        model_base_url=request.model_base_url or connection.get("model_base_url"),
        vllm_manager_url=request.manager_url,
        runtime_framework=request.runtime_framework,
        execution_budgets={
            "import_timeout": request.import_timeout,
            "pipeline_timeout": request.pipeline_timeout,
            "turn_timeout": request.turn_timeout,
            "qa_concurrency": request.qa_concurrency,
            "judge_backpressure": request.judge_backpressure,
            "reasoning": request.reasoning,
        },
        required_build_revision=connection.get("product_build_revision")
        or (revision if revision != "development" else None),
    )
    return replace(request, runtime_snapshot=RunRuntimeSnapshot(json.dumps(frozen), revision))


@dataclass(frozen=True)
class JudgeSettings:
    """judge 的**默认**配置。来源是 ``ConfigService``（提示词 / provider / 密钥）。

    ``RunRequest`` 上的同名项是**一次请求的覆盖**（1.0 的 ``start_suite`` 允许请求体
    带 ``judge_url`` / ``judge_model`` / ``judge_api_key`` / 三个提示词）。
    """

    judge_url: str = ""
    judge_model: str = ""
    judge_api_key: str = ""
    judge_provider_id: str = ""
    answer_quality_prompt: str | None = None
    task_judge_prompt: str | None = None
    evidence_judge_prompt: str | None = None
    evidence_enabled: bool = False
    judge_use_gt_images: bool = False


#: 端点探活的重试次数与间隔。一次瞬断（4/4 slot 饱和时服务端可能直接断开新连接）
#: 不应该让一整轮 QA 在开跑前失败；最坏约 3×15s 超时 + 2×5s 间隔。
_ENDPOINT_HEALTH_ATTEMPTS = 3
_ENDPOINT_HEALTH_BACKOFF_S = 5.0


@dataclass
class RunExecution:
    """跑完一条主链。构造一次跑一轮——状态不跨 run 复用（1.0 是一 run 一个对象）。

    ``http`` 与 ``judge_settings`` 都可空：空 ``http`` 意味着**这一轮不打分**
    （用例里的默认），此时 item 保留 ``pending_judge`` 占位。
    """

    client: SentrixClient
    albums: AlbumSource
    writer: RunResultWriter
    lifecycle: LifecycleProvider
    inference: InferenceProvider
    telemetry: TelemetryProvider
    sleep: Callable[[float], None] = field(default=time.sleep)
    http: JsonHttpClient | None = None
    judge_settings: JudgeSettings | None = None
    #: 选中的遥测来源（``select_runtime_providers`` 的 ``source``）。写进 run.json
    #: 供读侧与运维判断这轮的数字是什么口径（1.0 ``:1977`` 的 ``telemetry_source``）。
    runtime_snapshot: RunRuntimeSnapshot | None = None
    #: 外部 Sentrix 进程模式：模型活在 Sentrix 内，QA 前的健康门禁应看
    #: Sentrix diagnostics，而不是直连云端模型的 /models（ARK plan 端点不提供）。
    external_sentrix_health: bool = False
    telemetry_source: str = ""
    telemetry_history_enabled: bool = False
    #: 召回图 → data URL 的实现（要用 PIL）。由装配点注入，application 不许 import PIL。
    inline_images: InlineImages | None = None
    #: 换模型 = 重启 2.0（S9c · T923）：把 2.0 的 ``vlm_base_url`` 对准本轮的端点。
    #: ``None`` 时 ``model_deploy`` 如实报「未装配」——用例里的默认，不假装同步过。
    sentrix_switch: SentrixModelSwitch | None = None
    _state: RunState | None = field(default=None, repr=False)
    _judge: JudgeRunner | None = field(default=None, repr=False)
    _sampler: GpuSampler | None = field(default=None, repr=False)
    _background_threads: list[threading.Thread] = field(default_factory=list, repr=False)
    #: 这一轮的输入。**它不进 ``state.data``**：那份 dict 是落盘契约，会被
    #: ``json.dumps`` 写进 run.json，而 ``RunRequest`` 不是可序列化的值——
    #: 塞进去会让每一次快照写都抛 ``TypeError``，而错误被后台写线程记成
    #: ``_persist_error`` 之后只会表现为「run.json 一直没有出现」。
    _request: RunRequest | None = field(default=None, repr=False)
    _cancel_signal: threading.Event = field(default_factory=threading.Event, repr=False)
    _cancel_source: str = field(default="api", repr=False)

    @property
    def state(self) -> RunState | None:
        """当前/最近一轮的状态。取消与写侧路由要用它。"""
        return self._state

    def request_cancel(self, source: str = "api") -> None:
        """Broadcast-only path: no network, model lifecycle or synchronous persistence."""
        self._cancel_source = source
        self._cancel_signal.set()
        if self._state is not None:
            self._state.request_cancel(source)

    def cancel(self, source: str = "api") -> None:
        """1.0 ``BenchmarkRun.cancel``（``:2232``）的 2.0 版。

        **拆成三件事的顺序照搬**：先置取消信号（让正在等的那一段立刻醒来）、再尽力
        回收这一轮起过的模型（否则取消在 model_deploy 中间会把一个没人要的模型留在
        GPU 上）、最后 ``persist(wait=True)`` 把 ``cancelling`` 落盘。

        **1.0 的 ``_cancel_remote_batch`` 没有对应**：它打的是
        ``/api/ingest-batches/{id}/cancel`` 那个 2.0/1.0 都不存在的死端点（S9c 的
        T922 要处理它）。这里不假装调过——那会让 run.json 里出现一个假的
        ``batch_cancel_requested``。
        """
        self.request_cancel(source)
        state = self._state
        if state is None:
            return
        state.request_cancel(source)
        self._reclaim_model_after_cancel(state)
        state.persist(wait=True)

    def _reclaim_model_after_cancel(self, state: RunState) -> None:
        """1.0 ``_reclaim_vllm_after_cancel``（``:2245``）：这一轮起过的模型就停掉。

        判据用「Manager 报的 profile 与本轮要的一致」——不一致说明那个模型不是这一轮
        起的，停了会踩到别人。1.0 另外还看 ``use_current_model`` / ``use_cloud_model``
        两个开关，2.0 没有它们（外部端点那一支本来就没有 Manager 可停）。
        """
        request = self._request
        if request is None or not request.manager_url:
            return
        try:
            manager_state = self.lifecycle.state() or {}
        except Exception:  # noqa: BLE001 —— 回收是尽力而为，探不到就什么都不做
            return
        if manager_state.get("profile") and manager_state.get("profile") == request.model_profile:
            try:
                self.lifecycle.stop({"timeout": 60}, timeout=90)
                state.set("cancel_vllm_stopped", now_iso())
            except Exception as exc:  # noqa: BLE001
                state.set("cancel_vllm_stop_error", str(exc)[:300])

    def prepare_interactive_model(self, request: RunRequest, cancel: threading.Event) -> dict[str, Any]:
        """Prepare and verify a model without creating an evaluation result."""
        state = RunState({"phases": {}})
        state.cancel_event = cancel
        self._state, self._request = state, request
        self._cancel_wait(0)
        state.phase_start("model_deploy")
        self._phase_model_deploy(state, request)
        self._cancel_wait(0)
        return state.snapshot()

    def prepare(self, request: RunRequest) -> RunState:
        """创建并持久化 ``pending`` 状态，供后台线程开始前的读侧使用。

        ``POST /runs`` 返回的是后台任务句柄。此前 ``execute`` 只在后台线程里创建
        ``RunState``，所以请求返回与第一份 ``run.json`` 之间有一个竞态窗口：前端
        立刻轮询时看不到这条 run，随后停止轮询；用户再次点击又会创建重复任务。
        把元数据初始化提前到编排器返回响应前，既让列表/详情有稳定的读取对象，也
        让 ``cancel`` 能在真正的阶段开始前拿到取消信号。
        """
        if self._state is not None:
            return self._state
        run_id = request.run_id or f"run_{uuid.uuid4().hex[:12]}"
        album_id = request.album_id
        scope_id = request.scope_id or self._default_scope_id(album_id, request.model_profile)
        # Dataset files can disappear or become invalid after a request is accepted.
        # Keep an explicit terminal record even when no input facts could be loaded.
        try:
            manifest = self.albums.manifest(album_id)
            initial = self._initial_state(run_id, request, manifest, scope_id, album_id)
        except Exception as exc:  # noqa: BLE001 — accepted runs must not disappear
            initial = {
                "metrics_contract_version": 2,
                "build_revision": self.runtime_snapshot.build_revision
                if self.runtime_snapshot
                else "development",
                "runtime_snapshot": self.runtime_snapshot.connection() if self.runtime_snapshot else None,
                "run_id": run_id,
                "album_id": album_id,
                "qa_set": request.qa_set,
                "qa_count": None,
                "mode": request.mode,
                "scope_id": scope_id,
                "model_profile": request.model_profile,
                "sentrix_url": request.sentrix_url,
                "model_base_url": request.model_base_url,
                "input_integrity": None,
                "retest_context": copy.deepcopy(request.retest_context),
                "status": "failed",
                "failed_phase": "initialization",
                "telemetry_history_enabled": self.telemetry_history_enabled,
                "fatal_error": str(exc),
                "created_at": now_iso(),
                "finished_at": now_iso(),
                "phases": {},
                "items": [],
                "summary": {},
                "run_valid": None if request.mode == "build" else False,
            }
            self._state = RunState(initial, run_id=run_id, writer=self.writer)
            self._state.persist()
            return self._state
        state = RunState(
            initial,
            run_id=run_id,
            writer=self.writer,
        )
        if request.recover_pipeline:
            state.set("pipeline_asset_ids", list(request.recovery_asset_ids))
        # 取消回收模型时要读它（``_reclaim_model_after_cancel``）。存在 self 上而不是
        # state 里：state 要被 json.dumps 落盘，见 ``_request`` 的注释。
        self._request = request
        self._state = state
        if self._cancel_signal.is_set():
            state.request_cancel(self._cancel_source)
        self._judge = None if request.mode == "build" else self._build_judge(request, state)
        state.persist()
        return state

    def execute(self, request: RunRequest) -> dict[str, Any]:
        state = self.prepare(request)
        # ``prepare`` may have already persisted a terminal initialization
        # failure.  There is no phase to execute in that case; continuing would
        # turn a dataset error into a misleading identity/QA failure (and could
        # make a failed run appear completed).
        if state.get("finished_at") and state.get("status") in {"failed", "cancelled"}:
            return state.data
        state.start_persist_writer()
        run_id = str(state.get("run_id") or request.run_id)
        sampler = GpuSampler(
            self.telemetry,
            on_sample=self._sample_writer(state),
            on_aggregate=lambda metrics: self._publish_partial_gpu_metrics(state, metrics),
            publish_interval=GPU_METRICS_PUBLISH_SECONDS,
            history_enabled=bool(state.get("telemetry_history_enabled")),
        )
        self._sampler = sampler
        sampling = self._sampling_enabled() and self.telemetry_source != "unavailable"
        # **reuse 只跑「问答与收尾」四个相位。** 那三个导入相位（``identity_seed`` /
        # ``photo_import`` / ``pipeline_processing``）的产物上一次已经落在那个 scope 里
        # 了——重跑一遍测量不到任何新东西，只花掉 66 分钟，还会在导入期的显存高峰上
        # 再赌一次（2026-10-10 那轮 WeMM 侧车就是在导入之后没的）。
        #
        # ``scope_setup`` 留着：它是**绑定**那一件事的位置（1.0 的 ``scope_attach``），
        # reuse 不重建或修改空间，只记录「这一轮绑在哪个 scope 上」。
        if request.mode == "reuse":
            phases: list[tuple[str, Callable[[RunState, RunRequest], None]]] = [
                ("model_deploy", self._phase_model_deploy),
                ("scope_setup", self._phase_scope_setup),
                ("qa_eval", self._phase_qa_eval),
                ("gpu_metrics", self._phase_gpu_metrics),
                ("aggregate", self._phase_aggregate),
            ]
        else:
            phases = [
                ("model_deploy", self._phase_model_deploy),
                ("scope_setup", self._phase_scope_setup),
                ("identity_seed", self._phase_identity_seed),
                ("photo_import", self._phase_photo_import),
                ("pipeline_processing", self._phase_processing),
                ("qa_eval", self._phase_qa_eval),
                ("gpu_metrics", self._phase_gpu_metrics),
                ("aggregate", self._phase_aggregate),
            ]
        if request.mode == "build":
            phases = [(name, phase) for name, phase in phases if name != "qa_eval"]
        if request.recover_pipeline:
            phases.insert(2, ("pipeline_processing", self._phase_processing))
        state.set("status", "running")
        state.set("started_at", now_iso())
        state.set("hardware_snapshots", {"start": self._hardware_snapshot(), "end": None})
        if sampling:
            self.writer.reset_gpu_samples(run_id)
            sampler.start()
        current: str | None = None
        terminal_status = "failed"
        try:
            for name, phase in phases:
                if state.cancelled:
                    raise RunCancelledError(f"cancelled before phase {name}")
                current = name
                state.set("current_phase", name)
                state.phase_start(name)
                if sampling and name in {"photo_import", "pipeline_processing", "qa_eval"}:
                    sampler.sample_once()
                phase(state, request)
                state.persist()
                if (
                    request.recover_pipeline
                    and name == "pipeline_processing"
                    and (state.get("phases") or {}).get(name, {}).get("status") != "done"
                ):
                    raise RuntimeError("pipeline recovery is incomplete; QA has not started")
            partial = any(
                bucket.get("status") == "partial" for bucket in (state.get("phases") or {}).values()
            )
            terminal_status = "completed_with_errors" if partial else "completed"
        except RunCancelledError as exc:
            # **取消与失败必须分开**：一次主动取消落到 ``failed`` 会让读侧把它当成
            # 「这轮评测炸了」，而事实是有人叫停了它（1.0 ``:2417`` 的同一条区分）。
            if current:
                state.record_phase(current, "status", "cancelled")
                state.record_phase(current, "error", str(exc))
            terminal_status = "cancelled"
            state.set("cancelled_phase", current)
        except Exception as exc:  # noqa: BLE001 —— 1.0 ``:2404``：任何相位异常都收成 failed
            if current:
                state.phase_failed(current, str(exc))
            terminal_status = "failed"
            state.set("failed_phase", current)
            state.set("fatal_error", str(exc))
            if isinstance(exc, RequestOutcomeUnknownError):
                state.set("fatal_error_details", exc.facts)
                if current:
                    state.record_phase(current, "request_failure", exc.facts)
        finally:
            try:
                if sampling:
                    sampler.stop()
                    # The last in-flight sample may finish after gpu_metrics was
                    # aggregated. Persist statistics over the same complete raw set.
                    if (state.get("phases") or {}).get("gpu_metrics", {}).get("status") == "done":
                        for key, value in sampler.aggregate().items():
                            state.record_phase("gpu_metrics", key, value)
                    else:
                        # Cancellation keeps the observations already collected,
                        # including persistence failures, without claiming a full run.
                        state.phase_done(
                            "gpu_metrics",
                            {
                                **sampler.aggregate(),
                                "status": "partial",
                                "partial": True,
                                "collection_end_reason": terminal_status,
                            },
                        )
                if request.mode in {"full", "build"} or request.recover_pipeline:
                    build_phases = state.get("phases") or {}
                    build_ready = all(
                        (build_phases.get(key) or {}).get("status") == "done"
                        for key in (
                            ("pipeline_processing",)
                            if request.recover_pipeline
                            else ("identity_seed", "photo_import", "pipeline_processing")
                        )
                    )
                    state.set(
                        "scope_build",
                        {
                            "status": "ready" if build_ready else "incomplete",
                            "embedding": self.runtime_snapshot.connection().get("embedding")
                            if self.runtime_snapshot
                            else None,
                            "source_run_id": run_id,
                        },
                    )
                snapshots = dict(state.get("hardware_snapshots") or {})
                snapshots["end"] = self._hardware_snapshot()
                # 终态也是读侧停止轮询/归档、套件允许下一轮启动的信号。
                # 采样与末尾观测完成前不能提前发布，否则终态raw仍会继续变化。
                with state.lock:
                    state.set("hardware_snapshots", snapshots)
                    live = state.data.get("telemetry_live")
                    if isinstance(live, dict):
                        integrity = (state.data.get("phases", {}).get("gpu_metrics") or {}).get(
                            "sampling_integrity", {}
                        )
                        live["status"] = (
                            "stop_pending" if integrity.get("stop_pending_threads") else "stopped"
                        )
                    state.set("current_phase", None)
                    state.set("finished_at", now_iso())
                    state.set("status", terminal_status)
                    summary = effective_summary(state.data)
                    state.set("summary", summary)
                    state.set("run_valid", summary["run_valid"])
            finally:
                state.stop_persist_writer()
        return state.data

    # ---- 状态与落盘 ---------------------------------------------------------

    def _default_scope_id(self, album_id: str, model_profile: str) -> str:
        """1.0 ``:2646``：``PhotoBench-{时间戳}-{album}-{模型}``，截到 100 字符。

        2.0 里这个名字同时是 **scope id**（在 scope_setup 显式登记用途）
        ——1.0 的 ``POST /api/memory-spaces`` 收 ``{name}``
        并由服务端造 id。所以这里生成的就是 id 本身，读侧看到的 ``scope_id`` 与
        ``scope_name`` 会是同一个串（1.0 是两个不同的值）。**这条差异登记在行为基线里**：
        靠 scope 名字做正则解析的下游（1.0 的 ``_build_reuse_bases`` ``:1073``）在 2.0
        拿到的形状不同。
        """
        stamp = time.strftime("%Y%m%d-%H%M%S")
        return f"PhotoBench-{stamp}-{safe_slug(album_id)}-{safe_slug(model_profile)[-40:]}"[:100]

    def _initial_state(
        self,
        run_id: str,
        request: RunRequest,
        manifest: dict[str, Any],
        scope_id: str,
        album_id: str,
    ) -> dict[str, Any]:
        if request.frozen_qa_snapshot is not None:
            snapshot = copy.deepcopy(dict(request.frozen_qa_snapshot))
            if snapshot.get("album_id") != album_id or snapshot.get("qa_set") != request.qa_set:
                raise ValueError("resumed QA snapshot belongs to another dataset")
            if qa_fingerprint(snapshot["rows"]) != snapshot.get("definition_sha256"):
                raise ValueError("resumed QA snapshot fingerprint mismatch")
        else:
            rows = [] if request.mode == "build" else self.albums.qa_rows(album_id, request.qa_set)
            snapshot = {
                "album_id": album_id,
                "qa_set": request.qa_set,
                **copy.deepcopy((manifest.get("qa_set_versions") or {}).get(request.qa_set) or {}),
                "definition_sha256": qa_fingerprint(rows),
                "rows": copy.deepcopy(rows),
            }
        from photobench.domain.datasets.validation import require_valid_targets

        # Validate new input before import/Agent work. Recovery keeps its frozen protocol.
        preflight = (
            require_valid_targets(snapshot["rows"], manifest) if request.frozen_qa_snapshot is None else None
        )
        metadata = {}
        if request.frozen_qa_snapshot is None and any(
            uses_readable_metadata(c) for c in request.scoring_configs.values()
        ):
            metadata["gt_metadata_snapshot"] = self.albums.gt_metadata_snapshot(album_id)
        return {
            **metadata,
            "qa_snapshot": snapshot,
            "qa_validation": preflight,
            "resume_context": copy.deepcopy(request.resume_context),
            "retest_context": copy.deepcopy(request.retest_context),
            "metrics_contract_version": 2,
            "build_revision": self.runtime_snapshot.build_revision
            if self.runtime_snapshot
            else "development",
            "runtime_snapshot": self.runtime_snapshot.connection() if self.runtime_snapshot else None,
            "run_id": run_id,
            # **这两个键以前是硬编码的**（``"full"`` / ``"created_by_import"``），
            # 所以 run.json 里的 mode 永远是 full——复用过的 run 与新建的 run
            # 在事后分析时完全分不出来。
            "mode": request.mode,
            "scope_source": "reused" if request.mode == "reuse" else "created_by_import",
            # 1.0 的形状：``scope_id`` 是这一轮实际绑的空间，``existing_scope_id`` 是
            # 调用方**传进来要求复用**的那个。full 模式下没有后者。
            "existing_scope_id": scope_id if request.mode == "reuse" else None,
            "album_id": album_id,
            "album_name": manifest.get("album_name"),
            "model_profile": request.model_profile,
            "graph_enabled": request.graph_enabled,
            "reasoning": request.reasoning,
            "graph_baseline_run_id": request.graph_baseline_run_id or None,
            "model_name": None,
            "endpoint_model": request.endpoint_model or None,
            "model_identity": {"status": "pending"},
            "snapshot_source": request.snapshot_source,
            "execution_budgets": (
                self.runtime_snapshot.connection().get("execution_budgets") if self.runtime_snapshot else None
            ),
            "qa_set": request.qa_set,
            "qa_count": len(snapshot["rows"]),
            "scope_id": scope_id,
            "scope_name": scope_id,
            "sentrix_url": request.sentrix_url,
            "manager_url": request.manager_url or None,
            "model_base_url": request.model_base_url or None,
            # 1.0 ``:1977``：这两个是读侧与运维判断「这轮的数字是什么口径」的入口
            # （``run_list_entry`` 会取它们）。
            "telemetry_source": self.telemetry_source or None,
            "telemetry_history_enabled": self.telemetry_history_enabled,
            "runtime_framework": request.runtime_framework or "generic",
            "judge_url": request.judge_url
            or (self.judge_settings.judge_url if self.judge_settings else "")
            or None,
            "judge_model": request.judge_model
            or (self.judge_settings.judge_model if self.judge_settings else "")
            or None,
            "judge_provider_id": request.judge_provider_id
            or (self.judge_settings.judge_provider_id if self.judge_settings else ""),
            "judge_prompts": dict(request.judge_prompts),
            "judge_use_gt_images": request.judge_use_gt_images,
            "scoring_configs": copy.deepcopy(dict(request.scoring_configs)),
            "scoring_profiles": list(request.scoring_configs),
            **copy.deepcopy(dict(request.prior_scoring)),
            "evaluation_options": dict(request.evaluation_options),
            "evaluation_prompts": dict(request.evaluation_prompts),
            "evidence_judge_enabled": request.evidence_judge_enabled,
            "rejudge": None,
            "memory_profile": None,
            "input_integrity": (
                copy.deepcopy(request.resume_context["source_input_integrity"])
                if request.resume_context and request.resume_context.get("source_input_integrity")
                else self.albums.integrity(
                    album_id,
                    manifest,
                    ""
                    if request.mode == "build" or request.frozen_qa_snapshot is not None
                    else request.qa_set,
                )
            ),
            "hardware_snapshots": {"start": None, "end": None},
            "status": "pending",
            "created_at": now_iso(),
            "started_at": None,
            "finished_at": None,
            "phases": {},
            "items": [dict(item) for item in request.prior_items],
            "summary": {},
            "run_valid": None if request.mode == "build" else False,
            "fatal_error": None,
        }

    def _persist(self, run_id: str, state: RunState) -> None:
        """请求一份快照。``run_id`` 保留只为让调用点不必改——写线程知道自己的 run。"""
        del run_id
        state.persist()

    def _build_judge(self, request: RunRequest, state: RunState) -> JudgeRunner | None:
        """按「请求覆盖 > 配置默认」造一个 ``JudgeRunner``；两者都没有就是不判分。

        **不判分是一条合法路径**，不是错误：用例与「只想跑链路不要分数」的部署都走它。
        ``cancel`` 传的是这一轮的取消信号，所以 judge 的退避与限流等待可取消。
        """
        defaults = self.judge_settings
        if self.http is None:
            return None
        judge_url = request.judge_url or (defaults.judge_url if defaults else "")
        judge_model = request.judge_model or (defaults.judge_model if defaults else "")
        if not judge_url or not judge_model:
            return None
        prompts = request.judge_prompts or {}
        return JudgeRunner(
            http=self.http,
            judge_url=judge_url,
            judge_model=judge_model,
            judge_api_key=request.judge_api_key or (defaults.judge_api_key if defaults else ""),
            answer_quality_prompt=prompts.get("answer_quality")
            or (defaults.answer_quality_prompt if defaults else None),
            task_judge_prompt=prompts.get("task_decision")
            or (defaults.task_judge_prompt if defaults else None),
            evidence_judge_prompt=prompts.get("evidence")
            or (defaults.evidence_judge_prompt if defaults else None),
            evidence_enabled=bool(
                request.evidence_judge_enabled or (defaults.evidence_enabled if defaults else False)
            ),
            judge_use_gt_images=request.judge_use_gt_images,
            evaluation_options=request.evaluation_options,
            evaluation_prompts=request.evaluation_prompts,
            sentrix_url=request.sentrix_url,
            cancel=state.cancel_event,
            inline_images=self.inline_images,
        )

    def _sample_writer(self, state: RunState) -> Callable[[dict[str, Any]], None]:
        """更新最新值与全程峰值；仅在本轮启用历史时追加原始 JSONL。

        实时窗口随记录模式关闭或限制为 240 点；独立发布线程覆盖保存瘦快照。
        """

        def on_sample(sample: dict[str, Any]) -> None:
            if state.get("finished_at"):
                return
            phase = str(state.get("current_phase") or "unassigned")
            label = PHASE_LABELS.get(phase, phase)
            sample.setdefault("phase", phase)
            sample.setdefault("phase_label", label)
            history_enabled = bool(state.get("telemetry_history_enabled", self.telemetry_history_enabled))
            if history_enabled:
                self.writer.append_gpu_sample(state.run_id, dict(sample))
            live = state.mutate("telemetry_live")
            with state.lock:
                if state.data.get("finished_at"):
                    return
                live["history_enabled"] = history_enabled
                live["statistics_mode"] = "streaming_v1"
                apply_live_sample(
                    live,
                    sample,
                    phase,
                    label,
                    tail=LIVE_TELEMETRY_TAIL_POINTS,
                    record_history=history_enabled,
                )
                if sample.get("llama_server_args") and not state.data.get("llama_server_args"):
                    state.data["llama_server_args"] = sample.get("llama_server_args")

        return on_sample

    def _publish_partial_gpu_metrics(self, state: RunState, partial: dict[str, Any]) -> None:
        """1.0 ``_refresh_gpu_metrics_phase``（``:2209``）：让 GPU 卡片是活的。

        **已经 ``done`` / ``skipped`` 的相位不再被覆盖**——那说明聚合已经由
        ``_phase_gpu_metrics`` 写过，滚动值把它盖回去会让最终数字随机停在某一秒。
        """
        existing = (state.get("phases") or {}).get("gpu_metrics") or {}
        if existing.get("status") in {"done", "skipped"} or state.get("finished_at"):
            return
        if not partial.get("samples_count"):
            return
        partial.update(
            {
                "status": "running",
                "partial": True,
                "started_at": existing.get("started_at") or now_iso(),
                "updated_at": now_iso(),
                "llama_server_args": state.get("llama_server_args"),
            }
        )
        with state.lock:
            current = state.data.setdefault("phases", {}).get("gpu_metrics") or {}
            if current.get("status") not in {"done", "skipped"} and not state.data.get("finished_at"):
                state.data["phases"]["gpu_metrics"] = partial
            else:
                return
            view = copy.deepcopy(
                {
                    "run_id": state.run_id,
                    "started_at": state.data.get("started_at"),
                    "telemetry_live": state.data.get("telemetry_live", {}),
                    "gpu_metrics": partial,
                    "llama_server_args": state.data.get("llama_server_args"),
                }
            )
        self.writer.write_telemetry_view(state.run_id, view)

    def _sampling_enabled(self) -> bool:
        return os.environ.get("PHOTOBENCH_DISABLE_GPU_SAMPLING", "0") != "1"

    def _hardware_snapshot(self) -> dict[str, Any]:
        """1.0 ``:2303``：run 开始/结束时各采一次硬件与模型状态。

        与 1.0 的差别：1.0 在 ``use_cloud_model`` / ``telemetry_source == "unavailable"``
        时**整段跳过**。2.0 没有那两个标志（``select_runtime_providers`` 还没搬），
        所以改成「探不到就如实记 status」——1.0 对遥测的既定口径本来就是
        「探不到报 unavailable，绝不用 0 顶替」（``domain/runtime/ports.py`` 的注释）。
        """
        snapshot: dict[str, Any] = {"captured_at": now_iso()}
        try:
            snapshot["manager"] = self.lifecycle.state()
        except Exception as exc:  # noqa: BLE001
            snapshot["manager_error"] = str(exc)
        try:
            gpu = self.telemetry.gpu_stats()
            snapshot["gpu"] = (gpu.get("data") or {}).get("gpus") or []
            if gpu.get("status") != "available":
                snapshot["gpu_status"] = gpu
        except Exception as exc:  # noqa: BLE001
            snapshot["gpu_error"] = str(exc)
        try:
            memory = self.telemetry.process_memory()
            snapshot["process_memory"] = memory.get("data") if memory.get("status") == "available" else None
            if memory.get("status") != "available":
                snapshot["process_memory_status"] = memory
        except Exception as exc:  # noqa: BLE001
            snapshot["process_memory_error"] = str(exc)
        return snapshot

    # ---- model_deploy -------------------------------------------------------

    def _phase_model_deploy(self, state: RunState, request: RunRequest) -> None:
        """1.0 ``:2526``。

        **``LifecycleProvider.start`` / ``.stop`` 的唯一生产调用者。** 管理器没配时
        径直记 ``not_applicable``：1.0 用的是 ``use_cloud_model`` 那个开关，2.0 没有
        云端模型，判据换成「有没有 manager_url」——没有管理器就没有可起停的东西，
        与 1.0 的云端分支在语义上是同一件事。

        **1.0 的第 4 步（``bind-runtime`` 把 Sentrix 指向新模型）在 2.0 变成「重启 2.0」**
        （S9c · T923 / 裁决③）：2.0 的 ``vlm_base_url`` 是启动时从 Settings 读死的
        （``apps/api/src/sentrix/bootstrap/container.py`` 的
        ``ServedModel(settings.vlm_base_url)``），端点换不了，只能换一个环境变量再起一个
        进程。这一段的 ``gamma_sync`` 现在是真的（``_sync_sentrix_endpoint``），不再是
        占位——**两个分支都要做**：没有 Manager 的「外部端点」正是 153 上的形态，
        而 2.0 的助手用哪个模型只由它自己的 ``vlm_base_url`` 决定，与有没有 Manager 无关。
        """
        if (
            (request.mode == "reuse" and not request.switch_model)
            or request.model_profile == "__current__"
            or not request.manager_url
        ):
            if request.switch_model and request.endpoint_model:
                models = self.inference.list_models().get("models") or []
                if not models or models[0] != request.endpoint_model:
                    raise ValueError("所选模型与产品端点实际使用的模型不一致，请选择该模型的专用端点")
            state.phase_done(
                "model_deploy",
                {
                    "source": "external_endpoint",
                    "deployment_mode": "external_model_manager_not_configured",
                    "manager_status": "not_applicable",
                    "model_base_url": request.model_base_url or None,
                    "gamma_sync": self._sync_sentrix_endpoint(request),
                    "model_identity": self._record_model_identity(state, request),
                },
            )
            return
        started = time.perf_counter()
        stop_seconds = 0.0
        # 1.0 ``:2547``：卸载失败不阻断装载——没在跑的模型本来就停不掉。
        with contextlib.suppress(Exception):
            stop_seconds = self._timed(lambda: self.lifecycle.stop({"timeout": 60}, timeout=90))
        self._cancel_wait(MODEL_COOLDOWN_SECONDS)
        load_started = time.perf_counter()
        start_error: Exception | None = None
        for attempt, backoff in enumerate(MODEL_START_BACKOFF_SECONDS):
            try:
                self.lifecycle.start({"profile": request.model_profile, "wait_ready": False}, timeout=120)
                start_error = self._wait_model_ready(request)
                if start_error is None:
                    break
            except RunCancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                start_error = exc
            if attempt < len(MODEL_START_BACKOFF_SECONDS) - 1:
                self._cancel_wait(backoff)
        if start_error is not None:
            raise RuntimeError(
                f"model manager /start failed after {len(MODEL_START_BACKOFF_SECONDS)} attempts: "
                f"{start_error}"
            ) from start_error
        load_seconds = time.perf_counter() - load_started
        manager_state = self.lifecycle.state()
        health_error = self._probe_model_endpoint(manager_state, request)
        if health_error is not None:
            raise health_error
        state.phase_done(
            "model_deploy",
            {
                "model_identity": self._record_model_identity(state, request),
                "source": "managed",
                "deployment_mode": "model_manager",
                "manager_status": "ready",
                "unload_seconds": round(stop_seconds, 1),
                "load_seconds": round(load_seconds, 1),
                "model_probe": self._model_probe(manager_state, request),
                "gamma_sync": self._sync_sentrix_endpoint(request),
                "total_seconds": round(time.perf_counter() - started, 1),
                "model_state": {
                    key: manager_state.get(key)
                    for key in (
                        "profile",
                        "served_model_name",
                        "port",
                        "dtype",
                        "quantization",
                        "max_model_len",
                        "max_num_seqs",
                    )
                },
            },
        )

    def _sync_sentrix_endpoint(self, request: RunRequest) -> dict[str, Any]:
        """1.0 第 4 步（``bind-runtime``，``:2611``）的 2.0 落地：把 2.0 指到本轮端点。

        **失败要中断整轮，这一条与 1.0 刻意不同。** 1.0 的 ``bind-runtime`` 只是同步一个
        **缓存**——Sentrix 的答题用的是它自己的直连端点，同步失败最多让 grep 慢一点，
        所以 1.0 把异常收进 ``gamma_sync.error`` 就继续跑（``:2613``）。2.0 不是：
        **助手的答案由 2.0 用自己的 ``vlm_base_url`` 产出**，重启失败意味着这一轮
        评测的每一个答案都来自另一个模型——继续跑只会产出一份**标着 A 模型、其实是
        B 模型**的结果。那正是本项目最不想要的那种错。所以：真重启过（``restarted``）
        却没起来 → 抛，让 ``model_deploy`` 记 ``failed``。

        「本来就不用换」（``restarted=False``）不是失败，照常记结果——没有 Manager、
        端点又正好对得上，是 153 上最常见的形态。
        """
        if not request.switch_model:
            # reuse/冻结运行明确不切服务：切换等于把被测记忆与答题模型一起改掉。
            # 冻结 run 仍核对实际配置；没有冻结规格时只报告“未请求切换”。
            result = {
                "ok": True,
                "restarted": False,
                "endpoint": request.model_base_url or "",
                "reason": "model_switch_not_requested",
            }
            if self.runtime_snapshot is None:
                return result
            observed = self.client.diagnostics()
        else:
            if self.sentrix_switch is None:
                if self.runtime_snapshot is not None:
                    raise RuntimeError("Frozen run requires a wired product configuration verifier")
                return {
                    "ok": False,
                    "error": "sentrix process controller is not wired",
                    "restarted": False,
                }
            observed = self.client.diagnostics()
            actual = str((observed.get("runtime_configuration") or {}).get("vlm_base_url") or "")
            if _same_model_endpoint(actual, request.model_base_url):
                result = {"ok": True, "restarted": False, "endpoint": actual, "reason": "verified_live_endpoint"}
            else:
                outcome = self.sentrix_switch.ensure_endpoint(request.model_base_url)
                if not outcome.ok:
                    raise RuntimeError(
                        f"could not point Sentrix at {outcome.endpoint or '(none)'}: {outcome.error}"
                    )
                result = outcome.to_state()
                observed = self.client.diagnostics() if self.runtime_snapshot is not None else {}
        if self.runtime_snapshot is not None:
            expected = self.runtime_snapshot.connection()
            effective = observed.get("runtime_configuration")
            if not isinstance(effective, dict):
                raise RuntimeError("Sentrix did not report effective runtime configuration")
            mismatches = []
            observed_vlm = str(effective.get("vlm_base_url", ""))
            expected_vlm = str(expected["model_base_url"])
            if not _same_model_endpoint(observed_vlm, expected_vlm):
                mismatches.append("vlm_base_url")
            embedding = expected.get("embedding") or {}
            mode = embedding.get("mode")
            pairs = (
                {"wemm_url": "wemm_url"}
                if mode == "unified_multimodal"
                else {"text_url": "text_embedder_url", "image_url": "legacy_clip_url"}
            )
            if mode and effective.get("embedding_scheme") != (
                "wemm" if mode == "unified_multimodal" else "legacy"
            ):
                mismatches.append("embedding_scheme")
            for source, target in pairs.items():
                if embedding.get(source) and str(embedding[source]).rstrip("/") != str(
                    effective.get(target, "")
                ).rstrip("/"):
                    mismatches.append(target)
            for key, value in (expected.get("product_settings") or {}).items():
                if effective.get(key) != value:
                    mismatches.append(key)
            if (
                expected.get("required_build_revision")
                and observed.get("build_revision") != expected["required_build_revision"]
            ):
                mismatches.append(
                    f"build_revision (expected={expected['required_build_revision']}, "
                    f"actual={observed.get('build_revision')})"
                )
            if mismatches:
                raise RuntimeError("Sentrix effective configuration mismatch: " + ", ".join(mismatches))
            result["runtime_configuration"] = effective
            result["build_revision"] = observed.get("build_revision")
        return result

    def _record_model_identity(self, state: RunState, request: RunRequest) -> dict[str, Any]:
        from photobench.domain.runs.execution import model_identity

        requested = (
            str(self.runtime_snapshot.connection().get("endpoint_model") or "")
            if self.runtime_snapshot
            else ""
        )
        if requested == "__current__":
            requested = ""
        try:
            identity = model_identity(self.inference.list_models(), requested)
        except Exception as exc:
            identity = {"status": "unavailable", "reason": str(exc), "source": "endpoint_models"}
        identity["observed_at"] = now_iso()
        state.set("model_identity", identity)
        state.set("model_name", identity.get("display_name"))
        return identity

    def _cancel_wait(self, seconds: float) -> None:
        """等一段时间；被取消就抛 ``RunCancelledError``。1.0 ``self._cancel.wait(...)``。

        S9b-2 如实记过「``_wait_model_ready`` 与 ``_await_turn`` 的等待不是取消感知的」
        ——这里还清：等待走 ``Event.wait``，取消立刻打断，而不是「下一次循环才看到」。

        **``sleep`` 被注入过时走注入的那个**。用例注入 ``lambda _: None`` 是为了不真等
        （否则 5 秒冷却 + 3 秒轮询 × 每条用例会把秒级的用例拖成分钟级），而
        ``Event.wait`` 不吃这个替身。两种模式下**取消语义是同一份**：真等待时由
        ``Event.wait`` 的返回值给，假等待时由等待后的 ``is_set()`` 给——不会出现
        「用例里能取消、生产里不能」。
        """
        state = self._state
        event = state.cancel_event if state is not None else None
        if event is not None and self.sleep is _DEFAULT_SLEEP:
            if event.wait(seconds):
                raise RunCancelledError("cancelled while waiting")
            return
        self.sleep(seconds)
        if event is not None and event.is_set():
            raise RunCancelledError("cancelled while waiting")

    def _wait_model_ready(self, request: RunRequest) -> Exception | None:
        """1.0 ``:2471``：轮询 Manager 状态，再用一次探活确认端点真的在答。

        返回 ``None`` 表示就绪，返回异常表示这一轮没等到。1.0 用 ``self._cancel``
        的 ``wait`` 做取消感知——S9b-3 接上取消路由后这里是真的可取消的。
        """
        deadline = time.monotonic() + MODEL_READY_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            try:
                manager_state = self.lifecycle.state() or {}
            except Exception as exc:  # noqa: BLE001
                manager_state = {}
                if time.monotonic() >= deadline:
                    return exc
            served = {manager_state.get("profile"), manager_state.get("served_model_name")}
            if request.model_profile in served:
                probe = self._probe_model_endpoint(manager_state, request, timeout=20)
                if probe is None:
                    return None
            self._cancel_wait(2.0)
        return TimeoutError(f"model not ready within {MODEL_READY_TIMEOUT_SECONDS}s")

    def _probe_model_endpoint(
        self, manager_state: dict[str, Any], request: RunRequest, timeout: int = 180
    ) -> Exception | None:
        """1.0 ``:2496``：打一次最小对话确认端点活着。

        1.0 用 ``request_json`` 手拼 ``{root}/v1/chat/completions``；2.0 走
        ``InferenceProvider.chat``——**这正是那个端口存在的理由**（避免每个调用点
        自己拼 OpenAI 路径）。返回 ``None`` 表示通，返回异常表示不通。
        """
        deadline = time.monotonic() + timeout
        model = str(manager_state.get("served_model_name") or request.model_profile)
        while True:
            try:
                self.inference.chat(
                    {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1},
                    timeout=30,
                )
                return None
            except Exception as exc:  # noqa: BLE001
                if time.monotonic() >= deadline:
                    return RuntimeError(f"model endpoint did not become ready within {timeout}s: {exc}")

    def _model_probe(self, manager_state: dict[str, Any], request: RunRequest) -> dict[str, Any]:
        """1.0 ``model_probe``（``:809``）：流式测 TTFT 与吞吐。

        1.0 自己拼 ``/v1/chat/completions`` 并逐行解析 SSE；2.0 用
        ``InferenceProvider.chat_stream``——**这是那个端口的第一个生产调用者**
        （``domain/runtime/ports.py`` 的注释说它的返回类型是「逐行的迭代器」，
        正是为这段代码准备的）。探测失败不抛：1.0 ``:2635`` 把它收进 ``{"error": ...}``
        然后照常跑完整轮。
        """
        model = str(manager_state.get("served_model_name") or request.model_profile)
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "Hello, how are you? Please reply briefly."}],
            "max_tokens": 128,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        try:
            started = time.perf_counter()
            ttft: float | None = None
            content_tokens = 0
            usage: dict[str, Any] = {}
            for line in self.inference.chat_stream(payload, timeout=60):
                chunk = _parse_sse_line(line)
                if chunk is None:
                    continue
                choices = chunk.get("choices") or []
                delta = choices[0].get("delta", {}) if choices else {}
                if delta.get("content"):
                    if ttft is None:
                        ttft = (time.perf_counter() - started) * 1000
                    content_tokens += 1
                if chunk.get("usage"):
                    usage = chunk["usage"]
            total_ms = (time.perf_counter() - started) * 1000
            completion_tokens = usage.get("completion_tokens", content_tokens)
            return {
                "ttft_ms": round(ttft, 1) if ttft else None,
                "total_ms": round(total_ms, 1),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": completion_tokens,
                "tokens_per_second": round(completion_tokens / total_ms * 1000, 1) if total_ms > 0 else 0,
            }
        except Exception as exc:  # noqa: BLE001 —— 1.0 ``:2635``
            return {"error": str(exc)}

    @staticmethod
    def _timed(action: Callable[[], Any]) -> float:
        started = time.perf_counter()
        action()
        return time.perf_counter() - started

    # ---- scope_setup --------------------------------------------------------

    def _phase_scope_setup(self, state: RunState, request: RunRequest) -> None:
        """先登记空间用途再种人物/导入；失败阻断后续阶段，避免落成家庭空间。"""
        if request.mode != "reuse":
            space = self.client.ensure_space(
                scope_id=str(state.get("scope_id")),
                name=str(state.get("scope_name")),
                kind="benchmark",
            )
            if space.get("id") != state.get("scope_id") or space.get("kind") != "benchmark":
                raise RuntimeError("benchmark memory space registration was not confirmed")
        state.phase_done(
            "scope_setup",
            {
                "scope_id": state.get("scope_id"),
                "scope_name": state.get("scope_name"),
                "created_by": "existing_scope" if request.mode == "reuse" else "explicit_registration",
            },
        )

    # ---- identity_seed ------------------------------------------------------

    def _phase_identity_seed(self, state: RunState, request: RunRequest) -> None:
        """1.0 ``:2684``。

        **批量 → 逐个。** 1.0 的 ``POST /api/people/seed-batch`` 一次带 N 个人 + N 张
        参考图；2.0 只有 ``POST /people/seed``。**失败不中断整批**照搬 1.0 的语义
        （1.0 从 ``results`` 里过滤掉带 ``error`` 的条目，整段不抛），所以这里逐个人
        ``try/except`` 并把错误记进 ``details``——一个人种不上不该让整轮评测没有结果，
        但那条错误必须留在 run.json 里，否则「模型答不出明明」与「明明根本没入库」
        看起来一模一样。
        """
        started = time.perf_counter()
        scope_id = str(state.get("scope_id"))
        manifest = self.albums.manifest(str(state.get("album_id")))
        entity_by_name: dict[str, str] = {}
        details: list[dict[str, Any]] = []
        for face in manifest.get("faces") or []:
            name = str(
                face.get("canonical_name") or face.get("family_role") or (face.get("aliases") or ["未知"])[0]
            )
            relative = str(face.get("ref_image") or "")
            if not relative:
                details.append({"name": name, "error": "manifest 里这条 face 没有 ref_image"})
                continue
            try:
                content = self.albums.read_file(str(state.get("album_id")), relative)
                result = self.client.seed_person(
                    scope_id=scope_id,
                    name=name,
                    family_role=str(face.get("family_role") or ""),
                    aliases=[str(alias) for alias in face.get("aliases") or []],
                    file_name=relative.rsplit("/", 1)[-1],
                    content=content,
                    graph_enabled=request.graph_enabled,
                )
            except Exception as exc:  # noqa: BLE001 —— 单人失败不中断整批，见 docstring
                details.append({"name": name, "ref_image": relative, "error": str(exc)})
                continue
            entity_id = str(result.get("entity_id") or "")
            if entity_id:
                entity_by_name[name] = entity_id
            details.append(
                {
                    "name": name,
                    "entity_id": entity_id or None,
                    "cluster_id": result.get("cluster_id"),
                    "face_count": result.get("face_count"),
                    "photos_without_faces": result.get("photos_without_faces"),
                }
            )
        relationship_import: dict[str, Any] = {"status": "not_configured", "requested": 0}
        relationships = manifest.get("family_relationships") or []
        if relationships:
            try:
                relationship_import = dict(
                    self.client.import_relationships(
                        scope_id=scope_id,
                        relationships=list(relationships),
                        entity_by_name=entity_by_name,
                        graph_enabled=request.graph_enabled,
                    )
                )
            except Exception as exc:  # noqa: BLE001 —— 与种身份同一个形状
                relationship_import = {"status": "failed", "error": str(exc)}
        state.phase_done(
            "identity_seed",
            {
                "upload_seconds": round(time.perf_counter() - started, 3),
                "seeded_count": len(entity_by_name),
                "failed_count": sum(1 for item in details if item.get("error")),
                "details": details,
                "entity_by_name": entity_by_name,
                "family_relationship_import": relationship_import,
            },
        )

    # ---- photo_import -------------------------------------------------------

    def _phase_photo_import(self, state: RunState, request: RunRequest) -> None:
        """1.0 ``:2733`` 的 2.0 版：**按目录只导入资产**。

        1.0 把 manifest 列的每个文件按 8 个一块上传到 ``POST /api/import``，再调
        ``/api/ingest-batches/{id}/complete`` 收尾。新版 2.0 用 ``/imports/assets`` 收一个
        **服务端目录**，只落资产；完整处理由下一相位的 ``/pipeline/process`` 执行。

        于是「哪些文件被导了」的权威从 manifest 变成了目录内容——这是 2.0 端点形状
        决定的（``ImportAlbum.execute`` 用 ``root.iterdir()`` 非递归扫后缀
        ``import_album.py:100``）。manifest 仍然决定**导哪几个目录**
        （``import_directories``），而 manifest 里缺失的文件由
        ``input_integrity.missing_files`` 单独记录。
        """
        started = time.perf_counter()
        state.set("current_phase", "photo_import")
        scope_id = str(state.get("scope_id"))
        album_id = str(state.get("album_id"))
        manifest = self.albums.manifest(album_id)
        directories = import_directories(manifest)
        total_media = len(album_media_entries(manifest))
        accepted = 0
        deduplicated = 0
        events = 0
        summarized = 0
        failures: list[dict[str, Any]] = []
        timings_total: dict[str, float] = {}
        per_directory: list[dict[str, Any]] = []
        pipeline_asset_ids: list[str] = []
        processed = 0
        state.record_phase(
            "photo_import",
            "execution_mode",
            "explicit" if getattr(self.client, "supports_explicit_pipeline", False) else "legacy",
        )
        state.record_phase("photo_import", "total_media", total_media)
        state.record_phase("photo_import", "processed_count", 0)
        state.record_phase(
            "photo_import",
            "progress",
            {"processed": 0, "total": total_media, "failed": 0, "skipped": 0},
        )
        self._persist(str(state.get("run_id")), state)
        scanned_count: int | None = 0
        for relative in directories:
            # 逐个目录检查取消（1.0 ``:2843``）：一个 7200 秒超时的导入正在跑时，
            # 取消至少要能在**下一个目录之前**生效，而不是等整段结束。
            if state.cancelled:
                raise RunCancelledError("cancelled during photo_import")
            state.record_phase(
                "photo_import",
                "progress",
                {
                    "directories_done": len(per_directory),
                    "directories_total": len(directories),
                    "current_directory": relative,
                    "request_started_at": now_iso(),
                    "status": "waiting_for_synchronous_import",
                },
            )
            state.persist()
            absolute, entry_count = self.albums.import_target(album_id, relative)
            explicit_pipeline = bool(getattr(self.client, "supports_explicit_pipeline", False))
            limit = max(1, entry_count) if explicit_pipeline else min(1000, max(1, entry_count))
            if explicit_pipeline:
                if getattr(self.client, "supports_live_import_progress", False):
                    result, directory_processed = self._import_album_with_progress(
                        state,
                        scope_id=scope_id,
                        directory=absolute,
                        limit=limit,
                        timeout=request.import_timeout,
                        total_media=total_media,
                        processed_before=processed,
                    )
                else:
                    result = self.client.import_assets(
                        scope_id=scope_id, directory=absolute, limit=limit, timeout=request.import_timeout
                    )
                    directory_processed = (
                        int(result.get("imported") or 0)
                        + int(result.get("deduplicated") or 0)
                        + len(result.get("failures") or [])
                    )
                for asset_id in result.get("asset_ids") or []:
                    value = str(asset_id or "").strip()
                    if value and value not in pipeline_asset_ids:
                        pipeline_asset_ids.append(value)
            else:

                def save_progress(observed: dict[str, Any]) -> None:
                    with state.lock:
                        progress = dict(state.mutate("phases")["photo_import"].get("progress") or {})
                        progress.update(observed)
                        state.record_phase("photo_import", "progress", progress)
                    state.persist()

                try:
                    result = import_with_progress(
                        self.client,
                        observe=save_progress,
                        scope_id=scope_id,
                        directory=absolute,
                        limit=limit,
                        timeout=request.import_timeout,
                        cancel_event=state.cancel_event,
                        register_worker=self._background_threads.append,
                    )
                except Exception as error:
                    progress = (state.get("phases") or {}).get("photo_import", {}).get("progress", {})
                    operation_id = progress.get("operation_id")
                    if operation_id:
                        self._cancel_product_operation("import", str(operation_id))
                    if state.cancelled:
                        raise RunCancelledError(f"import cancelled: {error}") from error
                    raise
                directory_processed = (
                    int(result.get("imported") or 0)
                    + int(result.get("deduplicated") or 0)
                    + len(result.get("failures") or [])
                )
            raw_counts = [result.get("imported"), result.get("deduplicated")]
            raw_failures = result.get("failures")
            valid_counts = [
                value
                for value in raw_counts
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0
            ]
            if scanned_count is not None and len(valid_counts) == 2 and isinstance(raw_failures, list):
                scanned_count += sum(valid_counts) + len(raw_failures)
            else:
                scanned_count = None
            # 新接口这里只返回资产导入耗时；兼容旧客户端时仍可能带 prepare/finish，
            # 所以统一累加任意后端 timing 键，历史 run 也能继续展示。
            for key, value in (result.get("timings") or {}).items():
                timings_total[key] = timings_total.get(key, 0.0) + float(value or 0)
            accepted += int(result.get("imported") or 0)
            deduplicated += int(result.get("deduplicated") or 0)
            events += int(result.get("events") or 0)
            summarized += int(result.get("summarized") or 0)
            for failure in result.get("failures") or []:
                if isinstance(failure, dict):
                    failures.append(
                        {
                            "sample_id": failure.get("file_name") or "unknown",
                            "status": "failed",
                            "error_type": "import_error",
                            "reason": str(failure.get("reason") or "Sentrix 拒绝了这张媒体"),
                        }
                    )
            with state.lock:
                directory_progress = copy.deepcopy(state.mutate("phases")["photo_import"].get("progress"))
            per_directory.append(
                {
                    "directory": absolute,
                    "relative": relative,
                    "limit": limit,
                    "imported": result.get("imported"),
                    "deduplicated": result.get("deduplicated"),
                    "events": result.get("events"),
                    "lexical_terms": result.get("lexical_terms"),
                    "summarized": result.get("summarized"),
                    "timings": result.get("timings"),
                    "progress": directory_progress,
                }
            )
            processed += directory_processed
            state.record_phase("photo_import", "accepted_count", accepted)
            state.record_phase("photo_import", "processed_count", processed)
            state.record_phase(
                "photo_import",
                "progress",
                {
                    **dict(state.mutate("phases")["photo_import"].get("progress") or {}),
                    "processed": processed,
                    "total": total_media,
                    "failed": len(failures),
                    "skipped": 0,
                    "directories_done": len(per_directory),
                    "directories_total": len(directories),
                    "request_status": "returned",
                },
            )
            self._persist(str(state.get("run_id")), state)
        state.set("import_accepted_count", accepted)
        if getattr(self.client, "supports_explicit_pipeline", False):
            state.set("pipeline_asset_ids", pipeline_asset_ids)
        phase_result = {
            "total_seconds": round(time.perf_counter() - started, 1),
            # 显式两阶段链下这里恒为 0：关键帧/记忆/图构建全部记到下一相位。
            "pipeline_seconds": (
                0.0
                if getattr(self.client, "supports_explicit_pipeline", False)
                else round(timings_total.get("prepare", 0.0) + timings_total.get("finish", 0.0), 1)
            ),
            "asset_ids": pipeline_asset_ids,
            "timings": {key: round(value, 1) for key, value in timings_total.items()},
            "total_photos": len(manifest.get("photos") or []),
            "total_videos": len(manifest.get("videos") or []),
            "total_media": total_media,
            "processed_count": processed,
            "scanned_count": scanned_count,  # actual product directory scans, including the limit
            "accepted_count": accepted,
            "deduplicated_count": deduplicated,
            "event_count": events,
            "summarized_count": summarized,
            "failed_count": len(failures),
            "error": f"{len(failures)} 个媒体文件导入失败" if failures else None,
            "error_details": failures,
            "directories": per_directory,
        }
        if failures:
            state.phase_partial("photo_import", phase_result)
        else:
            state.phase_done("photo_import", phase_result)

    def _start_phase_request(
        self, call: Callable[[], dict[str, Any]], *, name: str
    ) -> concurrent.futures.Future[dict[str, Any]]:
        """Keep ownership of a synchronous request when cancellation stops waiting."""
        self._cancel_wait(0)
        future: concurrent.futures.Future[dict[str, Any]] = concurrent.futures.Future()

        def invoke() -> None:
            try:
                future.set_result(call())
            except Exception as error:
                future.set_exception(error)

        worker = threading.Thread(target=invoke, name=name, daemon=True)
        self._background_threads.append(worker)
        worker.start()
        return future

    def _import_album_with_progress(
        self,
        state: RunState,
        *,
        scope_id: str,
        directory: str,
        limit: int,
        timeout: int,
        total_media: int,
        processed_before: int,
    ) -> tuple[dict[str, Any], int]:
        """执行同步资产导入，同时从资产列表旁路采样实时数量。

        显式两阶段客户端调用 ``/imports/assets``；兼容客户端仍调用旧 ``/imports``。
        两者都是同步请求，因此放进单 worker，评测端并行查询同一 scope 已落库的资产数，
        让页面在请求返回前也能看到真实进度。
        """
        baseline = 0
        try:
            baseline = len(self.client.list_assets(scope_id=scope_id, limit=None, timeout=60))
        except Exception:  # noqa: BLE001 - 旁路进度失败不能影响导入主链
            baseline = 0

        import_call = (
            self.client.import_assets
            if getattr(self.client, "supports_explicit_pipeline", False)
            else self.client.import_album
        )
        future = self._start_phase_request(
            lambda: import_call(scope_id=scope_id, directory=directory, limit=limit, timeout=timeout),
            name="sentrix-import",
        )
        while not future.done():
            try:
                visible = self.client.list_assets(scope_id=scope_id, limit=None, timeout=3)
                current = max(0, len(visible) - baseline)
                processed = min(total_media, processed_before + current)
                state.record_phase("photo_import", "processed_count", processed)
                state.record_phase(
                    "photo_import",
                    "progress",
                    {"processed": processed, "total": total_media, "failed": 0, "skipped": 0},
                )
                self._persist(str(state.get("run_id")), state)
            except Exception:  # noqa: BLE001 - 进度旁路失败不应杀掉导入请求
                pass
            self._cancel_wait(IMPORT_PROGRESS_POLL_SECONDS)
        result = future.result()

        directory_processed = int(result.get("imported") or 0) + int(result.get("deduplicated") or 0)
        directory_processed += len(result.get("failures") or [])
        final_processed = min(total_media, processed_before + directory_processed)
        state.record_phase("photo_import", "processed_count", final_processed)
        state.record_phase(
            "photo_import",
            "progress",
            {
                "processed": final_processed,
                "total": total_media,
                "failed": len(result.get("failures") or []),
                "skipped": 0,
            },
        )
        self._persist(str(state.get("run_id")), state)
        return result, directory_processed

    # ---- pipeline_processing ------------------------------------------------

    def _phase_processing(self, state: RunState, request: RunRequest) -> None:
        """流水线处理；新客户端执行真实流水线，旧客户端保留状态轮询兼容路径。

        以下正文描述的是旧客户端兼容路径。1.0 同时看两处：``GET /api/assets`` 的状态计数
        与 ``GET /api/ingest-batches/{id}`` 的批次状态。**2.0 没有批次**——导入是同步的，
        请求返回时流水线已经走完
        （``api/routes/timeline.py`` 的 docstring 明说）。所以这里只剩资产那一半，
        判据也只剩一条：连续两次采样都是零待处理。

        「连续两次」不是多余的：1.0 ``:3010`` 的注释解释了它——资产状态行可能晚于
        批次翻转落地（上传与流水线重叠）。2.0 里这个窗口更小，但**判据去掉它就会
        在状态行恰好还没写的瞬间收工**，而那正是这段代码唯一要防的事。
        """
        if getattr(self.client, "supports_explicit_pipeline", False):
            self._phase_processing_explicit(state, request)
            return

        started = time.perf_counter()
        scope_id = str(state.get("scope_id"))
        stall_timeout = self._stall_timeout()
        poll_count = 0
        stable_polls = 0
        assets: list[dict[str, Any]] = []
        terminal_error: str | None = None
        last_progress_at = time.monotonic()
        last_progress_wall = now_iso()
        progress_signature: tuple[Any, ...] | None = None
        while True:
            poll_count += 1
            assets = self.client.list_assets(scope_id=scope_id, limit=None)
            pending = [item for item in assets if item.get("status") in PIPELINE_PENDING_STATUSES]
            failed = [item for item in assets if item.get("status") in PIPELINE_FAILED_STATUSES]
            processed = [item for item in assets if item.get("status") == "processed"]
            status_counts: dict[str, int] = {}
            for asset in assets:
                status = str(asset.get("status") or "unknown")
                status_counts[status] = status_counts.get(status, 0) + 1
            # 停滞判据用**稳定签名**：聚合计数 + 已经离开待处理集合的
            # （id, 终态）对。**待处理集合内部的状态抖动不算进展**——1.0
            # ``:2988-2996`` 的注释解释了为什么：视频在重试环里会在
            # ``video-keyframe-extracting`` 与 ``video-queued`` 之间来回，
            # 按「状态字符串变了」判进展的话，停滞检测会被这个抖动永久击败，
            # 管道挂死而没人发现。2.0 的状态少，但判据不能因此简化。
            non_pending_signature = tuple(
                sorted(
                    (
                        str(asset.get("id") or asset.get("file_name") or index),
                        str(asset.get("status") or "unknown"),
                    )
                    for index, asset in enumerate(assets)
                    if asset.get("status") not in PIPELINE_PENDING_STATUSES
                )
            )
            signature = (len(pending), len(processed), len(failed), non_pending_signature)
            now = time.monotonic()
            if signature != progress_signature:
                progress_signature = signature
                last_progress_at = now
                last_progress_wall = now_iso()
            no_progress_seconds = max(0.0, now - last_progress_at)
            state.record_phase(
                "pipeline_processing",
                "progress",
                {
                    "total": len(assets),
                    "processed": len(processed),
                    "pending": len(pending),
                    "failed": len(failed),
                    "poll_count": poll_count,
                    "status_counts": status_counts,
                    "last_progress_at": last_progress_wall,
                    "no_progress_seconds": round(no_progress_seconds, 1),
                },
            )
            self._persist(str(state.get("run_id")), state)
            if not pending:
                stable_polls += 1
                if stable_polls >= 2:
                    break
            else:
                stable_polls = 0
            if stall_timeout > 0 and no_progress_seconds >= stall_timeout:
                terminal_error = (
                    f"pipeline processing stalled: {no_progress_seconds:.0f}s 内没有资产状态变化"
                    f"（阈值 {stall_timeout}s）；仍有 {len(pending)} 个待处理"
                )
                state.record_phase("pipeline_processing", "status", "stalled")
                state.record_phase("pipeline_processing", "stalled_at", now_iso())
                break
            self._cancel_wait(PIPELINE_POLL_SECONDS)
        failed_assets = [item for item in assets if item.get("status") in PIPELINE_FAILED_STATUSES]
        skipped = [
            item for item in assets if terminal_error and item.get("status") in PIPELINE_PENDING_STATUSES
        ]

        def detail(asset: dict[str, Any], reason: str) -> dict[str, Any]:
            return {
                "sample_id": asset.get("file_name") or asset.get("id") or "unknown",
                "asset_id": asset.get("id"),
                "status": asset.get("status") or "failed",
                "error_type": "pipeline_error",
                "reason": reason,
            }

        error_details = [detail(asset, "资产处理失败") for asset in failed_assets] + [
            detail(asset, terminal_error or "批次处理中止") for asset in skipped
        ]
        phase_result = {
            "total_seconds": round(time.perf_counter() - started, 1),
            "poll_iterations": poll_count,
            "processed_photo_count": len([a for a in assets if a.get("status") == "processed"]),
            "failed_asset_count": len(failed_assets),
            "skipped_asset_count": len(skipped),
            "error": terminal_error or (f"{len(failed_assets)} 个资产处理失败" if failed_assets else None),
            "error_details": error_details,
            "progress": {
                "total": len(assets),
                "processed": len([a for a in assets if a.get("status") == "processed"]),
                "pending": 0
                if terminal_error
                else len([a for a in assets if a.get("status") in PIPELINE_PENDING_STATUSES]),
                "failed": len(failed_assets),
                "skipped": len(skipped),
            },
        }
        # **空 scope 不是「处理成功」。** 1.0 在 ``import_accepted_count == 0`` 时就
        # 早退成 partial（``:2913``），判据是「这一轮一张都没收进来」。2.0 的导入会报
        # ``deduplicated``，所以「一张都没收」有两种成因（导入全覆盖去重 / 什么都没导），
        # 但那两种对**接下来要做的事**是同一件：在空相册上把题全问一遍，产出的是一份
        # 全错的 run.json。所以判据换成「这个 scope 里到底有没有资产」——
        # 比 1.0 的那条更准，且不会把「重复导入同一个相册」误判成失败。
        if not assets:
            phase_result["error"] = "这个 scope 里没有任何资产可处理——导入没有落库"
            phase_result["error_details"] = [
                {
                    "sample_id": "media_batch",
                    "status": "skipped",
                    "error_type": "empty_import",
                    "reason": "导入之后 scope 里没有资产",
                }
            ]
        if error_details or terminal_error or not assets:
            state.phase_partial("pipeline_processing", phase_result)
        else:
            state.phase_done("pipeline_processing", phase_result)
        if not assets:
            raise RuntimeError("导入后相册为空，已停止测评；请修复导入错误后重新构建相册")

    def _phase_processing_explicit(self, state: RunState, request: RunRequest) -> None:
        """调用主产品的真实流水线，同时旁路轮询源资产状态用于实时进度。"""
        state.record_phase("pipeline_processing", "execution_mode", "explicit")
        if request.recover_pipeline:
            state.record_phase("pipeline_processing", "recovery_mode", "resume_unfinished_sources")
        started = time.perf_counter()
        scope_id = str(state.get("scope_id"))
        asset_ids = [str(value) for value in (state.get("pipeline_asset_ids") or []) if value]
        target_ids = set(asset_ids)
        poll_count = 0
        assets: list[dict[str, Any]] = []
        # ``pipeline_metrics.image_count`` 是「评测图片数」（不含身份参考图与视频关键帧）：
        # 只数本次流水线的目标资产里 ``media_type == "image"`` 的那些。没有它，前端那张
        # 卡的「评测图片墙钟均值」恒显示「未记录」（``details.ts:pipelineMetricRows``）。
        observed_image_count = 0
        state.record_phase(
            "pipeline_processing",
            "progress",
            {
                "total": len(asset_ids),
                "processed": 0,
                "pending": len(asset_ids),
                "failed": 0,
                "stage": "media_processing",
                "request_status": "running",
            },
        )
        self._persist(str(state.get("run_id")), state)

        process = self.client.recover_pipeline if request.recover_pipeline else self.client.process_pipeline
        future = self._start_phase_request(
            lambda: process(
                scope_id=scope_id,
                asset_ids=asset_ids,
                timeout=request.pipeline_timeout,
                graph_enabled=request.graph_enabled,
            ),
            name="sentrix-pipeline",
        )
        while not future.done():
            poll_count += 1
            try:
                visible = self.client.list_assets(scope_id=scope_id, limit=None, timeout=3)
                assets = [item for item in visible if str(item.get("id") or "") in target_ids]
                processed = [item for item in assets if item.get("status") == "processed"]
                pending = [item for item in assets if item.get("status") in PIPELINE_PENDING_STATUSES]
                failed = [item for item in assets if item.get("status") in PIPELINE_FAILED_STATUSES]
                status_counts: dict[str, int] = {}
                for asset in assets:
                    status = str(asset.get("status") or "unknown")
                    status_counts[status] = status_counts.get(status, 0) + 1
                state.record_phase(
                    "pipeline_processing",
                    "progress",
                    {
                        "total": len(asset_ids),
                        "processed": len(processed),
                        "pending": len(pending),
                        "failed": len(failed),
                        "poll_count": poll_count,
                        "status_counts": status_counts,
                        "request_status": "running",
                        "stage": (
                            "finalizing"
                            if len(processed) + len(failed) == len(asset_ids)
                            else "media_processing"
                        ),
                    },
                )
                observed_image_count = sum(
                    1 for asset in assets if str(asset.get("media_type") or "") == "image"
                )
                state.record_phase(
                    "pipeline_processing", "pipeline_metrics", {"image_count": observed_image_count}
                )
                self._persist(str(state.get("run_id")), state)
            except Exception:  # noqa: BLE001 - 进度旁路失败不影响流水线主请求
                pass
            self._cancel_wait(PIPELINE_POLL_SECONDS)
        result = future.result()
        state.record_phase("pipeline_processing", "operation_id", result.get("operation_id"))
        state.record_phase("pipeline_processing", "response", result)

        try:
            visible = self.client.list_assets(scope_id=scope_id, limit=None, timeout=60)
            assets = [item for item in visible if str(item.get("id") or "") in target_ids]
            poll_count += 1
        except Exception:  # noqa: BLE001 - 最终状态可由主响应兜底
            assets = []

        response_failures = [item for item in (result.get("failures") or []) if isinstance(item, dict)]
        error_details = [
            {
                "sample_id": item.get("file_name") or "unknown",
                "status": "failed",
                "error_type": "pipeline_error",
                "reason": str(item.get("reason") or "资产流水线处理失败"),
            }
            for item in response_failures
        ]
        timings = {
            str(key): round(float(value or 0.0), 3) for key, value in (result.get("timings") or {}).items()
        }
        processed_count = int(result.get("processed") or 0)
        skipped_count = int(result.get("skipped") or 0)
        failed_count = len(response_failures)
        if asset_ids and request.graph_enabled and result.get("memory_graph") is None:
            error_details.append(
                {
                    "sample_id": "memory_graph",
                    "status": "failed",
                    "error_type": "graph_build_error",
                    "reason": "记忆图构建未完成；源记忆已保留，请检查 API 日志后重试图投影",
                }
            )
        graph_result = result.get("memory_graph")
        if isinstance(graph_result, dict) and graph_result.get("causal_status") == "degraded":
            error_details.append(
                {
                    "sample_id": "causal_graph",
                    "status": "failed",
                    "error_type": "causal_inference_error",
                    "reason": "部分因果帧对判定失败；已保存其他图边，请检查 API 日志",
                }
            )
        if isinstance(graph_result, dict) and graph_result.get("keyframe_visual_status") in {
            "degraded",
            "partial_vectors",
            "vectors_unavailable",
        }:
            error_details.append(
                {
                    "sample_id": "visual_graph",
                    "status": "failed",
                    "error_type": "visual_graph_degraded",
                    "reason": "关键帧视觉近邻边不完整；其他记忆图边已保存，请检查视觉向量索引",
                }
            )
        final_processed = len([item for item in assets if item.get("status") == "processed"])
        image_count = (
            sum(1 for item in assets if str(item.get("media_type") or "") == "image")
            if assets
            else observed_image_count
        )
        phase_result = {
            "total_seconds": round(float(timings.get("total") or time.perf_counter() - started), 3),
            "poll_iterations": poll_count,
            "processed_photo_count": final_processed or processed_count + skipped_count,
            "processed_asset_count": processed_count,
            "failed_asset_count": failed_count,
            "skipped_asset_count": skipped_count,
            "event_count": int(result.get("events") or 0),
            "video_scene_count": int(result.get("video_scenes") or 0),
            "summarized_count": int(result.get("summarized") or 0),
            # 只记**手上确实有的事实**：评测图片数、事件数/总结调用数与总结墙钟。
            # 并发与 vLLM 上限 2.0 的流水线接口不返回，留空让前端显示「-」而不是编一个值。
            "pipeline_metrics": {
                "image_count": image_count,
                "event_count": int(result.get("events") or 0),
                "event_summary_call_count": int(result.get("summarized") or 0),
                "event_summary_wall_seconds": timings.get("event_summarize"),
            },
            "timings": timings,
            "timing_spans": result.get("timing_spans") or [],
            "keyframe_extraction_seconds": timings.get("video_keyframe_extraction", 0.0),
            "keyframe_memory_seconds": timings.get("video_keyframe_memory", 0.0),
            "source_memory_prepare_worker_seconds": timings.get("source_memory_prepare", 0.0),
            "source_memory_commit_seconds": timings.get("source_memory_commit", 0.0),
            "graph_build_seconds": timings.get("memory_graph", 0.0),
            "causal_graph_seconds": timings.get("causal_graph", 0.0),
            "memory_graph": result.get("memory_graph"),
            "error": (
                f"{failed_count} 个资产流水线处理失败"
                if failed_count
                else "记忆图构建未完成"
                if request.graph_enabled and graph_result is None
                else "因果边判定部分失败"
                if error_details
                else None
            ),
            "error_details": error_details,
            "progress": {
                "total": len(asset_ids),
                "processed": processed_count,
                "pending": 0,
                "stage": "completed",
                "request_status": "returned",
                "failed": failed_count,
                "skipped": skipped_count,
            },
        }
        if not asset_ids:
            phase_result["error"] = "资产导入阶段没有返回可处理的 asset_ids"
            phase_result["error_details"] = [
                {
                    "sample_id": "media_batch",
                    "status": "skipped",
                    "error_type": "empty_import",
                    "reason": "没有源资产进入流水线",
                }
            ]
        if error_details or not asset_ids:
            state.phase_partial("pipeline_processing", phase_result)
        else:
            state.phase_done("pipeline_processing", phase_result)
        if not asset_ids:
            raise RuntimeError("导入后没有可处理的源资产，已停止测评；请修复导入错误后重新构建相册")

    @staticmethod
    def _stall_timeout() -> int:
        """1.0 ``:2933`` 的 ``PHOTOBENCH_PIPELINE_STALL_TIMEOUT_SECONDS``，含它那条
        「非数字退回默认值」的处理——环境变量被写坏时不该让整轮评测起不来。"""
        try:
            return max(
                0,
                int(
                    os.environ.get(
                        "PHOTOBENCH_PIPELINE_STALL_TIMEOUT_SECONDS", str(DEFAULT_STALL_TIMEOUT_SECONDS)
                    )
                ),
            )
        except ValueError:
            return DEFAULT_STALL_TIMEOUT_SECONDS

    # ---- gpu_metrics / aggregate -------------------------------------------

    def _phase_gpu_metrics(self, state: RunState, request: RunRequest) -> None:
        """1.0 ``:4568``：把采样收成曲线统计。

        1.0 在这里有两条早退（``use_cloud_model`` / ``telemetry_source ==
        "unavailable"``）。2.0 没有云端模型这个概念，只保留第二条：**没有遥测来源时
        报 ``skipped`` 并写明原因**，绝不产出一份 ``samples_count: 0`` 的假聚合——
        那会让读侧把「这台机器没遥测」与「跑了但一个点都没采到」看成一回事。
        """
        if self.telemetry_source == "unavailable" or self._sampler is None:
            state.phase_done(
                "gpu_metrics",
                {
                    "status": "skipped",
                    "source": self.telemetry_source or "unavailable",
                    "reason": "no_local_telemetry_source",
                },
            )
            return
        agg = self._sampler.aggregate()
        agg["partial"] = False
        state.phase_done("gpu_metrics", agg)

    def _phase_aggregate(self, state: RunState, request: RunRequest) -> None:
        """1.0 ``:4580``：算总分分布、召回均值、能力汇总，写进 ``state["summary"]``。

        **2.0 复用读侧的 ``effective_summary``**（``domain.runs.analysis``），而不是
        把 1.0 那段 60 行再抄一遍：两者算的是同一批字段，而读侧那份还要在**老 run**
        上重算一次（``get_run`` 就是这么做的）。两份实现迟早会漂，一处就够了。
        ``summary`` 落盘之后读侧仍然会重算，所以即使这里的版本落后于代码，展示也不会
        错——它只是让 run.json 里有一份「当时算的」快照。
        """
        state.set("summary", {})
        summary = effective_summary(state.data)
        state.set("summary", summary)
        state.phase_done("aggregate", {"summary": summary})

    # ---- qa_eval ------------------------------------------------------------

    def _resolve_qa_concurrency(self, request: RunRequest, state: RunState) -> QaConcurrency:
        """1.0 ``:3632-3665`` 的四级来源：请求体 → env → 部署快照 → **实时问引擎** → 1。

        2.0 原先只实现了第一级，其余直接退回 1：串行。那**不是保守，是缺能力**——
        1.0 的默认值本身就是从被测模型那儿读来的，只有真读不到才退 1。恒定串行的代价
        是可测的：2026-10-10 那轮 qa_eval 用了 6570s，而 1.0 同题集同模型是 2876s。

        **「实时问引擎」这一级是 2.0 新接的**（此前全仓没有任何探测端点容量的路径）。
        它是唯一对**外部端点**也成立的一条：153 的 8100 不是 manager 拉起来的，
        manager 的 ``/state`` 对它一无所知，但 llama.cpp 自己在 ``/props`` 里报
        ``total_slots``。
        """
        runtime_limit = self._runtime_max_concurrency()
        requested = (
            max(1, request.qa_concurrency)
            if request.qa_concurrency
            else (None if self.runtime_snapshot else self._env_qa_concurrency())
            or self._snapshot_qa_concurrency(state)
        )
        if requested is None:
            requested = runtime_limit or 1
        # 1.0 ``:3665``：请求值永远被端点实际容量夹住——发超过槽位数的请求，
        # 服务端只会排队或拒绝，那**不是并发的收益**。
        effective = min(requested, runtime_limit) if runtime_limit is not None else requested
        return QaConcurrency(requested=requested, runtime_limit=runtime_limit, effective=effective)

    @staticmethod
    def _env_qa_concurrency() -> int | None:
        """``PHOTOBENCH_QA_CONCURRENCY``（1.0 ``:3642-3648``）。读不到或写坏了返回 ``None``。"""
        raw = str(os.environ.get("PHOTOBENCH_QA_CONCURRENCY") or "").strip()
        if not raw:
            # profile 只提供默认值：mac → 2，server → None（继续问端点槽位）。
            return default_qa_concurrency()
        try:
            return max(1, int(raw))
        except ValueError:
            return None

    def _probe_qa_health(self) -> str | None:
        """入 QA 前的健康门禁。

        外部 Sentrix 模式下模型不在 PhotoBench 可见的端点里：直连云端
        ``/models`` 会因 plan 端点不提供该路由而 401/400，不能当作模型故障。
        此时以 Sentrix 自己的 diagnostics 为准；其它模式保持原端点探活。
        """
        if not self.external_sentrix_health:
            return self._probe_endpoint_health()
        try:
            payload = self.client.diagnostics(timeout=15) or {}
        except Exception as error:  # noqa: BLE001 —— 探活失败本身就是答案
            return f"external Sentrix diagnostics failed: {error}"
        status = str(payload.get("status") or "").strip().lower()
        if status and status not in {"ok", "ready", "healthy", "degraded"}:
            return f"external Sentrix status={status}"
        return None

    def _probe_endpoint_health(self) -> str | None:
        """端点探活的**失败原因**；健康时返回 ``None``。1.0 ``:3797-3809``。

        用的是 ``InferenceProvider.health()`` —— 这个方法此前**没有任何生产调用者**
        （登记在 ``scripts/check_method_reachability.py`` 的例外表里，理由是「端点探活
        走的是 ``chat``」）。走 ``chat`` 只证明「这一句能通」，而这里问的是「现在值不值得
        开一轮题」——两件事，所以那个例外登记随本方法一起消失。

        **degraded 算健康**：它表示端点活着但自报状态不全（与 ``sentrix_process.py``
        的启动判据同一条口径）。真正要拦的是不可达与显式 error。

        **带重试。** 158 实测：导入刚结束、4/4 slot 仍在长生成时，一条新的
        ``GET /v1/models`` 被服务端直接断开（``Server disconnected without sending a
        response``），1167 题的 run 在开跑前就判失败。一次瞬断不该有这种杀伤力；探活
        本来就是“现在值不值得开一轮”的采样，采样失败先重采。
        """
        reason = ""
        for attempt in range(_ENDPOINT_HEALTH_ATTEMPTS):
            try:
                payload = self.inference.health()
            except Exception as error:  # noqa: BLE001 —— 探活失败本身就是答案
                reason = str(error) or type(error).__name__
            else:
                status = str((payload or {}).get("status") or "").strip().lower()
                if status in {"ok", "ready", "healthy", "available", "degraded"}:
                    return None
                detail = str((payload or {}).get("error") or "").strip()
                reason = (
                    f"{status or 'unknown_health_status'}: {detail}"
                    if detail
                    else (status or "unknown_health_status")
                )
            if attempt + 1 < _ENDPOINT_HEALTH_ATTEMPTS:
                time.sleep(_ENDPOINT_HEALTH_BACKOFF_S)
        return reason

    def _runtime_max_concurrency(self) -> int | None:
        """**实时问端点**（1.0 ``:3667-3688`` 的 ``_runtime_max_concurrency``）。

        「模型能同时服务几个请求」是**部署事实**，由端点自己说了算，不由请求说了算。
        读不到返回 ``None`` —— 那不是错误，是「这台机器没告诉我们」。
        """
        try:
            return self.inference.max_concurrency()
        except Exception:  # noqa: BLE001 —— 可选能力：探不到就退回串行，绝不因此让整轮挂掉
            return None

    @staticmethod
    def _snapshot_qa_concurrency(state: RunState) -> int | None:
        """``model_deploy`` 快照里的 ``max_num_seqs``（1.0 ``:3650-3658``）。

        **只有托管分支会写这一格**（``_phase_model_deploy`` 的 manager 分支）；
        外部端点那份快照里没有 ``model_state``，于是这一级为空、落到实时探测。
        """
        phase = (state.get("phases") or {}).get("model_deploy") or {}
        snapshot = phase.get("model_state") if isinstance(phase, dict) else None
        if not isinstance(snapshot, dict):
            return None
        declared = snapshot.get("max_num_seqs")
        try:
            value = int(declared) if declared is not None else None
        except (TypeError, ValueError):
            return None
        return max(1, value) if value is not None else None

    @staticmethod
    def _resolve_judge_concurrency(qa_concurrency: int) -> int:
        """1.0 ``:3347``：judge 是一个独立的池，绝不占 Agent 的槽位。"""
        raw = str(os.environ.get("PHOTOBENCH_JUDGE_CONCURRENCY") or "").strip()
        if raw:
            try:
                return max(1, int(raw))
            except ValueError:
                pass
        return min(8, max(1, int(qa_concurrency or 1)))

    def _phase_qa_eval(self, state: RunState, request: RunRequest) -> None:
        """1.0 ``:3103``：Agent 池 + 独立的 Judge 池。**Agent 一完成就立刻排进 Judge**。

        两个池分开是 1.0 的形态（``:3200``），理由写在 ``_resolve_judge_concurrency``
        上：judge 打的是另一个端点（云 API 或本机另一个模型），把它塞进 Agent 的
        并发预算会让「评测吞吐」与「打分吞吐」互相拖住。
        """
        started = time.perf_counter()
        # 1.0 ``:3394-3397``：**入 QA 前先探一次端点**。不健康就抛——487 道题跑在一个
        # 不回话的端点上，产出的是一份**看起来正常**的废数据，那比直接失败更糟
        # （2026-10-10 那轮 18:13 起端点连续 13 题 503/Connection refused，
        #  而整轮照常往下跑、只在每题上留一句「模型服务当前不可用」）。
        health_error = self._probe_qa_health()
        if health_error:
            raise RuntimeError(f"model service is unhealthy before QA evaluation: {health_error}")
        scope_id = str(state.get("scope_id"))
        assets = self.client.list_assets(scope_id=scope_id, limit=None)
        assets_by_name = index_assets_by_name(assets)
        snapshot = state.get("qa_snapshot")
        if not snapshot or "rows" not in snapshot:
            raise RuntimeError("run is missing its frozen QA input")
        rows = copy.deepcopy(snapshot["rows"])
        resolved = self._resolve_qa_concurrency(request, state)
        concurrency = resolved.effective
        judge = self._judge
        judge_concurrency = self._resolve_judge_concurrency(concurrency)
        state.set("qa_concurrency", concurrency)
        # 1.0 ``:3663-3665`` 的三个键都要落：要的数、端点自报的上限、真正用的数。
        # 少了后两个，「这轮为什么跑得慢」与「端点只给得了这么多」在 run.json 上分不开。
        state.set("qa_concurrency_requested", resolved.requested)
        state.set("qa_concurrency_runtime_limit", resolved.runtime_limit)
        state.set("qa_assets", len(assets))
        state.set("judge_concurrency", judge_concurrency if judge is not None else 0)
        state.set("judge_backpressure", request.judge_backpressure)
        state.record_phase("qa_eval", "agent_total", len(rows))
        state.record_phase("qa_eval", "agent_phase_started_at", now_iso())
        agent_phase_started = time.perf_counter()
        judge_phase_started: float | None = None
        if judge is not None:
            state.record_phase("qa_eval", "judge_total", len(rows))

        # **resume：上一次的结果先摆回来。** 1.0 的做法是把整份旧 state 当
        # ``resume_state`` 塞进新 run（``:7560-7564``），题级跳过靠
        # ``completed_qa_ids``（``:3414-3417``，判据是
        # ``execution_status not in {"scheduled", "running"}``）。
        #
        # 2.0 只带 items 那一格：**已完成的题不进池、直接当成结果**，于是续跑出来的
        # run.json 仍然是一份完整的 487 题结果，而不是「只剩没跑的那些」——后者会让
        # 汇总里所有的均值都只覆盖续跑的那一段，与上一轮不可比。
        prior_by_qa = {str(item.get("qa_id")): item for item in request.prior_items}
        items: dict[int, dict[str, Any]] = {
            index: dict(prior)
            for index, row in enumerate(rows)
            if (prior := prior_by_qa.get(str(row.get("qa_id")))) is not None
        }
        pending_rows = [(index, row) for index, row in enumerate(rows) if index not in items]
        judge_futures: dict[concurrent.futures.Future[dict[str, Any]], int] = {}
        recovery_indices = {
            index
            for index, item in items.items()
            if request.repair_missing_judges
            and judge is not None
            and (item.get("trace_quarantine") or {}).get("status") != "execution_anomaly"
            and judge.needs_judge_recovery(item)
        }
        recovery_queue = iter(sorted(recovery_indices))
        judge_done = sum(
            item.get("judge_status") in {"completed", "failed"} and index not in recovery_indices
            for index, item in items.items()
        )

        def record_progress() -> None:
            # One locked checkpoint for items and both counter locations. Legacy readers
            # still use the phase-level fields; the UI consumes progress.
            terminal_agents = sum(
                item.get("execution_status") not in {"scheduled", "running", "pending", None}
                for item in items.values()
            )
            with state.lock:
                state.record_phase("qa_eval", "agent_completed", terminal_agents)
                if judge is not None:
                    state.record_phase("qa_eval", "judge_completed", judge_done)
                state.record_phase(
                    "qa_eval",
                    "progress",
                    {
                        "total": len(rows),
                        "completed": sum(
                            item.get("execution_status") == "completed" for item in items.values()
                        ),
                        "agent_completed": terminal_agents,
                        "agent_total": len(rows),
                        "judge_completed": judge_done if judge is not None else None,
                        "judge_total": len(rows) if judge is not None else None,
                        "judge_skipped": sum(
                            item.get("judge_status") == "skipped" for item in items.values()
                        ),
                        "qa_concurrency": concurrency,
                        "judge_concurrency": judge_concurrency if judge is not None else 0,
                    },
                )
                state.data["items"] = [items[i] for i in sorted(items)]

        record_progress()
        judge_bounds: list[tuple[float, float, str, str]] = []
        judge_bounds_lock = threading.Lock()

        profile_service = None
        scoring_batches: list[dict[str, Any]] = []
        if request.scoring_configs and judge is not None:
            with state.lock:
                inherited_ids = state.data.get("primary_scoring_batch_ids") or []
                scoring_batches = [
                    b for b in state.data.get("scoring_batches") or [] if b["batch_id"] in inherited_ids
                ]
                scoring_batches = scoring_batches or prepare_batches(
                    state.data,
                    request.scoring_configs,
                    {
                        "url": judge.judge_url,
                        "model": judge.judge_model,
                        "provider_id": state.data.get("judge_provider_id"),
                        "diagnostics": {
                            "task_decision": judge.task_judge_prompt,
                            "evidence": judge.evidence_judge_prompt,
                            "evidence_enabled": judge.evidence_enabled,
                        },
                    },
                )
                state.data["primary_scoring_batch_ids"] = [b["batch_id"] for b in scoring_batches]
                if inherited_ids:
                    judge.judge_url = scoring_batches[0]["judge"]["url"]
                    judge.judge_model = scoring_batches[0]["judge"]["model"]
            profile_service = ProfileScoring(
                judge, state.data, state.lock, lambda: state.persist(wait=True), assets_by_name
            )

        def run_judge(item: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
            begin, begin_iso = time.perf_counter(), now_iso()
            try:
                assert judge is not None
                if profile_service is not None:
                    return profile_service.score_item(scoring_batches, copy.deepcopy(item), row)
                if request.repair_missing_judges and str(item.get("qa_id")) in prior_by_qa:
                    return judge.judge_item(copy.deepcopy(item), row, assets_by_name, only_missing=True)
                return judge.judge_item(copy.deepcopy(item), row, assets_by_name)
            finally:
                with judge_bounds_lock:
                    judge_bounds.append((begin, time.perf_counter(), begin_iso, now_iso()))

        judge_pool = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=judge_concurrency, thread_name_prefix="qa-judge"
            )
            if judge is not None
            else None
        )

        def fill_recovery_slots() -> None:
            nonlocal judge_phase_started
            if judge_pool is None or state.cancelled:
                return
            while len(judge_futures) < judge_concurrency:
                index = next(recovery_queue, None)
                if index is None:
                    break
                if judge_phase_started is None:
                    judge_phase_started = time.perf_counter()
                    state.record_phase("qa_eval", "judge_phase_started_at", now_iso())
                judge_futures[judge_pool.submit(run_judge, items[index], rows[index])] = index

        try:
            fill_recovery_slots()
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=concurrency, thread_name_prefix="qa-agent"
            ) as executor:
                queue = iter(pending_rows)
                queue_exhausted = False
                futures: dict[concurrent.futures.Future[dict[str, Any]], int] = {}

                def fill_agent_slots() -> None:
                    nonlocal queue_exhausted
                    while (
                        len(futures) < concurrency
                        and (
                            not request.judge_backpressure
                            or len(futures) + len(judge_futures) < concurrency + 2 * judge_concurrency
                        )
                        and not state.cancelled
                    ):
                        next_row = next(queue, None)
                        if next_row is None:
                            queue_exhausted = True
                            break
                        index, row = next_row
                        futures[
                            executor.submit(self._evaluate_one, row, scope_id, assets_by_name, request)
                        ] = index

                fill_agent_slots()
                # Drain both pools as work completes. Waiting only on Agent futures
                # withholds scores for the whole album when one Agent is slow.
                if not futures:
                    state.record_phase("qa_eval", "agent_phase_finished_at", now_iso())
                    state.record_phase("qa_eval", "agent_phase_wall_ms", 0.0)
                while futures or judge_futures:
                    if state.cancelled:
                        for pending in (*futures, *judge_futures):
                            pending.cancel()
                    done, _ = concurrent.futures.wait(
                        (*futures, *judge_futures),
                        timeout=0.2,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for completed_future in done:
                        if completed_future in judge_futures:
                            index = judge_futures.pop(completed_future)
                            try:
                                judged = completed_future.result()
                                with state.lock:
                                    items[index] = judged
                            except (RunCancelledError, concurrent.futures.CancelledError):
                                with state.lock:
                                    items[index]["judge_status"] = "cancelled"
                            except Exception as exc:  # noqa: BLE001
                                with state.lock:
                                    items[index]["judge_status"] = "failed"
                                    if index in recovery_indices:
                                        items[index].setdefault("judge_recovery_errors", []).append(str(exc))
                                    else:
                                        items[index]["judge"] = {
                                            "score": None,
                                            "reason": f"judge_error: {exc}",
                                        }
                            judge_done += 1
                            record_progress()
                            state.persist()
                            fill_recovery_slots()
                            fill_agent_slots()
                            continue
                        future = completed_future
                        index = futures.pop(future)
                        try:
                            item = future.result()
                        except (RunCancelledError, concurrent.futures.CancelledError) as exc:
                            # **被取消的题不是失败的题。** 1.0 的 resume 靠
                            # ``execution_status not in {"scheduled", "running"}`` 挑出「从没
                            # 开始过」的题（``:3414-3417``），而取消时还在排队里的题正好是从没
                            # 开始过的。标成 failed 会让 resume 把它们当成已完成跳过——
                            # 那正是「取消一次，155 题只能整轮重跑」的成因。
                            item = {
                                "qa_id": rows[index].get("qa_id"),
                                "error": f"cancelled while waiting: {exc}",
                                "execution_status": "scheduled",
                            }
                        except Exception as exc:  # noqa: BLE001 —— 1.0 ``:3218``
                            item = {
                                "qa_id": rows[index].get("qa_id"),
                                "error": repr(exc),
                                "failed": True,
                                "execution_status": "failed",
                            }
                        item["_index"] = index
                        # 「没有答案可打分的题」与「还没打分的题」是两件事（1.0 ``:3220``）：
                        # 前者标 skipped，后者标 pending。跳过判分的 item **绝不**再排进
                        # Judge 池——它没有答案可评，送进去只会产出一个假的 0 分。
                        if item.get("failed") or item.get("error"):
                            item["judge_status"] = "skipped"
                        else:
                            item.setdefault("judge_status", "pending")
                            if judge is not None and judge_pool is not None and not state.cancelled:
                                if judge_phase_started is None:
                                    judge_phase_started = time.perf_counter()
                                    state.record_phase("qa_eval", "judge_phase_started_at", now_iso())
                                if profile_service is not None:
                                    with state.lock:
                                        items[index] = item
                                        state.data["items"] = [items[i] for i in sorted(items)]
                                    state.persist(wait=True)
                                judge_futures[judge_pool.submit(run_judge, item, rows[index])] = index
                        items[index] = item
                        fill_agent_slots()
                        if not futures and queue_exhausted:
                            state.record_phase("qa_eval", "agent_phase_finished_at", now_iso())
                            state.record_phase(
                                "qa_eval",
                                "agent_phase_wall_ms",
                                round((time.perf_counter() - agent_phase_started) * 1000, 1),
                            )
                        record_progress()
                        state.persist()
        finally:
            if judge_pool is not None:
                judge_pool.shutdown(wait=True)
            if judge_bounds:
                first = min(judge_bounds, key=lambda bound: bound[0])
                last = max(judge_bounds, key=lambda bound: bound[1])
                state.record_phase("qa_eval", "judge_phase_started_at", first[2])
                state.record_phase("qa_eval", "judge_phase_finished_at", last[3])
                state.record_phase("qa_eval", "judge_phase_wall_ms", round((last[1] - first[0]) * 1000, 1))
        if state.cancelled:
            for index, row in pending_rows:
                items.setdefault(
                    index,
                    {
                        "qa_id": row.get("qa_id"),
                        "execution_status": "scheduled",
                        "judge_status": "skipped",
                        "cancellation_reason": "not started before cancellation",
                    },
                )
        with state.lock:
            ordered = [items[i] for i in sorted(items)]
            for item in ordered:
                item.pop("_index", None)
            state.data["items"] = ordered
            if scoring_batches:
                from photobench.domain.evaluation.profiles import summarize_batches

                state.data["scoring_summaries"] = summarize_batches(state.data)
                for batch in scoring_batches:
                    batch["status"] = (
                        "interrupted"
                        if state.cancelled
                        else state.data["scoring_summaries"][batch["batch_id"]]["status"]
                    )
            executed = sum(1 for item in ordered if item.get("execution_status") == "completed")
            state.data["run_valid"] = False
            record_progress()
        if state.cancelled:
            raise RunCancelledError("cancelled during qa_eval")
        errors = qa_completion_errors(
            rows,
            ordered,
            judge_required=judge is not None,
            scoring_state=state.data if scoring_batches else None,
        )
        state.set("run_valid", bool(not errors and len(ordered) == len(rows) and executed == len(rows)))
        phase_result = {
            "total_seconds": round(time.perf_counter() - started, 1),
            "qa_concurrency": concurrency,
            "failed_count": len(errors),
            "error": f"{len(errors)} 道题执行或评分失败" if errors else None,
            "error_details": errors,
        }
        if errors:
            state.phase_partial("qa_eval", phase_result)
        else:
            state.phase_done("qa_eval", phase_result)

    def _evaluate_one(
        self,
        row: dict[str, Any],
        scope_id: str,
        assets_by_name: dict[str, list[dict[str, Any]]],
        request: RunRequest,
    ) -> dict[str, Any]:
        """1.0 ``_evaluate_one``（``:3357``）去掉 judge。

        **两段式问答的落点**：1.0 一次 ``POST /api/assistant/turn`` 就拿到 ``turn_id``
        与（可能已经完成的）响应，靠 ``wait_for_assistant_turn``（``:909``）兜底轮询。
        2.0 把建会话拆成独立的一步，所以每题先建一个会话（1.0 每题本地 ``uuid4()``
        一个 conversation_id，语义相同），多轮题共用它。
        """
        started = time.perf_counter()
        conversation = row.get("conversation") or []
        if conversation and not isinstance(conversation, list):
            raise ValueError("conversation 必须是列表")
        messages = [str(turn.get("message") or "").strip() for turn in conversation if isinstance(turn, dict)]
        query = messages[-1] if messages else str(row["question"])
        gt_refs = normalize_media_refs(row, "retrieval")
        answer_refs = normalize_media_refs(row, "answer_evidence") or gt_refs
        item: dict[str, Any] = {
            "qa_id": row.get("qa_id"),
            "scope_id": scope_id,
            "question": query,
            "reference_answer": str(row.get("answer") or ""),
            "retrieval_media_refs": gt_refs,
            "retrieval_image_ids": [ref["media_id"] for ref in gt_refs if ref["media_type"] == "image"],
            "retrieval_video_ids": [ref["media_id"] for ref in gt_refs if ref["media_type"] == "video"],
            "answer_evidence_media_refs": answer_refs,
            "answer_evidence_image_ids": [
                ref["media_id"] for ref in answer_refs if ref["media_type"] == "image"
            ],
            "answer_evidence_video_ids": [
                ref["media_id"] for ref in answer_refs if ref["media_type"] == "video"
            ],
            "execution_status": "scheduled",
        }
        for name in PASSTHROUGH_FIELDS:
            if row.get(name) is not None:
                item[name] = row[name]
        request_stage = "start_conversation"
        try:
            self._cancel_wait(0)
            item["execution_status"] = "started"
            conversation_id = str(
                self.client.start_conversation(scope_id=scope_id, title=f"{row.get('qa_id') or 'qa'}").get(
                    "id"
                )
                or ""
            )
            if not conversation_id:
                raise RuntimeError("2.0 建会话没有返回 id")
            item["conversation_id"] = conversation_id
            turn_records: list[dict[str, Any]] = []
            last_result: dict[str, Any] = {}
            last_progress: list[Any] = []
            for turn_index, message in enumerate(messages or [query]):
                turn_definition = (
                    conversation[turn_index]
                    if turn_index < len(conversation) and isinstance(conversation[turn_index], dict)
                    else row
                    if not conversation
                    else {}
                )
                self._cancel_wait(0)

                # **评测必须打开完整轨迹。** 8772 的「模型这一步看到什么/回答什么」
                # 只能由主 API 在回合终态载荷里带出来；不开这个开关，run.json 里
                # 永远只有工具入参与摘要，和 1.0 的 debug_trace 对不上。
                request_stage = "start_turn"
                started_turn = self.client.start_turn(
                    conversation_id=conversation_id,
                    message=message,
                    include_debug=True,
                    reasoning=request.reasoning,
                    **({"graph_enabled": False} if not request.graph_enabled else {}),
                    timeout=300,
                )
                turn_id = str(started_turn.get("turn_id") or "")
                if not turn_id:
                    raise RuntimeError(f"2.0 发起回合没有返回 turn_id：{started_turn}")
                request_stage = "await_turn"
                if request.retest_context and self._state is not None:
                    polled = self._await_turn(
                        turn_id,
                        request,
                        on_progress=partial(
                            self._publish_retest_progress,
                            record={
                                "index": turn_index,
                                "message": message,
                                "qa_id": row.get("qa_id"),
                                "turn_id": turn_id,
                            },
                            previous_turns=turn_records,
                            assets=assets_by_name,
                            item=item,
                            started=started,
                        ),
                    )
                else:
                    polled = self._await_turn(turn_id, request)
                last_result = polled.get("result") or {}
                last_progress = polled.get("public_progress") or []
                # typed 引用按真实 asset/root 映射；视频组/场景不再因缺 asset_id 被丢掉。
                selected_refs = selected_media_refs(last_result)
                selected_media = resolve_predicted_media(selected_refs, assets_by_name)
                selected_mapping_ok = media_mapping_complete(selected_media)
                candidate_refs = retrieved_candidate_refs(last_result)
                candidate_media = resolve_predicted_media(candidate_refs, assets_by_name)
                member_refs = retrieved_member_refs(last_result)
                member_media = resolve_predicted_media(member_refs, assets_by_name)
                turn_records.append(
                    {
                        **{key: turn_definition[key] for key in PASSTHROUGH_FIELDS if key in turn_definition},
                        "index": turn_index,
                        "conversation_id": conversation_id,
                        "context_turn_count": turn_index,
                        "message": message,
                        "reasoning": request.reasoning,
                        "turn_id": turn_id,
                        "status": polled.get("status"),
                        "answer": str(last_result.get("answer") or ""),
                        "attachments": last_result.get("attachments") or [],
                        "predicted_source_refs": resolve_sources(
                            selected_asset_ids(last_result), assets_by_name
                        ),
                        "retrieved_source_refs": resolve_sources(
                            retrieved_candidate_asset_ids(last_result), assets_by_name
                        ),
                        "read_source_refs": resolve_sources(
                            [
                                str(r["asset_id"])
                                for r in (last_result.get("trace") or {}).get("source_reads", [])
                            ],
                            assets_by_name,
                        ),
                        "source_mapping_complete": source_mapping_complete(last_result, assets_by_name),
                        "requirements": last_result.get("requirements") or [],
                        "termination_reason": last_result.get("termination_reason") or "",
                        "error": polled.get("error") or "",
                        # **判分要用它**：``JudgeRunner.judge_item`` 从**回合**上读
                        # ``expected_action``（1.0 的 runtime_turns 带这个字段），
                        # 读不到就标 ``not_labeled`` 并且**一次判分都不发**——
                        # 一轮评测于是「跑完了、一个分数都没有」。多轮题按题面每一轮
                        # 的定义取，单轮题退回行级。
                        "expected_action": turn_definition.get("expected_action")
                        or row.get("expected_action"),
                        "reference_answer": str(
                            turn_definition.get("reference_answer")
                            or (turn_definition.get("answer") if not conversation else "")
                            or ""
                        ),
                        "agent_status": polled.get("status"),
                        # **本轮实际交出去的图**。名字叫 ``predicted_images`` 是为了与 1.0
                        # 的 ``runtime_turns[i].predicted_images`` 对齐——``JudgeRunner.
                        # judge_item`` 从**回合**上读它，读不到就永远标 ``not_applicable``：
                        # 2.0 此前**从不写这一格**，于是证据判分一次都没跑过（实测那一轮
                        # 487/487 全是 ``{"score": null, "reason": "not_applicable"}``，
                        # 而实现早就从 1.0 逐段移植齐了）。
                        "selected_media_refs": selected_refs,
                        "predicted_media": selected_media,
                        "media_mapping_complete": selected_mapping_ok,
                        "media_mapping_version": MEDIA_MAPPING_VERSION,
                        "retrieved_candidate_media": candidate_media,
                        "retrieved_member_media": member_media,
                        "retrieved_member_asset_ids": [
                            ref["asset_id"] for ref in member_refs if ref.get("asset_id")
                        ],
                        "retrieval_observations": (last_result.get("trace") or {}).get(
                            "retrieval_observations", {}
                        ),
                        "predicted_images": [
                            entry for entry in selected_media if entry.get("media_type") == "image"
                        ],
                        # 轨迹**逐条原样**落盘（2.0 的 ProgressEventPayload），
                        # 不做投影：它是 2.0 关于「这一轮怎么走的」的全部记录。
                        "trace": last_progress,
                        "trace_summary": summarize_progress(last_progress),
                        # 三块面板要的形状，全部由**同一个来源**（助手的回合级事实 +
                        # 事件流）投影出来。见 ``agent2_trace_from`` / ``debug_steps_from``。
                        "agent2_trace": agent2_trace_from(
                            last_result.get("trace"),
                            termination_reason=str(last_result.get("termination_reason") or ""),
                        ),
                        "debug_trace": debug_steps_from(last_progress),
                        "trace_bundle": dict(last_result.get("trace") or {}),
                    }
                )
            # 轨迹：从**同一条事件流**投影出两条（见 ``traces_from_progress``）。
            # 读侧的 ``bind_tool_calls_to_model_rounds`` 早就在等它们了。
            for record in turn_records:
                record["source_metrics"] = source_metrics_for_record(row, record)
            item.update(
                {
                    key: turn_records[-1][key]
                    for key in (
                        "predicted_source_refs",
                        "retrieved_source_refs",
                        "read_source_refs",
                        "source_mapping_complete",
                        "source_metrics",
                    )
                }
            )
            tool_trace, execution_trace = traces_from_progress(turn_records)
            last_record = turn_records[-1]
            selected = selected_asset_ids(last_result)
            selected_refs = last_record.get("selected_media_refs") or []
            predicted_media = last_record.get("predicted_media") or []
            mapping_complete = last_record.get("media_mapping_complete") is True
            gt_media = resolve_gt_media(gt_refs, assets_by_name, predicted_media)
            metrics = modality_metrics(gt_refs, predicted_media, available=mapping_complete)
            # **候选级指标单独算一份。** ``metrics`` 那一份比的是「交付集 vs GT」——它
            # 回答「模型交对了没有」，回答不了「检索找到没有」。两者分开之后，
            # 「零交付」不再必然等于「零召回」：候选集里有没有 GT 是**检索通道**的分数。
            candidate_media = last_record.get("retrieved_candidate_media") or []
            # 排名序列必须与候选媒体同一份映射：资产候选保留原 asset id（关键帧
            # 仍是帧 id，与旧口径一致），视频事件候选换成解析后的 root；解析失败的
            # 事件保留 event id，让 ``media_ranking`` 明确判 incomplete 而不是假通过。
            event_roots = {
                entry["event_id"]: entry["asset_id"]
                for entry in candidate_media
                if entry.get("event_id") and entry.get("asset_id")
            }
            candidate_ids = [
                identifier
                for identifier in dict.fromkeys(
                    ref.get("asset_id")
                    or event_roots.get(ref.get("event_id") or "")
                    or ref.get("event_id")
                    or ""
                    for ref in candidate_refs
                )
                if identifier
            ]
            candidate_complete = media_mapping_complete(candidate_media)
            candidate_metrics = modality_metrics(gt_refs, candidate_media, available=candidate_complete)
            # **事件成员展开**是第三层：图片事件/视频组命中后成员被展示，既不是
            # 直接候选也不是交付。GT 覆盖只用当次返回的成员算，并另存差异。
            member_media = last_record.get("retrieved_member_media") or []
            member_complete = media_mapping_complete(member_media)
            member_metrics = modality_metrics(gt_refs, member_media, available=member_complete)
            member_expansion = event_member_expansion(last_result)
            citation_refs = answer_references(last_result)
            selected_keys = {
                (str(entry.get("media_type")), str(entry.get("file_name"))) for entry in predicted_media
            }
            item.update(
                {
                    "answer": str(last_result.get("answer") or ""),
                    "conversation_id": conversation_id,
                    "conversation_turn_count": len(turn_records) if conversation else 1,
                    "conversation_context_mode": "shared_conversation_id" if conversation else "single_turn",
                    "runtime_turns": turn_records,
                    "turn_status": last_result.get("status"),
                    "termination_reason": last_result.get("termination_reason") or "",
                    "requirements": last_result.get("requirements") or [],
                    "trace_summary": summarize_progress(last_progress),
                    # 1.0 的 ``tool_trace`` / ``execution_trace``：工具入参、耗时、结果规模，
                    # 以及一条可用于绑定的执行步骤脊柱。前端有**五处**在读它们
                    # （Agent Loop 树、工具耗时两格、工具性能卡、记忆有效性「N 条」、链路图），
                    # 此前全是「未记录」/`0 条`。
                    "tool_trace": tool_trace,
                    "execution_trace": execution_trace,
                    # 摊平到 item 级：``AgentLoopTree`` 数的是**整题**的每一次模型调用。
                    "model_call_metrics": [
                        dict(call) | {"conversation_turn": turn.get("index")}
                        for turn in turn_records
                        for call in (turn.get("trace_bundle") or {}).get("model_calls") or []
                    ],
                    "selected_asset_ids": selected,
                    "selected_media_refs": selected_refs,
                    "attachments": last_result.get("attachments") or [],
                    # 交付映射是否完整。失败时媒体指标是 ``unavailable`` 而不是假 0。
                    "media_mapping_complete": mapping_complete,
                    "media_mapping_version": MEDIA_MAPPING_VERSION,
                    # **检索的排名质量**（1.0 ``image_ranking``）。读侧的
                    # ``ranking_from_item`` 会从 ``retrieved_candidate_media`` 兜底回算，
                    # 但那只对 summary 生效——**逐题详情读的是 item 上这一格**，
                    # 没有它就显示「未计算」。候选序是名次，所以这里算得出真值。
                    "image_ranking": ranking_metrics(
                        [
                            media_key(
                                entry.get("media_type"), entry.get("media_id") or entry.get("file_name")
                            )
                            for entry in candidate_media
                            if entry.get("media_type") == "image"
                        ],
                        {
                            media_key(ref.get("media_type"), ref.get("media_id"))
                            for ref in gt_refs
                            if ref.get("media_type") == "image"
                        },
                    ),
                    "predicted_media": predicted_media,
                    "predicted_file_names": sorted(
                        str(entry["file_name"])
                        for entry in predicted_media
                        if entry.get("file_name")
                        and entry.get("mapping_status", "ok") != "unavailable"
                    ),
                    "gt_media": gt_media,
                    "gt_images": [e for e in gt_media if e["media_type"] == "image"],
                    "delivery_matched_file_names": sorted(
                        str(entry["file_name"])
                        for entry in gt_media
                        if (str(entry["media_type"]), str(entry["file_name"])) in selected_keys
                    ),
                    # **候选级（检索通道）**：分子分母都取检索交给模型的那一批。
                    # 与下面那组「交付级」并列，不是它的替代——两个都要有，否则
                    # 「检索没找到」与「找到了没交付」分不开。
                    "retrieved_candidate_asset_ids": candidate_ids,
                    "retrieved_candidate_media": candidate_media,
                    "candidate_retrieval_counts": candidate_metrics["media"],
                    "candidate_retrieval_recall": candidate_metrics["media"]["recall"],
                    "candidate_retrieval_precision": candidate_metrics["media"]["precision"],
                    "candidate_retrieval_f1": candidate_metrics["media"]["f1"],
                    # **事件成员展开**与直接候选并列记录，不合并成「召回」。
                    "retrieved_member_asset_ids": [
                        ref.get("asset_id") for ref in member_refs if ref.get("asset_id")
                    ],
                    "retrieved_member_media": member_media,
                    "event_member_expansion": member_expansion,
                    "retrieved_member_retrieval_counts": member_metrics["media"],
                    "retrieved_member_retrieval_recall": member_metrics["media"]["recall"],
                    "retrieved_member_retrieval_precision": member_metrics["media"]["precision"],
                    "retrieved_member_retrieval_f1": member_metrics["media"]["f1"],
                    # **回答引用**是另一层：只记引用了哪条已返回对象，不等于召回或交付。
                    "answer_references": citation_refs,
                    # 映射失败逐条可见；这是诊断，不替换正式评分（正式评分仍看
                    # ``media_metrics`` 的 available/unavailable）。
                    "media_mapping_diagnostics": {
                        "selected": [
                            entry for entry in predicted_media
                            if entry.get("mapping_status") == "unavailable"
                        ],
                        "candidates": [
                            entry for entry in candidate_media
                            if entry.get("mapping_status") == "unavailable"
                        ],
                        "members": [
                            entry for entry in member_media
                            if entry.get("mapping_status") == "unavailable"
                        ],
                    },
                    "media_layer_counts": {
                        "recall_candidates": len(candidate_media),
                        "event_members": len(member_media),
                        "answer_references": len(citation_refs),
                        "delivered": len(predicted_media),
                    },
                    "media_retrieval_counts": metrics["media"],
                    "image_retrieval_counts": metrics["image"],
                    "video_retrieval_counts": metrics["video"],
                    "media_retrieval_recall": metrics["media"]["recall"],
                    "media_retrieval_precision": metrics["media"]["precision"],
                    "media_retrieval_f1": metrics["media"]["f1"],
                    "image_retrieval_recall": metrics["image"]["recall"],
                    "image_retrieval_precision": metrics["image"]["precision"],
                    "image_retrieval_f1": metrics["image"]["f1"],
                    "video_retrieval_recall": metrics["video"]["recall"],
                    "video_retrieval_precision": metrics["video"]["precision"],
                    "video_retrieval_f1": metrics["video"]["f1"],
                    # 兼容别名：1.0 未分模态的 run 用这三个键（``:3547``）
                    "retrieval_recall": metrics["media"]["recall"],
                    "retrieval_precision": metrics["media"]["precision"],
                    "retrieval_f1": metrics["media"]["f1"],
                    "metrics_contract_version": 2,
                    "wall_clock_ms": round((time.perf_counter() - started) * 1000, 1),
                    # judge 三个占位与 1.0 同一位置同一文案（``:3555-3557``）。
                    # 本切片不打分，所以它们**必须**是 pending 而不是 0——
                    # 0 是一个合法的分数，会污染读侧算出来的分布。
                    "judge": {"score": None, "reason": "pending_judge"},
                    "task_judge": {"actual_action": None, "correct": None, "reason": "pending_judge"},
                    "task_judges": [],
                    "evidence_judge": {"score": None, "reason": "pending_judge"},
                    "judge_ms": None,
                    "judge_status": "pending",
                }
            )
            item["execution_status"] = "completed"
        except RunCancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 —— 1.0 ``:3571``
            message = str(exc).lower()
            # **判据比 1.0 多一条 ``isinstance``**：1.0 ``:3573`` 只按文案里的
            # ``timed out`` / ``timeout`` 判，而它自己的 ``TimeoutError`` 文案是
            # "did not complete within Ns"——**里面没有那个词**，于是每次超时都被
            # 记成 ``failed``。这是照搬会连带搬过来的缺陷，不是风格差异。
            timed_out = isinstance(exc, TimeoutError) or "timed out" in message or "timeout" in message
            item["execution_status"] = "timeout" if timed_out else "failed"
            item.update(
                {
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                    "retrieval_recall": 0,
                    "retrieval_precision": None,
                    "retrieval_f1": None,
                    "media_retrieval_recall": 0 if gt_refs else None,
                    "media_retrieval_precision": None,
                    "media_retrieval_f1": None,
                    "judge": {"score": None, "reason": "error"},
                    "metrics_contract_version": 2,
                    "wall_clock_ms": round((time.perf_counter() - started) * 1000, 1),
                }
            )
            if isinstance(exc, RequestOutcomeUnknownError):
                item["diagnostics"] = {
                    **exc.facts,
                    "error_category": "request_outcome_unknown",
                    "request_sent": None,
                    "request_stage": request_stage,
                }
        item.update(retrieval_metric_projection(item))
        if item["execution_status"] == "completed":
            item["attribution"] = derive_attribution(item)
        return item

    def refresh_cleanup(self) -> bool:
        """Recheck retained ownership after execution exited; never claim a live worker is stopped."""
        state = self._state
        if state is None:
            return False
        with state.lock:
            cleanup = copy.deepcopy(state.data.get("cleanup") or {})
        for operation in cleanup.get("operations") or []:
            if operation.get("cleanup_status") == "stopped":
                continue
            if isinstance(self.client, CancellableOperations):
                try:
                    operation.update(
                        self.client.cancel_operation(
                            kind=str(operation["kind"]),
                            operation_id=str(operation["operation_id"]),
                            timeout=1,
                        )
                    )
                except Exception as error:
                    operation["error"] = str(error)
        pending = [thread.name for thread in self._background_threads if thread.is_alive()]
        if self._sampler is not None:
            pending.extend(self._sampler.pending_work())
        if state.writer_pending():
            pending.append("snapshot-writer")
        if any(operation.get("cleanup_status") != "stopped" for operation in cleanup.get("operations") or []):
            pending.append("product-operation")
        cleanup.update(
            status="stop_pending" if pending else "stopped", pending_work=pending, checked_at=now_iso()
        )
        with state.lock:
            state.data["cleanup"] = cleanup
            if not pending:
                progress = state.data.get("phases", {}).get("photo_import", {}).get("progress", {})
                if progress.get("observer_stop_pending"):
                    progress.update(observer_stop_pending=False, observer_stopped_after_deadline=True)
                integrity = state.data.get("phases", {}).get("gpu_metrics", {}).get("sampling_integrity", {})
                if integrity.get("stop_pending_threads"):
                    integrity.update(stop_pending_threads=[], stopped_after_deadline=True)
                persistence = state.data.get("persistence") or {}
                if persistence.get("status") == "stop_pending":
                    persistence.update(status="recovered", recovered_at=now_iso())
        # A successful explicit checkpoint is required before releasing the retained execution.
        self.writer.write_snapshot(state.run_id, state.snapshot())
        return not pending

    def _cancel_product_operation(self, kind: str, operation_id: str) -> dict[str, Any]:
        facts: dict[str, Any] = {"kind": kind, "operation_id": operation_id, "cleanup_status": "pending"}
        deadline = time.monotonic() + 10
        if isinstance(self.client, CancellableOperations):
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining < 1:
                        break
                    facts.update(
                        self.client.cancel_operation(
                            kind=kind, operation_id=operation_id, timeout=min(3, int(remaining))
                        )
                    )
                    if facts.get("cleanup_status") == "stopped":
                        return facts
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.1)
            except Exception as error:
                facts["error"] = str(error)
        else:
            facts["error"] = "product cancellation unsupported"
        if self._state is not None:
            with self._state.lock:
                self._state.data.setdefault("cleanup", {}).setdefault("operations", []).append(facts)
                self._state.data["cleanup"]["status"] = "stop_pending"
        return facts

    def _publish_retest_progress(
        self,
        polled: dict[str, Any],
        *,
        record: dict[str, Any],
        previous_turns: list[dict[str, Any]],
        assets: dict[str, list[dict[str, Any]]],
        item: dict[str, Any],
        started: float,
    ) -> None:
        from photobench.domain.chat.projection import turn_item

        assert self._state is not None
        live = {**item, **turn_item(record, polled, assets)}
        live["runtime_turns"][0].update(
            {
                "index": record["index"],
                "context_turn_count": record["index"],
                "conversation_id": item.get("conversation_id"),
            }
        )
        live["runtime_turns"] = [*previous_turns, *live["runtime_turns"]]
        live["tool_trace"], live["execution_trace"] = traces_from_progress(live["runtime_turns"])
        live["model_call_metrics"] = [
            {**metric, "conversation_turn": turn["index"]}
            for turn in live["runtime_turns"]
            for metric in (turn.get("trace_bundle") or {}).get("model_calls", [])
        ]
        live["wall_clock_ms"] = round((time.perf_counter() - started) * 1000)
        self._state.set("interactive_item", live)
        self._state.persist()

    def _await_turn(
        self,
        turn_id: str,
        request: RunRequest,
        *,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """1.0 ``wait_for_assistant_turn``（``:909``）的 2.0 版。

        1.0 的判据是状态字符串落在 ``{"complete","completed","done","success"}``；
        2.0 换了枚举（``TurnStatus.is_terminal = not in {pending, running}``）——**用
        「不是 pending/running」而不是列举成功值**，因为 2.0 把失败也做成了终态
        （``failed`` / ``blocked`` / ``cancelled`` / ``partial``），列举成功值会把
        每一个业务失败都变成一次轮询超时（1.0 那个写法的后果就是「前端拿到的每一个
        失败都是一个成功的帧」，2.0 的 ``TurnStatus`` 注释点名批评过）。

        非终态之外**不抛**：``failed`` 时 ``result`` 可能为 None，状态与错误原文
        由调用方写进 item——1.0 在 ``failed`` 时抛 ``RuntimeError``，那会把
        「模型答错/被 guard 拦下」与「网络断了」压成同一个 ``execution_status``。
        """
        deadline = time.monotonic() + request.turn_timeout
        try:
            retry_index = 0
            while True:
                self._cancel_wait(0)
                try:
                    polled = self.client.get_turn(
                        turn_id=turn_id,
                        timeout=TURN_POLL_HTTP_TIMEOUT_SECONDS,
                    )
                    # 一次成功的轮询说明连接已经恢复，后续瞬态错误从最短退避重新开始。
                    retry_index = 0
                except Exception as exc:  # noqa: BLE001 — 只吞连接级瞬态错误
                    error_text = f"{type(exc).__name__}: {exc}".lower()
                    transient = any(marker in error_text for marker in TRANSIENT_TURN_POLL_ERROR_MARKERS)
                    if not transient:
                        raise
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"assistant turn {turn_id} polling did not recover within {request.turn_timeout}s"
                        ) from exc
                    backoff = TURN_POLL_RETRY_BACKOFF_SECONDS[
                        min(retry_index, len(TURN_POLL_RETRY_BACKOFF_SECONDS) - 1)
                    ]
                    retry_index += 1
                    self._cancel_wait(min(backoff, max(0.0, deadline - time.monotonic())))
                    continue

                if on_progress is not None:
                    on_progress(polled)
                if str(polled.get("status") or "") not in TURN_PENDING_STATUSES:
                    return polled
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"assistant turn {turn_id} did not complete within {request.turn_timeout}s"
                    )
                self._cancel_wait(0.5)
        except Exception:
            cleanup = self._cancel_product_operation("turn", turn_id)
            if self._state is not None:
                with self._state.lock:
                    self._state.data.setdefault("phases", {}).setdefault("qa_eval", {}).setdefault(
                        "cancelled_operations", []
                    ).append(cleanup)
            raise


def _parse_sse_line(line: str) -> dict[str, Any] | None:
    """1.0 ``model_probe``（``:826-836``）里那段解析，抽成纯函数。

    ``[DONE]`` 与坏 JSON 都返回 ``None``（1.0 是 ``break`` 与 ``continue`` 两种出口，
    对调用方等价：两者都不产出 chunk）。
    """
    stripped = line.strip()
    if not stripped.startswith("data:"):
        return None
    data = stripped[5:].strip()
    if data == "[DONE]":
        return None
    try:
        chunk = json.loads(data)
    except json.JSONDecodeError:
        return None
    return chunk if isinstance(chunk, dict) else None


def _same_model_endpoint(observed: str, expected: str) -> bool:
    """产品端点的两种合法形态：直连本轮模型，或指向控制入口而入口上游就是本轮模型。

    只对同机共享模型成立；评测换到远端/其他模型时，入口变量不参与，仍按原值逐字比较。
    """
    if observed.rstrip("/") == expected.rstrip("/"):
        return True
    gateway = os.getenv(BENCHMARK_GATEWAY_URL_ENV, "").strip().rstrip("/")
    upstream = os.getenv(BENCHMARK_GATEWAY_UPSTREAM_ENV, "").strip().rstrip("/")
    token = os.getenv(BENCHMARK_GATEWAY_TOKEN_ENV, "").strip()
    if not (gateway and upstream and token):
        return False
    return observed.rstrip("/") == gateway and expected.rstrip("/") == upstream


__all__ = [
    "PASSTHROUGH_FIELDS",
    "PIPELINE_FAILED_STATUSES",
    "PIPELINE_PENDING_STATUSES",
    "JudgeSettings",
    "RunExecution",
    "RunRequest",
]
