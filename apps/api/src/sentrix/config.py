"""Typed configuration.

Only ``SENTRIX_DATA_DIR`` and a handful of connection settings are configurable.
Everything else is derived, because 1.0's failure mode was ~126 env flags whose
values disagreed with each other and with the code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field, computed_field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from sentrix.domain.retrieval.scheme import SCHEMES as EMBEDDING_SCHEMES

#: ``config.py`` 的上四级是 ``sentrix`` → ``src`` → ``api`` → ``apps``，再上一级是仓库根。
REPO_ROOT = Path(__file__).resolve().parents[4]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SENTRIX_", extra="forbid", populate_by_name=True)

    face_providers: str = Field(
        default="CUDAExecutionProvider,CPUExecutionProvider", validation_alias="FACE_PROVIDERS"
    )
    retinaface_providers: str = Field(
        default="CUDAExecutionProvider,CPUExecutionProvider", validation_alias="RETINAFACE_PROVIDERS"
    )
    data_dir: Path = Field(default=Path("data"))
    document_tokenizer_path: str = ""
    document_chunk_tokens: int = Field(default=2048, ge=128)

    @property
    def speech_model_dir(self) -> Path:
        return self.data_dir / "models" / "sensevoice-small"

    # 部署形态的**唯一开关**。只提供一组默认值，显式 env 永远优先：
    # - server：wemm / 180s / 120s
    # - mac：legacy / 600s / 180s（CPU 人脸另见 onnx_runtime 的 provider 默认）
    # 数据根、模型/侧车地址、judge 配置不归它管。
    deployment_profile: Literal["server", "mac"] = "server"

    # ---- 云端 LLM 接入（2026-11-17） ------------------------------------------
    # local = 当前行为：探测端点模型名、单端点、所有 LLM 角色共用。
    # cloud = 读 llm_config_path 的 JSON，按 chat/vision 角色显式指定模型与端点。
    llm_profile: Literal["local", "cloud"] = "local"
    llm_config_path: Path | None = Field(default=None, validation_alias="SENTRIX_LLM_CONFIG")
    # 显式模型名。local 下设置后跳过 /v1/models；cloud 下作为角色未写 model 时的默认。
    vlm_model: str = ""

    @field_validator("face_providers", "retinaface_providers")
    @classmethod
    def validate_provider_chain(cls, raw: str) -> str:
        chain = [part.strip() for part in raw.split(",")]
        allowed = {"CUDAExecutionProvider", "CPUExecutionProvider", "CoreMLExecutionProvider"}
        if not chain or any(part not in allowed for part in chain):
            raise ValueError("unsupported or empty ONNX provider chain")
        return ",".join(chain)

    @model_validator(mode="after")
    def apply_deployment_profile(self) -> Settings:
        if self.deployment_profile == "mac":
            for key, value in {
                "embedding_scheme": "legacy",
                "agent_wall_time_s": 600.0,
                "chat_timeout_s": 180.0,
                "album_workers": 2,
                "face_providers": "CPUExecutionProvider",
                "retinaface_providers": "CPUExecutionProvider",
            }.items():
                if key not in self.model_fields_set:
                    object.__setattr__(self, key, value)
        return self

    def runtime_configuration(self) -> dict[str, Any]:
        """Non-secret startup facts, never a benchmark policy."""
        return {
            key: getattr(self, key)
            for key in (
                "deployment_profile",
                "llm_profile",
                "vlm_model",
                "vlm_base_url",
                "utility_vlm_base_url",
                "utility_vlm_timeout_s",
                "utility_vlm_concurrency",
                "embedding_scheme",
                "text_embedder_url",
                "legacy_clip_url",
                "wemm_url",
                "reranker_url",
                "rerank_top_k",
                "agent_wall_time_s",
                "agent_turn_workers",
                "chat_timeout_s",
                "vlm_timeout_s",
                "agent_max_steps",
                "agent_max_tool_calls",
                "reasoning_max_model_calls",
                "reasoning_max_tool_calls",
                "reasoning_max_search_calls",
                "reasoning_max_other_tool_calls",
                "vlm_generation_profile",
                "vlm_exact_output_budget",
                "vlm_context_tokens",
                "vlm_reasoning_context_tokens",
                "album_workers",
                "face_providers",
                "retinaface_providers",
            )
        }

    # Web 的构建产物（``apps/web/dist``，``vite build`` 的产物，``.gitignore`` 里）。
    # **它是本模块里第二个可配的根，和开头那句「data_dir 是唯一可配的根」是有出入
    # 的，这是有意的**：那条约束针对**数据**——数据根换掉时索引 / 媒体 / 缓存必须整体
    # 跟着走，散开配置就会各指一处。dist 不是数据，它是构建出来的只读产物，位置由
    # 「谁构建、构建到哪」决定，而且**允许不存在**（开发时只跑 vite）。可配是为了让
    # 「有产物 / 没产物」两种情形都能被摆到门禁里（见 ``main.py`` 的挂载逻辑）。
    web_dist_dir: Path = Field(default=REPO_ROOT / "apps" / "web" / "dist")

    api_port: int = 8191
    api_host: str = "0.0.0.0"

    # 体验实例由控制面独占转发；内部令牌未设置时保持旧 8191/PhotoBench 语义不变。
    require_internal_token: bool = False
    internal_token: str = ""
    experience_mode: bool = False

    # 2.0 reuses 1.0's already-running model services; it never manages them.
    vlm_base_url: str = "http://127.0.0.1:8100/v1"
    # Optional Utility-MRAG-style local surrogate.  It is deliberately a separate
    # endpoint: the production VLM must not be used for one extra image request per
    # candidate.  Empty means the graph-enabled retriever keeps its normal ordering.
    utility_vlm_base_url: str = ""
    utility_vlm_timeout_s: float = 45.0
    utility_vlm_concurrency: int = Field(default=2, ge=1, le=4)
    # Optional OpenAI-compatible Qwen-ASR endpoint. Empty keeps speech transcription disabled.
    qwen_asr_base_url: str = ""
    qwen_asr_model: str = "Qwen3-ASR"
    qwen_asr_api_key: str = ""
    qwen_asr_timeout_s: float = 300.0
    # 模型服务端口按 8100–8106 现有分配顺延，8106 已用于图效用模型/MOSS 部署。
    speech_service_url: str = "http://127.0.0.1:8107"
    text_embedder_url: str = "http://127.0.0.1:8101"
    # W1：检索用的统一多模态嵌入侧车（WeMM-Embedding-2B，2048 维）。与 8100 的 VLM、
    # 8101 的 bge 同一条口径——2.0 不管理模型进程的生命周期，只连它。
    wemm_url: str = "http://127.0.0.1:8102"

    # ---- 嵌入方案（2026-10-20：为 16 GB Mac mini 恢复 legacy 回退） ----------------
    # **整方案切换**，不是两个槽各切各的。默认 wemm，153 不设此变量即行为不变。
    # 可选值与模型/维度见 ``domain/retrieval/scheme.py`` 的 ``SCHEMES``。
    embedding_scheme: str = "wemm"
    wemm9b_timeout_s: float = 300.0
    # Controlled ablation for video-memory experiments. False keeps timestamp-overlap
    # ASR assignment and skips semantic cross-modal attention.
    cross_modal_attention_enabled: bool = True
    # legacy 方案的视觉侧车（chinese-clip ViT-L-14，768 维）。模型已在 130 上，
    # 由 ``scripts/maintenance/legacy_clip_sidecar.py`` 拉起（默认 8103）。
    legacy_clip_url: str = "http://127.0.0.1:8103"
    # 侧车超时：chinese-clip 是单卡/单 MPS 进程内的编码，比 WeMM 的 2B 快，
    # 但首次加载权重需要时间；30s 覆盖冷启动后的单张编码。
    legacy_clip_timeout_s: float = 30.0
    # bge-m3 侧车（8101）的查询超时，照 1.0 ``bge_text.py`` 的 10 秒。
    text_embedder_timeout_s: float = 10.0

    # ---- 重排（BGE Reranker，可选增强） -------------------------------------------
    # **空串 = 关闭**。这是重建检索顺序的增强，不是召回能力：侧车没起时检索照常
    # 返回 RRF 顺序，只是少一次精排。默认关闭，避免「装了 API 却没有侧车」的部署
    # 每次查询都先吃一次连接失败。本地启动：
    # ``.venv/bin/python scripts/maintenance/bge_reranker_sidecar.py``（8104）。
    reranker_url: str = ""
    # 只重排 RRF 融合结果的前 K 条（2026-10-26 用户裁决：top 24，纯重排分数排序）。
    # K 之后的候选保持 RRF 顺序跟在后面，用于补齐交付条数。
    rerank_top_k: int = Field(default=24, ge=1)
    # 侧车一次要过 K 对「查询 + 文档」；10 秒覆盖 MPS/CPU 冷启动后的单批交叉编码。
    rerank_timeout_s: float = 10.0
    # 单个 Agent 回合的墙钟上限。180 是 153（GPU）的默认；Mac/CPU 上 4 并发时
    # 一次 inspect_photo 就可能 30-60s，正常回合会被截成 timeout，可放宽到 600。
    agent_wall_time_s: float = 180.0
    # Product defaults to one; isolated QA can opt into bounded concurrency.
    agent_turn_workers: int = Field(default=1, ge=1, le=64, validation_alias="SENTRIX_AGENT_TURN_MAX_WORKERS")
    agent_max_steps: int = Field(default=8, ge=3)
    agent_max_tool_calls: int = Field(default=6, ge=0)
    reasoning_max_model_calls: int = Field(default=100, ge=3)
    reasoning_max_tool_calls: int = Field(default=600, ge=3)
    reasoning_max_search_calls: int = Field(default=100, ge=1)
    reasoning_max_other_tool_calls: int = Field(default=500, ge=3)
    vlm_generation_profile: Literal["legacy", "qwen35_nonthinking"] = "legacy"
    # Requires the serving engine's /tokenize endpoint, including vision tokens.
    vlm_exact_output_budget: bool = False

    # **模型名不在这里。** 8100 上跑 llama.cpp 还是 vLLM、名字叫什么，由部署方决定，而且
    # 会在 2.0 运行期间被换掉——2026-09-24 实测：8100 从 llama.cpp 换成 vLLM，2.0 配的
    # ``gemma4-qat-iq3xxs`` 立刻 404，助手整条链路停摆。写一个常量在这儿，就是拿配置去追
    # 运行时的状态，正是本模块开头点名的那种坏法（「1.0 的失败模式是 ~126 env flags whose
    # values disagreed with each other and with the code」）。
    # 名字由 infrastructure/assistant/model_endpoint.py 问端点自己的 ``GET /v1/models``
    # 得到；探测失败就大声报错，不退回任何默认值。
    chat_timeout_s: float = 120.0

    # 8100 上**一个并发槽**的上下文窗口。llama.cpp 的 ``--ctx-size`` 是**整台服务**的
    # 总窗口，要除以 ``--parallel`` 才是单次请求能用的那一份：生产是
    # ``--ctx-size 24576 --parallel 4`` → **6144 / 槽**（2026-10-07 实测）。
    #
    # **为什么它是配置而不是常量。** 1.0 的 ``4400`` 是照它自己的
    # ``max_model_len = 4501`` 算的（``app.py:2734`` 的注释：「Phase H H4：
    # max_model_len=4501 的硬上限保护」）。2.0 换了端点、窗口变成 6144，而那个常量
    # 没跟着改——于是 ``4400 - prompt`` 在 ``prompt > 4336`` 时给负数、被下限抬成 64，
    # 发出去一个注定被截断的请求。这和「模型名不写死」是同一条理由：**窗口是部署事实，
    # 不是代码事实**（见本模块开头对 126 个 env flag 的那段）。
    vlm_context_tokens: int = 6144
    # 推理回合的目标窗口；云端默认128K。单端点未自报容量时，可在这里声明
    # 云端代理的窗口；本地端点仍以探测到的容量和精确计数合同为上限。
    vlm_reasoning_context_tokens: int | None = Field(default=None, ge=1)

    # 视觉观察走同一个端点（multimodal 可用），模型名同样来自探测。
    # 一张图最多 3 次调用（首轮 / 补全 / 中文化），每次是一次带图的推理，比纯文本慢得多；
    # 整册导入是**串行**的（单卡 GPU），所以这个超时按单次调用算，不是按一张图算。
    vlm_timeout_s: float = 180.0

    # 整册导入的预取窗口：同时在飞的**推理**数。Mac profile 默认 2；llama-server 单槽
    # 加 CPU 人脸推理时，4 个 worker 会堆积请求并放大内存压力。server 默认 4。
    # 可通过 SENTRIX_ALBUM_WORKERS 显式覆盖；提交仍始终串行保序。
    album_workers: int = Field(default=4, ge=1, le=16)

    # 体验入口逐文件导入的在飞窗口：多个作业的 prepare_image 同时请求主模型，
    # 单用户也能吃满 8100 的多个槽位。提交仍按认领顺序串行（事件归属是语义的一部分）。
    # 取 4 是因为生产 8100 是 --parallel 4；调小等于主动让出槽位，调大会在网关排队。
    import_workers: int = Field(default=4, ge=1, le=16)

    # 体验入口的持久上传（任务 4/5）。配额按用户原件计，派生预览与向量另计。
    upload_quota_bytes: int = 20 * 1024**3
    upload_photo_max_bytes: int = 250 * 1024**2
    upload_video_max_bytes: int = 2 * 1024**3
    # Server deployments retain a 100 GiB safety buffer; the Mac profile uses
    # a smaller local-disk buffer unless an operator explicitly overrides it.
    upload_min_free_bytes: int = 100 * 1024**3
    upload_max_inflight: int = 2
    upload_cleanup_grace_s: int = 3600

    def model_post_init(self, _context: Any, /) -> None:  # noqa: D105
        self.data_dir = self.data_dir.expanduser().resolve()
        self.web_dist_dir = self.web_dist_dir.expanduser().resolve()
        # **云端必须显式给配置文件。** 静默回退到「单个本地端点」会让云端部署在
        # 启动后才以 404/空观察的形式失败，那是本模块开头点名的那类静默退化。
        if self.llm_profile == "cloud" and self.llm_config_path is None:
            raise ValueError("SENTRIX_LLM_PROFILE=cloud 需要 SENTRIX_LLM_CONFIG")
        # **profile 只填默认值，显式环境变量永远优先。** ``model_fields_set`` 含 env
        # 解析出来的字段；显式设了就不再覆盖。
        mac = self.deployment_profile == "mac"
        if "embedding_scheme" not in self.model_fields_set:
            self.embedding_scheme = "legacy" if mac else "wemm"
        if self.embedding_scheme == "wemm9b" and "rerank_timeout_s" not in self.model_fields_set:
            self.rerank_timeout_s = 900.0
        if "agent_wall_time_s" not in self.model_fields_set:
            self.agent_wall_time_s = 600.0 if mac else 180.0
        if "chat_timeout_s" not in self.model_fields_set:
            self.chat_timeout_s = 180.0 if mac else 120.0
        if mac and "upload_min_free_bytes" not in self.model_fields_set:
            self.upload_min_free_bytes = 10 * 1024**3
        # **未知方案直接启动失败。** 静默回退到默认会让「配错了」变成「跑的是另一套
        # 模型」——两套模型的向量互不兼容，而检索侧不会报错，只会算不出相似度。
        if self.embedding_scheme not in EMBEDDING_SCHEMES:
            available = ", ".join(sorted(EMBEDDING_SCHEMES))
            raise ValueError(f"SENTRIX_EMBEDDING_SCHEME={self.embedding_scheme!r} 未知；可选：{available}")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def database_path(self) -> Path:
        return self.data_dir / "sentrix.db"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def preview_dir(self) -> Path:
        return self.data_dir / "previews"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def qdrant_dir(self) -> Path:
        """派生向量索引的目录。

        **必须由 data_dir 派生**，不允许单独配路径。1.0 的 ``data/qdrant`` 被 8091
        进程以 flock 独占（嵌入式 Qdrant 的目录只能一个进程用），2.0 若指过去，
        第二个实例起不来——而且是那种「起了、只是检索悄悄降级成全表扫」的坏法。
        派生自 data_dir 意味着换数据目录就整体换，不存在「只把索引指到 1.0」的口子。
        """
        return self.data_dir / "qdrant"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def geo_dir(self) -> Path:
        """GeoNames dump 的目录（``*.txt`` / ``*.zip``）。

        **同样由 data_dir 派生**，且**不进版本控制**：官方子集 35 MB、全量 402 MB，
        放进仓库是拿源码托管当数据分发。部署方按 ``docs/runbooks/geonames-data.md``
        把文件放到这里，``GeoNamesNearestResolver`` 扫该目录。
        """
        return self.data_dir / "geo"

    def ensure_directories(self) -> None:
        for path in (self.data_dir, self.media_dir, self.preview_dir, self.geo_dir):
            path.mkdir(parents=True, exist_ok=True)


def load_settings() -> Settings:
    return Settings()
