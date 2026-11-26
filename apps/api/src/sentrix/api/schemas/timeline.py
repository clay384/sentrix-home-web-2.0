"""时间线端点的传输模型。字段与 ``application/memories/read_timeline.py`` 一一对应。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from sentrix.api.schemas.family import FamilyRunResponse


class TimelinePhoto(BaseModel):
    asset_id: str
    file_name: str
    captured_at: str | None
    # ``Place.display()`` 的原样输出。**后端算好的最终字符串**——前端不做任何拼接，
    # 否则「附近」加给谁、什么时候加就成了两套规则。
    place: str


class TimelineDocumentParticipant(BaseModel):
    person_id: str
    display_label: str
    verified_name: str = ""
    pending: bool = True
    identity_states: list[str] = Field(default_factory=list)
    descriptions: list[str] = Field(default_factory=list)
    face_instance_ids: list[str] = Field(default_factory=list)


class TimelineDocumentContentItem(BaseModel):
    item_id: str
    text: str
    observation_id: str
    asset_id: str
    observation_revision: int = 0
    source: str = "observation"
    state: str = "effective"
    evidence_refs: list[str] = Field(default_factory=list)


class TimelineDocument(BaseModel):
    """active 事件文档的展示投影；legacy 事件没有这一段。"""

    document_id: str
    revision: int
    doc_version: str
    title: str
    short_summary: str
    summary_source: str
    summary_state: str
    source_modalities: list[str] = Field(default_factory=list)
    time_basis: str = "capture"
    display_time: str = ""
    capture_start: str | None = None
    capture_end: str | None = None
    precision: str = "unknown"
    timezone_state: str = "unknown"
    member_dates: list[str] = Field(default_factory=list)
    occurrence_time: str | None = None
    occurrence_time_state: str = "unknown"
    scene: list[str] = Field(default_factory=list)
    physical_locations: list[str] = Field(default_factory=list)
    display_place: str = ""
    place_conflict: bool = False
    participants: list[TimelineDocumentParticipant] = Field(default_factory=list)
    content_items: list[TimelineDocumentContentItem] = Field(default_factory=list)
    coverage: dict[str, Any] = Field(default_factory=dict)
    evidence_refs: list[str] = Field(default_factory=list)


class TimelineEvent(BaseModel):
    id: str
    title: str
    event_type: str
    time_start: str | None
    time_end: str | None
    # 事件的行政区归属（可做硬条件过滤的那一级，可能为空）。``place`` 是给展示的整串。
    admin_district: str
    place: str
    activity: str
    summary: str
    confidence: float
    photos: list[TimelinePhoto]
    # 服务端算好的归属日期与相册；浏览器不从时间戳重新推断。
    timeline_date: str = ""
    scope_id: str = ""
    document: TimelineDocument | None = None


class TimelineEventSummary(BaseModel):
    """按日列表的紧凑卡片：代表素材与关联素材总数，不展开全部照片。"""

    id: str
    title: str
    time_start: str | None
    time_end: str | None
    place: str
    admin_district: str
    summary: str
    representative_asset_id: str | None = None
    representative_media_type: str | None = None
    asset_count: int = 0
    document: TimelineDocument | None = None


class TimelineDay(BaseModel):
    date: str
    events: list[TimelineEventSummary]


class CalendarDay(BaseModel):
    date: str
    count: int


class CalendarMonth(BaseModel):
    month: int
    count: int
    days: list[CalendarDay]


class CalendarYear(BaseModel):
    year: int
    count: int
    months: list[CalendarMonth]


class TimelineCalendarResponse(BaseModel):
    scope_id: str
    #: 没有拍摄时间的事件数。前端把它渲染成单独的「时间未知」分组。
    unknown_count: int = 0
    years: list[CalendarYear]


class EventSearchMember(BaseModel):
    observation_id: str
    asset_id: str
    media_type: str
    captured_at: str | None = None
    matched: bool = False


class EventSearchHit(BaseModel):
    event_id: str
    document: TimelineDocument
    matched_fields: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    channels: list[str] = Field(default_factory=list)
    score: float = 0.0
    matched_observation_ids: list[str] = Field(default_factory=list)
    members: list[EventSearchMember] = Field(default_factory=list)


class EventSearchResponse(BaseModel):
    query: str
    scope_id: str
    items: list[EventSearchHit] = Field(default_factory=list)


class TimelineResponse(BaseModel):
    scope_id: str
    # scope 内的事件总数（不是本页条数），分页据此判断还有没有下一段。
    total: int
    offset: int
    limit: int
    days: list[TimelineDay]


class ImportBatchRequest(BaseModel):
    """整册导入。``directory`` 是**服务端**路径——相册在服务器上，不在浏览器里。"""

    directory: str = Field(..., min_length=1, max_length=4096)
    scope_id: str = "home-default"
    limit: int = Field(200, ge=1, le=1000)
    operation_id: str | None = Field(None, pattern=r"^[A-Za-z0-9_-]{1,96}$")


class AssetImportRequest(ImportBatchRequest):
    """资产登记不执行模型推理，允许一次登记完整目录。"""

    limit: int = Field(200, ge=1)


class ImportProgressResponse(BaseModel):
    operation_id: str
    scope_id: str
    status: str
    stage: str
    total: int | None
    completed: int
    imported: int
    deduplicated: int
    failed: int
    current_file: str | None
    updated_at: str
    sequence: int
    error: str | None
    observed_at: str


class ImportFailure(BaseModel):
    file_name: str
    reason: str


class InsightCounts(BaseModel):
    """批末自动跑画像那一趟的计数（Task 86i，裁决④）。

    六个字段就是 ``application/identity/run_insights.py`` 的 ``InsightRun``。直接回给
    调用方而不是只落日志：这一趟会走几十次模型调用、让本来就长的导入请求再长一截，
    **"到底跑了没有、跑了多少"必须能从响应里看见**——否则它就是一个没人能观测的副作用。
    """

    ranked: int
    core: int
    selections: int
    moments: int
    moment_failures: int
    portraits: int


class ImportBatchResponse(BaseModel):
    scope_id: str
    directory: str
    imported: int
    deduplicated: int
    events: int
    lexical_terms: int
    # 批末被总结过的事件数（去重后）。不为 0 是「事件拿到了真标题」的可观测面——
    # 这个数小于 ``events`` 说明有事件被折叠进了已总结过的那个（1.0 亦然）。
    summarized: int
    #: 分项耗时（秒）：stage 落库/读文件、prepare VLM 观察、finish 归属写入、
    #: summarize 事件总结、total 合计。2.0 的导入是同步的，不拆的话整段都记在导入上。
    timings: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Stage seconds: *_wall is earliest start to latest end; *_start_seconds and "
            "*_end_seconds are relative to pipeline start. Unsuffixed task totals remain "
            "cumulative; overlapping spans must not be added."
        ),
    )
    failures: list[ImportFailure]
    # 批末自动跑的那一趟画像。**没有新照片时是 None**（判据在路由里，理由写在那儿）。
    # 用 ``None`` 而不是全 0 的计数对象：那两件事不一样——「没跑」与「跑了但一个人都
    # 没认出来」在排查时是完全不同的结论。
    insights: InsightCounts | None = None
    # **2.0 自加的第二个键**（``insights`` 是第一个，同一条理由）：批末触发是**同步**的，
    # 装作异步只会把「跑没跑、跑成没成」藏起来。1.0 那边它是后台线程，响应里什么都没有。
    family_graph: FamilyRunResponse | None = None


class AssetImportBatchResponse(BaseModel):
    """资产导入阶段响应：只落盘/登记，不包含关键帧、记忆或图构建。"""

    scope_id: str
    directory: str
    imported: int
    deduplicated: int
    asset_ids: list[str]
    timings: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Stage seconds: *_wall is earliest start to latest end; *_start_seconds and "
            "*_end_seconds are relative to pipeline start. Unsuffixed task totals remain "
            "cumulative; overlapping spans must not be added."
        ),
    )
    failures: list[ImportFailure]


class PipelineProcessRequest(BaseModel):
    """显式流水线请求。``asset_ids`` 的顺序是语义提交顺序。"""

    scope_id: str = Field(..., min_length=1, max_length=255)
    # 流水线按 workers 有界预取，源资产清单不决定推理并发。
    asset_ids: list[str] = Field(default_factory=list)
    operation_id: str | None = Field(default=None, min_length=1, max_length=128)
    graph_enabled: bool = True
    # 逐视频构建时跳过全 scope 的 participant/graph/family/insights 收尾；
    # 这些投影与影响范围无关，按每个视频跑一遍会让 533 个视频变成不可用。
    # 需要时由显式 finalize 一次补齐，不能把它当成视频本身的完成条件。
    skip_scope_projections: bool = False


class MemoryGraphBuildResponse(BaseModel):
    scope_id: str
    node_count: int
    edge_count: int
    causal_candidate_pairs: int = 0
    causal_edges: int = 0
    causal_status: str = "not_configured"
    # 普通图片、关键帧、语义边和图写入的合计耗时；UI 只展示这一项。
    graph_structure_seconds: float = 0.0
    # 这些计数保留在 API 诊断包，耗时不再按它们拆分展示。
    image_count: int = 0
    image_temporal_edges: int = 0
    image_object_edges: int = 0
    image_visual_edges: int = 0
    image_visual_status: str = "no_images"
    semantic_observation_count: int = 0
    semantic_edges: int = 0
    semantic_status: str = "no_observations"
    confirmed_mention_edges: int = 0
    causal_seconds: float = 0.0
    keyframe_count: int = 0
    keyframe_temporal_edges: int = 0
    keyframe_object_edges: int = 0
    keyframe_relation_edges: int = 0
    keyframe_visual_edges: int = 0
    keyframe_visual_status: str = "no_frames"


class PipelineStageSpan(BaseModel):
    stage: str
    asset_id: str | None
    started_at: str
    finished_at: str
    started_offset_seconds: float
    finished_offset_seconds: float
    elapsed_seconds: float
    status: str


class PipelineProcessResponse(BaseModel):
    operation_id: str | None = None
    resumed_asset_ids: list[str] = Field(default_factory=list)
    scope_id: str
    processed: int
    skipped: int
    events: int
    lexical_terms: int
    video_scenes: int
    summarized: int
    timings: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Stage seconds: *_wall is earliest start to latest end; *_start_seconds and "
            "*_end_seconds are relative to pipeline start. Unsuffixed task totals remain "
            "cumulative; overlapping spans must not be added."
        ),
    )
    timing_spans: list[PipelineStageSpan] = []
    failures: list[ImportFailure]
    memory_graph: MemoryGraphBuildResponse | None = None
    insights: InsightCounts | None = None
    family_graph: FamilyRunResponse | None = None
