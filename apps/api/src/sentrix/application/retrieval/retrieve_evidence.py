"""多路召回编排：把已启用的通道按加权 RRF 融成一份排名。

对应 1.0 ``backend/evidence_retrieval.py:152-243`` 的
``EvidenceRetrievalKernel._retrieve_multi`` 的**召回 + 融合**两段。1.0 那条链有四步：

    多通道召回 → rank(weighted_rrf) → 种子门控的 adjacency 扩展 → 条件证据判定

S4 只搬前两步。后两步要种子分级与 ``EvidencePacket``，属于 S6。

**接线逐条照搬 1.0：**

- 通道集合来自 ``build_default_retrievers``（``backend/retrieval/__init__.py:65-85``），
  构建顺序 ``metadata → entity → lexical → visual_ann → text_ann → adjacency``；
- 召回循环**跳过 ``kind == "expander"`` 的通道**（``evidence_retrieval.py:198-201``），
  只有 primary 通道进 ``channel_hits``；
- 融合只有一次调用，权重表用 ``DEFAULT_CHANNEL_WEIGHTS``：``evidence_retrieval.py:241-243``
  → ``retrieval/ranking.py:101-110``（``weighted_rrf`` 分支）→ ``fusion.fuse``；
- **缺通道的形态是「不出现」**，不是空列表也不是错误。1.0 里没启用的通道压根不在
  ``retrievers`` 列表里，``channel_hits`` 里就没有那个键。2.0 的 entity 到 S5b 才有类
  （Task 83），text_ann 要等 S6——后者在这里连调用都没有，不是「调了然后返回空」。

**adjacency 不接。** 1.0 ``configs/retrieval/defaults.json:10`` 里 ``"adjacency": false``，
它连实例都不会被建；即使建了，``kind="expander"`` 也让它不进并行召回——Kernel 拿
primary 融合结果里的 exact/strong 当种子再 ``expand``（``evidence_retrieval.py:246-273``），
扩展结果 append 在主结果之后。S4 没有种子分级（那是 S6 的条件判定），接进来只会多一条
恒空的通道。

**通道顺序是语义，不是排版。** ``fusion.fuse`` 在候选**第一次出现**时按当时那个通道定
``evidence_class``（``domain/retrieval/fusion.py:76-84``），而 metadata 是 anchor 通道：
一个同时被 metadata 与 lexical 命中的候选，只有 metadata 先进才拿得到 +1.0 的锚点加成。
1.0 的构建顺序就是 metadata 在前。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from datetime import datetime

from sentrix.application.retrieval.evaluate_conditions import EvaluateConditions
from sentrix.application.retrieval.index_observation_text import compose_text
from sentrix.application.retrieval.retrieve_entity import RetrieveEntity
from sentrix.application.retrieval.retrieve_graph import GRAPH_CHANNEL, RetrieveGraph
from sentrix.application.retrieval.retrieve_lexical import RetrieveLexical
from sentrix.application.retrieval.retrieve_metadata import RetrieveMetadata
from sentrix.application.retrieval.retrieve_text_ann import (
    RetrieveTextAnn,
    TextSearchRequest,
    TextSearchResult,
)
from sentrix.application.retrieval.retrieve_visual import (
    RetrieveVisual,
    VisualSearchRequest,
    VisualSearchResult,
)
from sentrix.domain.media.models import MediaType
from sentrix.domain.media.ports import AssetRepository, MediaStorage, ObservationRepository
from sentrix.domain.retrieval.conditions import Condition
from sentrix.domain.retrieval.fusion import DEFAULT_CHANNEL_WEIGHTS, fuse
from sentrix.domain.retrieval.models import CandidateHit, ChannelTrace, FusedCandidate
from sentrix.domain.retrieval.ports import Reranker, VisualEvidenceUtility

log = logging.getLogger("sentrix.retrieval.evidence")

METADATA_CHANNEL = "metadata"
ENTITY_CHANNEL = "entity"
LEXICAL_CHANNEL = "lexical"
VISUAL_CHANNEL = "visual_ann"
TEXT_CHANNEL = "text_ann"
# 重排不是召回通道，但它同样要有一条轨迹：侧车没起时结果集合不变、只有顺序退化，
# 没有这一条的话「重排真的跑过」在响应里看不出来。
RERANK_CHANNEL = "rerank"

# 每条通道按调用方上限过取一层再融合。1.0 把理由写在了注释里
# （``evidence_retrieval.py:171-176``）："Ask each enabled channel for the complete
# authorized scope so a relevant asset cannot disappear merely because another channel
# ranked it below an arbitrary head."——它的做法是把每条通道的 ``recall_limit`` 抬到
# ``max(requested_limit, authorized_count)``，即整个已授权 scope（``:176-181``）。
# 2.0 不整册回灌（一次查询把全 scope 拉进内存），改用与视觉 ANN 同一个过取倍数
# （``retrieve_visual.py`` 的 ``OVERSAMPLE_FACTOR = 4``）：**融合前不裁到交付上限**，
# 融合之后才按 limit 交付。
RECALL_OVERSAMPLE_FACTOR = 4
GRAPH_CHANNEL_WEIGHT = 0.5


@dataclass(frozen=True, slots=True)
class EvidenceRequest:
    """一次多路召回的输入。

    结构化条件（时间窗 / 媒体类型 / 地点）对应 1.0 ``HardFilterContext``
    （``backend/retrieval/base.py:23-67``）的正向条件那几格。S4 的 HTTP 端点还传不了
    它们（硬条件与查询解析属于 S6），但 metadata 通道**只在有正向条件时才给召回信号**
    （``retrieve_metadata.py`` 的早退），所以这几个字段必须存在，否则那条通道在类型上
    就没法被喂过——它会永远返回空，而不是「被接上了」。
    """

    text: str
    # None = 跨全部相册（1.0 `db.py:1514` 的 `if scope_id:`）。原先默认 `"home-default"`，
    # 那是一个**具体的空间**——不传 scope 时去查它，而它在 2.0 的空库里不存在。
    scope_id: str | None = None
    limit: int = 20
    graph_enabled: bool = True
    media_types: tuple[MediaType, ...] = ()
    source_types: tuple[str, ...] = ()
    negated_media: tuple[MediaType, ...] = ()
    time_bounds: tuple[datetime, datetime] | None = None
    place: str = ""
    # 人物条件（1.0 ``RetrievalQuery.constraints`` 里 ``dimension == "person"`` 的那几条）。
    # 与上面三个正向条件同一个处境：S5 的 HTTP 端点还传不了它（把「妈妈的照片」解析成
    # 人物条件属于 S6 的查询解析），但 **entity 通道只在有人物条件时才给召回信号**——
    # 这个字段不存在的话，那条通道在类型上就没法被喂过，它会永远返回空，而不是「被接上了」。
    person: tuple[str, ...] = ()
    # A resolved identity is a hard condition across every retrieval channel.
    linked_person_assets: tuple[str, ...] | None = None
    #: 编译阶段算出的**硬条件资格集合**。它在每个通道取 top-k 之前生效；融合后的
    #: 过滤只能删掉不合格项，补不回被挤掉的合格候选。
    eligible_asset_ids: frozenset[str] | None = None
    excluded_scopes: frozenset[str] = frozenset()
    # 结构化条件（时间 / 媒体 / 地点 / 人物）。**与上面几个字段不是一回事**：
    # 那几个是传给通道的**召回前筛**，它们影响「召回什么」，不保证结果满足条件；
    # 这一条走的是**融合后的排除**，那才是「硬条件」的全部含义。
    conditions: tuple[Condition, ...] = ()


@dataclass(frozen=True, slots=True)
class EvidenceHit:
    """一条融合后的候选。``channels`` 是「被哪些通道以第几名召回」。"""

    asset_id: str
    score: float
    channels: Mapping[str, int] = field(default_factory=dict)
    raw_scores: Mapping[str, float] = field(default_factory=dict)
    # 融合层给这条候选的**证据分级**（``anchor`` / ``semantic`` / ``expander``，见
    # ``fusion.evidence_class_for``）。``FusedCandidate`` 一直在算它，而这里原先
    # 在转成 ``EvidenceHit`` 时把它丢了——于是「这条命中的是确定性锚点还是相似度」
    # 到不了检索预览，模型只能按名次猜哪张更可能是自己要找的。
    evidence_class: str = "semantic"


@dataclass(frozen=True, slots=True)
class EvidenceResult:
    """融合结果 + 视觉通道报出来的后端健康度。

    ``backend`` / ``degraded`` 取自视觉通道：它是唯一一个「派生索引可能落后于权威
    存储」的通道（``retrieve_visual.py`` 的模块注释）。缺口必须一路传到 HTTP 响应，
    不能只有日志里那一行——1.0 就是这么把降级丢掉的。
    """

    hits: Sequence[EvidenceHit] = field(default_factory=tuple)
    backend: str = "none"
    degraded: bool = False
    degraded_reason: str = ""
    authoritative_vectors: int = 0
    # 被条件排除掉的候选数。1.0 ``EvidencePacket.excluded_count``（``:42``）。
    # **必须传出来**：没有它，「条件把所有候选都排除了」与「本来就没有候选」
    # 在响应上长得一模一样，而这两件事该做的处置相反。
    excluded_count: int = 0
    # 每个通道这一次的轨迹。1.0 ``EvidencePacket.channel_trace``——**§8 给 S6 的
    # 验收条件就是这一格**。顺序与融合的通道顺序一致（它有意义，见 ``execute``）。
    channel_trace: Sequence[ChannelTrace] = field(default_factory=tuple)
    # PhotoBench 的图记忆评测需要知道「图加入前」和「最终交付」两份候选头。
    # 这几格是内部遥测，不进入模型可见结果；助手工具会把它们写进 run trace。
    primary_asset_ids: Sequence[str] = field(default_factory=tuple)
    graph_asset_ids: Sequence[str] = field(default_factory=tuple)
    fused_asset_ids: Sequence[str] = field(default_factory=tuple)


def _visual_candidates_health(
    result: VisualSearchResult,
) -> tuple[tuple[CandidateHit, ...], str, bool, str]:
    """视觉通道的候选 + 它的健康度。**两个一起取**，理由见 ``record`` 的 docstring。"""
    return _visual_candidates(result), result.backend, result.degraded, result.degraded_reason


def _text_candidates_health(
    result: TextSearchResult,
) -> tuple[tuple[CandidateHit, ...], str, bool, str]:
    return _text_candidates(result), result.backend, result.degraded, result.degraded_reason


def _visual_candidates(result: VisualSearchResult) -> tuple[CandidateHit, ...]:
    """还原成 1.0 ``VisualAnnRetriever.retrieve`` 交给 Kernel 的那张命中表。

    ``RetrieveVisual`` 是 S2 的单通道用例，内部已经 ``fuse`` 过一次；但融合只消费
    ``rank``，而名次原样记在 ``channels["visual_ann"]``、原始分数记在 ``raw_scores`` 里，
    所以这里是无损还原——分数由编排层按名次重算，不沿用这里带回来的那个。
    """
    return tuple(
        CandidateHit(
            asset_id=hit.asset_id,
            channel=VISUAL_CHANNEL,
            rank=hit.channels[VISUAL_CHANNEL],
            raw_score=hit.raw_scores.get(VISUAL_CHANNEL, 0.0),
        )
        for hit in result.hits
        if VISUAL_CHANNEL in hit.channels
    )


def _text_candidates(result: TextSearchResult) -> tuple[CandidateHit, ...]:
    """还原成 1.0 ``TextAnnRetriever.retrieve`` 交给 Kernel 的那张命中表。

    与 ``_visual_candidates`` 同形：``RetrieveTextAnn`` 内部已经 ``fuse`` 过一次，
    但融合只消费 ``rank``，而名次记在 ``channels["text_ann"]``、原始分数记在
    ``raw_scores`` 里，所以这里是无损还原——分数由编排层按名次重算。
    """
    return tuple(
        CandidateHit(
            asset_id=hit.asset_id,
            channel=TEXT_CHANNEL,
            rank=hit.channels[TEXT_CHANNEL],
            raw_score=hit.raw_scores.get(TEXT_CHANNEL, 0.0),
        )
        for hit in result.hits
        if TEXT_CHANNEL in hit.channels
    )


class RetrieveEvidence:
    """五条 primary 通道 → 加权 RRF，再接可选的 graph 拓展通道。"""

    def __init__(
        self,
        *,
        visual: RetrieveVisual,
        lexical: RetrieveLexical,
        metadata: RetrieveMetadata,
        entity: RetrieveEntity,
        text: RetrieveTextAnn,
        conditions: EvaluateConditions | None = None,
        graph: RetrieveGraph | None = None,
        # 重排是可选增强：``reranker`` 为 ``None`` 时整段逻辑不执行。
        # ``observations`` 只在重排启用时需要——候选文本来自观察，不由请求自带。
        reranker: Reranker | None = None,
        observations: ObservationRepository | None = None,
        rerank_top_k: int = 24,
        utility: VisualEvidenceUtility | None = None,
        assets: AssetRepository | None = None,
        media_storage: MediaStorage | None = None,
        utility_concurrency: int = 2,
    ) -> None:
        self._visual = visual
        self._lexical = lexical
        self._metadata = metadata
        self._entity = entity
        self._text = text
        self._conditions = conditions
        self._graph = graph
        self._reranker = reranker
        self._observations = observations
        self._rerank_top_k = rerank_top_k
        self._utility = utility
        self._assets = assets
        self._media_storage = media_storage
        self._utility_concurrency = max(1, min(4, utility_concurrency))
        if reranker is not None and observations is None:
            raise ValueError("启用重排时必须提供 ObservationRepository：候选文本来自观察")

    def _rerank(
        self,
        *,
        query: str,
        candidates: Sequence[FusedCandidate],
        traces: list[ChannelTrace],
    ) -> list[FusedCandidate]:
        """把 RRF 头部交给交叉编码器重排；任何失败都原样返回。

        **只动顺序，不动集合。** 头部 ``rerank_top_k`` 条按重排分数降序（同分保持
        RRF 顺序），没有观察文本的候选排在它们之后、仍是 RRF 顺序，``rerank_top_k``
        之后的尾部原样跟在最后。这三条合起来保证重排不可能把一条候选弄丢——它带来
        的只是「头部换序」，而交付上限截断的正是头部，所以顺序变化会真实影响结果。

        **分数只进 ``raw_scores["rerank"]``，不覆盖 RRF 分数。** 交付的 ``score``
        仍是融合分数，两个数在 trace 里能分开看：一个是「多路召回有多同意」，一个
        是「交叉编码器认为有多相关」，混成一个数就再也拆不开。

        失败（侧车没起、超时、分数条数对不上）→ 返回原列表并记一条 ``degraded``
        轨迹。**降级必须被读出来**：1.0 的教训是降级只写日志，接口照常返回，读数
        上看不出这一路其实没跑。
        """
        reranker = self._reranker
        observations = self._observations
        if reranker is None or observations is None:
            return list(candidates)
        head = list(candidates[: self._rerank_top_k])
        tail = list(candidates[self._rerank_top_k :])
        if not head:
            return list(candidates)

        started = time.monotonic()
        documents: list[str] = []
        for candidate in head:
            latest = max(
                observations.list_by_asset(candidate.asset_id),
                key=lambda item: item.updated_at,
                default=None,
            )
            documents.append(compose_text(latest) if latest is not None else "")
        scorable = [index for index, document in enumerate(documents) if document]
        if not scorable:
            traces.append(
                ChannelTrace(
                    channel=RERANK_CHANNEL,
                    status="ok",
                    candidate_count=0,
                    latency_ms=round((time.monotonic() - started) * 1000, 1),
                    backend=reranker.model_id,
                )
            )
            return list(candidates)

        scores = reranker.rerank(query, [documents[index] for index in scorable])
        latency_ms = round((time.monotonic() - started) * 1000, 1)
        if len(scores) != len(scorable):
            detail = getattr(reranker, "load_error", "")
            reason = f"重排返回 {len(scores)}/{len(scorable)} 个分数"
            if detail:
                reason = f"{reason}；{detail}"
            traces.append(
                ChannelTrace(
                    channel=RERANK_CHANNEL,
                    status="degraded",
                    candidate_count=0,
                    latency_ms=latency_ms,
                    backend=reranker.model_id,
                    reason=reason,
                )
            )
            return list(candidates)

        # 同分时按候选在 RRF 里的原位置排序（``sorted`` 本身稳定，显式带上位置更清楚）。
        ranked = sorted(
            ((index, float(scores[position])) for position, index in enumerate(scorable)),
            key=lambda item: (-item[1], item[0]),
        )
        scored = [
            replace(head[index], raw_scores={**head[index].raw_scores, RERANK_CHANNEL: score})
            for index, score in ranked
        ]
        unscored = [candidate for index, candidate in enumerate(head) if not documents[index]]
        traces.append(
            ChannelTrace(
                channel=RERANK_CHANNEL,
                status="ok",
                candidate_count=len(scored),
                latency_ms=latency_ms,
                backend=reranker.model_id,
            )
        )
        return [*scored, *unscored, *tail]

    @staticmethod
    def _unique_candidates(candidates: Sequence[FusedCandidate]) -> list[FusedCandidate]:
        """Keep the first fused record for an asset while preserving retrieval order."""
        unique: list[FusedCandidate] = []
        seen: set[str] = set()
        for candidate in candidates:
            if candidate.asset_id in seen:
                continue
            seen.add(candidate.asset_id)
            unique.append(candidate)
        return unique

    def _graph_fallback(
        self,
        *,
        primary: Sequence[FusedCandidate],
        graph: Sequence[FusedCandidate],
        limit: int,
    ) -> list[FusedCandidate]:
        """The pre-utility graph policy, used only when utility scoring is unavailable."""
        graph_slots = min(len(graph), max(1, min(4, limit // 4 or 1)))
        selected = [*primary[: max(0, limit - graph_slots)], *graph[:graph_slots]]
        selected_ids = {candidate.asset_id for candidate in selected}
        if len(selected) < limit:
            selected.extend(candidate for candidate in primary if candidate.asset_id not in selected_ids)
        return selected[:limit]

    def _utility_select(
        self,
        *,
        question: str,
        candidates: Sequence[FusedCandidate],
        limit: int,
        traces: list[ChannelTrace],
    ) -> list[FusedCandidate] | None:
        """Score the complete retrieved union, then select the utility-ranked head.

        This follows Utility-MRAG's separation of recall and evidence selection: the
        ordinary and graph candidate pools are first unioned, every scoreable image in
        that pool is sent to the small surrogate, and only then is the final ``limit``
        applied.  A failed score is local to that candidate; it must not discard scores
        already obtained for the rest of the pool.
        """
        utility = self._utility
        assets = self._assets
        storage = self._media_storage
        if utility is None or assets is None or storage is None:
            return None
        pool = self._unique_candidates(candidates)
        started = time.monotonic()
        prepared: list[tuple[int, FusedCandidate, bytes]] = []
        fallback: list[tuple[int, FusedCandidate]] = []
        failures: list[str] = []
        for position, candidate in enumerate(pool):
            asset = assets.get(candidate.asset_id)
            if asset is None:
                fallback.append((position, candidate))
                failures.append(f"missing:{candidate.asset_id}")
                continue
            if asset.media_type != MediaType.IMAGE:
                # Utility-MRAG's surrogate is an image scorer.  Video assets in this
                # project are represented by image keyframes, so the video row itself
                # remains a deterministic fallback rather than being silently dropped.
                fallback.append((position, candidate))
                continue
            try:
                prepared.append((position, candidate, storage.read_asset(asset)))
            except OSError as error:
                fallback.append((position, candidate))
                failures.append(f"unreadable:{candidate.asset_id}:{error}")

        def score_one(image: bytes) -> float | None:
            try:
                return utility.score(question, image)
            except Exception as error:  # noqa: BLE001 - one bad image must not abort selection
                log.warning("效用评分候选失败: %s", error)
                return None

        scored: list[tuple[float, int, FusedCandidate]] = []
        unscored_images: list[tuple[int, FusedCandidate]] = []
        if prepared:
            with ThreadPoolExecutor(max_workers=self._utility_concurrency) as executor:
                futures = [executor.submit(copy_context().run, score_one, image) for _, _, image in prepared]
                scores = [future.result() for future in futures]
            for (position, candidate, _), score in zip(prepared, scores, strict=True):
                if score is None:
                    unscored_images.append((position, candidate))
                    failures.append(f"score_unavailable:{candidate.asset_id}")
                else:
                    scored.append(
                        (
                            float(score),
                            position,
                            replace(candidate, raw_scores={**candidate.raw_scores, "utility": float(score)}),
                        )
                    )

        latency_ms = round((time.monotonic() - started) * 1000, 1)
        if not scored:
            traces.append(
                ChannelTrace(
                    channel="utility",
                    status="degraded",
                    candidate_count=len(pool),
                    latency_ms=latency_ms,
                    reason=("no_scoreable_candidates" if not prepared else ";".join(failures[:3])),
                )
            )
            return None

        ranked_images = [candidate for _, _, candidate in sorted(scored, key=lambda row: (-row[0], row[1]))]
        fallback_with_order = [
            candidate
            for _, candidate in sorted(
                [*[(position, candidate) for position, candidate in unscored_images], *fallback],
                key=lambda row: row[0],
            )
        ]
        ranked = self._unique_candidates([*ranked_images, *fallback_with_order])
        backend = "utility"
        with suppress(Exception):
            backend = utility.model_id
        traces.append(
            ChannelTrace(
                channel="utility",
                status="degraded" if failures else "ok",
                candidate_count=len(pool),
                latency_ms=latency_ms,
                backend=backend,
                reason=(";".join(failures[:3]) if failures else ""),
            )
        )
        return ranked[:limit]

    def execute(self, request: EvidenceRequest) -> EvidenceResult:
        text = request.text.strip()
        if not text:
            return EvidenceResult()
        limit = max(1, request.limit)
        recall_limit = limit * RECALL_OVERSAMPLE_FACTOR
        person_assets = request.linked_person_assets
        eligible = frozenset(person_assets) if person_assets is not None else None
        if request.eligible_asset_ids is not None:
            eligible = (
                request.eligible_asset_ids
                if eligible is None
                else eligible & request.eligible_asset_ids
            )
        visibility: dict[str, bool] = {}

        def included(asset_id: str) -> bool:
            if eligible is not None and asset_id not in eligible:
                return False
            if not request.excluded_scopes or self._assets is None:
                return True
            if asset_id not in visibility:
                asset = self._assets.get(asset_id)
                visibility[asset_id] = asset is not None and asset.scope_id not in request.excluded_scopes
            return visibility[asset_id]

        channel_weights = {**DEFAULT_CHANNEL_WEIGHTS, GRAPH_CHANNEL: GRAPH_CHANNEL_WEIGHT}
        primary_weights = {name: weight for name, weight in channel_weights.items() if name != GRAPH_CHANNEL}

        # **每个通道都先记一条 trace，再谈命中**——1.0 ``evidence_retrieval.py:203-230``。
        # 通道抛异常时 ``channel_hits[name] = []`` 而 trace 照样留一条带 ``reason`` 的：
        # 「这一路挂了」与「这一路跑了没找到」在候选列表上长得一模一样，
        # 而那正是 S6 要证明的东西（见 ``ChannelTrace`` 的 docstring）。
        traces: list[ChannelTrace] = []

        def record(
            name: str, run: Callable[[], tuple[Sequence[CandidateHit], str, bool, str]]
        ) -> Sequence[CandidateHit]:
            """跑一个通道并记下它的轨迹。

            ``run`` **把调用本身包在里面**，返回 ``(候选, backend, 是否降级, 原因)``。
            健康度必须在**跑完之后**才拿得到，所以不能像早先那样当参数先算出来——
            那样两个向量通道的调用会落在 try 之外，它们抛异常时整次检索就挂了
            （定点变异抓到过这一版）。**一个通道挂了不该让整次检索挂掉**，
            那是 1.0 那个 ``except`` 的全部意义。
            """
            started = time.monotonic()
            try:
                hits, backend, degraded, degraded_reason = run()
            except Exception as error:  # noqa: BLE001 - 见 docstring
                log.warning("召回通道 %s 抛异常，本次按空结果继续: %s", name, error)
                traces.append(
                    ChannelTrace(
                        channel=name,
                        status="error",
                        candidate_count=0,
                        latency_ms=round((time.monotonic() - started) * 1000, 1),
                        reason=str(error),
                    )
                )
                return ()
            traces.append(
                ChannelTrace(
                    channel=name,
                    # 降级与失败是两回事：降级说明这一路**跑到了**、只是后端换了
                    # （1.0 的 ``getattr(retriever, "status", "ok")`` 是同一个自由度）。
                    status="degraded" if degraded else "ok",
                    candidate_count=len(hits),
                    latency_ms=round((time.monotonic() - started) * 1000, 1),
                    backend=backend,
                    reason=degraded_reason if degraded else "",
                )
            )
            return hits

        def plain(hits: Sequence[CandidateHit]) -> tuple[Sequence[CandidateHit], str, bool, str]:
            """三条没有健康度的通道（metadata / entity / lexical）用这个包一下。"""
            return hits, "", False, ""

        def person_hits() -> Sequence[CandidateHit]:
            if person_assets is None:
                return self._entity.execute(
                    people=request.person,
                    scope_id=request.scope_id,
                    limit=recall_limit,
                    eligible_asset_ids=eligible,
                )
            candidates = person_assets[:recall_limit]
            if self._conditions is not None and request.conditions:
                # Apply qualifiers before truncating the entity channel, so an older
                # matching photo survives even when the person has many newer photos.
                kept: list[str] = []
                for start in range(0, len(person_assets), recall_limit):
                    kept.extend(
                        self._conditions.filter(
                            person_assets[start : start + recall_limit],
                            request.conditions,
                            scope_id=request.scope_id,
                        ).kept
                    )
                    if len(kept) >= recall_limit:
                        break
                candidates = tuple(kept[:recall_limit])
            return [
                CandidateHit(
                    asset_id=asset_id, channel=ENTITY_CHANNEL, rank=rank, raw_score=1.0, score_kind="discrete"
                )
                for rank, asset_id in enumerate(candidates, 1)
            ]

        # 视觉通道的健康度**还要往上报一层**（``EvidenceResult.backend`` / ``degraded``
        # 是响应顶层的字段），而它的调用现在在 ``record`` 里面。用一个一格盒子把它带出来。
        # 通道挂了时盒子是空的 → 顶层回 ``none``/未降级，那正是 ``EvidenceResult`` 的
        # 默认值，也是实情。
        visual_box: list[VisualSearchResult] = []

        def run_visual() -> tuple[Sequence[CandidateHit], str, bool, str]:
            result = self._visual.execute(
                VisualSearchRequest(
                    text=text,
                    scope_id=request.scope_id,
                    limit=recall_limit,
                    eligible_asset_ids=eligible,
                )
            )
            visual_box.append(result)
            return _visual_candidates_health(result)

        # 这个 dict 的插入顺序必须与 1.0 的构建顺序一致：metadata 最先，锚点加成才会
        # 落在同时被 metadata 与语义通道命中的候选上。
        channel_hits: dict[str, Sequence[CandidateHit]] = {
            METADATA_CHANNEL: record(
                METADATA_CHANNEL,
                lambda: plain(
                    self._metadata.execute(
                        scope_id=request.scope_id,
                        time_bounds=request.time_bounds,
                        media_types=request.media_types,
                        negated_media=request.negated_media,
                        place=request.place,
                        eligible_asset_ids=eligible,
                    )
                ),
            ),
            # entity 排在 metadata 之后、lexical 之前——1.0 ``build_default_retrievers``
            # 的构建顺序就是 metadata → entity → lexical → visual_ann。anchor 加成按
            # **候选第一次出现时**的通道给，顺序换了，同时被 entity 与 lexical 命中的
            # 候选就拿不到那 +1.0。
            ENTITY_CHANNEL: record(
                ENTITY_CHANNEL,
                lambda: plain(person_hits()),
            ),
            LEXICAL_CHANNEL: record(
                LEXICAL_CHANNEL,
                lambda: plain(
                    self._lexical.execute(
                        whole_query=text,
                        scope_id=request.scope_id,
                        limit=recall_limit,
                        eligible_asset_ids=eligible,
                    )
                ),
            ),
            # 两个向量通道把后端的健康度一路带上来（``backend`` / ``degraded``）——
            # 那是它们唯一能说清「为什么这一路没结果」的地方。
            VISUAL_CHANNEL: record(
                VISUAL_CHANNEL,
                run_visual,
            ),
            # text_ann 排在最后——1.0 ``build_default_retrievers`` 的构建顺序是
            # metadata → entity → lexical → visual_ann → text_ann。anchor 加成按
            # **候选第一次出现时**的通道给，顺序换了拿到的加成就不一样。
            TEXT_CHANNEL: record(
                TEXT_CHANNEL,
                lambda: _text_candidates_health(
                    self._text.execute(
                        TextSearchRequest(
                            text=text,
                            scope_id=request.scope_id,
                            limit=recall_limit,
                            eligible_asset_ids=eligible,
                        )
                    )
                ),
            ),
        }
        # 先固定 primary 基线，再把它的头部交给图做种子。不能把所有过取候选都
        # 送进图：那会让一个低置信度的尾部命中扩大遍历面，也会令图效果基线失去
        # 「图加入前实际交付头部」的含义。
        if request.source_types:
            if self._assets is None:
                raise ValueError("来源筛选需要资产仓储")
            source_assets = self._assets.get_many(
                [hit.asset_id for hits in channel_hits.values() for hit in hits]
            )
            allowed = {
                identifier
                for identifier, asset in source_assets.items()
                if asset.media_type is MediaType.TEXT
                and (asset.source_metadata.document_type or "document") in request.source_types
            }
            channel_hits = {
                channel: tuple(hit for hit in hits if hit.asset_id in allowed)
                for channel, hits in channel_hits.items()
            }
        primary_fused = fuse(channel_hits, channel_weights=primary_weights)
        if eligible is not None or request.excluded_scopes:
            primary_fused = [candidate for candidate in primary_fused if included(candidate.asset_id)]

        # 图是由 primary 结果提供种子的 expander，不参与前面的并行召回。
        # 这样即使图尚未构建，原有五路检索仍然完整返回；图本身的降级会单独出现在
        # channel_trace，而不是伪装成「没有相关结果」。
        if request.graph_enabled and self._graph is not None and not request.source_types:
            graph_started = time.monotonic()
            try:
                graph_result = self._graph.execute(
                    seed_asset_ids=[candidate.asset_id for candidate in primary_fused[:limit]],
                    scope_id=request.scope_id,
                    limit=max(recall_limit, limit * 2),
                    question=text,
                )
                channel_hits[GRAPH_CHANNEL] = tuple(
                    hit for hit in graph_result.hits if included(hit.asset_id)
                )
                traces.append(
                    ChannelTrace(
                        channel=GRAPH_CHANNEL,
                        status="degraded" if graph_result.degraded else "ok",
                        candidate_count=len(graph_result.hits),
                        latency_ms=round((time.monotonic() - graph_started) * 1000, 1),
                        backend=graph_result.backend,
                        reason=graph_result.reason if graph_result.degraded else "",
                    )
                )
            except Exception as error:  # noqa: BLE001 - 图是可降级的派生通道
                log.warning("图记忆拓展抛异常，本次按空结果继续: %s", error)
                channel_hits[GRAPH_CHANNEL] = ()
                traces.append(
                    ChannelTrace(
                        channel=GRAPH_CHANNEL,
                        status="error",
                        candidate_count=0,
                        latency_ms=round((time.monotonic() - graph_started) * 1000, 1),
                        reason=str(error),
                    )
                )

        fused = fuse(channel_hits, channel_weights=channel_weights)

        # **条件判定排在融合之后、交付之前。** 1.0 ``evidence_retrieval.py:325``
        # 的 ``_evaluate_fused`` 就是这个位置。放在前面（比如放在通道里）会变成
        # 「每条通道各自过滤」，而条件判定要的是「对整个候选集一次」，
        # 否则被 A 通道排除的候选还会从 B 通道进来。
        excluded_count = 0
        if eligible is not None or request.excluded_scopes:
            eligible_fused = [candidate for candidate in fused if included(candidate.asset_id)]
            excluded_count = len(fused) - len(eligible_fused)
            fused = eligible_fused
        if self._conditions is not None and request.conditions:
            outcome = self._conditions.filter(
                [candidate.asset_id for candidate in fused],
                request.conditions,
                scope_id=request.scope_id,
            )
            kept = set(outcome.kept)
            fused = [candidate for candidate in fused if candidate.asset_id in kept]
            primary_fused = [candidate for candidate in primary_fused if candidate.asset_id in kept]
            excluded_count += outcome.excluded_count

        # **重排排在条件过滤之后、交付之前。** 条件判定是硬筛，先后顺序不影响筛的
        # 结果；而交付截断与图槽位选择都应该看到重排后的头部。图种子在上面已经按
        # **未重排**的 primary 头取过——图的基线是「图加入前实际交付的头部」，让
        # 重排去改种子会把两个变量缠在一起，回头分不清是谁的效果。
        primary_fused = self._rerank(query=text, candidates=primary_fused, traces=traces)

        # graph 是 expander，不应像第六条独立 primary 通道一样凭 RRF 分数把结果
        # 全部压在尾部（primary 的 RRF 分数天然大一个数量级，旧实现因此在正常
        # limit 下几乎永远看不到图扩展）。保留 primary 的排序作为基线，并为图扩展
        # 预留一个小而确定的尾部窗口；窗口内按 graph 的 0.5 应用层权重与路径排名
        # 选择，未命中时再由 primary 补位。这样既不改冻结 DEFAULT_CHANNEL_WEIGHTS，
        # 也不会让图候选反向改变 primary 排名。
        graph_candidates: list[FusedCandidate] = []
        if channel_hits.get(GRAPH_CHANNEL):
            primary_ids = {candidate.asset_id for candidate in primary_fused}
            graph_candidates = [
                candidate
                for candidate in fused
                if GRAPH_CHANNEL in candidate.channels and candidate.asset_id not in primary_ids
            ]
            graph_candidates.sort(
                key=lambda candidate: (
                    candidate.channels.get(GRAPH_CHANNEL, 10**9),
                    -candidate.score,
                    candidate.asset_id,
                )
            )
        fallback = self._graph_fallback(primary=primary_fused, graph=graph_candidates, limit=limit)
        if request.graph_enabled and self._utility is not None:
            # Score the complete ordinary+graph recall pool, not only the six
            # delivery slots and not only three graph candidates.
            utility_selected = self._utility_select(
                question=text,
                candidates=[*primary_fused, *graph_candidates],
                limit=limit,
                traces=traces,
            )
            fused = utility_selected if utility_selected is not None else fallback
        elif graph_candidates:
            fused = fallback
        else:
            fused = primary_fused[:limit]

        graph_asset_ids = tuple(candidate.asset_id for candidate in channel_hits.get(GRAPH_CHANNEL, ()))
        primary_asset_ids = tuple(candidate.asset_id for candidate in primary_fused[:limit])
        fused_asset_ids = tuple(candidate.asset_id for candidate in fused[:limit])

        return EvidenceResult(
            hits=tuple(
                EvidenceHit(
                    asset_id=candidate.asset_id,
                    score=candidate.score,
                    channels=dict(candidate.channels),
                    raw_scores=dict(candidate.raw_scores),
                    evidence_class=candidate.evidence_class,
                )
                for candidate in fused[:limit]
            ),
            backend=visual_box[0].backend if visual_box else "none",
            degraded=visual_box[0].degraded if visual_box else False,
            degraded_reason=visual_box[0].degraded_reason if visual_box else "",
            authoritative_vectors=visual_box[0].authoritative_vectors if visual_box else 0,
            excluded_count=excluded_count,
            channel_trace=tuple(traces),
            primary_asset_ids=primary_asset_ids,
            graph_asset_ids=graph_asset_ids,
            fused_asset_ids=fused_asset_ids,
        )
