"""事件文档搜索：事件 FTS + ``event_document`` 向量空间，命中展开真实成员。

事件命中不重写成最后一张图的命中；返回 active 文档版本、命中字段/证据与全部成员，
并单独标出实际命中的成员。旧文档/已撤回文档不会被返回。

**向量通道接的是 ``memory_vectors``**（``IndexEventDocument`` 的写入目标），不是
``text_vectors``；接错仓储时索引“看起来正常”，只是这一路永远查不到。

每次调用返回自己的通道报告，不再把 ``last_vector_status`` 写在实例上——并发/重用时
上一次调用的状态会冒充这一次的结果。向量命中还要核对 metadata 里的
``document_id`` / ``document_revision``：命中旧文档的向量不能给新文档背书。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from sentrix.domain.memories.events import EventDocument, EventDocumentMember
from sentrix.domain.memories.ports import EventDocumentRepository, EventRepository
from sentrix.domain.retrieval import scheme
from sentrix.domain.retrieval.ports import (
    TextEmbedder,
    VectorHit,
    VectorIndex,
    VectorIndexUnavailable,
    VectorRepository,
)

EVENT_SOURCE = "event_document"
#: 本轮图片事件检索协议。只融合名次，不把不同尺度的原始分相加。
RRF_K = 60


@dataclass(frozen=True, slots=True)
class EventSearchResult:
    event_id: str
    document: EventDocument
    matched_fields: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    channels: tuple[str, ...]
    score: float
    matched_observation_ids: tuple[str, ...]
    all_members: tuple[EventDocumentMember, ...]
    #: 通道实际名次。融合与 trace 都读它，不能再把 rank 写成常数 1。
    rank_by_channel: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EventChannelReport:
    channel: str
    status: str
    candidate_count: int = 0
    backend: str = ""
    reason: str = ""
    eligible_count: int = 0
    raw_candidate_count: int = 0
    valid_candidate_count: int = 0

    def as_dict(self) -> dict[str, object]:
        return {
            "channel": self.channel,
            "status": self.status,
            "candidate_count": self.candidate_count,
            "backend": self.backend,
            "reason": self.reason,
            "eligible_count": self.eligible_count,
            "raw_candidate_count": self.raw_candidate_count,
            "valid_candidate_count": self.valid_candidate_count,
        }


@dataclass(frozen=True, slots=True)
class EventSearchOutcome:
    results: tuple[EventSearchResult, ...] = ()
    channels: tuple[EventChannelReport, ...] = ()
    coverage: Mapping[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class _Lexical:
    score: float
    fields: set[str]
    refs: set[str]
    observations: set[str]


class SearchEventDocuments:
    def __init__(
        self,
        *,
        documents: EventDocumentRepository,
        embedder: TextEmbedder | None = None,
        index: VectorIndex | None = None,
        vectors: VectorRepository | None = None,
        events: EventRepository | None = None,
    ) -> None:
        self._documents = documents
        self._embedder = embedder
        self._index = index
        self._vectors = vectors
        self._events = events

    def _is_image_event(self, event_id: str) -> bool:
        """图片事件文档只能对应非 ``video_scene`` 事件。

        视频场景也会发布事件文档，但它必须走 ``video_scene``/``video_group`` 的视频
        读取链路；让它出现在图片事件榜会把占位场景摘要当成图片事件交付。
        """
        if self._events is None:
            return True
        record = self._events.get(event_id)
        return record is None or record.source_type != "video_scene"

    def execute(
        self,
        *,
        query: str,
        scope_id: str,
        limit: int = 20,
        member_detail_ranks: Mapping[str, int] | None = None,
        eligible_event_ids: frozenset[str] | None = None,
        modalities: frozenset[str] = frozenset({"image"}),
    ) -> tuple[EventSearchResult, ...]:
        """兼容入口（timeline/REST）；状态与覆盖走 :meth:`search` 的 outcome。"""
        return self.search(
            query=query,
            scope_id=scope_id,
            limit=limit,
            member_detail_ranks=member_detail_ranks,
            eligible_event_ids=eligible_event_ids,
            modalities=modalities,
        ).results

    def search(
        self,
        *,
        query: str,
        scope_id: str,
        limit: int = 20,
        member_detail_ranks: Mapping[str, int] | None = None,
        eligible_event_ids: frozenset[str] | None = None,
        modalities: frozenset[str] = frozenset({"image"}),
    ) -> EventSearchOutcome:
        """三路排名融合：event_fts / event_vector / member_detail。

        RRF 只消费名次，不把 FTS 分与余弦分直接相加。``member_detail_ranks`` 表达
        “资产细节命中后归入事件”的最佳名次；同一事件每通道最多一条排名。

        **只服务图片事件文档。** 视频事件（group/scene）走共同词法投影
        （``SearchVideoMemories``），因此 video-only 时这里明确 ``not_run``，而不是
        返回一个“图片事件没有结果”的空榜；member_detail 也只读文本，不调用任何视觉通道。
        """
        text = query.strip()
        limit = max(1, int(limit))
        if "image" not in modalities:
            return EventSearchOutcome(
                channels=(
                    EventChannelReport("event_fts", "not_run", reason="video_events_use_source_index"),
                    EventChannelReport("event_vector", "not_run", reason="video_events_use_source_index"),
                    EventChannelReport("member_detail", "not_run", reason="video_events_use_source_index"),
                ),
                coverage={
                    "execution_complete": False,
                    "reason": "video_events_use_source_index",
                    "no_match": True,
                },
            )
        if eligible_event_ids is not None and not eligible_event_ids:
            return EventSearchOutcome(
                channels=(
                    EventChannelReport("event_fts", "ok", reason="no_eligible_events"),
                    EventChannelReport("event_vector", "not_run", reason="no_eligible_events"),
                    EventChannelReport("member_detail", "not_run", reason="no_eligible_events"),
                ),
                coverage={
                    "execution_complete": True,
                    "candidate_pool_exhausted": True,
                    "no_match": True,
                    "eligible_count": 0,
                },
            )
        if not text:
            return EventSearchOutcome(
                channels=(
                    EventChannelReport("event_fts", "not_run", reason="empty_query"),
                    EventChannelReport("event_vector", "not_run", reason="empty_query"),
                    EventChannelReport("member_detail", "not_run", reason="empty_query"),
                ),
                coverage={"execution_complete": False, "reason": "empty_query"},
            )

        lex_raw, fts_error = self._fts(text, scope_id, limit, eligible_event_ids)
        vector_raw, vector_report, query_vector = self._vector(
            text, scope_id, limit, eligible_event_ids
        )
        detail_raw = dict(member_detail_ranks or {})

        canonical: dict[str, str] = {}
        redirect_errors: dict[str, str] = {}

        def canon(event_id: str) -> str | None:
            if event_id in canonical:
                return canonical[event_id]
            target, reason = self._documents.canonical_event_id(event_id)
            if reason:
                redirect_errors[event_id] = reason
                return None
            canonical[event_id] = target
            return target

        lex: dict[str, _Lexical] = {}
        for hit in lex_raw:
            target = canon(hit.event_id)
            if target is None:
                continue
            if eligible_event_ids is not None and target not in eligible_event_ids:
                continue
            current = lex.get(target)
            if current is None:
                lex[target] = _Lexical(
                    score=float(hit.score),
                    fields=set(hit.matched_fields),
                    refs=set(hit.evidence_refs),
                    observations=set(hit.content_observation_ids),
                )
            else:
                # 同一 canonical 事件的多条旧 id 贡献：汇总最佳分数、并集字段/证据。
                current.score = max(current.score, float(hit.score))
                current.fields.update(hit.matched_fields)
                current.refs.update(hit.evidence_refs)
                current.observations.update(hit.content_observation_ids)

        vector_candidates: dict[str, tuple[float, Mapping[str, object]]] = {}
        for hit in vector_raw:
            if hit.source_type != EVENT_SOURCE:
                continue
            target = canon(hit.source_id)
            if target is None:
                continue
            if eligible_event_ids is not None and target not in eligible_event_ids:
                continue
            previous = vector_candidates.get(target)
            if previous is None or hit.score > previous[0]:
                vector_candidates[target] = (float(hit.score), dict(hit.metadata))

        detail: dict[str, int] = {}
        for event_id, rank in detail_raw.items():
            target = canon(event_id)
            if target is None:
                continue
            if eligible_event_ids is not None and target not in eligible_event_ids:
                continue
            detail[target] = min(detail.get(target, rank), rank)

        event_ids = list(dict.fromkeys([*lex, *vector_candidates, *detail]))
        documents = self._documents.active_for_events(event_ids)
        raw_candidate_count = len(event_ids)

        # 向量命中必须属于**当前 active 文档**；旧向量不能给新文档背书。
        vector_scores: dict[str, float] = {}
        invalid_vector = 0
        for event_id, (score, metadata) in vector_candidates.items():
            document = documents.get(event_id)
            if document is None:
                invalid_vector += 1
                continue
            if str(metadata.get("document_id") or "") not in {"", document.id}:
                invalid_vector += 1
                continue
            revision = str(metadata.get("document_revision") or "")
            if revision and revision != str(document.revision):
                invalid_vector += 1
                continue
            vector_scores[event_id] = score

        # 索引命中全部指向旧文档时，回退到同一事件文档空间的权威向量；旧向量不能
        # 给新文档背书，但同一份权威存储里通常已经有当前版本。
        fallback_used = False
        if invalid_vector and not vector_scores and query_vector is not None:
            if self._vectors is not None and self._embedder is not None:
                try:
                    fresh = self._vectors.search_exact(
                        space=scheme.EVENT_DOCUMENT_SPACE,
                        vector=query_vector,
                        limit=max(limit * 2, 20),
                        scope_id=scope_id or None,
                        model_name=self._embedder.model_id,
                        source_ids=eligible_event_ids,
                    )
                except Exception:  # noqa: BLE001 - 回退失败保留原有降级原因
                    fresh = ()
                for hit in fresh:
                    if hit.source_type != EVENT_SOURCE:
                        continue
                    target = canon(hit.source_id)
                    if target is None or target in vector_scores:
                        continue
                    document = documents.get(target)
                    if document is None:
                        continue
                    if str(hit.metadata.get("document_id") or "") not in {"", document.id}:
                        continue
                    revision = str(hit.metadata.get("document_revision") or "")
                    if revision and revision != str(document.revision):
                        continue
                    vector_scores[target] = float(hit.score)
                if vector_scores:
                    invalid_vector = 0
                    fallback_used = True

        lex_ranks = {
            event_id: rank
            for rank, event_id in enumerate(
                sorted(lex, key=lambda key: (-lex[key].score, key)), start=1
            )
        }
        vector_ranks = {
            event_id: rank
            for rank, event_id in enumerate(
                sorted(vector_scores, key=lambda key: (-vector_scores[key], key)), start=1
            )
        }
        results: list[EventSearchResult] = []
        for event_id in event_ids:
            document = documents.get(event_id)
            if document is None:
                continue
            if not self._is_image_event(event_id):
                continue
            lexical = lex.get(event_id)
            ranks = {
                "event_fts": lex_ranks.get(event_id, 0),
                "event_vector": vector_ranks.get(event_id, 0),
                "member_detail": detail.get(event_id, 0),
            }
            channels = tuple(name for name, rank in ranks.items() if rank > 0)
            if not channels:
                continue
            score = sum(1.0 / (RRF_K + rank) for rank in ranks.values() if rank > 0)
            matched_obs = tuple(sorted(lexical.observations)) if lexical is not None else ()
            results.append(
                EventSearchResult(
                    event_id=event_id,
                    document=document,
                    matched_fields=tuple(sorted(lexical.fields)) if lexical is not None else (),
                    evidence_refs=tuple(sorted(lexical.refs)) if lexical is not None else (),
                    channels=channels,
                    score=score,
                    matched_observation_ids=matched_obs,
                    all_members=document.members,
                    rank_by_channel={name: rank for name, rank in ranks.items() if rank > 0},
                )
            )
        results.sort(key=lambda item: (-item.score, item.event_id))
        results = results[:limit]

        vector_reason = "index_stale_fallback" if fallback_used else vector_report.reason
        if invalid_vector and not vector_reason:
            vector_reason = f"vector_document_mismatch:{invalid_vector}"
        if redirect_errors and not vector_reason:
            vector_reason = "redirect_invalid:" + ",".join(
                f"{key}={reason}" for key, reason in sorted(redirect_errors.items())[:3]
            )
        channels = (
            EventChannelReport(
                "event_fts",
                "error" if fts_error else "ok",
                candidate_count=len(lex),
                reason=fts_error,
                eligible_count=len(eligible_event_ids) if eligible_event_ids is not None else 0,
                raw_candidate_count=len(lex_raw),
                valid_candidate_count=len(lex),
            ),
            EventChannelReport(
                "event_vector",
                vector_report.status,
                candidate_count=len(vector_scores),
                backend="sqlite_exact" if fallback_used else vector_report.backend,
                reason=vector_reason,
                eligible_count=len(eligible_event_ids) if eligible_event_ids is not None else 0,
                raw_candidate_count=len(vector_raw),
                valid_candidate_count=len(vector_scores),
            ),
            EventChannelReport(
                "member_detail",
                "ok" if detail_raw else "not_run",
                candidate_count=len(detail),
                reason="" if detail_raw else "no_query_member_detail",
                eligible_count=len(eligible_event_ids) if eligible_event_ids is not None else 0,
                raw_candidate_count=len(detail_raw),
                valid_candidate_count=len(detail),
            ),
        )
        complete = not fts_error and vector_report.status in {"ok", "degraded"}
        return EventSearchOutcome(
            results=tuple(results),
            channels=channels,
            coverage={
                "execution_complete": complete,
                "search_partial": not complete,
                "active_documents": len(documents),
                "candidate_pool_exhausted": len(results) < limit,
                "raw_candidate_count": raw_candidate_count,
                "redirect_errors": dict(redirect_errors),
                "vector_backend": vector_report.backend,
            },
        )

    # ---- 通道 -------------------------------------------------------------

    def _fts(
        self,
        text: str,
        scope_id: str,
        limit: int,
        eligible_event_ids: frozenset[str] | None,
    ) -> tuple[Sequence, str]:
        try:
            return (
                self._documents.search_terms(
                    text,
                    scope_id=scope_id or None,
                    limit=max(limit * 4, 20),
                    eligible_event_ids=eligible_event_ids,
                ),
                "",
            )
        except Exception as error:  # noqa: BLE001 - 单通道异常不能拖垮整次事件检索
            return (), f"event_fts_error:{type(error).__name__}:{error}"

    def _vector(
        self,
        text: str,
        scope_id: str,
        limit: int,
        eligible_event_ids: frozenset[str] | None,
    ) -> tuple[Sequence[VectorHit], EventChannelReport, tuple[float, ...] | None]:
        if self._embedder is None:
            return (), EventChannelReport(
                "event_vector", "not_run", reason="embedder_not_configured"
            ), None
        model = self._embedder.model_id
        try:
            query = self._embedder.embed_query(text)
        except Exception as error:  # noqa: BLE001 - 一次嵌入失败只让这一路降级
            return (), EventChannelReport(
                "event_vector", "degraded", reason=f"embedding_failed:{type(error).__name__}:{error}"
            ), None
        if not query or len(query) != self._embedder.dimension:
            return (), EventChannelReport(
                "event_vector", "degraded", reason="embedding_dimension_mismatch"
            ), None
        vector = tuple(float(value) for value in query)
        fetch = max(limit * 2, 20)

        authoritative = self._count_vectors(scope_id, model)
        documents = self._count_documents(scope_id)
        if authoritative == 0 and documents == 0:
            # 合法空 scope：没有文档、也没有应有向量，正常返回空。
            return (), EventChannelReport(
                "event_vector", "ok", reason="no_event_documents"
            ), vector
        degraded_reason = ""
        if authoritative == 0 and documents > 0:
            degraded_reason = f"event_vectors_missing:documents={documents}"
        elif documents == 0 and authoritative > 0:
            degraded_reason = f"orphan_event_vectors:vectors={authoritative}"
        elif 0 < authoritative < documents:
            degraded_reason = (
                f"vector_coverage_low:vectors={authoritative},documents={documents}"
            )

        if self._index is not None:
            try:
                hits = self._index.search(
                    space=scheme.EVENT_DOCUMENT_SPACE,
                    vector=vector,
                    limit=fetch,
                    scope_id=scope_id or None,
                    model_name=model,
                    source_ids=eligible_event_ids,
                )
            except VectorIndexUnavailable as error:
                degraded_reason = degraded_reason or f"vector_index_unavailable:{error}"
            except Exception as error:  # noqa: BLE001 - 索引故障回退权威存储
                degraded_reason = degraded_reason or (
                    f"vector_index_error:{type(error).__name__}:{error}"
                )
            else:
                if hits:
                    return hits, EventChannelReport(
                        "event_vector",
                        "degraded" if degraded_reason else "ok",
                        backend="qdrant",
                        reason=degraded_reason,
                    ), vector
                if authoritative == 0:
                    # 合法空库：没有应该存在的向量，正常返回空。
                    return (), EventChannelReport(
                        "event_vector", "ok", backend="qdrant", reason="no_authoritative_vectors"
                    ), vector
                degraded_reason = degraded_reason or "index_empty_fallback"

        if self._vectors is None:
            return (), EventChannelReport(
                "event_vector",
                "degraded",
                reason=degraded_reason or "authoritative_repository_missing",
            ), vector
        try:
            hits = self._vectors.search_exact(
                space=scheme.EVENT_DOCUMENT_SPACE,
                vector=vector,
                limit=fetch,
                scope_id=scope_id or None,
                model_name=model,
                source_ids=eligible_event_ids,
            )
        except Exception as error:  # noqa: BLE001
            return (), EventChannelReport(
                "event_vector",
                "error",
                reason=f"authoritative_vector_error:{type(error).__name__}:{error}",
            ), vector
        return hits, EventChannelReport(
            "event_vector",
            "degraded" if degraded_reason else "ok",
            backend="sqlite_exact",
            reason=degraded_reason,
        ), vector

    def _count_vectors(self, scope_id: str, model: str) -> int:
        if self._vectors is None:
            return 0
        try:
            return self._vectors.count(
                space=scheme.EVENT_DOCUMENT_SPACE, model_name=model, scope_id=scope_id or None
            )
        except Exception:  # noqa: BLE001 - 计数失败不能阻断检索
            return 0

    def _count_documents(self, scope_id: str) -> int:
        try:
            return self._documents.count_active(scope_id or None)
        except Exception:  # noqa: BLE001
            return 0
