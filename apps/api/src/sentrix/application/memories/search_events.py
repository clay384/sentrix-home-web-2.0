"""事件文档搜索：事件 FTS + ``event_document`` 向量空间，命中展开真实成员。

事件命中不重写成最后一张图的命中；返回 active 文档版本、命中字段/证据与全部成员，
并单独标出实际命中的成员。旧文档/已撤回文档不会被返回。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from sentrix.domain.memories.events import EventDocument, EventDocumentMember
from sentrix.domain.memories.ports import EventDocumentRepository
from sentrix.domain.retrieval import scheme
from sentrix.domain.retrieval.ports import (
    TextEmbedder,
    VectorHit,
    VectorIndex,
    VectorIndexUnavailable,
    VectorRepository,
)

log = logging.getLogger("sentrix.memories.search_events")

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


class SearchEventDocuments:
    def __init__(
        self,
        *,
        documents: EventDocumentRepository,
        embedder: TextEmbedder | None = None,
        index: VectorIndex | None = None,
        vectors: VectorRepository | None = None,
    ) -> None:
        self._documents = documents
        self._embedder = embedder
        self._index = index
        self._vectors = vectors
        # 最近一次执行的向量通道健康度；调用方据此写 coverage，不能默认 ok。
        self.last_vector_status = "not_configured"
        self.last_vector_reason = ""

    def execute(
        self,
        *,
        query: str,
        scope_id: str,
        limit: int = 20,
        member_detail_ranks: Mapping[str, int] | None = None,
    ) -> tuple[EventSearchResult, ...]:
        """三路排名融合：event_fts / event_vector / member_detail。

        RRF 只消费名次，不把 FTS 分与余弦分直接相加。``member_detail_ranks`` 表达
        “资产细节命中后归入事件”的最佳名次；同一事件每通道最多一条排名。
        """
        text = query.strip()
        self.last_vector_status = "not_configured" if self._embedder is None else "ok"
        self.last_vector_reason = "" if self._embedder is not None else "embedder_not_configured"
        if not text:
            return ()
        lex = {
            item.event_id: item
            for item in self._documents.search_terms(
                text, scope_id=scope_id or None, limit=max(limit * 4, 20)
            )
        }
        vector_scores: dict[str, float] = {}
        if self._embedder is not None:
            vector = self._embedder.embed_query(text)
            if not vector or len(vector) != self._embedder.dimension:
                self.last_vector_status = "degraded"
                self.last_vector_reason = "embedding_dimension_mismatch"
            else:
                hits = self._vector_hits(tuple(float(value) for value in vector), scope_id, limit)
                for hit in hits:
                    if hit.source_type != EVENT_SOURCE:
                        continue
                    vector_scores[hit.source_id] = max(
                        vector_scores.get(hit.source_id, 0.0), float(hit.score)
                    )
        detail_ranks = dict(member_detail_ranks or {})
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
        event_ids = list(dict.fromkeys([*lex, *vector_scores, *detail_ranks]))
        documents = self._documents.active_for_events(event_ids)
        results: list[EventSearchResult] = []
        for event_id in event_ids:
            document = documents.get(event_id)
            if document is None:
                target = self._documents.redirect_target(event_id)
                document = self._documents.active_for_event(target) if target is not None else None
                if document is None:
                    continue
                event_id = document.event_id
            lexical = lex.get(event_id)
            ranks = {
                "event_fts": lex_ranks.get(event_id, 0),
                "event_vector": vector_ranks.get(event_id, 0),
                "member_detail": detail_ranks.get(event_id, 0),
            }
            channels = tuple(name for name, rank in ranks.items() if rank > 0)
            score = sum(1.0 / (RRF_K + rank) for rank in ranks.values() if rank > 0)
            matched_obs = tuple(lexical.content_observation_ids) if lexical is not None else ()
            results.append(
                EventSearchResult(
                    event_id=event_id,
                    document=document,
                    matched_fields=tuple(lexical.matched_fields) if lexical is not None else (),
                    evidence_refs=tuple(lexical.evidence_refs) if lexical is not None else (),
                    channels=channels,
                    score=score,
                    matched_observation_ids=matched_obs,
                    all_members=document.members,
                )
            )
        results.sort(key=lambda item: (-item.score, item.event_id))
        return tuple(results[: max(1, int(limit))])

    def _vector_hits(self, vector: tuple[float, ...], scope_id: str, limit: int) -> Sequence[VectorHit]:
        if self._index is not None:
            try:
                return self._index.search(
                    space=scheme.EVENT_DOCUMENT_SPACE,
                    vector=vector,
                    limit=max(limit * 2, 20),
                    scope_id=scope_id or None,
                    model_name=self._embedder.model_id if self._embedder is not None else None,
                )
            except VectorIndexUnavailable as error:
                log.warning("事件向量索引不可用，退回权威存储: %s", error)
                self.last_vector_status = "degraded"
                self.last_vector_reason = f"vector_index_unavailable:{error}"
        if self._vectors is None:
            return ()
        return self._vectors.search_exact(
            space=scheme.EVENT_DOCUMENT_SPACE,
            vector=vector,
            limit=max(limit * 2, 20),
            scope_id=scope_id or None,
            model_name=self._embedder.model_id if self._embedder is not None else None,
        )
