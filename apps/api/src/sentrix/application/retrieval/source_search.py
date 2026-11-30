"""S2 source-level retrieval over the live Sentrix memory indexes."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field, replace

from sentrix.domain.media.memory_refs import VIDEO_ASSET, MemoryObjectRef, ObjectKind, fingerprint
from sentrix.domain.retrieval.memory_search import (
    MAX_LIMIT,
    ChannelReport,
    ChannelStatus,
    MatchMode,
    RankingDetail,
    SearchGranularity,
    SearchHit,
    SearchRequest,
    SearchResult,
    decode_continuation,
    encode_continuation,
)
from sentrix.domain.retrieval.query_embedding import query_embedding_turn

# RRF(k=60) matches the historical S2. Bound expensive cross-encoder work per question.
RRF_K = 60
RERANK_POOL = 64


class SourceSearchUnavailable(RuntimeError):
    """An essential S2 retrieval channel failed. This is a retryable operational error."""


def _root_refs(hit: SearchHit, scope: str):
    """Project each actual native association to an original. Do not infer IDs from filenames."""
    ref = hit.ref
    if ref.scope_id != scope:
        raise SourceSearchUnavailable("native retrieval returned a cross-scope reference")
    if ref.root_asset_id and ref.root_asset_id != ref.object_id:
        for linked in hit.related:
            if (
                linked.scope_id == scope
                and linked.object_id == ref.root_asset_id
                and linked.resolved_source_kind == VIDEO_ASSET
            ):
                return (linked,)
        return (MemoryObjectRef(ObjectKind.ASSET, scope, ref.root_asset_id, source_kind=VIDEO_ASSET),)
    if ref.object_kind is ObjectKind.ASSET:
        return (ref,)
    # Image event documents refer to actual members and contain no source material of their own.
    return tuple(
        linked
        for linked in hit.related
        if linked.scope_id == scope and linked.object_kind is ObjectKind.ASSET
    )


def _excerpt(hit: SearchHit, root: MemoryObjectRef):
    content = hit.content
    if hit.ref.object_kind is ObjectKind.EVENT and not hit.ref.root_id:
        # A family event may mention several photos; only borrow this member's own description.
        parts = [
            m.get("text", "")
            for m in content.get("members", ())
            if isinstance(m, dict) and m.get("asset_id") == root.object_id
        ]
    else:
        parts = [
            content.get(k)
            for k in (
                "short_caption",
                "caption",
                "detail_caption",
                "snippet",
                "summary",
                "transcript",
                "ocr_text",
                "text",
                "source_text",
                "place",
                "captured_at",
                "file_name",
            )
        ]
    return "\n".join(dict.fromkeys(p.strip()[:1200] for p in parts if isinstance(p, str) and p.strip()))[
        :2200
    ]


@dataclass
class _Source:
    ref: MemoryObjectRef
    channels: dict[str, int] = field(default_factory=dict)
    children: dict[str, MemoryObjectRef] = field(default_factory=dict)
    evidence: dict[str, None] = field(default_factory=dict)
    snippets: list[str] = field(default_factory=list)
    content: dict = field(default_factory=dict)
    rrf: float = 0.0

    def add(self, hit, root, channel, rank):
        self.channels[channel] = min(rank, self.channels.get(channel, rank))
        if hit.ref.key() != root.key():
            self.children.setdefault(hit.ref.key(), hit.ref)
        if root.key() == hit.ref.key():
            self.ref = root
            self.content = dict(hit.content)
        self.evidence.update(dict.fromkeys(hit.evidence_refs))
        excerpt = _excerpt(hit, root)
        if excerpt and excerpt not in self.snippets and len(self.snippets) < 4:
            self.snippets.append(excerpt)

    def hit(self, score=None):
        return SearchHit(
            ref=self.ref,
            score=self.rrf if score is None else score,
            channels=self.channels,
            evidence_refs=tuple(self.evidence),
            related=tuple(self.children.values()),
            content={
                **self.content,
                "source_search_preview": "\n".join(self.snippets)[:2800],
                "matched_refs": [ref.as_dict() for ref in self.children.values()],
                "rrf_score": self.rrf,
                "rerank_score": score,
            },
            ranking_details=tuple(
                RankingDetail(ch, rank, 1.0, 1 / (RRF_K + rank)) for ch, rank in self.channels.items()
            ),
        )


class SearchSources:
    """Fuse lexical, visual, text and event candidates by parent before reranking and pagination."""

    def __init__(self, native_search, *, reranker, versions, embedding_model: str):
        self.native = native_search
        self.reranker = reranker
        self.versions = versions
        self.embedding_model = embedding_model

    def execute(
        self, request: SearchRequest, *, scope_id: str, graph_enabled=False, queries=()
    ) -> SearchResult:
        if (
            request.granularity is not SearchGranularity.ASSET
            or request.match is not MatchMode.SEMANTIC
            or not request.query.strip()
        ):
            return self.native.execute(request, scope_id=scope_id, graph_enabled=graph_enabled)
        if not scope_id:
            raise ValueError("source_search_requires_scope")
        if (
            isinstance(queries, str)
            or len(queries) > 2
            or any(not isinstance(q, str) or not q.strip() for q in queries)
        ):
            raise ValueError("at most two nonempty query alternatives are supported")
        phrases = tuple(dict.fromkeys(q.strip() for q in (request.query, *queries)))
        modalities = request.effective_modalities
        if problems := request.unsupported():
            return SearchResult(
                request=request,
                unsupported=problems,
                coverage={"invalid_request": True, "execution_complete": False},
            )
        revision = self.versions.get(scope_id)
        ranker_id = getattr(self.reranker, "model_id", "rrf")
        cursor = dict(
            query_hash=fingerprint(
                [request.normalized(), phrases, graph_enabled, dict(revision.index_generations)]
            ),
            scope_id=scope_id,
            granularity="asset",
            modalities=modalities,
            ranking_protocol=f"s2-source-rrf-v1:{self.embedding_model}:{ranker_id}",
            content_generation=revision.content_generation,
            index_generation=revision.index_generations.get("memory_source_search", 0),
        )
        offset, previous_pool = decode_continuation(request.continuation, **cursor)
        sources = {}
        reports = []
        with query_embedding_turn():
            for index, phrase in enumerate(phrases):
                for modality in modalities:
                    levels = [SearchGranularity.ASSET]
                    if (
                        modality in ("image", "video")
                        and request.filters.empty
                        and not request.content_sources
                    ):
                        levels.append(SearchGranularity.EVENT)
                    for level in levels:
                        native_request = replace(
                            request,
                            query=phrase,
                            modalities=(modality,),
                            granularity=level,
                            limit=MAX_LIMIT,
                            continuation="",
                        )
                        result = self.native.execute(
                            native_request, scope_id=scope_id, graph_enabled=graph_enabled
                        )
                        reports.extend(result.channels)
                        if result.unsupported or result.coverage.get("invalid_request"):
                            return replace(result, request=request)
                        self._add_channel(
                            sources, result.hits, scope_id, f"q{index}.{modality}.{level.value}"
                        )
        failure = next(
            (
                item
                for item in reports
                if item.status in (ChannelStatus.ERROR, ChannelStatus.DEGRADED)
                and (
                    item.status is ChannelStatus.ERROR
                    or any(
                        token in item.reason.lower()
                        for token in (
                            "embedding_unavailable",
                            "embedding_failed",
                            "embedder",
                            "vectorization",
                            "scheme_out_of_sync",
                            "dimension_mismatch",
                            "rerank",
                        )
                    )
                )
            ),
            None,
        )
        if failure:
            raise SourceSearchUnavailable(f"{failure.channel}: {failure.reason}")
        for source in sources.values():
            source.rrf = sum(1 / (RRF_K + rank) for rank in source.channels.values())
        ordered = sorted(sources.values(), key=lambda row: (-row.rrf, row.ref.object_id))
        hits = self._rank(request.query, ordered, reports)
        if previous_pool is not None and previous_pool != len(hits):
            raise ValueError("stale_continuation:source candidate pool changed")
        page = hits[offset : offset + request.limit]
        end = offset + len(page)
        partial = any(item.status in (ChannelStatus.ERROR, ChannelStatus.DEGRADED) for item in reports)
        return SearchResult(
            request=request,
            hits=tuple(page),
            channels=tuple(reports),
            candidate_count=len(hits),
            returned=len(page),
            has_more=end < len(hits),
            continuation=(
                encode_continuation(offset=end, candidate_pool=len(hits), **cursor) if end < len(hits) else ""
            ),
            coverage={
                "execution_complete": not partial,
                "search_partial": partial,
                "scope_exhausted": False,
                "candidate_pool_exhausted": end >= len(hits),
                "ranking_protocol": cursor["ranking_protocol"],
                "parent_dedup_before_rerank": True,
                "rerank_pool_limit": RERANK_POOL,
                "no_match": not hits,
            },
        )

    @staticmethod
    def _add_channel(sources, hits, scope, prefix):
        # A hundred matching frames from one video are one parent vote per retrieval channel.
        lists = defaultdict(dict)
        for position, hit in enumerate(hits, start=1):
            for root in _root_refs(hit, scope):
                source = sources.setdefault(root.object_id, _Source(root))
                for channel, rank in (hit.channels or {"native": position}).items():
                    name = f"{prefix}.{channel}"
                    source.add(hit, root, name, rank)
                    ranks = lists[name]
                    ranks[root.object_id] = min(rank, ranks.get(root.object_id, rank))
        for name, ranks in lists.items():
            for compact_rank, source_id in enumerate(
                sorted(ranks, key=lambda sid: (ranks[sid], sid)), start=1
            ):
                sources[source_id].channels[name] = compact_rank

    def _rank(self, query, ordered, reports):
        if self.reranker is None:
            if self.embedding_model.startswith("tencent/WeMM-Embedding-9B"):
                raise SourceSearchUnavailable("wemm9b source search requires the Qwen reranker")
            reports.append(ChannelReport("source_rerank", ChannelStatus.NOT_RUN, reason="unconfigured"))
            return [source.hit() for source in ordered]
        head, tail = ordered[:RERANK_POOL], ordered[RERANK_POOL:]
        scorable = [source for source in head if source.snippets]
        unscorable = [source for source in head if not source.snippets]
        docs = ["\n".join(source.snippets)[:3600] for source in scorable]
        scores = self.reranker.rerank(query, docs) if docs else []
        if len(scores) != len(docs) or not all(math.isfinite(value) for value in scores):
            raise SourceSearchUnavailable(f"source rerank failed: {getattr(self.reranker, 'load_error', '')}")
        ranked = sorted(
            zip(scores, scorable, strict=True),
            key=lambda item: (-item[0], -item[1].rrf, item[1].ref.object_id),
        )
        reports.append(
            ChannelReport("source_rerank", ChannelStatus.OK, len(docs), backend=self.reranker.model_id)
        )
        return [source.hit(score) for score, source in ranked] + [
            source.hit() for source in (*unscorable, *tail)
        ]
