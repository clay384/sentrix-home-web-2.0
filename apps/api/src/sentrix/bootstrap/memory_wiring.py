"""Assembly of the native Memory Engine. Repositories stay inside this boundary."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING

from sentrix.application.identity.person_directory import assets_for_names
from sentrix.application.memories.search_events import SearchEventDocuments
from sentrix.application.memory_api import AssetAccessAPI, MemoryBuildAPI, MemoryQueryAPI
from sentrix.application.memory_engine.gallery import NativeGallerySearch
from sentrix.application.memory_engine.operations import NativeMemoryBuilds
from sentrix.application.memory_engine.query import NativeAssetAccess, NativeMemoryQuery
from sentrix.application.memory_engine.query_memory_facts import QueryMemoryFacts
from sentrix.application.memory_engine.read_memory import ReadMemory
from sentrix.application.memory_engine.tool_reads import MemoryReadTools
from sentrix.application.memory_engine.tools import AssistantToolbox
from sentrix.application.retrieval.compile_memory_query import MemoryQueryCompiler
from sentrix.application.retrieval.evaluate_conditions import EvaluateConditions
from sentrix.application.retrieval.retrieve_entity import RetrieveEntity
from sentrix.application.retrieval.retrieve_evidence import RetrieveEvidence
from sentrix.application.retrieval.retrieve_graph import RetrieveGraph
from sentrix.application.retrieval.retrieve_lexical import RetrieveLexical
from sentrix.application.retrieval.retrieve_metadata import RetrieveMetadata
from sentrix.application.retrieval.retrieve_text_ann import RetrieveTextAnn
from sentrix.application.retrieval.retrieve_visual import RetrieveVisual
from sentrix.application.retrieval.search_memories import SearchMemories
from sentrix.application.retrieval.search_video_memories import SearchVideoMemories
from sentrix.application.retrieval.source_search import SearchSources

if TYPE_CHECKING:
    from sentrix.bootstrap.container import Container


def build_retrieve_evidence(
    container: Container, *, conditions: EvaluateConditions, rerank: bool = True
) -> RetrieveEvidence:
    return RetrieveEvidence(
        visual=RetrieveVisual(
            embedder=container.visual_embedder,
            vectors=container.vector_repository,
            index=container.vector_index,
        ),
        text=RetrieveTextAnn(embedder=container.text_embedder, vectors=container.text_vector_repository),
        entity=RetrieveEntity(index=container.lexical_search, observations=container.observation_repository),
        lexical=RetrieveLexical(index=container.lexical_search),
        metadata=RetrieveMetadata(
            assets=container.asset_repository,
            places=container.asset_place_repository,
            aliases=container.place_aliases,
            recognize_place=lambda asset_id: _has_gps(container, asset_id),
        ),
        conditions=conditions,
        graph=RetrieveGraph(graph=container.memory_graph),
        # 普通 search 不再调用视觉模型复核相关性；显式查看只走 inspect_asset。
        utility=None,
        utility_concurrency=container.settings.utility_vlm_concurrency,
        assets=container.asset_repository,
        media_storage=container.media_storage,
        # 重排只重排 RRF 后的头部；``container.reranker is None`` 时整段不执行。
        reranker=container.reranker if rerank else None,
        observations=container.observation_repository,
        rerank_top_k=container.settings.rerank_top_k,
    )


def embedding_profile(container: Container) -> dict:
    def describe(embedder):
        model, separator, fingerprint = embedder.model_id.partition("@")
        return {
            "model": model,
            "dimension": embedder.dimension,
            "fingerprint": fingerprint if separator else None,
        }

    return {
        "scheme": container.settings.embedding_scheme,
        "text": describe(container.text_embedder),
        "visual": describe(container.visual_embedder),
    }


def embedding_identity(container: Container) -> str:
    return json.dumps(embedding_profile(container), sort_keys=True, separators=(",", ":"))


def scope_embedding_guard(container: Container) -> Callable[[str], None]:
    identity = embedding_identity(container)
    return lambda scope: container.import_jobs.verify_scope_embedding(scope, identity)


def build_memory_writer(container: Container) -> MemoryBuildAPI:
    return NativeMemoryBuilds(
        jobs=container.import_jobs,
        assets=container.asset_repository,
        observations=container.observation_repository,
        videos=container.video_repository,
        quota_bytes=container.settings.upload_quota_bytes,
        embedding_identity=embedding_identity(container),
    )


def build_memory_engine(container: Container) -> tuple[MemoryQueryAPI, AssetAccessAPI]:
    if container.memory_engine_factory is not None:
        return container.memory_engine_factory()
    conditions = EvaluateConditions(
        assets=container.asset_repository,
        observations=container.observation_repository,
        places=container.asset_place_repository,
        aliases=container.place_aliases,
        confirmed_people=_confirmed_people(container),
    )
    gallery_retrieval = build_retrieve_evidence(container, conditions=conditions)
    gallery = NativeGallerySearch(
        retrieve=gallery_retrieval,
        assets=container.asset_repository,
        faces=container.face_repository,
        resolve_names=lambda names, scope: assets_for_names(container.person_directory, names, scope),
        conditions=conditions,
    )
    # In the S2 profile the agent ranks once after parent-source fusion.
    retrieval = (
        build_retrieve_evidence(container, conditions=conditions, rerank=False)
        if container.settings.embedding_scheme == "wemm9b"
        else gallery_retrieval
    )
    views = container.read_memory_views
    video_search = SearchVideoMemories(
        source_search=container.memory_source_search,
        views=views,
        assets=container.asset_repository,
        retrieval=RetrieveVisual(
            embedder=container.visual_embedder,
            vectors=container.vector_repository,
            index=container.vector_index,
        ),
    )
    search_memories = SearchMemories(
        retrieval=retrieval,
        lexical=container.lexical_search,
        observations=container.observation_repository,
        events=container.event_repository,
        event_search=SearchEventDocuments(
            documents=container.event_documents,
            embedder=container.text_embedder,
            index=container.vector_index,
            # 事件文档向量写在 ``memory_vectors``（IndexEventDocument 的写入目标）；
            # 接 ``text_vector_repository`` 会让这一路永远查不到。
            vectors=container.vector_repository,
            events=container.event_repository,
        ),
        views=views,
        versions=container.scope_versions,
        compiler=MemoryQueryCompiler(
            assets=container.asset_repository,
            observations=container.observation_repository,
            events=container.event_documents,
            places=container.asset_place_repository,
            aliases=container.place_aliases,
            people=container.person_directory,
            faces=container.face_repository,
            video=container.video_repository,
        ),
        assets=container.asset_repository,
        video=video_search,
    )
    if container.settings.embedding_scheme == "wemm9b":
        search_memories = SearchSources(
            search_memories,
            reranker=container.reranker,
            versions=container.scope_versions,
            embedding_model=container.text_embedder.model_id,
        )
    reads = MemoryReadTools(
        search=search_memories,
        read=ReadMemory(views=views),
        views=views,
        assets=container.asset_repository,
        observations=container.observation_repository,
        result_sets=container.result_set_repository,
        photo_inspector=container.photo_inspector,
    )
    toolbox = AssistantToolbox(
        assets=container.asset_repository,
        result_sets=container.result_set_repository,
        people=container.person_directory,
        memory_facts=QueryMemoryFacts(
            structured=container.structured_query_repository,
            people=container.person_directory,
        ),
        observations=container.observation_repository,
        reads=reads,
        validate_attachment=reads.reference_is_current,
        source_ids=container.import_jobs.source_ids,
    )
    return NativeMemoryQuery(
        toolbox,
        reads,
        container.observation_repository.has_source_text,
        scope_embedding_guard(container),
        gallery,
    ), NativeAssetAccess(toolbox, reads)


def _confirmed_people(container: Container) -> Callable[[str | None], frozenset[str]]:
    def names(scope_id: str | None) -> frozenset[str]:
        if scope_id is None:
            return frozenset()
        return container.entity_repository.confirmed_person_names(scope_id)

    return names


def _has_gps(container: Container, asset_id: str) -> bool:
    asset = container.asset_repository.get(asset_id)
    return asset is not None and asset.captured_location is not None
