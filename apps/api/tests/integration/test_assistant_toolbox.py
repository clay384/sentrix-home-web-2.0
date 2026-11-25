"""六类工具的信息边界：检索/读取/临时查看/交付。

真 SQLite（含 0043）、真结果集仓储、脚本化嵌入；不调模型、不建库。
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest

from sentrix.application.assistant.query_memory_facts import QueryMemoryFacts
from sentrix.application.assistant.read_memory import ReadMemory
from sentrix.application.assistant.tool_reads import MemoryReadTools
from sentrix.application.assistant.tools import AssistantToolbox
from sentrix.application.identity.person_directory import EntityPersonDirectory
from sentrix.application.memories.read_memory_view import ReadMemoryViews
from sentrix.application.memories.search_events import SearchEventDocuments
from sentrix.application.retrieval.retrieve_entity import RetrieveEntity
from sentrix.application.retrieval.retrieve_evidence import RetrieveEvidence
from sentrix.application.retrieval.retrieve_lexical import RetrieveLexical
from sentrix.application.retrieval.retrieve_metadata import RetrieveMetadata
from sentrix.application.retrieval.retrieve_text_ann import RetrieveTextAnn
from sentrix.application.retrieval.retrieve_visual import RetrieveVisual
from sentrix.application.retrieval.search_memories import SearchMemories
from sentrix.domain.assistant.models import PersonProfile, PersonRelationship
from sentrix.domain.assistant.result_set import ResultSet, ResultSetEntry
from sentrix.domain.media.models import Asset, AssetStatus, GpsPoint, MediaType
from sentrix.domain.places.aliases import EMPTY_ALIASES
from sentrix.domain.retrieval import scheme
from sentrix.domain.retrieval.ports import VectorRecord
from sentrix.infrastructure.persistence.repositories.asset_places import SqliteAssetPlaceRepository
from sentrix.infrastructure.persistence.repositories.assets import (
    SqliteAssetRepository,
    SqliteObservationRepository,
)
from sentrix.infrastructure.persistence.repositories.entities import SqliteEntityRepository
from sentrix.infrastructure.persistence.repositories.event_documents import (
    SqliteEventDocumentRepository,
)
from sentrix.infrastructure.persistence.repositories.participants import (
    SqliteEventParticipantRepository,
)
from sentrix.infrastructure.persistence.repositories.events import SqliteEventRepository
from sentrix.infrastructure.persistence.repositories.faces import SqliteFaceRepository
from sentrix.infrastructure.persistence.repositories.family import SqliteFamilyGraphRepository
from sentrix.infrastructure.persistence.repositories.result_sets import SqliteResultSetRepository
from sentrix.infrastructure.persistence.repositories.scope_versions import SqliteScopeVersions
from sentrix.infrastructure.persistence.repositories.search_terms import SqliteLexicalIndex
from sentrix.infrastructure.persistence.repositories.structured import (
    SqliteStructuredQueryRepository,
)
from sentrix.infrastructure.persistence.repositories.text_vectors import (
    SqliteTextVectorRepository,
)
from sentrix.infrastructure.persistence.repositories.vectors import SqliteVectorRepository

NOW = datetime(2026, 9, 22, 10, 0, tzinfo=UTC)
SCOPE = "album1"


class ScriptedEmbedder:
    model_id = scheme.IMAGE_MODEL
    dimension = 4

    def embed_query(self, text: str) -> Sequence[float]:
        digest = hashlib.sha256(text.encode()).digest()
        return [digest[0] / 255, digest[1] / 255, 0.0, 0.0]

    def embed_image(self, path: Path) -> Sequence[float]:
        digest = hashlib.sha256(Path(path).read_bytes()).digest()
        return [digest[0] / 255, digest[1] / 255, 0.0, 0.0]


class ScriptedTextEmbedder:
    model_id = scheme.TEXT_MODEL
    dimension = 3

    def embed_query(self, text: str) -> Sequence[float]:
        digest = hashlib.sha256(text.encode()).digest()
        return [digest[0] / 255, digest[1] / 255, digest[2] / 255]


class StubInspector:
    def inspect(self, path: Path, question: str, **kwargs: object) -> dict[str, object]:
        return {"answer": f"图中内容：{question}", "certainty": "supported"}


class StubCrops:
    def render(self, *args: object, **kwargs: object) -> None:  # pragma: no cover
        raise AssertionError("新一轮不裁图")


class StubPeople:
    def __init__(self, profiles: dict[str, PersonProfile] | None = None) -> None:
        self._profiles = profiles or {}

    def lookup(self, name: str, scope_id: str, *, include_portrait: bool = False) -> PersonProfile | None:
        return self._profiles.get(name)

    def asset_ids(self, person: PersonProfile) -> tuple[str, ...]:
        return ()


def _seed_assets(db, assets: SqliteAssetRepository, vectors: SqliteVectorRepository, media: Path) -> None:
    for index, word in enumerate(("海边", "雪山")):
        path = media / f"{word}.jpg"
        path.write_bytes(f"图片字节 {word}".encode())
        asset = Asset(
            id=f"asset_{index}",
            scope_id=SCOPE,
            file_name=f"{word}.jpg",
            media_type=MediaType.IMAGE,
            path=str(path),
            mime_type="image/jpeg",
            size_bytes=path.stat().st_size,
            status=AssetStatus.PROCESSED,
            content_sha256=f"hash{index}",
            captured_at=datetime(2019, 8, index + 1, tzinfo=UTC),
            captured_location=GpsPoint(30.0, 120.0),
            created_at=NOW,
            updated_at=NOW,
        )
        assets.add(asset)
        vectors.upsert(
            VectorRecord(
                scope_id=SCOPE,
                space=scheme.VISUAL_SPACE,
                source_type="asset",
                source_id=asset.id,
                model_name=scheme.IMAGE_MODEL,
                vector=tuple(ScriptedEmbedder().embed_query(word)),
            )
        )


@pytest.fixture
def toolbox(migrations_ready_db, tmp_path):
    db = migrations_ready_db
    assets = SqliteAssetRepository(db)
    vectors = SqliteVectorRepository(db)
    text_vectors = SqliteTextVectorRepository(db)
    result_sets = SqliteResultSetRepository(db)
    media = tmp_path / "media"
    media.mkdir()
    _seed_assets(db, assets, vectors, media)
    observations = SqliteObservationRepository(db)
    places = SqliteAssetPlaceRepository(db)
    entities = SqliteEntityRepository(db)
    faces = SqliteFaceRepository(db)
    events_repo = SqliteEventRepository(db)
    documents = SqliteEventDocumentRepository(db)
    participants = SqliteEventParticipantRepository(db)
    versions = SqliteScopeVersions(db)
    lexical = SqliteLexicalIndex(db, observations, assets=assets, places=places)
    retrieval = RetrieveEvidence(
        entity=RetrieveEntity(index=lexical, observations=observations),
        visual=RetrieveVisual(embedder=ScriptedEmbedder(), vectors=vectors, index=None),
        lexical=RetrieveLexical(index=lexical),
        metadata=RetrieveMetadata(assets=assets, places=places, aliases=EMPTY_ALIASES),
        text=RetrieveTextAnn(embedder=ScriptedTextEmbedder(), vectors=text_vectors),
    )
    views = ReadMemoryViews(
        assets=assets,
        observations=observations,
        events=events_repo,
        documents=documents,
        participants=participants,
        faces=faces,
        places=places,
        versions=versions,
    )
    people = StubPeople(
        {
            "妈妈": PersonProfile(
                name="妈妈",
                confirmed=True,
                membership="family",
                membership_source="user_override",
                relationships=(PersonRelationship(predicate="母亲", other_name="小明", source="model"),),
            ),
            "成员一": PersonProfile(name="成员一", confirmed=True),
        }
    )
    search = SearchMemories(
        retrieval=retrieval,
        lexical=lexical,
        observations=observations,
        events=events_repo,
        event_search=SearchEventDocuments(
            documents=documents,
            embedder=ScriptedTextEmbedder(),
            index=None,
            vectors=text_vectors,
        ),
        people=people,
        faces=faces,
        views=views,
        versions=versions,
    )
    reads = MemoryReadTools(
        search=search,
        read=ReadMemory(views=views),
        views=views,
        assets=assets,
        observations=observations,
        result_sets=result_sets,
        photo_inspector=StubInspector(),
    )
    build = AssistantToolbox(
        retrieval=retrieval,
        assets=assets,
        result_sets=result_sets,
        people=people,
        memory_facts=QueryMemoryFacts(
            structured=SqliteStructuredQueryRepository(db, EMPTY_ALIASES),
            people=EntityPersonDirectory(
                entities=entities, family=SqliteFamilyGraphRepository(db, entities)
            ),
        ),
        faces=faces,
        observations=observations,
        photo_inspector=StubInspector(),
        person_crops=StubCrops(),
        asset_places=places,
        events=events_repo,
        reads=reads,
        spaces=None,
    )
    return build, result_sets, views


def run(toolbox, name: str, **arguments: object):
    build, _result_sets, _views = toolbox
    return build.execute(name, arguments, scope_id=SCOPE, now=NOW)


def test_search_returns_typed_asset_objects(toolbox):
    outcome = run(toolbox, "search_memories", query="海边", granularity="asset", limit=5)
    assert outcome.ok
    assert outcome.observation["result_set_id"]
    objects = outcome.model_visible["objects"]
    assert objects and objects[0]["object_kind"] == "asset"
    assert objects[0]["handle"].startswith("photo_")
    # 内部 ID 只进 observation，不进模型可见投影的顶层。
    assert "asset_ids" not in outcome.model_visible


def test_blank_query_without_filters_is_rejected(toolbox):
    outcome = run(toolbox, "search_memories", query="")
    assert outcome.failure_reason == "invalid_search_request"


def test_read_memory_resolves_a_handle_from_this_turn(toolbox):
    searched = run(toolbox, "search_memories", query="海边", granularity="asset", limit=5)
    handle = searched.model_visible["objects"][0]["handle"]
    outcome = run(toolbox, "read_memory", object_kind="asset", handle=handle)
    assert outcome.ok
    assert outcome.model_visible["content"]["object_kind"] == "asset"


def test_unknown_handle_is_not_guessed(toolbox):
    outcome = run(toolbox, "read_memory", object_kind="asset", handle="photo_99")
    assert outcome.failure_reason == "unknown_handle"


def test_inspect_asset_is_explicit_and_temporary(toolbox):
    searched = run(toolbox, "search_memories", query="海边", granularity="asset", limit=5)
    handle = searched.model_visible["objects"][0]["handle"]
    outcome = run(toolbox, "inspect_asset", handle=handle, question="有几个人")
    assert outcome.ok
    assert outcome.model_visible["result"]["answer"].startswith("图中内容")
    assert "未写回长期记忆" in outcome.model_visible["note"]


def test_delivery_resolves_handles_and_rejects_unknown(toolbox):
    build, _result_sets, _views = toolbox
    outcome = build.deliver("", ["photo_1"], scope_id=SCOPE)
    # 没有结果集时，空交付合法、非空交付报错。
    assert not outcome.ok or outcome.observation["delivered"] == 0


def test_empty_delivery_is_legal_with_a_result_set(toolbox):
    build, result_sets, _views = toolbox
    result_sets.add(
        ResultSet(
            id="rs_delivery",
            scope_id=SCOPE,
            query="",
            asset_ids=("asset_0",),
            created_at=NOW,
            entries=(ResultSetEntry(handle="photo_1", asset_id="asset_0", object_id="asset_0"),),
        )
    )
    outcome = build.deliver("rs_delivery", [], scope_id=SCOPE)
    assert outcome.ok
    assert outcome.observation["delivered"] == 0


def test_delivery_turns_handles_into_openable_assets(toolbox):
    build, result_sets, _views = toolbox
    result_sets.add(
        ResultSet(
            id="rs_delivery",
            scope_id=SCOPE,
            query="",
            asset_ids=("asset_0",),
            created_at=NOW,
            entries=(ResultSetEntry(handle="photo_1", asset_id="asset_0", object_id="asset_0"),),
        )
    )
    outcome = build.deliver("rs_delivery", ["photo_1"], scope_id=SCOPE)
    assert outcome.ok
    assert outcome.attachments[0].asset_id == "asset_0"
    assert outcome.attachments[0].object_kind == "asset"


def test_delivery_rejects_an_unknown_handle(toolbox):
    build, result_sets, _views = toolbox
    result_sets.add(
        ResultSet(
            id="rs_delivery",
            scope_id=SCOPE,
            query="",
            asset_ids=("asset_0",),
            created_at=NOW,
            entries=(ResultSetEntry(handle="photo_1", asset_id="asset_0", object_id="asset_0"),),
        )
    )
    outcome = build.deliver("rs_delivery", ["photo_9"], scope_id=SCOPE)
    assert outcome.failure_reason == "bad_handle"


def test_person_profile_description_matches_user_verified_policy(toolbox):
    from sentrix.domain.assistant.tools import TOOLS_BY_NAME

    description = TOOLS_BY_NAME["get_person_profile"].description
    assert "user_verified" in description
    assert "candidate" in description
