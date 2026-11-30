import json
from dataclasses import replace

import pytest

from sentrix.application.media.index_place import IndexAssetPlace
from sentrix.domain.media.source_metadata import SourceMetadata
from sentrix.infrastructure.media.source_address import read_source_address


def package():
    return [
        {
            "id": "email202407260006",
            "timestamp": "2024-07-26 18:29:00",
            "short_summary": "Cairo booking change ZEPHYR",
            "detail": "Date: 2024-07-26\nSubject: Cairo booking\n\nContent: Total $64.08.",
        },
        {
            "id": "email202407260012",
            "timestamp": "2024-07-26 19:29:00",
            "short_summary": "Cairo payment",
            "detail": "Subject: Cairo receipt\nTotal $367.99.",
        },
    ]


def upload(client, rows=None, scope="emails", **data):
    return client.post(
        "/api/v1/documents/import",
        files={"file": ("emails.json", json.dumps(rows or package()).encode(), "application/json")},
        data={"scope_id": scope, **data},
    )


def test_official_emails_are_distinct_idempotent_and_preserve_original(client):
    validation = upload(client, validate_only="true")
    assert validation.status_code == 200
    assert client.get("/api/v1/assets", params={"scope_id": "emails"}).json()["total"] == 0
    first = upload(client)
    assert first.status_code == 200, first.text
    assert first.json()["failed"] == 0
    assert len({r["asset_id"] for r in first.json()["items"]}) == 2
    assert all(r["indexed"] for r in first.json()["items"])
    again = upload(client).json()
    assert all(r["status"] == "reused" for r in again["items"])
    identifier = first.json()["items"][0]["asset_id"]
    asset = client.get(f"/api/v1/assets/{identifier}").json()
    assert asset["source_metadata"]["title"] == "Cairo booking"
    assert asset["source_metadata"]["document_type"] == "email"
    assert asset["captured_at"] == "2024-07-26T18:29:00"
    assert client.get(f"/api/v1/assets/{identifier}/file").text == package()[0]["detail"]
    container = client.app.state.container
    assert container.lexical_index.search_fts("ZEPHYR", scope_id="emails", limit=2)[0][0] == identifier
    changed = package()
    changed[0]["short_summary"] = "changed"
    result = upload(client, changed).json()
    assert result["items"][0]["status"] == "failed"
    assert result["items"][1]["status"] == "reused"


def test_qa_and_duplicate_ids_rejected_before_mutation(client):
    rows = package()
    rows[0]["answer"] = "$64.08"
    assert upload(client, rows).status_code == 400
    assert upload(client, [package()[0], package()[0]]).status_code == 400
    assert client.get("/api/v1/assets", params={"scope_id": "emails"}).json()["total"] == 0


def test_standard_jsonl_and_markdown(client):
    record = {"external_source_id": "doc-v1", "text": "Original 内容", "title": "Title", "summary": "Summary"}
    response = client.post(
        "/api/v1/documents/import", files={"file": ("docs.jsonl", json.dumps(record).encode(), "text/plain")}
    )
    assert response.json()["failed"] == 0

    response = client.post(
        "/api/v1/documents/import", files={"file": ("note.md", b"# My document", "text/markdown")}
    )
    assert response.json()["failed"] == 0


def test_citation_binds_scope_source_and_read_offsets(client):
    from datetime import UTC, datetime

    from sentrix.bootstrap.assistant_wiring import build_run_turn
    from sentrix.domain.assistant.result_set import ResultSet

    container = client.app.state.container
    identifier = upload(client).json()["items"][0]["asset_id"]
    now = datetime.now(UTC)
    container.result_set_repository.add(ResultSet("rs-email", "emails", "Cairo", (identifier,), now))
    toolbox = build_run_turn(container, reasoning=True)._toolbox
    citation = {"result_set_id": "rs-email", "asset_handle": "photo_1"}
    with pytest.raises(ValueError, match="先使用"):
        toolbox.cite_sources([citation], scope_id="emails", reads=[])
    read = toolbox.execute("read_source_text", citation, scope_id="emails", now=now)
    assert read.ok
    assert read.model_visible["external_source_id"] == package()[0]["id"]
    result = toolbox.cite_sources([citation], scope_id="emails", reads=[read.observation])
    assert len(result) == 1
    assert result[0].source_id == package()[0]["id"]
    assert result[0].excerpt == package()[0]["detail"]
    assert result[0].end_offset == len(package()[0]["detail"])
    with pytest.raises(ValueError, match="范围"):
        toolbox.cite_sources([{**citation, "end_offset": 10000}], scope_id="emails", reads=[read.observation])
    with pytest.raises(ValueError, match="访问"):
        toolbox.cite_sources([citation], scope_id="other", reads=[read.observation])


@pytest.mark.parametrize("gps", [None, "keep"])
def test_provided_address_is_fallback_while_gps_is_resolved_first(client, gps):
    """S1b：provided 地址不再短路 GPS 解析；无 GPS 时才回退到 provided。"""
    identifier = upload(client).json()["items"][0]["asset_id"]
    container = client.app.state.container
    asset = container.asset_repository.get(identifier)
    from sentrix.domain.media.models import GpsPoint
    from sentrix.domain.places.models import (
        AdminArea,
        NearestPlace,
        Place,
        PlacePrecision,
        PlaceSource,
    )

    asset = replace(
        asset,
        captured_location=GpsPoint(30, 120) if gps else None,
        source_metadata=SourceMetadata(
            precise_address="杭州市湖滨路 1 号",
            address_source="atm_geocoding_cache",
            address_source_sha256="a" * 64,
        ),
    )

    class Geocoder:
        calls = 0

        def resolve(self, point):
            self.calls += 1
            return Place(
                admin=AdminArea(province="浙江省", city="杭州市"),
                nearest=NearestPlace(),
                precision=PlacePrecision.CITY,
                source=PlaceSource.PYGEOCN,
                gps=point,
            )

    geocoder = Geocoder()
    assert IndexAssetPlace(resolver=geocoder, places=container.asset_place_repository).index(asset)
    place = container.asset_place_repository.get(identifier)
    if gps:
        assert geocoder.calls == 1
        assert place.display() == "浙江省杭州市"
        assert place.precise_address == ""
    else:
        assert geocoder.calls == 0
        assert place.display() == "杭州市湖滨路 1 号"
        assert place.searchable_text() == "杭州市湖滨路 1 号"
        assert place.address_source_sha256 == "a" * 64


def test_xmp_is_read_from_image_and_mp4_packets(tmp_path):
    for suffix in (".jpg", ".mp4"):
        path = tmp_path / ("sample" + suffix)
        path.write_bytes(
            b"header" * 12000 + b'<x:xmpmeta xmlns:x="adobe:ns:meta/" xmlns:s="urn:sentrix:media:1.0/">'
            b"<s:PreciseAddress>Hobson &amp; Co</s:PreciseAddress>"
            b"<s:AddressSource>atm_geocoding_cache</s:AddressSource></x:xmpmeta>" + b"tail"
        )
        address = read_source_address(path)
        assert address.precise_address == "Hobson & Co"
        assert address.address_source == "atm_geocoding_cache"


def test_text_tool_pages_are_bound_to_the_current_scope_and_read_range(client):
    from datetime import UTC, datetime

    from sentrix.bootstrap.assistant_wiring import build_run_turn
    from sentrix.domain.assistant.tools import SOURCE_TEXT_PAGE_CHARS

    record = {"external_source_id": "letter-42", "text": "A" * SOURCE_TEXT_PAGE_CHARS + "TICKET-953"}
    result = client.post("/api/v1/documents/import", data={"scope_id": "letters"},
                         files={"file": ("docs.jsonl", json.dumps(record).encode(), "text/plain")})
    assert result.json()["failed"] == 0, result.text
    tools = build_run_turn(client.app.state.container)._toolbox
    now = datetime.now(UTC)
    found = tools.execute("search_memories", {"modalities": ["text"], "query": "TICKET-953",
                          "match": "exact", "filters": {"fields": ["source_text"]}},
                          scope_id="letters", now=now)
    assert found.ok and found.model_visible["objects"], found.model_visible
    token = found.model_visible["objects"][0]["ref_token"]
    def read(scope, **args):
        return tools.execute("read_memory", {"ref_token": token, **args}, scope_id=scope, now=now)
    first = read("letters")
    assert first.ok and len(first.model_visible["content"]["text"]) == SOURCE_TEXT_PAGE_CHARS
    assert not read("elsewhere").ok
    second = read("letters", continuation=first.model_visible["continuation"]["token"])
    assert second.ok and second.model_visible["content"]["text"] == "TICKET-953"
    citation = [{"ref_token": token, "offset": SOURCE_TEXT_PAGE_CHARS,
                 "end_offset": SOURCE_TEXT_PAGE_CHARS + len("TICKET-953")}]
    with pytest.raises(ValueError):
        tools.cite_objects(citation, scope_id="letters", reads=[first.observation["source_read"]])
    accepted = tools.cite_objects(citation, scope_id="letters", reads=[second.observation["source_read"]])
    assert [(item.source_id, item.excerpt) for item in accepted] == [("letter-42", "TICKET-953")]
