"""Published query payloads, preserved v1 rejection behavior and the previous-release diff gate."""

from copy import deepcopy
from pathlib import Path
from runpy import run_path

import pytest
import yaml
from pydantic import TypeAdapter

from sentrix.api.schemas.memory_api import EntityResponse, QueryBody, SearchBody


@pytest.mark.parametrize(
    ("mode", "arguments", "status"),
    [
        ("semantic", {"queries": ["a", "b", "c"]}, 200),
        ("aggregate", {"operation": "unknown", "subject": "asset"}, 200),
        ("semantic", [], 422),
        ("unexpected", {}, 422),
    ],
)
def test_malformed_arguments_and_envelopes_have_distinct_wire_semantics(client, mode, arguments, status):
    response = client.post(
        "/api/v1/memory/search", json={"mode": mode, "scope_id": "a", "arguments": arguments}
    )
    assert response.status_code == status
    if status == 200:
        assert response.json()["ok"] is False
        assert response.json()["error"]
        assert response.json()["trace"]["memory_operation"] == "Search/" + mode


def test_typed_payloads_preserve_omissions_explicit_nulls_and_extensions():
    arguments = {"query": "x", "filters": {"time": None}, "provider_extension": [True, 2]}
    search = TypeAdapter(SearchBody).validate_python(
        {"mode": "semantic", "scope_id": "a", "arguments": arguments}
    )
    assert search.wire_arguments() == arguments
    aliases = {"object_ref": "rs_1:photo_1", "fields": ["summary"]}
    assert QueryBody(scope_id="a", arguments=aliases).wire_arguments() == aliases
    wire = {
        "api_version": "1.0",
        "ok": True,
        "error": "",
        "result": {"person": "Ada", "found": False, "extras": {"known": None}},
        "trace": {"memory_operation": "Search/entity", "memory_api_version": "1.0"},
    }
    assert EntityResponse.model_validate(wire).model_dump(mode="json", exclude_unset=True) == wire


def test_openapi_documents_mode_specific_inputs_and_results(client):
    spec = client.app.openapi()
    schemas = spec["components"]["schemas"]
    operation = spec["paths"]["/api/v1/memory/search"]["post"]
    request = operation["requestBody"]["content"]["application/json"]["schema"]
    assert set(request["discriminator"]["mapping"]) == {"semantic", "entity", "aggregate"}
    inputs = {"semantic": "queries", "entity": "person", "aggregate": "operation"}
    for mode, field in inputs.items():
        envelope = schemas[request["discriminator"]["mapping"][mode].rsplit("/", 1)[-1]]
        arguments = envelope["properties"]["arguments"]
        assert field in schemas[arguments["$ref"].rsplit("/", 1)[-1]]["properties"]
    output = operation["responses"]["200"]["content"]["application/json"]["schema"]
    models = [schemas[item["$ref"].rsplit("/", 1)[-1]] for item in output["anyOf"]]
    required = set()
    for model in models:
        data = schemas[model["properties"]["result"]["$ref"].rsplit("/", 1)[-1]]
        required.update(data.get("required", []))
    assert {"objects", "value", "person"} <= required


def test_release_gate_rejects_breakage_even_if_the_checked_in_schema_was_regenerated(client):
    root = Path(__file__).resolve().parents[4]
    gate = run_path(str(root / "scripts/check_memory_api_compat.py"))
    baseline = yaml.safe_load(gate["BASELINE"].read_text())
    check = gate["differences"]
    current = client.app.openapi()
    assert not check(baseline, current)
    broken = deepcopy(current)
    gallery = broken["paths"]["/api/v1/search"]["get"]
    next(p for p in gallery["parameters"] if p["name"] == "limit")["schema"]["default"] = 99
    del broken["components"]["schemas"]["SearchHit"]["properties"]["score"]
    del broken["paths"]["/api/v1/memory/evidence"]["post"]["responses"]["404"]
    broken["components"]["schemas"]["EntitySearchBody"]["required"].append("cursor")
    reasons = "\n".join(check(baseline, broken))
    for text in ("default", "score", "404", "cursor"):
        assert text in reasons

    typed = yaml.safe_load(gate["TYPED_BASELINE"].read_text())
    assert not check(typed, current)
    broken = deepcopy(current)
    del broken["components"]["schemas"]["SemanticData"]["properties"]["result_set_id"]
    broken["components"]["schemas"]["EntityArguments"]["required"].append("new_filter")
    output = broken["paths"]["/api/v1/memory/search"]["post"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"]
    output["anyOf"] = [entry for entry in output["anyOf"] if "AggregateData" not in entry["$ref"]]
    reasons = "\n".join(check(typed, broken))
    for text in ("result_set_id", "new_filter", "missing result Search/aggregate"):
        assert text in reasons
