from __future__ import annotations

import json

from sentrix.domain.assistant.intent import parse_initial_search


def _payload(**extra: object) -> str:
    declaration = {"goal": "找照片", "requirements": [], **extra}
    return json.dumps({"action": "declare", "declaration": declaration}, ensure_ascii=False)


def test_empty_query_means_no_first_search() -> None:
    value, error = parse_initial_search(_payload(initial_search={"query": "", "granularity": "event", "limit": 20}))
    assert value is None
    assert error == ""


def test_valid_first_search_is_parsed() -> None:
    value, error = parse_initial_search(
        _payload(initial_search={"query": "海边", "granularity": "asset", "limit": 500})
    )
    assert error == ""
    assert value == {"query": "海边", "granularity": "asset", "limit": 100}


def test_invalid_granularity_keeps_requirements_but_reports_error() -> None:
    value, error = parse_initial_search(
        _payload(initial_search={"query": "海边", "granularity": "segment", "limit": 20})
    )
    assert value is None
    assert error == "invalid_initial_search_granularity"


def test_missing_declaration_is_invalid() -> None:
    value, error = parse_initial_search("{}")
    assert value is None
    assert error == "invalid_planner_action"
