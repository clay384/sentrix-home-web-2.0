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


def test_image_first_search_keeps_the_default_limit_and_shape() -> None:
    value, error = parse_initial_search(
        _payload(initial_search={"query": "海边", "granularity": "event", "limit": 20})
    )
    assert error == ""
    assert value == {"query": "海边", "granularity": "event", "limit": 20}


def test_video_modalities_and_sources_are_passed_through() -> None:
    value, error = parse_initial_search(
        _payload(
            initial_search={
                "query": "妈妈 说了什么",
                "granularity": "event",
                "limit": 20,
                "modalities": ["video"],
                "content_sources": ["transcript", "group_description"],
            }
        )
    )
    assert error == ""
    assert value == {
        "query": "妈妈 说了什么",
        "granularity": "event",
        "limit": 20,
        "modalities": ["video"],
        "content_sources": ["transcript", "group_description"],
    }


def test_unknown_modality_is_reported_without_losing_requirements() -> None:
    value, error = parse_initial_search(
        _payload(initial_search={"query": "海边", "granularity": "asset", "modalities": ["audio"]})
    )
    assert value is None
    assert error == "invalid_initial_search_modalities"


def test_unknown_content_source_is_reported() -> None:
    value, error = parse_initial_search(
        _payload(
            initial_search={
                "query": "海边",
                "granularity": "asset",
                "content_sources": ["made_up_source"],
            }
        )
    )
    assert value is None
    assert error == "invalid_initial_search_sources"
