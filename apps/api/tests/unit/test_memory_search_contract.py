from __future__ import annotations

import pytest

from sentrix.domain.retrieval.memory_search import (
    SearchFilters,
    SearchGranularity,
    SearchRequest,
)


def test_empty_query_and_filters_rejected() -> None:
    with pytest.raises(ValueError):
        SearchRequest()


def test_structured_only_request_allowed() -> None:
    request = SearchRequest(filters=SearchFilters(time="2023年7月"), granularity=SearchGranularity.ASSET)
    assert request.effective_modalities == ("image",)
    assert request.normalized()["filters"]["time"] == "2023年7月"


def test_unimplemented_capabilities_are_explicit() -> None:
    request = SearchRequest(
        query="海边",
        modalities=("video",),
        filters=SearchFilters(fields=("email_body",)),
    )
    problems = request.unsupported()
    assert any("unsupported_modality:video" in item for item in problems)
    # exact 字段限定只对支持的字面字段生效；email_body 是内容文类，不是字段。
    assert any("unsupported_exact_field" in item for item in problems) is False


def test_limit_bounds() -> None:
    with pytest.raises(ValueError):
        SearchRequest(query="x", limit=0)
    with pytest.raises(ValueError):
        SearchRequest(query="x", limit=101)
