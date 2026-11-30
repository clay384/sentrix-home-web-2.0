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
    # 省略 modalities 时按已接入的 image/video 执行。
    assert request.effective_modalities == ("image", "video", "text")
    assert request.normalized()["filters"]["time"] == "2023年7月"


def test_modalities_and_media_types_intersect() -> None:
    request = SearchRequest(
        query="海边",
        modalities=("image", "video"),
        filters=SearchFilters(media_types=("image",)),
    )
    assert request.effective_modalities == ("image",)
    assert request.unsupported() == ()


def test_empty_intersection_is_explicit_conflict() -> None:
    request = SearchRequest(
        query="海边",
        modalities=("image",),
        filters=SearchFilters(media_types=("video",)),
    )
    assert request.effective_modalities == ()
    assert "conflicting_media_filters" in request.unsupported()


def test_unimplemented_capabilities_are_explicit() -> None:
    request = SearchRequest(
        query="海边",
        modalities=("text",),
        filters=SearchFilters(fields=("email_body",)),
    )
    problems = request.unsupported()
    assert "unsupported_text_event:use_asset" in problems
    assert "unsupported_field:email_body" in problems
    # exact 字段限定只对支持的字面字段生效；email_body 是内容文类，不是字段。
    assert any("unsupported_exact_field" in item for item in problems) is False


def test_same_segment_requires_video_event() -> None:
    from sentrix.domain.retrieval.memory_search import ConditionScope

    image = SearchRequest(
        query="海边",
        modalities=("image",),
        condition_scope=ConditionScope.SAME_SEGMENT,
    )
    assert "unsupported_condition_scope:same_segment_without_video" in image.unsupported()
    asset = SearchRequest(
        query="海边",
        modalities=("video",),
        granularity=SearchGranularity.ASSET,
        condition_scope=ConditionScope.SAME_SEGMENT,
    )
    assert "unsupported_condition_scope:same_segment_requires_event" in asset.unsupported()


def test_limit_bounds() -> None:
    with pytest.raises(ValueError):
        SearchRequest(query="x", limit=0)
    with pytest.raises(ValueError):
        SearchRequest(query="x", limit=101)
