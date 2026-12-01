"""Gallery HTTP compatibility adapter to the memory query port."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from sentrix.api.deps import get_memory_query
from sentrix.api.errors import ConflictError, DomainErrorResponse, UnprocessableError
from sentrix.api.schemas.search import SearchResponse
from sentrix.application.gallery_contract import (
    AmbiguousPersonName,
    GallerySearchRequest,
    InvalidGalleryQuery,
    UnknownGalleryMediaType,
)
from sentrix.application.memory_api import MemoryQueryAPI

router = APIRouter(tags=["search"])


@router.get(
    "/search",
    responses={409: {"model": DomainErrorResponse, "description": "有多位已确认人物匹配所填姓名或别名"}},
)
def search_assets(
    q: str = Query("", max_length=200, description="内容词，例如 桥 / 海边 / 红色"),
    # 空串与不传都表示**全部相册**（1.0 的 `if scope_id:`）。默认值从 "home-default"
    # 改成 "" 是行为修正：原来不传会去查一个叫 home-default 的空间，而它不存在。
    scope_id: str = "",
    limit: int = Query(20, ge=1, le=100),
    time_range: str = Query("", max_length=60, description="时间条件，例如 2023年10月 / 2025年-2026年"),
    person: list[str] = Query(default=[], description="人物条件，可重复：已确认人物的本名或别名"),
    person_id: list[str] = Query(default=[], description="显式人物 ID，可重复；未命名人物也可查"),
    description: str = Query("", max_length=200, description="人物描述，例如 灰色上衣"),
    place: str = Query("", max_length=60, description="地点条件，服务端按解析出的行政区/地名匹配"),
    media_type: str = Query("", max_length=20, description="媒体类型：image / video / audio / text"),
    memory: MemoryQueryAPI = Depends(get_memory_query),
) -> SearchResponse:
    try:
        result = memory.search_assets(
            GallerySearchRequest(
                query=q,
                scope_id=scope_id or None,
                limit=limit,
                time_range=time_range,
                person_names=tuple(person),
                person_ids=tuple(person_id),
                description=description,
                place=place,
                media_type=media_type,
            )
        )
    except AmbiguousPersonName as error:
        raise ConflictError("有多位已确认人物匹配这个姓名") from error
    except UnknownGalleryMediaType as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except InvalidGalleryQuery as error:
        raise UnprocessableError(str(error)) from error
    return SearchResponse.model_validate(result, from_attributes=True)
