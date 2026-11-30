"""Memory API v1. Scope is mandatory on every externally addressable object."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from sentrix.api.deps import get_container
from sentrix.api.routes.media import deliver_asset
from sentrix.api.schemas.memory_api import (
    MemoryAssetSources,
    MemoryCapabilities,
    MemoryHTTPError,
    MemoryOperation,
    MemoryQueryResult,
)
from sentrix.application.memory_api import MEMORY_API_VERSION, SearchMode
from sentrix.bootstrap.container import Container
from sentrix.bootstrap.memory_wiring import build_memory_engine, build_memory_writer, embedding_profile

router = APIRouter(prefix="/memory", tags=["memory api v1"])
Scope = Query(..., min_length=1, max_length=64)


class QueryBody(BaseModel):
    scope_id: str = Field(min_length=1, max_length=64)
    arguments: dict[str, Any]


class SearchBody(QueryBody):
    mode: SearchMode


def _public(result):
    return {
        "api_version": MEMORY_API_VERSION,
        "ok": result.ok,
        "result": result.model_visible,
        "trace": result.observation,
        "error": result.failure_reason,
    }


@router.post(
    "/search",
    response_model=MemoryQueryResult,
    responses={
        409: {"model": MemoryQueryResult, "description": "Query embedding conflicts with the scope binding."},
        503: {"model": MemoryQueryResult, "description": "A required retrieval component is unavailable."},
    },
)
def search(body: SearchBody, container: Container = Depends(get_container)):
    memory, _ = build_memory_engine(container)
    result = memory.search(body.mode, body.arguments, scope_id=body.scope_id, now=datetime.now(UTC))
    if result.failure_reason == "scope_embedding_mismatch":
        return JSONResponse(status_code=409, content=_public(result))
    if result.failure_reason == "retrieval_unavailable":
        return JSONResponse(status_code=503, content=_public(result))
    return _public(result)


@router.post(
    "/evidence",
    response_model=MemoryQueryResult,
    responses={404: {"model": MemoryHTTPError, "description": "Unknown or cross-scope evidence reference."}},
)
def get_evidence(body: QueryBody, container: Container = Depends(get_container)):
    memory, _ = build_memory_engine(container)
    result = memory.get_evidence(body.arguments, scope_id=body.scope_id, published=True)
    if result.failure_reason == "unknown_reference":
        raise HTTPException(404, "evidence not found")
    return _public(result)


@router.get("/capabilities", response_model=MemoryCapabilities)
def capabilities(scope_id: str = Scope, container: Container = Depends(get_container)):
    """Inventory only. Reading these adapter properties never dispatches a model request."""
    embedding = embedding_profile(container)
    binding_status, bound_profile = container.import_jobs.scope_embedding(scope_id)
    settings = container.settings
    count, digest = container.import_jobs.scope_source_inventory(scope_id)
    profile = json.loads(bound_profile) if bound_profile else None
    return {
        "api_version": MEMORY_API_VERSION,
        "scope_id": scope_id,
        "scope_source_count": count,
        "scope_source_ids_sha256": digest,
        "embedding": {"scheme": embedding["scheme"], **embedding["text"]},
        "scope_binding": {
            "status": binding_status,
            "profile": profile,
            "matches": profile == embedding if profile is not None else None,
        },
        "reranker": {"model": container.reranker.model_id if container.reranker else None},
        "video_asr_configured": container.audio_transcriber is not None,
        "storage": {
            "free_bytes": shutil.disk_usage(settings.data_dir).free,
            "min_free_bytes": settings.upload_min_free_bytes,
            "quota_bytes": settings.upload_quota_bytes,
            "used_bytes": container.import_jobs.original_bytes(),
        },
    }


@router.get(
    "/operations/{operation_id}",
    response_model=MemoryOperation,
    response_model_exclude_unset=True,
    responses={404: {"model": MemoryHTTPError, "description": "Operation not found in scope."}},
)
def get_operation(operation_id: str, scope_id: str = Scope, container: Container = Depends(get_container)):
    result = build_memory_writer(container).get_operation(operation_id, scope_id)
    if result is None:
        raise HTTPException(404, "operation not found")
    return result


def _asset(asset_id: str, scope_id: str, container: Container):
    asset = container.asset_repository.get(asset_id)
    if asset is None or asset.scope_id != scope_id:
        raise HTTPException(404, "asset not found")
    return asset


@router.get(
    "/assets/{asset_id}/sources",
    response_model=MemoryAssetSources,
    responses={404: {"model": MemoryHTTPError, "description": "Asset not found in scope."}},
)
def get_asset_sources(asset_id: str, scope_id: str = Scope, container: Container = Depends(get_container)):
    asset = _asset(asset_id, scope_id, container)
    root = _asset(asset.parent_asset_id, scope_id, container) if asset.parent_asset_id else asset
    ids = container.import_jobs.source_ids(scope_id, root.id)
    if root.external_source_id and root.external_source_id not in ids:
        ids.append(root.external_source_id)
    return {
        "asset_id": asset.id,
        "root_asset_id": root.id,
        "source_ids": ids,
        "scope_id": scope_id,
        "source_timestamp_sec": asset.source_timestamp_sec,
    }


@router.get(
    "/assets/{asset_id}/file",
    response_class=Response,
    responses={
        200: {
            "description": "Original media with its detected content type.",
            "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
        },
        404: {"model": MemoryHTTPError, "description": "Asset or original file not found in scope."},
    },
)
def get_file(asset_id: str, scope_id: str = Scope, container: Container = Depends(get_container)):
    _asset(asset_id, scope_id, container)
    return deliver_asset(asset_id, original=True, container=container)
