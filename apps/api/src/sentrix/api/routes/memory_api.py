"""Memory API v1. Scope is mandatory on every externally addressable object."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse, Response

from sentrix.api.deps import get_container, get_memory_query
from sentrix.api.routes.media import deliver_asset
from sentrix.api.schemas.memory_api import (
    AggregateResponse,
    EntityResponse,
    EvidenceResponse,
    FailedQuery,
    MemoryAssetSources,
    MemoryCapabilities,
    MemoryHTTPError,
    MemoryOperation,
    MemoryQueryResult,
    QueryBody,
    SearchBody,
    SemanticResponse,
)
from sentrix.application.memory_api import MEMORY_API_VERSION, MemoryQueryAPI, OperationReceipt, SearchMode
from sentrix.application.memory_requests import run_evidence, run_search
from sentrix.bootstrap.container import Container
from sentrix.bootstrap.memory_wiring import build_memory_writer, embedding_profile
from sentrix.domain.media.models import Asset

if TYPE_CHECKING:
    from sentrix.application.memory_api import MemoryErrorReply, MemoryReply


router = APIRouter(prefix="/memory", tags=["memory api v1"])
Scope = Query(..., min_length=1, max_length=64)


def _public(outcome: MemoryReply[object, Mapping[str, object]] | MemoryErrorReply) -> dict[str, object]:
    return {
        "api_version": MEMORY_API_VERSION,
        "ok": outcome.ok,
        "result": outcome.data,
        "trace": outcome.trace,
        "error": outcome.error,
    }


@router.post(
    "/search",
    response_model=MemoryQueryResult,
    response_model_exclude_unset=True,
    responses={
        409: {"model": FailedQuery, "description": "Query embedding conflicts with the scope binding."},
        503: {"model": FailedQuery, "description": "A required retrieval component is unavailable."},
    },
)
def search(
    body: SearchBody, memory: MemoryQueryAPI = Depends(get_memory_query)
) -> MemoryQueryResult | Response:
    mode = SearchMode(body.mode)
    outcome = run_search(memory, mode, body.wire_arguments(), scope_id=body.scope_id, now=datetime.now(UTC))
    if not outcome.ok:
        failure = FailedQuery.model_validate(_public(outcome))
        status = {"scope_embedding_mismatch": 409, "retrieval_unavailable": 503}.get(outcome.error)
        if status is not None:
            return JSONResponse(
                status_code=status, content=failure.model_dump(mode="json", exclude_unset=True)
            )
        return failure
    models: dict[SearchMode, type[MemoryQueryResult]] = {
        SearchMode.SEMANTIC: SemanticResponse,
        SearchMode.ENTITY: EntityResponse,
        SearchMode.AGGREGATE: AggregateResponse,
    }
    return models[mode].model_validate(_public(outcome))


@router.post(
    "/evidence",
    response_model=EvidenceResponse | FailedQuery,
    response_model_exclude_unset=True,
    responses={404: {"model": MemoryHTTPError, "description": "Unknown or cross-scope evidence reference."}},
)
def get_evidence(
    body: QueryBody, memory: MemoryQueryAPI = Depends(get_memory_query)
) -> EvidenceResponse | FailedQuery:
    outcome = run_evidence(memory, body.wire_arguments(), scope_id=body.scope_id, published=True)
    if outcome.error == "unknown_reference":
        raise HTTPException(404, "evidence not found")
    if outcome.ok:
        return EvidenceResponse.model_validate(_public(outcome))
    return FailedQuery.model_validate(_public(outcome))


@router.get("/capabilities", response_model=MemoryCapabilities)
def capabilities(scope_id: str = Scope, container: Container = Depends(get_container)) -> dict[str, object]:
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
def get_operation(
    operation_id: str, scope_id: str = Scope, container: Container = Depends(get_container)
) -> OperationReceipt:
    result = build_memory_writer(container).get_operation(operation_id, scope_id)
    if result is None:
        raise HTTPException(404, "operation not found")
    return result


def _asset(asset_id: str, scope_id: str, container: Container) -> Asset:
    asset = container.asset_repository.get(asset_id)
    if asset is None or asset.scope_id != scope_id:
        raise HTTPException(404, "asset not found")
    return asset


@router.get(
    "/assets/{asset_id}/sources",
    response_model=MemoryAssetSources,
    responses={404: {"model": MemoryHTTPError, "description": "Asset not found in scope."}},
)
def get_asset_sources(
    asset_id: str, scope_id: str = Scope, container: Container = Depends(get_container)
) -> dict[str, object]:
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
def get_file(asset_id: str, scope_id: str = Scope, container: Container = Depends(get_container)) -> Response:
    _asset(asset_id, scope_id, container)
    return deliver_asset(asset_id, original=True, container=container)
