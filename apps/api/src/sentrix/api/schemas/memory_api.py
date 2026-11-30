"""Published v1 Memory Engine response contracts."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class MemoryAccepted(BaseModel):
    operation_id: str
    asset_id: str = Field(description="Provisional until GetOperation resolves duplicate media.")
    external_source_id: str
    status: Literal["accepted"]


class MemoryOperationCapabilities(BaseModel):
    """Additional keys contain the per-stage status of the durable import job."""

    model_config = ConfigDict(extra="allow")
    album_postprocess: Literal["ready", "pending", "partial"]
    source: Literal["available", "withdrawn"] | None = None
    video: str | None = None
    video_stages: dict[str, str] | None = None
    audio_status: str | None = Field(default=None, description="Native video audio/transcription status.")


class MemoryOperation(BaseModel):
    api_version: Literal["1.0"]
    operation_id: str
    external_source_id: str
    asset_id: str
    scope_id: str
    status: Literal["accepted", "processing", "ready", "partial", "failed"]
    stage: str
    capabilities: MemoryOperationCapabilities
    error: str


class MemoryQueryResult(BaseModel):
    api_version: Literal["1.0"]
    ok: bool
    result: dict[str, Any] = Field(
        description="Fields returned by the selected search mode or evidence read."
    )
    trace: dict[str, Any] = Field(
        description="Scoped evidence, delivery references and execution provenance."
    )
    error: str = Field(description="Machine-readable failure reason; empty on success.")


class MemoryEmbedding(BaseModel):
    model: str
    dimension: int
    fingerprint: str | None


class ConfiguredMemoryEmbedding(MemoryEmbedding):
    scheme: str


class MemoryEmbeddingProfile(BaseModel):
    scheme: str
    text: MemoryEmbedding
    visual: MemoryEmbedding


class MemoryScopeBinding(BaseModel):
    status: Literal["empty", "legacy_unbound", "bound"]
    profile: MemoryEmbeddingProfile | None
    matches: bool | None


class MemoryReranker(BaseModel):
    model: str | None


class MemoryStorage(BaseModel):
    free_bytes: int
    min_free_bytes: int
    quota_bytes: int
    used_bytes: int


class MemoryCapabilities(BaseModel):
    api_version: Literal["1.0"]
    scope_id: str
    scope_source_count: int = Field(
        description="External source IDs currently resolving to live scope assets."
    )
    scope_source_ids_sha256: str = Field(
        pattern="^[0-9a-f]{64}$",
        description="SHA-256 of live external source IDs in UTF-8 byte order, each terminated with LF.",
    )
    embedding: ConfiguredMemoryEmbedding
    scope_binding: MemoryScopeBinding
    reranker: MemoryReranker
    video_asr_configured: bool
    storage: MemoryStorage


class MemoryAssetSources(BaseModel):
    scope_id: str
    asset_id: str
    root_asset_id: str
    source_ids: list[str]
    source_timestamp_sec: float | None


class MemoryHTTPError(BaseModel):
    detail: str
