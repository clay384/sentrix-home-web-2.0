"""Check the serving instance before it can receive any full-campaign inference."""

from __future__ import annotations

import hashlib


def check_profile(info, *, remaining_bytes=0, ingest=False):
    embedding = info["embedding"]
    if (info.get("api_version"), embedding["scheme"], embedding["model"], embedding["dimension"]) != (
        "1.0",
        "wemm9b",
        "tencent/WeMM-Embedding-9B",
        4096,
    ) or not embedding.get("fingerprint"):
        raise ValueError(f"requested WeMM-9B index is not bound: {embedding}")
    if not str(info.get("reranker", {}).get("model", "")).endswith("Qwen3-VL-Reranker-2B"):
        raise ValueError(f"unexpected S2 reranker: {info.get('reranker')}")
    binding = info.get("scope_binding", {})
    if binding.get("status") == "bound":
        if binding.get("matches") is not True:
            raise ValueError("scope belongs to another embedding model; use a fresh scope")
    elif not (ingest and binding.get("status") == "empty"):
        raise ValueError("expected a bound scope matching the deployment; use a fresh scope for ingestion")
    if ingest:
        if not info.get("video_asr_configured"):
            raise ValueError("full video ingestion requires a configured speech transcription endpoint")
        disk = info["storage"]
        # Existing import receipts are excluded when resuming. Indexes/derived media need additional space.
        if disk["free_bytes"] - remaining_bytes < disk["min_free_bytes"]:
            raise ValueError("insufficient storage for remaining originals and configured free-space reserve")
        if disk["quota_bytes"] > 0 and disk["used_bytes"] + remaining_bytes > disk["quota_bytes"]:
            raise ValueError("remaining originals would exceed this instance's media quota")


def check_sources(info, ids):
    expected = hashlib.sha256("".join(sid + "\n" for sid in sorted(ids)).encode("utf-8")).hexdigest()
    if info.get("scope_source_count") != len(ids) or info.get("scope_source_ids_sha256") != expected:
        raise ValueError("serving scope does not contain the frozen set of original source IDs")
