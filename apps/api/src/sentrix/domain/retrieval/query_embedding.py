"""Per-query embedding reuse across lexical/visual/document recall passes."""

from __future__ import annotations

import contextvars
import hashlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Protocol


class QueryEmbedder(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_query(self, text: str) -> Sequence[float]: ...


#: 本回合内按真实编码签名复用的查询向量。跨回合不保留：模型/索引代际变化后
#: 旧向量不能当缓存用，而回合边界是唯一能证明「参数和索引仍相同」的时刻。
_QUERY_EMBEDDINGS: contextvars.ContextVar[dict[str, list[float]] | None] = contextvars.ContextVar(
    "sentrix_query_embeddings", default=None
)


@contextmanager
def query_embedding_turn() -> Iterator[None]:
    """在一次检索回合内启用查询嵌入复用。"""
    if _QUERY_EMBEDDINGS.get() is not None:
        yield
        return
    token = _QUERY_EMBEDDINGS.set({})
    try:
        yield
    finally:
        _QUERY_EMBEDDINGS.reset(token)


def query_embedding_signature(embedder: QueryEmbedder, text: str) -> str:
    """真实编码签名：模型身份 + 维度 + 原文，不含 scope/过滤条件。

    同一 WeMM 实例同时承担文本与视觉查询时，同一个 query 只应打一次模型。
    """
    digest = hashlib.sha256(str(text).encode("utf-8")).hexdigest()
    return f"{embedder.model_id}\x1f{embedder.dimension}\x1f{digest}"


def memoized_embed_query(embedder: QueryEmbedder, text: str) -> list[float]:
    """有活动回合则复用同签名向量；否则保持直通，不建立跨请求全局缓存。"""
    memo = _QUERY_EMBEDDINGS.get()
    if memo is None:
        return list(embedder.embed_query(text))
    key = query_embedding_signature(embedder, text)
    existing = memo.get(key)
    if existing is not None:
        return list(existing)
    vector = list(embedder.embed_query(text))
    if vector:
        memo[key] = vector
    return vector
