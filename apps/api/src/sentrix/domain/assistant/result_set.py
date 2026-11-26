"""结果集：一次检索的有序对象，以及它在对话里的分页视图。

1.0 的三条不变量仍然成立，但对象不再只有照片：

1. 每页有固定宽度（本版 20 个对象），显式续页；没有游标。
2. ``handle`` 在**本结果集内**稳定：资产是 ``photo_N``，事件是 ``event_N``。
   跨结果集同号句柄不是同一个对象，解析必须带结果集授权。
3. 真实对象 ID 只在应用层解引用，模型看到的是 handle；「只能交付真的看过的对象」
   仍然是结构性事实，而不是靠提示词约束。

类型化条目让事件与资产共存：事件条目不伪造 ``asset_id``，资产条目也不冒充事件。
旧结果集只有 ``asset_ids_json``，读取时投影为资产条目，不重写历史行。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime

#: 一页对象数。旧版固定 6 张并假设「检索上限也是 6」；这会静默截断大集合。
PAGE_SIZE = 20


@dataclass(frozen=True, slots=True)
class ResultSetEntry:
    handle: str
    #: 资产对象保留原字段，兼容旧消费者；事件对象为空串。
    asset_id: str = ""
    #: 融合层给这条候选的证据分级（``anchor`` / ``semantic`` / ``expander``）。
    evidence_class: str = ""
    graph_provenance: Mapping[str, object] = field(default_factory=dict)
    #: ADR-001 类型化对象引用。``object_kind`` 为 asset/event。
    object_kind: str = "asset"
    object_id: str = ""
    document_id: str = ""
    document_revision: int = 0
    view_version: str = ""
    authority_fingerprint: str = ""
    stale: bool = False
    stale_reason: str = ""
    # 原始读取来源与定位：图片事件文档 / 视频组 / 视频场景 / 原图 / 原视频 / 关键帧。
    source_kind: str = ""
    root_asset_id: str = ""
    native_locator: Mapping[str, object] = field(default_factory=dict)
    read_fingerprint: str = ""

    def __post_init__(self) -> None:
        if not self.object_id:
            object.__setattr__(self, "object_id", self.asset_id)
        if self.object_kind == "asset" and not self.asset_id:
            object.__setattr__(self, "asset_id", self.object_id)
        # 历史 entries 没有 source_kind：只能按对象类型确定性落到图片来源。
        if not self.source_kind:
            source_kind = (
                "image_event_document" if self.is_event else "image_asset"
            )
            object.__setattr__(self, "source_kind", source_kind)

    @property
    def is_event(self) -> bool:
        return self.object_kind == "event"

    def key(self) -> str:
        """跨来源稳定的对象键；不同来源同 ID 不能合并。"""
        return f"{self.object_kind}:{self.source_kind}:{self.object_id}"


@dataclass(frozen=True, slots=True)
class ResultSetPage:
    page: int
    page_size: int
    total: int
    has_more: bool
    remaining: int
    entries: tuple[ResultSetEntry, ...]


@dataclass(frozen=True, slots=True)
class ResultSet:
    id: str
    scope_id: str
    query: str
    asset_ids: tuple[str, ...]
    created_at: datetime
    evidence_classes: Mapping[str, str] = field(default_factory=dict)
    graph_provenance: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    #: 类型化对象序列。为空时由 ``asset_ids`` 投影成资产条目（旧结果集）。
    entries: tuple[ResultSetEntry, ...] = ()
    query_spec: Mapping[str, object] = field(default_factory=dict)
    coverage: Mapping[str, object] = field(default_factory=dict)
    continuation: Mapping[str, object] = field(default_factory=dict)

    def objects(self) -> tuple[ResultSetEntry, ...]:
        if self.entries:
            return self.entries
        return tuple(
            ResultSetEntry(
                handle=f"photo_{index + 1}",
                asset_id=asset_id,
                evidence_class=self.evidence_classes.get(asset_id, ""),
                graph_provenance=self.graph_provenance.get(asset_id, {}),
            )
            for index, asset_id in enumerate(self.asset_ids)
        )

    def page(self, page_no: int, page_size: int = PAGE_SIZE) -> ResultSetPage:
        """第 ``page_no`` 页（1-based）。越界返回空页，不抛异常。"""
        size = min(PAGE_SIZE, max(1, page_size))
        page_no = max(1, page_no)
        objects = self.objects()
        total = len(objects)
        start = max(0, (page_no - 1) * size)
        end = min(total, start + size)
        return ResultSetPage(
            page=page_no,
            page_size=size,
            total=total,
            has_more=end < total,
            remaining=max(0, total - end),
            entries=objects[start:end],
        )

    def first_page(self) -> ResultSetPage:
        return self.page(1)

    def resolve_object(self, handle: str) -> ResultSetEntry | None:
        for entry in self.objects():
            if entry.handle == handle:
                return entry
        return None

    def resolve(self, handle: str) -> str | None:
        """``photo_N`` → ``asset_id``；事件句柄或不在本结果集里返回 ``None``。"""
        entry = self.resolve_object(handle)
        if entry is None or entry.is_event:
            return None
        return entry.asset_id

    def handle_for(self, asset_id: str, *, source_kind: str = "") -> str | None:
        """资产 ID → 句柄。给 ``source_kind`` 时按来源收窄，避免同 ID 碰撞。"""
        for entry in self.objects():
            if entry.object_kind != "asset" or entry.asset_id != asset_id:
                continue
            if source_kind and entry.source_kind != source_kind:
                continue
            return entry.handle
        return None
