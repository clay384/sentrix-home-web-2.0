"""ADR-001：记忆对象的类型化引用与读取版本。

这里只有引用、指纹和显示规则，零 IO。三个入口（timeline / search / Agent
read_memory）共用同一套引用语义，避免各自挑字段：

- 事件引用是 ``scope + event_id + document_id + document_revision``。``document_id``
  定位活跃发布记录，``revision`` 只做一致性校验；不拿 ``updated_at`` 冒充版本。
- 资产引用是 ``scope + asset_id + content_sha256``，需要语义内容时再带
  ``observation_id + observation_revision + active_build_id``。``build_id`` 描述模型
  构建，不能替代用户修正后的 observation revision。
- 读取视图另带 ``view_version`` 与 ``authority_fingerprint``：前者是本次投影的控制
  令牌，后者是实际参与投影的权威值摘要；两者都不伪造新的 document_id。
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

#: 读取投影协议的版本。改变投影字段或权威判定时递增，缓存和 trace 都引用它。
VIEW_POLICY_VERSION = "agent-view-v1"

#: redirect 解析上限。循环或跨 scope 立即失效，不做无限追踪。
MAX_REDIRECT_HOPS = 8


class ObjectKind(StrEnum):
    ASSET = "asset"
    EVENT = "event"

    @classmethod
    def parse(cls, value: object) -> ObjectKind:
        text = str(value or "").strip().lower()
        if text == cls.EVENT:
            return cls.EVENT
        return cls.ASSET


def fingerprint(payload: object) -> str:
    """稳定摘要。只用于一致性比较，不作为事实或版本链的证明。"""
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def stable_person_label(person_id: str = "") -> str:
    suffix = (person_id or "")[-6:]
    return f"人物…{suffix}" if suffix else "本图人物"


@dataclass(frozen=True, slots=True)
class MemoryObjectRef:
    """一个可定位、可校验的记忆对象引用。"""

    object_kind: ObjectKind
    scope_id: str
    object_id: str
    # 事件：发布快照身份。资产：内容身份。
    document_id: str = ""
    document_revision: int = 0
    content_sha256: str = ""
    # 资产语义内容：多观察时由调用方选择有序子集，不强行取第一条。
    observation_id: str = ""
    observation_revision: int = 0
    active_build_id: str = ""
    # 读取视图。空串表示尚未构造视图（例如历史结果集），调用方必须自行校验。
    view_version: str = ""
    authority_fingerprint: str = ""
    redirect_chain: tuple[str, ...] = ()
    stale: bool = False
    stale_reason: str = ""

    def __post_init__(self) -> None:
        if not self.scope_id or not self.object_id:
            raise ValueError("记忆引用必须带 scope 与对象 id")
        # 允许构造“事件存在但文档未就绪”的引用；此时 stale_reason 必须说明。
        if (
            self.object_kind is ObjectKind.EVENT
            and not self.document_id
            and not self.stale_reason
        ):
            raise ValueError("无文档的事件引用必须说明未就绪原因")

    @property
    def is_event(self) -> bool:
        return self.object_kind is ObjectKind.EVENT

    def key(self) -> str:
        return f"{self.object_kind.value}:{self.scope_id}:{self.object_id}"

    def as_dict(self) -> dict[str, object]:
        return {
            "object_kind": self.object_kind.value,
            "scope_id": self.scope_id,
            "object_id": self.object_id,
            "document_id": self.document_id,
            "document_revision": self.document_revision,
            "content_sha256": self.content_sha256,
            "observation_id": self.observation_id,
            "observation_revision": self.observation_revision,
            "active_build_id": self.active_build_id,
            "view_version": self.view_version,
            "authority_fingerprint": self.authority_fingerprint,
            "redirect_chain": list(self.redirect_chain),
            "stale": self.stale,
            "stale_reason": self.stale_reason,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> MemoryObjectRef:
        chain = payload.get("redirect_chain") or []
        return cls(
            object_kind=ObjectKind.parse(payload.get("object_kind")),
            scope_id=str(payload.get("scope_id") or ""),
            object_id=str(payload.get("object_id") or ""),
            document_id=str(payload.get("document_id") or ""),
            document_revision=int(payload.get("document_revision") or 0),
            content_sha256=str(payload.get("content_sha256") or ""),
            observation_id=str(payload.get("observation_id") or ""),
            observation_revision=int(payload.get("observation_revision") or 0),
            active_build_id=str(payload.get("active_build_id") or ""),
            view_version=str(payload.get("view_version") or ""),
            authority_fingerprint=str(payload.get("authority_fingerprint") or ""),
            redirect_chain=tuple(str(item) for item in chain),
            stale=bool(payload.get("stale")),
            stale_reason=str(payload.get("stale_reason") or ""),
        )


@dataclass(frozen=True, slots=True)
class ReadViewStamp:
    """一次投影的控制令牌；三个入口必须返回同一 stamp。"""

    view_version: str
    authority_fingerprint: str
    content_generation: int = 0
    index_generations: Mapping[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "view_version": self.view_version,
            "authority_fingerprint": self.authority_fingerprint,
            "content_generation": self.content_generation,
            "index_generations": dict(self.index_generations),
        }
