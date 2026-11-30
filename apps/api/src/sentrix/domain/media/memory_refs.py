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
from typing import Protocol

#: 读取投影协议的版本。改变投影字段或权威判定时递增，缓存和 trace 都引用它。
VIEW_POLICY_VERSION = "agent-view-v1"

#: redirect 解析上限。循环或跨 scope 立即失效，不做无限追踪。
MAX_REDIRECT_HOPS = 8

#: 读取来源，不是向量 source_type，也不代表新增了持久事件。
IMAGE_EVENT_DOCUMENT = "image_event_document"
VIDEO_GROUP = "video_group"
VIDEO_SCENE = "video_scene"
IMAGE_ASSET = "image_asset"
TEXT_ASSET = "text_asset"
VIDEO_ASSET = "video_asset"
VIDEO_KEYFRAME = "video_keyframe"

SOURCE_KINDS = frozenset(
    {
        IMAGE_EVENT_DOCUMENT,
        VIDEO_GROUP,
        VIDEO_SCENE,
        IMAGE_ASSET,
        TEXT_ASSET,
        VIDEO_ASSET,
        VIDEO_KEYFRAME,
    }
)
EVENT_SOURCE_KINDS = frozenset({IMAGE_EVENT_DOCUMENT, VIDEO_GROUP, VIDEO_SCENE})
ASSET_SOURCE_KINDS = frozenset({IMAGE_ASSET, TEXT_ASSET, VIDEO_ASSET, VIDEO_KEYFRAME})
VIDEO_SOURCE_KINDS = frozenset({VIDEO_GROUP, VIDEO_SCENE, VIDEO_ASSET, VIDEO_KEYFRAME})
#: 需要根资产才能定位的来源。视频组/场景/关键帧不能脱离源视频解释。
ROOTED_SOURCE_KINDS = frozenset({VIDEO_GROUP, VIDEO_SCENE, VIDEO_KEYFRAME})


class ScopeViolation(ValueError):
    """引用落在调用方 scope 之外；越 scope 一律拒绝，不重定向。"""


class NativeSourceMissing(ValueError):
    """原生来源当前不存在（已删除或从未落库）。"""


class NativeSourceStale(ValueError):
    """原生来源存在，但指纹与引用时不一致；只能报告变化，不能证明历史版本。"""


class ObjectKind(StrEnum):
    ASSET = "asset"
    EVENT = "event"

    @classmethod
    def parse(cls, value: object) -> ObjectKind:
        text = str(value or "").strip().lower()
        if text == cls.EVENT:
            return cls.EVENT
        return cls.ASSET


def default_source_kind(object_kind: ObjectKind) -> str:
    """历史引用没有 ``source_kind`` 时的确定性解析。

    v3 之前只有图片事件/图片资产，空值只能落到这两种来源；视频来源必须显式写，
    不能靠猜测把视频组当成图片事件。
    """
    return IMAGE_EVENT_DOCUMENT if object_kind is ObjectKind.EVENT else IMAGE_ASSET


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
    # 读取来源与原生定位。``source_kind`` 为空只对历史引用成立，解析见
    # ``default_source_kind``；视频来源必须显式写，不能猜。
    source_kind: str = ""
    root_asset_id: str = ""
    native_locator: Mapping[str, object] = field(default_factory=dict)
    # 读取指纹只检测内容变化，不证明历史版本存在；空串表示调用方必须自行校验。
    read_fingerprint: str = ""

    def __post_init__(self) -> None:
        if not self.scope_id or not self.object_id:
            raise ValueError("记忆引用必须带 scope 与对象 id")
        if self.source_kind and self.source_kind not in SOURCE_KINDS:
            raise ValueError(f"未知 memory source_kind: {self.source_kind!r}")
        source_kind = self.resolved_source_kind
        if source_kind in EVENT_SOURCE_KINDS and self.object_kind is not ObjectKind.EVENT:
            raise ValueError(f"{source_kind} 只能引用事件对象")
        if source_kind in ASSET_SOURCE_KINDS and self.object_kind is not ObjectKind.ASSET:
            raise ValueError(f"{source_kind} 只能引用资产对象")
        if source_kind in ROOTED_SOURCE_KINDS and not self.root_asset_id:
            raise ValueError(f"{source_kind} 引用必须带 root_asset_id")
        if source_kind in VIDEO_SOURCE_KINDS and (self.document_id or self.document_revision):
            raise ValueError("视频原生来源没有图片文档身份，不能伪造 document/revision")
        # 允许构造“事件存在但文档未就绪”的引用；此时 stale_reason 必须说明。
        if (
            source_kind == IMAGE_EVENT_DOCUMENT
            and not self.document_id
            and not self.stale_reason
        ):
            raise ValueError("无文档的事件引用必须说明未就绪原因")

    @property
    def is_event(self) -> bool:
        return self.object_kind is ObjectKind.EVENT

    @property
    def resolved_source_kind(self) -> str:
        """显式来源优先；历史引用按对象类型确定性解析。"""
        return self.source_kind or default_source_kind(self.object_kind)

    @property
    def root_id(self) -> str:
        """读取时的根素材：视频组/场景/帧回源视频，资产自身即根。"""
        return self.root_asset_id or (self.object_id if self.object_kind is ObjectKind.ASSET else "")

    def key(self) -> str:
        # 把 source_kind 纳入键，防止不同来源恰好复用同一个 object_id。
        return (
            f"{self.object_kind.value}:{self.resolved_source_kind}:"
            f"{self.scope_id}:{self.object_id}"
        )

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
            "source_kind": self.source_kind,
            "root_asset_id": self.root_asset_id,
            "native_locator": dict(self.native_locator),
            "read_fingerprint": self.read_fingerprint,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> MemoryObjectRef:
        chain = payload.get("redirect_chain") or []
        locator = payload.get("native_locator") or {}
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
            source_kind=str(payload.get("source_kind") or ""),
            root_asset_id=str(payload.get("root_asset_id") or ""),
            native_locator=dict(locator) if isinstance(locator, Mapping) else {},
            read_fingerprint=str(payload.get("read_fingerprint") or ""),
        )


class NativeSourceReader(Protocol):
    """读取原生来源的窄端口；实现方负责按 scope 过滤，domain 不碰 IO。"""

    def read_native(
        self, source_kind: str, object_id: str, root_asset_id: str
    ) -> Mapping[str, object] | None: ...


def ensure_ref_scope(ref: MemoryObjectRef, scope_id: str) -> None:
    """越 scope 一律拒绝；不把引用重定向到同 ID 的另一个 scope。"""
    if not scope_id:
        raise ValueError("scope_id 不能为空")
    if ref.scope_id != scope_id:
        raise ScopeViolation(f"引用 scope={ref.scope_id!r} 不属于 {scope_id!r}")


def validate_native_source(
    ref: MemoryObjectRef,
    *,
    scope_id: str,
    reader: NativeSourceReader,
) -> MemoryObjectRef:
    """按来源分别校验。

    - 图片事件仍要求有效 document 身份（存在性由读取视图校验，本函数只拒绝空身份）；
    - 视频组/场景/资产/关键帧走真实原生记录存在性 + 指纹，缺 ``document_id`` 不是坏引用；
    - 指纹只检测变化，不能证明历史版本。
    """
    ensure_ref_scope(ref, scope_id)
    source_kind = ref.resolved_source_kind
    if source_kind == IMAGE_EVENT_DOCUMENT:
        if not ref.document_id:
            raise ValueError("图片事件引用必须带有效 document_id")
        return ref
    if source_kind in VIDEO_SOURCE_KINDS:
        if not ref.read_fingerprint:
            raise ValueError(f"{source_kind} 引用缺少 read_fingerprint，无法校验原生内容")
        payload = reader.read_native(source_kind, ref.object_id, ref.root_id)
        if payload is None:
            raise NativeSourceMissing(f"{source_kind} 原生记录不存在: {ref.object_id}")
        payload_scope = str(payload.get("scope_id") or "")
        if payload_scope and payload_scope != scope_id:
            raise ScopeViolation(f"{source_kind} 原生记录不属于 {scope_id!r}")
        if fingerprint(payload) != ref.read_fingerprint:
            raise NativeSourceStale(f"{source_kind} 原生内容已变化: {ref.object_id}")
        return ref
    return ref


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
