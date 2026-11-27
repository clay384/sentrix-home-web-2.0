"""``final_answer.selected_object_handles`` 的确定性归一化。

模型有三种写法：结果集限定的字符串（``rs_x:photo_1``）、裸句柄/对象 ID，以及
``read_memory`` 返回的结构化引用对象。前两种一直是契约，第三种在真实轨迹里反复
出现（item6 的三个选择都是 ``{ref_token, object_id, kind}`` 对象），而旧入口只保留
字符串，非空选择被过滤成空数组，随后交付层把它当作合法的「本轮不交付」。

这里只做**结构**归一化，不查库、不信模型自报的身份：每个条目提取出 token 与
object_id 线索，交给交付层用本回合登记表解析；任何无法提取身份的条目保留原因，
不能被静默删除。
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_TOKEN_KEYS = ("ref_token", "token", "handle", "object_handle")
_OBJECT_ID_KEYS = ("object_id", "asset_id", "event_id")
_KIND_KEYS = ("object_kind", "kind", "object_type", "type")
_KIND_ALIASES = {
    "asset": "asset",
    "photo": "asset",
    "image": "asset",
    "video": "asset",
    "keyframe": "asset",
    "frame": "asset",
    "event": "event",
    "group": "event",
    "scene": "event",
}


@dataclass(frozen=True, slots=True)
class DeliverySelectionItem:
    """一项选择；``error`` 非空时表示结构上不可解析，必须逐项报告。"""

    position: int
    tokens: tuple[str, ...] = ()
    object_ids: tuple[str, ...] = ()
    object_kind: str = ""
    scope_id: str = ""
    root_asset_id: str = ""
    original: str = ""
    error: str = ""
    reason: str = ""

    @property
    def display(self) -> str:
        if self.original:
            return self.original
        if self.tokens:
            return self.tokens[0]
        if self.object_ids:
            return self.object_ids[0]
        return f"#{self.position}"


@dataclass(frozen=True, slots=True)
class DeliverySelection:
    requested_count: int
    items: tuple[DeliverySelectionItem, ...] = ()
    status: str = "ok"  # none_requested | ok | invalid
    reason: str = ""


def normalize_delivery_selection(raw: object) -> DeliverySelection:
    """把 final 的原始参数归一化成逐项线索，不做对象解析。

    ``None`` 与 ``[]`` 都是明确的「本轮不交付」。模型有时把整个数组序列化成
    JSON 字符串（实际轨迹：``"[\\"rs_x:photo_3\\"]"``），这是可确定解析的格式问题，
    直接展开；单个对象/字符串也按一项处理。只有 number/bool 等无法解释的标量
    才返回 ``invalid``，绝不能把非空输入静默变成空数组。
    """
    if raw is None:
        return DeliverySelection(requested_count=0, status="none_requested")
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return DeliverySelection(
                requested_count=0,
                status="invalid",
                reason="empty_string",
            )
        try:
            decoded = json.loads(text)
        except (TypeError, ValueError):
            decoded = None
        if isinstance(decoded, (list, tuple)):
            return normalize_delivery_selection(decoded)
        if isinstance(decoded, Mapping):
            return DeliverySelection(requested_count=1, items=(_normalize_item(1, decoded),))
        # 普通字符串就是单个引用；不要因为模型少包一层数组就丢掉它。
        return DeliverySelection(requested_count=1, items=(_normalize_item(1, text),))
    if isinstance(raw, Mapping):
        return DeliverySelection(requested_count=1, items=(_normalize_item(1, raw),))
    if not isinstance(raw, (list, tuple)):
        return DeliverySelection(
            requested_count=1,
            status="invalid",
            reason=f"unsupported_selection_type:{type(raw).__name__}",
        )
    if not raw:
        return DeliverySelection(requested_count=0, status="none_requested")
    return DeliverySelection(
        requested_count=len(raw),
        items=tuple(
            _normalize_item(index, value) for index, value in enumerate(raw, start=1)
        ),
    )


def _normalize_item(position: int, raw: object) -> DeliverySelectionItem:
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return DeliverySelectionItem(
                position=position,
                original="",
                error="invalid_selection",
                reason="empty_string",
            )
        return DeliverySelectionItem(position=position, tokens=(text,), original=text)
    if not isinstance(raw, Mapping):
        return DeliverySelectionItem(
            position=position,
            original=_display(raw),
            error="invalid_selection",
            reason=f"unsupported_type:{type(raw).__name__}",
        )

    data = _flatten_reference(raw)
    tokens: list[str] = []
    object_ids: list[str] = []
    kinds: list[str] = []
    scopes: list[str] = []
    roots: list[str] = []
    result_set_id = _text(data.get("result_set_id"))

    for key in _TOKEN_KEYS:
        text = _text(data.get(key))
        if not text:
            continue
        if key == "token" and ":" not in text and text.startswith(("asset_", "evt_")):
            # read_memory 的 ``token`` 本身就是 object_id；两条线索都要保留，
            # 但都指向同一登记对象，不能因此判冲突。
            tokens.append(text)
            object_ids.append(text)
            continue
        tokens.append(text)
    for key in _OBJECT_ID_KEYS:
        text = _text(data.get(key))
        if text:
            object_ids.append(text)
    nested_ref = data.get("ref")
    if isinstance(nested_ref, str) and nested_ref.strip():
        tokens.append(nested_ref.strip())
    nested_object_ref = data.get("object_ref")
    if isinstance(nested_object_ref, str) and nested_object_ref.strip():
        tokens.append(nested_object_ref.strip())

    # ``result_set_id + handle`` 是引用对象的另一种合法形状。限定 token 优先，
    # 不再额外加入裸 handle——裸句柄可能在不同结果集里同名，加入只会制造假歧义。
    if result_set_id:
        for key in ("handle", "ref_token", "token"):
            handle = _text(data.get(key))
            if not handle:
                continue
            qualified = handle if ":" in handle else f"{result_set_id}:{handle}"
            tokens = [item for item in tokens if item != handle]
            tokens.insert(0, qualified)
            break

    for key in _KIND_KEYS:
        text = _text(data.get(key)).lower()
        if not text:
            continue
        kind = _KIND_ALIASES.get(text)
        if kind is None:
            return DeliverySelectionItem(
                position=position,
                original=_display(raw),
                error="invalid_selection",
                reason=f"invalid_object_kind:{text}",
            )
        kinds.append(kind)
    for key in ("scope_id", "root_asset_id", "root"):
        text = _text(data.get(key))
        if not text:
            continue
        if key == "scope_id":
            scopes.append(text)
        else:
            roots.append(text)

    tokens = _unique(tokens)
    object_ids = _unique(object_ids)
    if not tokens and not object_ids:
        return DeliverySelectionItem(
            position=position,
            original=_display(raw),
            error="invalid_selection",
            reason="no_identity",
        )
    if len(set(kinds)) > 1 or len(set(scopes)) > 1 or len(set(roots)) > 1:
        return DeliverySelectionItem(
            position=position,
            original=_display(raw),
            error="conflicting_reference",
            reason="reference_fields_disagree",
        )
    return DeliverySelectionItem(
        position=position,
        tokens=tuple(tokens),
        object_ids=tuple(object_ids),
        object_kind=kinds[0] if kinds else "",
        scope_id=scopes[0] if scopes else "",
        root_asset_id=roots[0] if roots else "",
        original=_display(raw),
    )


def _flatten_reference(raw: Mapping[str, object]) -> dict[str, object]:
    """把 ``ref``/``object_ref`` 里的身份字段提升到外层；外层显式字段优先。"""
    data = dict(raw)
    for key in ("ref", "object_ref"):
        nested = raw.get(key)
        if not isinstance(nested, Mapping):
            continue
        for nested_key, value in nested.items():
            data.setdefault(nested_key, value)
    return data


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _unique(values: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return tuple(result)


def _display(value: object) -> str:
    text = str(value)
    return text[:120]
