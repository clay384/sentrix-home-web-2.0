"""Agent turn delivery state; ToolOutcome remains importable for legacy callers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from sentrix.application.memory_result import ToolOutcome as ToolOutcome
from sentrix.application.memory_result import failure as failure
from sentrix.domain.assistant.models import Attachment


def is_empty_result(outcome: ToolOutcome) -> bool:
    total = outcome.observation.get("total")
    return isinstance(total, int) and total == 0


@dataclass(frozen=True, slots=True)
class DeliveredPhotos:
    """本回合累计交付的照片。只由模型在终止动作里**显式**填的 ``selected_image_handles``
    产生——1.0 的交付口径（``runtime.py:1404``）明确不做回填：「模型没选、或答案本就没有
    依据图（拒答/闲聊）→ 交付为空，这是合法状态」。"""

    items: tuple[Attachment, ...] = field(default_factory=tuple)

    def merge(self, attachments: Sequence[Attachment]) -> DeliveredPhotos:
        def key(item: Attachment) -> tuple[str, str]:
            # 事件没有 asset_id；按 object_kind+event_id 去重，否则第二个事件会被空串吞掉。
            if item.object_kind == "event":
                return ("event", item.event_id)
            return ("asset", item.asset_id)

        seen = {key(item) for item in self.items}
        return DeliveredPhotos(
            items=self.items + tuple(item for item in attachments if key(item) not in seen)
        )

    @property
    def asset_ids(self) -> tuple[str, ...]:
        return tuple(item.asset_id for item in self.items)
