"""工具结果封套：工具失败也是一份正常观察，不抛异常。

放在独立模块是为了让检索/读取 handler 可以单独拆分，而不把执行器主文件当公共依赖。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from sentrix.domain.assistant.evidence_ledger import EvidenceType
from sentrix.domain.assistant.models import Attachment


@dataclass(frozen=True, slots=True)
class ToolOutcome:
    observation: Mapping[str, object]
    model_visible: Mapping[str, object]
    #: 这次调用确认了「某类证据本轮拿不到」——账本据此封口。
    blocks: EvidenceType | None = None
    attachments: tuple[Attachment, ...] = ()
    failure_reason: str = ""

    @property
    def ok(self) -> bool:
        return not self.failure_reason


def failure(reason: str, message: str) -> ToolOutcome:
    return ToolOutcome(
        observation={"failure_reason": reason},
        model_visible={"error": reason, "message": message},
        failure_reason=reason,
    )
