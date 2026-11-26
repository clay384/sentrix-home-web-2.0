"""视频记忆链路的模型调用账本：runtime 与 offline 分账，一条调用一行 JSONL。

只记**已经发生的**调用。读取、统计、索引重建和外部清理都走零模型路径，不得在这里
补出 VLM/ASR 调用。``accounting="runtime"`` 是处理/问答链路，``"offline"`` 是冻结后的
Judge/评测；两者共用文件但按字段分开统计，避免把离线评分算成线上成本。
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RUNTIME = "runtime"
OFFLINE = "offline"


def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True, slots=True)
class ModelCallEntry:
    call_id: str
    kind: str
    accounting: str
    stage: str
    status: str
    recorded_at: str
    duration_ms: float
    model: str = ""
    scope_id: str = ""
    asset_id: str = ""
    video_id: str = ""
    group_id: str = ""
    input_signature: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    counts: Mapping[str, int] = field(default_factory=dict)
    metadata: Mapping[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "call_id": self.call_id,
            "kind": self.kind,
            "accounting": self.accounting,
            "stage": self.stage,
            "status": self.status,
            "recorded_at": self.recorded_at,
            "duration_ms": self.duration_ms,
            "model": self.model,
            "scope_id": self.scope_id,
            "asset_id": self.asset_id,
            "video_id": self.video_id,
            "group_id": self.group_id,
            "input_signature": self.input_signature,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "counts": dict(self.counts),
            "metadata": dict(self.metadata),
        }


class ModelCallLedger:
    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def record(
        self,
        *,
        kind: str,
        accounting: str = RUNTIME,
        stage: str = "",
        status: str = "complete",
        duration_ms: float = 0.0,
        model: str = "",
        scope_id: str = "",
        asset_id: str = "",
        video_id: str = "",
        group_id: str = "",
        input_signature: str = "",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        counts: Mapping[str, int] | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> ModelCallEntry:
        entry = ModelCallEntry(
            call_id=uuid.uuid4().hex,
            kind=str(kind),
            accounting=str(accounting),
            stage=str(stage),
            status=str(status),
            recorded_at=_now(),
            duration_ms=round(float(duration_ms), 3),
            model=str(model),
            scope_id=str(scope_id),
            asset_id=str(asset_id),
            video_id=str(video_id),
            group_id=str(group_id),
            input_signature=str(input_signature),
            prompt_tokens=int(prompt_tokens or 0),
            completion_tokens=int(completion_tokens or 0),
            counts=dict(counts or {}),
            metadata=dict(metadata or {}),
        )
        payload = json.dumps(entry.as_dict(), ensure_ascii=False, sort_keys=True)
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as output:
                output.write(payload + "\n")
        return entry

    @contextmanager
    def measured(
        self,
        *,
        kind: str,
        accounting: str = RUNTIME,
        stage: str = "",
        model: str = "",
        scope_id: str = "",
        asset_id: str = "",
        video_id: str = "",
        group_id: str = "",
        input_signature: str = "",
    ) -> Iterator[dict[str, Any]]:
        """记一条已发生的调用；异常路径也落 ``status=error``，不伪装成功。"""
        started = time.perf_counter()
        context: dict[str, Any] = {"status": "complete"}
        try:
            yield context
        except BaseException:
            context["status"] = "error"
            raise
        finally:
            self.record(
                kind=kind,
                accounting=accounting,
                stage=stage,
                status=str(context.get("status") or "complete"),
                duration_ms=(time.perf_counter() - started) * 1000.0,
                model=str(context.get("model") or model),
                scope_id=scope_id,
                asset_id=asset_id,
                video_id=video_id,
                group_id=str(context.get("group_id") or group_id),
                input_signature=str(context.get("input_signature") or input_signature),
                prompt_tokens=int(context.get("prompt_tokens") or 0),
                completion_tokens=int(context.get("completion_tokens") or 0),
                counts=context.get("counts") or {},
                metadata=context.get("metadata") or {},
            )

    def entries(self) -> tuple[dict[str, object], ...]:
        if not self._path.is_file():
            return ()
        result: list[dict[str, object]] = []
        with self._path.open("r", encoding="utf-8") as source:
            for line in source:
                line = line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    result.append(parsed)
        return tuple(result)

    def count(self, *, kind: str = "", accounting: str = "") -> int:
        return sum(
            1
            for entry in self.entries()
            if (not kind or entry.get("kind") == kind)
            and (not accounting or entry.get("accounting") == accounting)
        )

    def size_bytes(self) -> int:
        return self._path.stat().st_size if self._path.is_file() else 0
