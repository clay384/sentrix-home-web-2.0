from __future__ import annotations

import json
from pathlib import Path


def test_trace_contract_declares_required_ledgers() -> None:
    path = Path(__file__).resolve().parents[4] / "packages/contracts/agent-trace-v1.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    assert schema["properties"]["schema_version"]["const"] == "agent-trace-v1"
    for key in ("tool_spans", "retrieval_spans", "model_calls", "provider_attempts", "final"):
        assert key in schema["properties"]
    attempt = schema["$defs"]["providerAttempt"]
    assert "usage_source" in attempt["properties"]
    # 未采集必须是 unknown，而不是 0。
    assert "unknown" in attempt["properties"]["usage_source"]["enum"]
