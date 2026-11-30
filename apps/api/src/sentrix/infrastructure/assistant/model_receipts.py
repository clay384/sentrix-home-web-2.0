"""Durable ownership and observation of an individual cloud chat POST."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from threading import Thread
from typing import Any

import httpx


class UnresolvedReceipt(httpx.ReadTimeout):
    def __init__(self, receipt_id: str, state: str, provider_error: str = ""):
        self.receipt_id = receipt_id
        self.state = state
        self.provider_error = provider_error
        super().__init__(f"cloud receipt {receipt_id}: {state} {provider_error}".rstrip())


def post_with_receipt(
    directory: Path,
    *,
    turn_id: str,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    wait_s: float,
    provider_s: float,
    send=httpx.post,
    poll_s: float = 0.25,
    attempt: int = 1,
    admit: Callable[[], Any] | None = None,
) -> httpx.Response:
    if not turn_id or wait_s < 0 or min(provider_s, poll_s) <= 0 or attempt < 1:
        raise ValueError("invalid model receipt context")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    identity = [turn_id, url, payload]
    if attempt > 1:
        # A subsequent transmission is only authorized by a known retryable HTTP response.
        identity.append(attempt)
    canonical = json.dumps(
        identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    key = hashlib.sha256(canonical.encode()).hexdigest()
    database = directory / "model-receipts.sqlite3"

    def connect():
        return sqlite3.connect(database, timeout=30)

    with closing(connect()) as db, db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS receipts
                      (key TEXT PRIMARY KEY, state TEXT NOT NULL, code INTEGER, body BLOB, error TEXT)"""
        )
        # Keep receipts written by earlier builds readable, including unresolved requests.
        db.execute(
            """CREATE TABLE IF NOT EXISTS receipt_metadata
                      (key TEXT PRIMARY KEY, turn_id TEXT NOT NULL, expires REAL NOT NULL, headers TEXT)"""
        )
        db.execute("CREATE INDEX IF NOT EXISTS receipts_by_turn ON receipt_metadata(turn_id)")
        owner = db.execute("INSERT OR IGNORE INTO receipts(key,state) VALUES (?, 'pending')", (key,)).rowcount
        if owner:
            # Rebuilt tool results can carry different handles after a worker restart. A changed
            # payload must not bypass ownership of an unresolved request in this same turn.
            prior = db.execute(
                """SELECT key,state,error FROM receipt_metadata JOIN receipts USING(key)
                   WHERE turn_id=? AND state IN ('pending','unknown') LIMIT 1""",
                (turn_id,),
            ).fetchone()
            if prior:
                raise UnresolvedReceipt(prior[0], prior[1], prior[2] or "")
            if admit is not None:
                admit()  # caller context; failure rolls back ownership before any POST
        db.execute(
            "INSERT OR IGNORE INTO receipt_metadata (key,turn_id,expires) VALUES (?,?,?)",
            (key, turn_id, time.time() + provider_s),
        )

    if owner:

        def dispatch():
            persisted_headers = {}
            try:
                response = send(
                    url, json=payload, headers={**headers, "Idempotency-Key": key}, timeout=provider_s
                )
                values = ("received", response.status_code, response.content, "")
                for name in ("retry-after", "x-request-id", "request-id", "content-type"):
                    if name in response.headers:
                        persisted_headers[name] = response.headers[name]
            except Exception as exc:
                values = ("unknown", None, None, type(exc).__name__)
            with closing(connect()) as db, db:
                db.execute("UPDATE receipts SET state=?,code=?,body=?,error=? WHERE key=?", (*values, key))
                db.execute(
                    "UPDATE receipt_metadata SET headers=? WHERE key=?", (json.dumps(persisted_headers), key)
                )

        Thread(target=dispatch, daemon=True, name="sentrix-model-receipt").start()

    deadline = time.monotonic() + wait_s
    with closing(connect()) as db:
        while True:
            state, code, body, error, expires, stored_headers = db.execute(
                """SELECT state,code,body,error,expires,headers
                   FROM receipts LEFT JOIN receipt_metadata USING(key) WHERE key=?""",
                (key,),
            ).fetchone()
            if state == "received":
                response = httpx.Response(
                    code,
                    content=body,
                    headers=json.loads(stored_headers or "{}"),
                    request=httpx.Request("POST", url),
                )
                response.extensions.update(sentrix_receipt=key, receipt_replayed=not owner)
                return response
            remaining = deadline - time.monotonic()
            if expires is not None:
                remaining = min(remaining, expires - time.time())
            if state == "unknown" or remaining <= 0:
                raise UnresolvedReceipt(key, state, error or "")
            time.sleep(min(poll_s, remaining))
