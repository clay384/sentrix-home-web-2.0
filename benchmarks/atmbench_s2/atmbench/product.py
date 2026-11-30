"""Campaigns drive the public product API. Checkpoints contain no gold labels."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from urllib.parse import quote

import httpx

from .inputs import media_path, read_json, rows, save, sha256


def checked(response):
    response.raise_for_status()
    return response.json()


def wait(read_status, is_terminal, timeout, interval=2.0):
    deadline = time.monotonic() + timeout
    while True:
        current = read_status()
        if is_terminal(current):
            return current
        if time.monotonic() >= deadline:
            raise TimeoutError("poll deadline; resume will poll the same operation")
        time.sleep(interval)


def map_workers(work, items, workers):
    if workers < 1:
        raise ValueError("workers must be positive")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Bound the submission queue, so an interrupted campaign has only a small tail in flight.
        items = iter(items)
        while batch := list(islice(items, workers)):
            yield from pool.map(work, batch)


def upload(client, scope, row, raw_root):
    sid, kind = row["source_id"], row["modality"]
    supplied = row.get("metadata") or {}
    provenance = {k: v for k, v in supplied.items() if not k.endswith("_path")}
    provenance.update(
        official_source_id=sid,
        timestamp_basis=row.get("timestamp_basis"),
        timestamp_role=row.get("timestamp_role"),
        published_sha256=row["source_sha256"],
    )
    metadata = {"metadata": provenance}
    if kind == "email":
        subject = next(
            (
                line.removeprefix("Subject:").strip()
                for line in row["detail"].splitlines()
                if line.startswith("Subject:")
            ),
            "",
        )
        metadata.update(document_type="email", title=subject, summary=row.get("short_summary", ""))
    elif supplied.get("location_name"):
        metadata.update(
            precise_address=supplied["location_name"],
            address_source=supplied.get("location_basis", ""),
            address_source_sha256=supplied.get("location_cache_sha256", ""),
        )
    data = {
        "scope_id": scope,
        "external_source_id": sid,
        "source_metadata": json.dumps(metadata, ensure_ascii=False),
    }
    if row.get("timestamp"):
        data["source_timestamp"] = row["timestamp"]
    if kind == "email":
        body = row["detail"].encode()
        data["content_sha256"] = hashlib.sha256(body).hexdigest()
        return checked(
            client.post("memory/add", data=data, files={"file": (sid + ".txt", body, "text/plain")})
        )
    filename = row.get("source_filename") or Path(row["asset_path"]).name
    path = media_path(row, raw_root)
    if sha256(path) != row["source_sha256"]:
        raise ValueError(f"file differs from frozen release: {path}")
    data["content_sha256"] = row["source_sha256"]
    with path.open("rb") as f:
        return checked(
            client.post(
                "memory/add", data=data, files={"file": (filename, f, mimetypes.guess_type(filename)[0])}
            )
        )


def ingest(client, rows_path, raw_root, scope, out, *, workers, timeout):
    def submit(row):
        receipt_file = out / "sources" / (row["source_id"] + ".json")
        receipt = read_json(receipt_file) if receipt_file.exists() else {}
        if not receipt.get("operation_id"):
            try:
                accepted = upload(client, scope, row, raw_root)
            except (httpx.HTTPStatusError, httpx.ReadTimeout, OSError, ValueError) as error:
                accepted = {
                    "external_source_id": row["source_id"],
                    "status": "upload_error",
                    "error": str(error),
                }
            save(receipt_file, accepted)
        return receipt_file

    def finish(receipt_file):
        receipt = read_json(receipt_file)
        if not receipt.get("operation_id"):
            return receipt["status"]
        operation = quote(receipt["operation_id"], safe="")
        try:
            result = wait(
                lambda: checked(client.get(f"memory/operations/{operation}", params={"scope_id": scope})),
                lambda item: item["status"] in {"ready", "partial", "failed"},
                timeout,
            )
        except (TimeoutError, httpx.ReadTimeout, httpx.HTTPStatusError) as error:
            result = {**receipt, "status": "poll_error", "error": str(error)}
            # The instance may have been restored from backup. Reconcile a missing
            # operation with the same idempotent source registration on the next run.
            if isinstance(error, httpx.HTTPStatusError) and error.response.status_code == 404:
                result.pop("operation_id")
        save(receipt_file, result)
        return result["status"]

    # Register all sources first: album-wide postprocessing must see one album, not 11,034 batches of one.
    receipts = list(map_workers(submit, rows(rows_path), workers))
    return dict(Counter(map_workers(finish, receipts, workers)))


def delivered_ids(result, resolve, valid_ids):
    ids, unresolved = [], []
    for attachment in result.get("attachments", []):
        direct = attachment.get("source_id")
        root = attachment.get("root_asset_id") or attachment.get("asset_id")
        if direct in valid_ids:
            candidates = [direct]
        elif root:
            candidates = resolve(root)
        else:
            candidates = []
        # Multiple official aliases on one content hash do not identify a unique delivered original.
        chosen = list(dict.fromkeys(x for x in candidates if x in valid_ids))
        if len(chosen) == 1:
            if chosen[0] not in ids:
                ids.append(chosen[0])
        else:
            unresolved.append(attachment)
    return ids, unresolved


def answer_handles(result, resolve, valid_ids):
    """Only resolve references explicitly written in the answer; preserve ambiguous short handles."""
    answer = result.get("answer", "")
    mappings = {}
    roots = {}
    for row in result.get("trace", {}).get("source_handles", []):
        root = row.get("root_asset_id")
        tokens = [t for t in (row.get("token"), row.get("object_id"), row.get("handle")) if t and t in answer]
        if not root or not tokens:
            continue
        if root not in roots:
            roots[root] = {sid for sid in resolve(root) if sid in valid_ids}
        for token in tokens:
            mappings.setdefault(token, set()).update(roots[root] or {None})
    return {token: next(iter(ids)) for token, ids in mappings.items() if len(ids) == 1 and None not in ids}


def answer_one(client, scope, out, split, question, source_ids, *, timeout, reasoning, retry_failed):
    qid = question["id"]
    checkpoint = out / "questions" / split / (qid + ".json")
    record = (
        read_json(checkpoint)
        if checkpoint.exists()
        else {
            "id": qid,
            "split": split,
            "question": question["question"],
            "attempts": [],
        }
    )
    if any(
        record[key] != expected
        for key, expected in (("id", qid), ("split", split), ("question", question["question"]))
    ):
        raise ValueError(f"question checkpoint does not match the current release: {qid}")
    attempts = record["attempts"]
    if not attempts or (retry_failed and attempts[-1].get("state") in {"failed", "partial_answer"}):
        attempts.append({"state": "pending", "attempt": len(attempts) + 1})
    attempt = attempts[-1]
    if attempt["state"] in ("answered", "partial_answer", "failed", "model_receipt_hold"):
        return attempt["state"]
    if not attempt.get("conversation_id"):
        conversation = checked(client.post("assistant/conversations", json={"scope_id": scope}))
        attempt["conversation_id"] = conversation["id"]
        save(checkpoint, record)
    if not attempt.get("turn_id"):
        cid = quote(attempt["conversation_id"], safe="")
        # After a lost POST response the same conversation, key and payload recover the original turn.
        turn = checked(
            client.post(
                f"assistant/conversations/{cid}/turns",
                headers={"Idempotency-Key": f"atm-{qid}-{attempt['attempt']}"},
                json={"message": question["question"], "reasoning": reasoning, "graph_enabled": False},
            )
        )
        attempt["turn_id"] = turn["turn_id"]
        save(checkpoint, record)
    turn_id = quote(attempt["turn_id"], safe="")
    poll = wait(
        lambda: checked(client.get(f"assistant/turns/{turn_id}")),
        lambda item: item.get("result") is not None,
        timeout,
    )
    result = poll["result"]

    def resolve(root):
        response = client.get(
            "memory/assets/" + quote(root, safe="") + "/sources", params={"scope_id": scope}
        )
        if response.status_code == 404:
            return []
        return checked(response)["source_ids"]

    ids, missing = delivered_ids(result, resolve, source_ids)
    aliases = answer_handles(result, resolve, source_ids)
    # Preserve the product's original result/trace including turn termination and recorded citations.
    trace_path = out / "turns" / (turn_id + ".json")
    save(trace_path, result)
    state = {"complete": "answered", "partial": "partial_answer"}.get(result["status"], "failed")
    attempt.update(
        state=state if result.get("answer") else "failed",
        status=result["status"],
        termination_reason=result.get("termination_reason"),
        answer=result.get("answer", ""),
        answer_aliases=aliases,
        selected_source_ids=ids,
        unmapped_attachments=missing,
        trace=str(trace_path.relative_to(out)),
    )
    hold = result.get("trace", {}).get("model_receipt_hold")
    if hold and hold.get("state") in {"pending", "unknown"}:
        attempt.update(state="model_receipt_hold", model_receipt_hold=hold)
    save(checkpoint, record)
    return attempt["state"]
