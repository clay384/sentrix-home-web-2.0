"""Public ATM release inputs. The QA process never opens evaluator_private."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from uuid import UUID

REVISION = "78e826dc07e97466b2f54443831ef9a83ab8b27c"
RELEASE = {
    "queries/main.jsonl": "0919f9d7a7a979a0a438eb74c742e8953115804256c6fcb6f9cc71430bda2d2c",
    "queries/hard.jsonl": "1ac13b04dd6226617279d2b416d4256e46aab29a7863c1dd2db4fef27aa200c8",
    "ingest/sources.jsonl": "69abfc5353b1be531550bd84461db5e7a1119075d66ab549c3255cf5ee85fd74",
}
RM_SOURCES_SHA256 = "577ab5bab3923904022d9f99cf7fe9d436053db564e17c363d1a27e29dc1f9c6"
SOURCE_COUNTS = {"image": 3759, "video": 533, "email": 6742}
SPLIT_COUNTS = {"main": 1013, "hard": 31}


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def save(path, value):
    """Atomic checkpoints survive interruption during a write."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        try:
            json.dump(value, f, ensure_ascii=False, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            Path(f.name).unlink(missing_ok=True)
            raise
    os.replace(f.name, path)


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inspect_release(root, selection, *, audit_sources=True):
    manifest = read_json(root / "manifest.json")
    if manifest["dataset_revision"] != REVISION:
        raise ValueError("unexpected ATM dataset revision")
    verified_hashes = {}
    for name, digest in RELEASE.items():
        if not audit_sources and name.startswith("ingest/"):
            continue
        actual = sha256(root / name)
        valid = {digest, RM_SOURCES_SHA256} if name == "ingest/sources.jsonl" else {digest}
        if actual not in valid or manifest["outputs_sha256"].get(name) != actual:
            raise ValueError(f"incorrect release file: {name}")
        verified_hashes[name] = actual
    counts = SOURCE_COUNTS
    if audit_sources:
        source_ids = set()
        counts = Counter()
        for row in rows(root / "ingest/sources.jsonl"):
            sid = row["source_id"]
            if not sid or sid in source_ids or row["parent_id"] != sid:
                raise ValueError(f"invalid original source: {sid}")
            source_ids.add(sid)
            counts[row["modality"]] += 1
        if counts != SOURCE_COUNTS:
            raise ValueError(f"unexpected source counts: {counts}")
    questions = []
    seen = set()
    for split, expected in SPLIT_COUNTS.items():
        items = list(rows(root / f"queries/{split}.jsonl"))
        if len(items) != expected:
            raise ValueError(f"unexpected {split} question count")
        for item in items:
            qid = item["id"]
            if set(item) != {"id", "question"} or not item["question"].strip():
                raise ValueError(f"invalid public question: {qid}")
            if str(UUID(qid)) != qid or qid in seen:
                raise ValueError(f"invalid/duplicate question UUID: {qid}")
            seen.add(qid)
            if selection in (split, "all"):
                questions.append((split, item))
    return questions, {
        "revision": REVISION,
        "split": selection,
        "questions": len(questions),
        "scope_counts": SPLIT_COUNTS,
        "unique_questions": len(seen),
        "original_sources": sum(counts.values()),
        "source_counts": dict(counts),
        "sha256": verified_hashes,
    }


def verify_originals(root, raw_root=None):
    """Stream the source files without parsing media, loading models or opening the evaluator."""
    media = Counter()
    checked_bytes = 0
    mail = 0
    for row in rows(root / "ingest/sources.jsonl"):
        if row["modality"] == "email":
            if not isinstance(row["detail"], str) or not row["detail"]:
                raise ValueError(f"missing published text: {row['source_id']}")
            mail += 1
            continue
        path = media_path(row, raw_root)
        if not path.is_file() or sha256(path) != row["source_sha256"]:
            raise ValueError(f"original missing or different: {row['source_id']}")
        media[row["modality"]] += 1
        checked_bytes += path.stat().st_size
    return {"media_sha256_verified": dict(media), "media_bytes": checked_bytes, "published_emails": mail}


def media_path(row, raw_root):
    if raw_root is None:
        return Path(row["asset_path"])
    return raw_root / row["modality"] / (row.get("source_filename") or Path(row["asset_path"]).name)
