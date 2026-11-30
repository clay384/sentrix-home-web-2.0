"""Evaluator-only entry point using the frozen official prompt and deterministic rules."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter

import httpx

from . import official
from .inputs import read_json, rows, save, sha256

GOLD_HASH = {
    "main": "4ee9fc175af635b7c5d07011c56015feaca951cacafd8629fab8ebbeb973d9c5",
    "hard": "a082d40426dbee9eb43498d3d7bfd9c86c558b96c9f87cf31c73b3343a3dc710",
}
SOURCE_ID = re.compile(r"(?<!\w)(?:\d{8}_\d{6}(?:\(\d+\))?|email\d+)(?!\w)", re.I)
TRACKS = ("official_raw", "official_id_corrected", "delivered_id")
SCORING_VERSION = "s2-q1-three-tracks-v2"


def corrected_answer(answer, aliases):
    """Resolve whole, explicit references from this turn, preserving unknown qualified handles."""
    if not aliases:
        return answer
    known = "|".join(re.escape(k) for k in sorted(aliases, key=len, reverse=True) if k)
    if not known:
        return answer
    pattern = rf"(?<![A-Za-z0-9_-])(?:rs_[A-Za-z0-9_-]+:[A-Za-z0-9_-]+|{known})(?![A-Za-z0-9_-])"

    def replace(match):
        value = aliases.get(match[0])
        if value is None:
            return match[0]
        # Place an ASCII ID on a word boundary even where Chinese prose touches the original handle.
        left = " " if match.start() and answer[match.start() - 1].isalnum() else ""
        right = " " if match.end() < len(answer) and answer[match.end()].isalnum() else ""
        return left + value + right

    return re.sub(pattern, replace, answer)


def _verdict(text):
    if not isinstance(text, str):
        raise ValueError("judge returned no text")
    content = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, re.I | re.S)
    parsed = json.loads(fence[1] if fence else content)
    if (
        not isinstance(parsed, dict)
        or type(parsed.get("accuracy")) is not bool
        or parsed.get("parse_fallback")
    ):
        raise ValueError("judge response requires an explicit JSON boolean accuracy")
    return float(parsed["accuracy"])


def score_answer(gold, attempt, judge=None):
    answer, truth, kind = attempt["answer"], str(gold["answer"]), gold["qtype"]
    if kind == "list_recall":
        # evidence_ids can include sources used to find the requested originals, including unrelated email.
        gold_ids = set(SOURCE_ID.findall(truth))
        if not gold_ids and truth.strip() not in {"", "[]"}:
            raise ValueError("list gold answer has no identifiable source IDs")
        submitted = attempt.get("selected_source_ids")
        valid = isinstance(submitted, list) and not attempt.get("unmapped_attachments")
        delivery = None
        if valid:
            selected = set(submitted)
            union = gold_ids | selected
            delivery = len(gold_ids & selected) / len(union) if union else 1.0
        return {
            "official_raw": official.list_jaccard_score(truth, answer),
            "official_id_corrected": official.list_jaccard_score(
                truth, corrected_answer(answer, attempt.get("answer_aliases", {}))
            ),
            "delivered_id": delivery,
            "state": "scored" if valid else "unmapped_delivery",
        }
    if kind == "number":
        value = float(official.deterministic_accuracy(truth, answer, gold["question"]))
        return {**dict.fromkeys(TRACKS, value), "state": "scored"}
    if kind != "open_end":
        raise ValueError(f"unsupported official question type {kind}")
    if judge is None:
        return {**dict.fromkeys(TRACKS), "state": "judge_pending"}
    text = judge(official.build_judge_prompt(gold["question"], truth, answer))
    return {**dict.fromkeys(TRACKS, _verdict(text)), "state": "scored", "judge_response": text}


def _ask(url, model, prompt):
    key = os.environ.get("ATM_JUDGE_API_KEY", "")
    headers = {"Authorization": "Bearer " + key} if key else {}
    resp = httpx.post(
        url.rstrip("/") + "/chat/completions",
        headers=headers,
        json={"model": model, "messages": [{"role": "user", "content": prompt}]},
        timeout=300,
    )
    resp.raise_for_status()
    choice = resp.json()["choices"][0]
    if choice.get("finish_reason") not in {None, "stop"} or choice["message"].get("refusal"):
        raise ValueError("judge response was interrupted or refused")
    return choice["message"]["content"]


def _digest(parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _verified(item):
    if item.get("state") != "scored":
        return False
    if item.get("qtype") != "open_end":
        return True
    try:
        verdict = _verdict(item.get("judge_response"))
    except ValueError:
        return False
    return all(item.get(track) == verdict for track in TRACKS)


def _grade_attempt(gold, attempt, split, out, judge_url, judge_model):
    qid = gold["id"]
    common = {
        "id": qid,
        "qtype": gold["qtype"],
        "answer_state": attempt["state"],
        "official_commit": official.UPSTREAM_COMMIT,
        "scoring_version": SCORING_VERSION,
        "gold_sha256": GOLD_HASH[split],
    }
    inputs = {"answer": attempt["answer"]}
    if gold["qtype"] == "list_recall":
        inputs.update(
            {
                key: attempt.get(key)
                for key in ("selected_source_ids", "unmapped_attachments", "answer_aliases")
            }
        )
    # A new turn with the same scoring input can reuse its verdict even if its trace or attempt ID changed.
    answer_basis = _digest([SCORING_VERSION, official.UPSTREAM_COMMIT, GOLD_HASH[split], qid, inputs])
    model = judge_model if gold["qtype"] == "open_end" else None
    endpoint = judge_url.rstrip("/") if model else None
    basis = _digest([answer_basis, endpoint, model])
    cache = out / "scores" / split / (qid + ".json")
    versions = cache.parent / "versions" / qid
    version_file = versions / (basis + ".json")
    current = read_json(cache) if cache.exists() else {}
    item = {**common, "answer_basis": answer_basis, "basis": basis, **dict.fromkeys(TRACKS)}
    if model:
        item.update(judge_model=model, judge_url=endpoint)
    offline = gold["qtype"] == "open_end" and not model
    if (
        _verified(current)
        and current.get("answer_basis") == answer_basis
        and (offline or current.get("basis") == basis)
    ):
        return {**current, "answer_state": attempt["state"]}
    if offline and versions.is_dir():
        # A run can stop after archiving a decision but before updating the current receipt.
        for candidate in sorted(versions.glob("*.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
            archived = read_json(candidate)
            if archived.get("answer_basis") == answer_basis and _verified(archived):
                archived["answer_state"] = attempt["state"]
                save(cache, archived)
                return archived
    if model and version_file.exists():
        archived = read_json(version_file)
        if archived.get("basis") == basis and _verified(archived):
            archived["answer_state"] = attempt["state"]
            save(cache, archived)
            return archived
    # Older receipts lacked an independent answer hash. Only the original configuration can prove identity.
    if model:
        legacy_basis = _digest([attempt, GOLD_HASH[split], official.UPSTREAM_COMMIT, [judge_url, model]])
        legacy_path = versions / (legacy_basis + ".json")
        legacy = read_json(legacy_path) if legacy_path.exists() else current
        if legacy.get("basis") == legacy_basis and _verified(legacy):
            item.update(
                {track: legacy[track] for track in TRACKS},
                state="scored",
                judge_response=legacy["judge_response"],
                legacy_basis=legacy_basis,
            )
    if "state" not in item:
        if model:
            try:
                item.update(score_answer(gold, attempt, lambda prompt: _ask(endpoint, model, prompt)))
            except (httpx.HTTPError, KeyError, ValueError, TypeError, IndexError, AttributeError) as exc:
                item.update(state="judge_error", error=str(exc))
        else:
            item.update(score_answer(gold, attempt))
    if gold["qtype"] != "open_end":
        save(cache, item)
    elif item["state"] == "scored":
        if current.get("basis") and "answer_basis" not in current and _verified(current):
            save(versions / (current["basis"] + ".json"), current)
        save(version_file, item)
        save(cache, item)
    elif item["state"] == "judge_error":
        save(versions / "errors" / (basis + ".json"), item)
    return item


def grade(root, selection, out, *, judge_url=None, judge_model=None):
    summaries = {}
    if bool(judge_url) != bool(judge_model):
        raise ValueError("judge URL and model must be specified together")
    for split in ("main", "hard") if selection == "all" else (selection,):
        source = root / "evaluator_private" / (split + ".jsonl")
        if sha256(source) != GOLD_HASH[split]:
            raise ValueError(f"unexpected evaluator file {split}")
        result = []
        for gold in rows(source):
            qid = gold["id"]
            path = out / "questions" / split / (qid + ".json")
            item = {"id": qid, "qtype": gold["qtype"], "state": "unanswered", **dict.fromkeys(TRACKS)}
            if path.exists():
                record = read_json(path)
                if record["id"] != qid or record["question"] != gold["question"]:
                    raise ValueError(f"question identity changed: {qid}")
                if record["attempts"]:
                    attempt = record["attempts"][-1]
                    item.update(state=attempt["state"], answer_state=attempt["state"])
                    if attempt["state"] in {"answered", "partial_answer"}:
                        item = _grade_attempt(gold, attempt, split, out, judge_url, judge_model)
            error_file = out / "request-errors" / split / (qid + ".json")
            if item["state"] in {"pending", "unanswered"} and error_file.exists():
                item.update(state="request_error", error=read_json(error_file)["error"])
            result.append(item)
        coverage_fields = ("id", "qtype", "state", "answer_state", *TRACKS)
        save(
            out / "scores" / (split + "-coverage.json"),
            [{key: item.get(key) for key in coverage_fields} for item in result],
        )
        totals = {}
        for track in TRACKS:
            scores = [item[track] for item in result if item.get(track) is not None]
            totals[track] = {
                "scored": len(scores),
                "total": len(result),
                "mean_scored": sum(scores) / len(scores) if scores else None,
                "full_mean": sum(scores) / len(result) if scores and len(scores) == len(result) else None,
            }
        judge_versions = Counter(
            (item["judge_url"], item["judge_model"])
            for item in result
            if item.get("judge_url") and item["state"] == "scored"
        )
        summaries[split] = {
            "scoring_version": SCORING_VERSION,
            "official_commit": official.UPSTREAM_COMMIT,
            "gold_sha256": GOLD_HASH[split],
            "judges": [
                {"url": url, "model": model, "scored": n}
                for (url, model), n in sorted(judge_versions.items())
            ],
            "tracks": totals,
            "states": dict(Counter(item["state"] for item in result)),
        }
        save(out / "scores" / (split + "-summary.json"), summaries[split])
    return summaries
