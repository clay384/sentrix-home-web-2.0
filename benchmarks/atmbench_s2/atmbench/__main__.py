"""Run with PYTHONPATH=benchmarks/atmbench_s2 python -m atmbench --help."""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
from collections import Counter
from pathlib import Path

import httpx

from .inputs import inspect_release, read_json, rows, save, verify_originals
from .product import answer_one, checked, ingest, map_workers
from .readiness import check_profile, check_sources


def main(argv=None):
    parser = argparse.ArgumentParser(description="Sentrix full ATMbench campaigns")
    parser.add_argument("command", choices=["preflight", "ingest", "qa", "score"])
    parser.add_argument("--freeze", type=Path, required=True, help="frozen protocol directory")
    parser.add_argument("--out", type=Path, required=True, help="isolated campaign directory")
    parser.add_argument("--split", choices=["main", "hard", "all"], default="all")
    parser.add_argument("--url", default="http://127.0.0.1:19840/api/v1")
    parser.add_argument("--scope", default="atm-wemm9b-v1")
    parser.add_argument(
        "--verify-media", action="store_true", help="preflight: hash every original media file"
    )
    parser.add_argument("--raw-root", type=Path, help="raw_memory with image/ and video/")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=7200)
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="create a new attempt for failed or partial terminal answers",
    )
    parser.add_argument("--allow-cloud", action="store_true", help="enable inference or remote judging")
    parser.add_argument("--judge-url", help="OpenAI-compatible base URL ending in /v1")
    parser.add_argument("--judge-model")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.timeout <= 0:
        parser.error("workers and timeout must be positive")
    if (args.command in {"ingest", "qa"} or args.judge_url) and not args.allow_cloud:
        parser.error("model-bearing operations require --allow-cloud")
    questions, report = inspect_release(
        args.freeze, args.split, audit_sources=args.command in {"preflight", "ingest", "qa"}
    )
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "preflight":
            if args.verify_media:
                report["integrity"] = verify_originals(args.freeze, args.raw_root)
            save(
                out / f"plan-{args.split}.json",
                {**report, "items": [{"split": s, "id": q["id"]} for s, q in questions]},
            )
            print(json.dumps(report))
            return 0
        if args.command == "score":
            from .score import grade

            result = grade(
                args.freeze, args.split, out, judge_url=args.judge_url, judge_model=args.judge_model
            )
            print(json.dumps(result, ensure_ascii=False))
            return (
                0
                if all(
                    track["full_mean"] is not None for s in result.values() for track in s["tracks"].values()
                )
                else 2
            )
        sources_path = args.freeze / "ingest/sources.jsonl"
        identity = {
            "revision": report["revision"],
            "scope": args.scope,
            "url": args.url,
            "embedding": "tencent/WeMM-Embedding-9B",
            "dimension": 4096,
        }
        meta = out / "campaign.json"
        if meta.exists() and read_json(meta) != identity:
            raise ValueError("campaign configuration changed; use a fresh output directory")
        with httpx.Client(base_url=args.url.rstrip("/") + "/", timeout=300, trust_env=False) as client:
            capabilities = checked(client.get("memory/capabilities", params={"scope_id": args.scope}))
            remaining_bytes = 0
            if args.command == "ingest":

                def registered(row):
                    receipt = out / "sources" / (row["source_id"] + ".json")
                    return receipt.is_file() and read_json(receipt).get("operation_id")

                remaining_bytes = sum(
                    row.get("source_bytes", len(row.get("detail", "").encode()))
                    for row in rows(sources_path)
                    if not registered(row)
                )
            check_profile(capabilities, remaining_bytes=remaining_bytes, ingest=args.command == "ingest")
            binding = out / "index-binding.json"
            index_identity = {"embedding": capabilities["embedding"], "reranker": capabilities["reranker"]}
            if binding.exists() and read_json(binding) != index_identity:
                raise ValueError("serving index changed; create a new campaign")
            save(binding, index_identity)
            save(meta, identity)
            if args.command == "ingest":
                result = ingest(
                    client,
                    sources_path,
                    args.raw_root,
                    args.scope,
                    out,
                    workers=args.workers,
                    timeout=args.timeout,
                )
                save(out / "source-ids.json", [row["source_id"] for row in rows(sources_path)])
                save(out / "ingest-summary.json", result)
                print(json.dumps(result))
                return 0 if result == {"ready": report["original_sources"]} else 2
            ids = set(read_json(out / "source-ids.json")) if (out / "source-ids.json").exists() else set()
            if (
                len(ids) != report["original_sources"]
                or not (out / "ingest-summary.json").exists()
                or read_json(out / "ingest-summary.json") != {"ready": len(ids)}
            ):
                raise ValueError("this campaign requires a complete ready import before QA")
            if ids != {row["source_id"] for row in rows(sources_path)}:
                raise ValueError("campaign source IDs differ from the frozen release")
            check_sources(capabilities, ids)

            def run(item):
                split, question = item
                try:
                    return answer_one(
                        client,
                        args.scope,
                        out,
                        split,
                        question,
                        ids,
                        timeout=args.timeout,
                        reasoning=True,
                        retry_failed=args.retry_failed,
                    )
                except (TimeoutError, httpx.ReadTimeout, httpx.HTTPStatusError) as error:
                    # Keep per-turn checkpoints intact. One unavailable turn must not hide later UUIDs.
                    save(
                        out / "request-errors" / split / (question["id"] + ".json"),
                        {"id": question["id"], "question": question["question"], "error": str(error)},
                    )
                    return "request_error"

            states = Counter(map_workers(run, questions, args.workers))
            save(out / f"qa-{args.split}.json", {"expected": len(questions), "states": dict(states)})
            print(json.dumps(states))
            return 0 if states == {"answered": len(questions)} else 2


if __name__ == "__main__":
    sys.exit(main())
