"""Rebuild the rebuildable ``memory_source_search`` projection for one scope.

This projection is derived data: it reads current image events/observations and
native video group/segment/OCR records, and never calls an embedding or VLM
model.  The command is intentionally scope-explicit so an operator cannot
accidentally rebuild a shared library while a migration or QA run is active.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from sentrix.bootstrap.container import Container
from sentrix.config import load_settings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-id", required=True, help="memory scope to rebuild")
    parser.add_argument("--limit", type=int, default=100_000, help="source rows per pass")
    args = parser.parse_args()

    settings = load_settings()
    container = Container.build(settings)
    outcome = container.index_memory_sources.rebuild_scope(
        args.scope_id, limit=args.limit
    )
    payload = asdict(outcome)
    payload["changed"] = outcome.changed
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
