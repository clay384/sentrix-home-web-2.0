"""Execute hash-locked upstream pure functions without upstream cloud/config side effects."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
import types
from collections import Counter
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1] / "vendor/upstream"
LOCK = json.loads((ROOT / "source-lock.json").read_text())
for item in LOCK["files"]:
    if hashlib.sha256((ROOT / item["path"]).read_bytes()).hexdigest() != item["sha256"]:
        raise RuntimeError("Official source hash mismatch: " + item["path"])
BASE = ROOT / "memqa/utils/evaluator"
config = ast.parse((BASE / "config.py").read_text())
CONSTANTS = {
    node.targets[0].id: ast.literal_eval(node.value)
    for node in config.body
    if isinstance(node, ast.Assign)
    and isinstance(node.targets[0], ast.Name)
    and node.targets[0].id in {"LLM_JUDGE_PROMPT", "ABSTENTION_PHRASES"}
}
normalizer = types.ModuleType(__name__ + "._normalizer")
normalizer.__dict__.update(CONSTANTS)
sys.modules[normalizer.__name__] = normalizer
tree = ast.parse((BASE / "normalizer.py").read_text())
tree.body = [
    n for n in tree.body if not (isinstance(n, ast.ImportFrom) and (n.module or "").startswith("memqa."))
]
exec(compile(tree, str(BASE / "normalizer.py"), "exec"), normalizer.__dict__)

FUNCTIONS = {
    "_extract_list_ids_from_text",
    "date_component_match",
    "date_token_match",
    "dates_match",
    "tokens_match",
    "_deterministic_accuracy_core",
    "deterministic_accuracy",
    "_prediction_list_items",
    "_list_jaccard_core",
    "list_jaccard_score",
    "build_judge_prompt",
    "parse_judge_response",
}
source = ast.parse((BASE / "evaluate_qa.py").read_text())
nodes = [
    n
    for n in source.body
    if (isinstance(n, ast.ImportFrom) and n.module == "__future__")
    or (isinstance(n, ast.FunctionDef) and n.name in FUNCTIONS)
    or (
        isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in {"_RE_MEDIA_ID", "_RE_EMAIL_ID"}
    )
]
if {n.name for n in nodes if isinstance(n, ast.FunctionDef)} != FUNCTIONS:
    raise RuntimeError("Upstream scoring function set changed")
namespace = {
    **normalizer.__dict__,
    **CONSTANTS,
    "re": re,
    "json": json,
    "Counter": Counter,
    "Any": Any,
    "Dict": dict,
    "List": list,
    "Optional": Optional,
}
exec(compile(ast.Module(body=nodes, type_ignores=[]), str(BASE / "evaluate_qa.py"), "exec"), namespace)
for name in FUNCTIONS:
    globals()[name] = namespace[name]
UPSTREAM_COMMIT = LOCK["commit"]
