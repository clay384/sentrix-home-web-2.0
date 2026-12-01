#!/usr/bin/env python3
"""Check the published v1 search, gallery and evidence HTTP contracts against a release snapshot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

CONTRACTS = Path(__file__).resolve().parents[1] / "packages/contracts/openapi"
BASELINE = CONTRACTS / "memory-v1-released.yaml"
TYPED_BASELINE = CONTRACTS / "memory-v1-typed.json"
CURRENT = CONTRACTS / "sentrix-v1.yaml"
OPERATIONS = {"/api/v1/search": "get", "/api/v1/memory/search": "post", "/api/v1/memory/evidence": "post"}
Schema = dict[str, Any]
Visited = frozenset[tuple[int, int]]


def branches(spec: Schema, schema: Schema) -> list[Schema]:
    """Expand references and unions at this node only (payloads can have recursive JSON fields)."""
    if "$ref" in schema:
        name = schema["$ref"].rsplit("/", 1)[1]
        return branches(spec, spec["components"]["schemas"][name])
    choices = schema.get("anyOf", schema.get("oneOf"))
    if choices:
        return [leaf for choice in choices for leaf in branches(spec, choice)]
    return [schema]


def compare_schema(
    old: Schema,
    new: Schema,
    old_spec: Schema,
    new_spec: Schema,
    at: str,
    *,
    request: bool,
    seen: Visited = frozenset(),
) -> list[str]:
    """Inputs must retain old alternatives, outputs must still satisfy a published alternative."""
    previous, current = branches(old_spec, old), branches(new_spec, new)
    errors = []
    for expected in previous if request else current:
        available = current if request else previous
        candidates = [s for s in available if s.get("type") == expected.get("type")]
        if not candidates:
            errors.append(f"{at}: incompatible type {expected.get('type')!r}")
            continue
        mismatches: list[list[str]] = []
        for candidate in candidates:
            before, after = (expected, candidate) if request else (candidate, expected)
            pair = id(before), id(after)
            if pair in seen:
                break
            issues = compare_node(before, after, old_spec, new_spec, at, request=request, seen=seen | {pair})
            if not issues:
                break
            mismatches.append(issues)
        else:
            closest: list[str] = min(mismatches, key=len)
            errors.extend(closest)
    return errors


def compare_node(
    before: Schema,
    after: Schema,
    old_spec: Schema,
    new_spec: Schema,
    at: str,
    *,
    request: bool,
    seen: Visited = frozenset(),
) -> list[str]:
    errors = []
    # Defaults, formats and wire restrictions matter even when the Python type name is unchanged.
    for key in (
        "default",
        "format",
        "pattern",
        "minimum",
        "maximum",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "exclusiveMinimum",
        "exclusiveMaximum",
    ):
        if key in before and (key not in after or after[key] != before[key]):
            errors.append(f"{at}: changed {key}")
        elif request and key not in before and key in after and key not in ("default",):
            errors.append(f"{at}: added {key}")
    left = [before["const"]] if "const" in before else before.get("enum")
    right = [after["const"]] if "const" in after else after.get("enum")
    if request and right is not None and (left is None or not set(left) <= set(right)):
        errors.append(f"{at}: fewer input choices")
    if not request and left is not None and (right is None or not set(right) <= set(left)):
        errors.append(f"{at}: changed output choices")
    old_fields, new_fields = before.get("properties", {}), after.get("properties", {})
    old_required, new_required = set(before.get("required", [])), set(after.get("required", []))
    if request and new_required - old_required and (old_fields or at != "POST body.arguments"):
        errors.append(f"{at}: new required inputs {sorted(new_required - old_required)}")
    if not request and old_required - new_required:
        errors.append(f"{at}: lost required outputs {sorted(old_required - new_required)}")
    for name, schema in old_fields.items():
        if name not in new_fields:
            errors.append(f"{at}: missing field {name}")
        else:
            errors.extend(
                compare_schema(
                    schema, new_fields[name], old_spec, new_spec, at + "." + name, request=request, seen=seen
                )
            )
    for key in ("items", "additionalProperties"):
        if isinstance(before.get(key), dict):
            if not isinstance(after.get(key), dict):
                errors.append(f"{at}: changed {key}")
            else:
                errors.extend(
                    compare_schema(
                        before[key],
                        after[key],
                        old_spec,
                        new_spec,
                        at + "." + key,
                        request=request,
                        seen=seen,
                    )
                )
    return errors


def mode_inputs(spec: Schema, body: Schema) -> dict[str, Schema]:
    result = {}
    for branch in branches(spec, body):
        (mode,) = branches(spec, branch["properties"]["mode"])
        for name in [mode["const"]] if "const" in mode else mode.get("enum", []):
            result[name] = {
                **branch,
                "properties": {**branch["properties"], "mode": {"type": "string", "const": name}},
            }
    return result


def result_modes(spec: Schema, schema: Schema) -> dict[str, Schema]:
    """Use published values, allowing structural component names to change."""
    result = {}
    for branch in branches(spec, schema):
        fields = branch.get("properties", {})
        ok = fields.get("ok", {}).get("const")
        if ok is False:
            result["failure"] = branch
        elif ok is True:
            (trace,) = branches(spec, fields["trace"])
            operation = trace["properties"]["memory_operation"].get("const")
            if operation is not None:
                result[operation] = branch
    return result


def released_projection(spec: Schema) -> Schema:
    """Retain just wire schemas referenced by the three operations; drop display-only metadata."""
    schemas: dict[str, Schema] = {}

    def trim(value: Any) -> Any:
        if isinstance(value, list):
            return [trim(item) for item in value]
        if not isinstance(value, dict):
            return value
        if "$ref" in value:
            name = value["$ref"].rsplit("/", 1)[1]
            if name not in schemas:
                schemas[name] = {}  # recursive JsonValue
                schemas[name] = trim(spec["components"]["schemas"][name])
        out = {}
        for key, item in value.items():
            if key == "properties":
                out[key] = {name: trim(field) for name, field in item.items()}
            elif key not in {"title", "description", "summary", "tags", "operationId", "examples"}:
                out[key] = trim(item)
        return out

    paths = {path: {method: trim(spec["paths"][path][method])} for path, method in OPERATIONS.items()}
    return {"paths": paths, "components": {"schemas": schemas}}


def differences(old: Schema, new: Schema) -> list[str]:
    errors = []
    for path, method in OPERATIONS.items():
        previous = old["paths"][path][method]
        current = new.get("paths", {}).get(path, {}).get(method)
        if current is None:
            errors.append(f"{method.upper()} {path}: missing operation")
            continue
        reported: list[str] = []
        params = {(p["name"], p["in"]): p for p in current.get("parameters", [])}
        for p in previous.get("parameters", []):
            key = (p["name"], p["in"])
            other = params.pop(key, None)
            if other is None or (not p.get("required") and other.get("required")):
                reported.append(f"changed parameter {key}")
            else:
                reported += compare_schema(p["schema"], other["schema"], old, new, str(key), request=True)
        reported.extend(f"new required parameter {key}" for key, p in params.items() if p.get("required"))
        if "requestBody" in previous:
            current_body = current.get("requestBody", {}).get("content", {}).get("application/json", {})
            schema = current_body.get("schema")
            if schema is None:
                reported.append("missing JSON request body")
            else:
                prior = previous["requestBody"]["content"]["application/json"]["schema"]
                if path == "/api/v1/memory/search":
                    inputs = mode_inputs(new, schema)
                    for name, typed in mode_inputs(old, prior).items():
                        if name not in inputs:
                            reported.append(f"missing search mode {name}")
                            continue
                        reported += compare_schema(typed, inputs[name], old, new, "POST body", request=True)
                else:
                    reported += compare_schema(prior, schema, old, new, "POST body", request=True)
        for code, response in previous["responses"].items():
            new_response = current["responses"].get(code, {}).get("content", {})
            for media_type, content in response.get("content", {}).items():
                if media_type not in new_response:
                    reported.append(f"missing {code} {media_type}")
                else:
                    newer = new_response[media_type]["schema"]
                    older = content["schema"]
                    at = f"{code} {media_type}"
                    reported += compare_schema(older, newer, old, new, at, request=False)
                    # Preserve each independently callable mode, even if removing a variant
                    # would technically narrow the server's response union.
                    actual = result_modes(new, newer)
                    for name, branch in result_modes(old, older).items():
                        if name not in actual:
                            reported.append(f"{at}: missing result {name}")
                        else:
                            reported += compare_schema(branch, actual[name], old, new, at, request=False)
        errors.extend(f"{method.upper()} {path}: {message}" for message in dict.fromkeys(reported))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, action="append", help="Override default release baselines")
    parser.add_argument("--freeze", type=Path, help="Write the typed projection for a reviewed release")
    parser.add_argument("--current", type=Path, default=CURRENT)
    args = parser.parse_args()
    spec = yaml.safe_load(args.current.read_text())
    if args.freeze:
        snapshot = released_projection(spec)
        args.freeze.write_text(
            json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        )
        return 0
    errors: list[str] = []
    for path in args.baseline or [BASELINE, TYPED_BASELINE]:
        errors.extend(f"{path.name}: {err}" for err in differences(yaml.safe_load(path.read_text()), spec))
    for error in errors:
        print(error, file=sys.stderr)
    if not errors:
        print("Memory v1 release compatibility passed")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
