from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class LLMResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    request_id: str | None = None
    model: str = ""


class LLMProvider(Protocol):
    provider: str
    model: str

    def estimate_cost(self, prompt_chars: int, max_tokens: int) -> float: ...

    def complete(self, *, system: str, user: str, schema: dict | None, max_tokens: int,
                 hints: dict | None = None) -> LLMResult: ...


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> Any:
    """Parse model output that should be JSON; tolerate code fences or leading prose."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = _FENCE.search(text)
    if m:
        return json.loads(m.group(1))
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise json.JSONDecodeError("no JSON found", text, 0)
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


_DROP = {"pattern", "minLength", "maxLength", "maxItems", "uniqueItems", "minimum", "maximum",
         "$schema", "title", "if", "then", "else", "allOf", "format", "default", "description",
         "exclusiveMinimum", "exclusiveMaximum"}


def simplify_schema(schema: dict) -> dict:
    """Conservative subset for provider-side structured output. Full validation still runs locally."""
    schema = copy.deepcopy(schema)
    defs = schema.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            out = {}
            for k, v in node.items():
                if k in _DROP:
                    continue
                if k == "minItems" and isinstance(v, int) and v > 1:
                    v = 1
                if k == "oneOf":
                    k = "anyOf"
                if k == "properties":
                    out[k] = {pk: walk(pv) for pk, pv in v.items()}
                else:
                    out[k] = walk(v)
            if "const" in out and "type" not in out:
                out["type"] = "string" if isinstance(out["const"], str) else "number"
            if out.get("type") == "object" and "properties" in out:
                out.setdefault("additionalProperties", False)
            return out
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(schema)
