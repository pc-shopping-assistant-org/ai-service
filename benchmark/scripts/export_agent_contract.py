"""Export the production ReAct prompt and tool schemas for the standalone runner.

Run with ``ai-service/.venv/Scripts/python.exe`` from the repository root.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ai_service.capabilities.assistant.react.contracts import (
    TOOL_SCHEMAS,
    ToolContext,
)
from ai_service.capabilities.assistant.react.control_actions import (
    CONTROL_DESCRIPTIONS,
    CONTROL_SCHEMAS,
    ControlName,
)
from ai_service.capabilities.assistant.react.tools import allowed_tools
from ai_service.infrastructure.providers.react_model import (
    REACT_PROTOCOL_VERSION,
    REACT_SYSTEM_PROMPT,
)
from ai_service.infrastructure.providers.tool_schema import (
    model_tool_schema,
)


def clean(schema: dict, raw_schema: dict | None = None) -> dict:
    result = json.loads(json.dumps(schema))
    result.get("properties", {}).pop("kind", None)
    if "required" in result:
        result["required"] = [name for name in result["required"] if name != "kind"]
    if raw_schema:
        raw_props = raw_schema.get("properties", {})
        for prop_name, prop_def in result.get("properties", {}).items():
            raw_prop = raw_props.get(prop_name)
            if isinstance(prop_def, dict) and isinstance(raw_prop, dict):
                if "minItems" in raw_prop and "minItems" not in prop_def:
                    prop_def["minItems"] = raw_prop["minItems"]
    return result


allowed_context = ToolContext.model_construct(
    execution_allowed=True,
    read_catalog_allowed=True,
    saved_build=object(),
)
model_tool_names = allowed_tools(allowed_context, [])

tools = [
    {
        "type": "function",
        "function": {
            "name": name.value,
            "description": TOOL_SCHEMAS[name].__doc__ or f"Execute {name.value}.",
            "parameters": clean(
                model_tool_schema(TOOL_SCHEMAS[name]),
                TOOL_SCHEMAS[name].model_json_schema(),
            ),
        },
    }
    for name in model_tool_names
]
tools.extend(
    {
        "type": "function",
        "function": {
            "name": name.value,
            "description": CONTROL_DESCRIPTIONS[name],
            "parameters": clean(
                model_tool_schema(CONTROL_SCHEMAS[name]),
                CONTROL_SCHEMAS[name].model_json_schema(),
            ),
        },
    }
    # ``ask_clarification`` remains an internal action type, but production no
    # longer exposes it as a model tool. Missing build input is published by the
    # graph from a plain-text response.
    for name in (ControlName.PROPOSE_REQUIREMENTS, ControlName.SUBMIT_RESULT)
)
payload = {
    "protocol_version": REACT_PROTOCOL_VERSION,
    "system_prompt": REACT_SYSTEM_PROMPT,
    "tools": tools,
}
payload["sha256"] = hashlib.sha256(
    json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
).hexdigest()
(ROOT / "benchmark" / "fixtures" / "production_agent_contract.json").write_text(
    json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
