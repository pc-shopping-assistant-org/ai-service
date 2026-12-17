"""Model projection only; Pydantic validators keep their complete constraints."""

from typing import Any

from langchain_core.utils.json_schema import dereference_refs
from pydantic import BaseModel

_ANNOTATIONS = {
    "title",
    "default",
    "examples",
    "$comment",
    "$defs",
    "definitions",
    "additionalProperties",
    "discriminator",
    # Strip JSON Schema validation bounds/formats that bloat provider grammar
    # compilers (e.g. Gemini constrained decoding state limits); Pydantic
    # validators enforce these constraints at runtime.
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "pattern",
    "format",
}
_EXCLUDED_PROPERTIES = {
    "task_index",
    "text",
    "review",
    "explanation_refs",
    # Server owns per-tier source budgets; exposing max_sources invites out-of-range
    # arguments without improving retrieval quality.
    "max_sources",
}
_MODEL_EXCLUDED_PROPERTIES: dict[str, set[str]] = {
    # Expose canonical subjects/query/source_preference on research_hardware while
    # keeping legacy model/question/focus aliases accepted in Pydantic validation.
    "ResearchHardwareArgs": {"model", "question", "focus"},
}
_MODEL_REQUIRED_PROPERTIES: dict[str, tuple[str, ...]] = {
    "ResearchHardwareArgs": ("subjects",),
}


def model_tool_schema(model: type[BaseModel]) -> dict[str, Any]:
    excluded = _EXCLUDED_PROPERTIES | _MODEL_EXCLUDED_PROPERTIES.get(
        model.__name__, set()
    )

    def project(schema: Any) -> Any:
        if isinstance(schema, list):
            return [project(item) for item in schema]
        if not isinstance(schema, dict):
            return schema
        projected = {
            key: {
                name: project(item)
                for name, item in value.items()
                if name not in excluded
            }
            if key == "properties"
            else project(value)
            for key, value in schema.items()
            if key not in _ANNOTATIONS
        }
        if "required" in projected and isinstance(projected["required"], list):
            projected["required"] = [
                field
                for field in projected["required"]
                if field not in excluded
            ]
        props = projected.get("properties")
        if (
            isinstance(props, dict)
            and "explanation" in props
            and "refs" in props
        ):
            required = list(projected.get("required") or [])
            if "explanation" not in required:
                required.append("explanation")
            projected["required"] = required
        if "anyOf" in projected:
            variants = projected["anyOf"]
            non_null = [
                v
                for v in variants
                if not (isinstance(v, dict) and v.get("type") == "null")
            ]
            if len(variants) == 2 and len(non_null) == 1 and isinstance(non_null[0], dict):
                desc = projected.get("description")
                target = dict(non_null[0])
                del projected["anyOf"]
                projected.update(target)
                if desc and "description" not in projected:
                    projected["description"] = desc
            elif variants and all(
                isinstance(v, dict) and v.get("type") == "string" and "enum" in v
                for v in variants
            ):
                merged_enum = []
                for v in variants:
                    for e in v["enum"]:
                        if e not in merged_enum:
                            merged_enum.append(e)
                desc = projected.get("description")
                del projected["anyOf"]
                projected["type"] = "string"
                projected["enum"] = merged_enum
                if desc:
                    projected["description"] = desc
        return projected

    projected_root = project(dereference_refs(model.model_json_schema()))
    extra_required = _MODEL_REQUIRED_PROPERTIES.get(model.__name__, ())
    if extra_required and isinstance(projected_root, dict):
        props = projected_root.get("properties")
        if isinstance(props, dict):
            required = list(projected_root.get("required") or [])
            for field in extra_required:
                if field in props and field not in required:
                    required.append(field)
            if required:
                projected_root["required"] = required
    return projected_root
