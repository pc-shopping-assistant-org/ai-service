"""OpenAI-compatible and native tool schemas for benchmark models."""

from copy import deepcopy
from typing import Any

BENCHMARK_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_catalog",
            "description": "Search store catalog for PC components and peripherals by concise keyword, category, brand, and price filters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Concise product or keyword (e.g. 'RTX 3060', 'i5-14400F', 'RAM 16GB', or '*' for all).",
                    },
                    "semantic_query": {
                        "type": "string",
                        "description": "Natural language usage description.",
                    },
                    "brand": {
                        "type": "string",
                        "description": "Component brand (e.g. 'ASUS', 'MSI', 'Gigabyte', 'Corsair', 'Intel', 'AMD').",
                    },
                    "category": {
                        "type": "string",
                        "description": "Component category (e.g. 'CPU', 'MAINBOARD', 'RAM', 'GPU', 'STORAGE', 'PSU', 'CASE', 'COOLER', 'MONITOR', 'KEYBOARD', 'MOUSE', 'HEADPHONE').",
                    },
                    "min_price": {
                        "type": "integer",
                        "description": "Minimum price in VND.",
                    },
                    "max_price": {
                        "type": "integer",
                        "description": "Maximum price in VND.",
                    },
                    "in_stock_only": {
                        "type": "boolean",
                        "description": "Filter only items currently in stock.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of items to return (1-20).",
                        "default": 10,
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_product_details",
            "description": "Retrieve comprehensive store catalog details, specifications, price, and stock for a product.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {
                        "type": "string",
                        "description": "Store product UUID or unique identifier.",
                    },
                    "slug": {"type": "string", "description": "Product SEO slug."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_products",
            "description": "Compare 2 to 5 store products side-by-side by product names/keywords or UUIDs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "queries": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of 2 to 5 product names/keywords to compare directly.",
                    },
                    "product_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of 2 to 5 store product UUIDs.",
                    },
                    "question": {
                        "type": "string",
                        "description": "Specific comparison question or criteria.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_build_compatibility",
            "description": "Check hardware compatibility and physical clearance across CPU, Mainboard, RAM, GPU, Case, Cooler, and PSU.",
            "parameters": {
                "type": "object",
                "properties": {
                    "parts": {
                        "type": "object",
                        "description": "Dictionary of slots to product IDs or spec objects (CPU, MAINBOARD, RAM, GPU, CASE, COOLER, PSU).",
                    }
                },
                "required": ["parts"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "optimize_pc_build",
            "description": "Generate an optimal, constraint-satisfying PC configuration based on budget, workload profile, and optimization objective.",
            "parameters": {
                "type": "object",
                "properties": {
                    "budget": {
                        "type": "integer",
                        "description": "Target budget in VND.",
                    },
                    "profile": {
                        "type": "string",
                        "description": "Workload profile (e.g. 'GAMING_1080P', 'GAMING_1440P', 'GAMING_4K', 'CONTENT_CREATION', 'OFFICE', 'AI_DATA_SCIENCE').",
                    },
                    "objective": {
                        "type": "string",
                        "description": "Optimization objective: 'PERFORMANCE', 'BALANCED', or 'UPGRADE_FRIENDLY'.",
                    },
                    "pinned_components": {
                        "type": "object",
                        "description": "Components locked into the build (e.g. specific CPU or GPU).",
                    },
                },
                "required": ["budget"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "research_hardware",
            "description": "Research technical specifications, hardware architectures, release details, and official specs from verified sources.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subject": {
                        "type": "string",
                        "description": "Hardware subject (e.g. 'RTX 4060 Ti 16GB architecture', 'Ryzen 7 7800X3D TDP').",
                    }
                },
                "required": ["subject"],
            },
        },
    },
]

# Testcases and the production agent use these public tool names.  Keep every
# alias in the schema sent to the model; otherwise an expected action can never
# be selected, even though the mock engine supports it.
_ALIASES = {
    "build_pc": "optimize_pc_build",
    "check_compatibility": "check_build_compatibility",
    "research_compatibility": "research_hardware",
    "research_workload": "research_hardware",
    "research_driver": "research_hardware",
    "research_pc_build": "research_hardware",
    "search_web": "research_hardware",
    "read_web_page": "research_hardware",
}
_BY_NAME = {tool["function"]["name"]: tool for tool in BENCHMARK_TOOLS}
for _alias, _source in _ALIASES.items():
    _tool = deepcopy(_BY_NAME[_source])
    _tool["function"]["name"] = _alias
    _tool["function"]["description"] = (
        f"Alias for {_source}. " + _tool["function"]["description"]
    )
    BENCHMARK_TOOLS.append(_tool)


def model_tools() -> list[dict[str, Any]]:
    """Tools available at the production model boundary.

    ``check_*`` is deliberately excluded: production exposes compatibility as
    a deterministic API, not as a ReAct model tool.
    """

    from ..production_contract import PRODUCTION_TOOL_NAMES

    tools = [
        deepcopy(tool)
        for tool in BENCHMARK_TOOLS
        if tool["function"]["name"] in PRODUCTION_TOOL_NAMES
    ]
    tools.extend(
        [
            {
                "type": "function",
                "function": {
                    "name": "propose_requirements",
                    "description": "Extract requirements explicitly stated by the user before a build.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "items": {"type": "array", "items": {"type": "object"}},
                            "source_text": {"type": "string"},
                        },
                        "required": ["items"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_result",
                    "description": "Submit the final grounded answer after observing tool results.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "results": {"type": "array", "items": {"type": "object"}},
                        },
                    },
                },
            },
        ]
    )
    return tools
