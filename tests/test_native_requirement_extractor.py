import pytest
from pydantic import ValidationError

from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.capabilities.assistant.requirements.resolver import (
    RequirementDraft,
)
from ai_service.infrastructure.providers.requirement_extractor import (
    build_requirement_extraction_request,
)


class Model:
    def __init__(self, result):
        self.result = result
        self.messages = []

    def with_structured_output(self, schema, **kwargs):
        self.schema, self.options = schema, kwargs
        return self

    async def ainvoke(self, messages):
        self.messages = messages
        return self.result


class Provider:
    name = "openai"

    def __init__(self, result):
        self.model = Model(result)

    def create_model(self):
        return self.model


class Budget:
    def __init__(self, denied=False):
        self.denied = denied
        self.reservations = []

    async def invoke(self, kind, key, digest, dispatch):
        self.reservations.append((kind, key, digest))
        if self.denied:
            raise ValueError("CALL_BUDGET_EXHAUSTED")
        return await dispatch()


def test_requirement_extraction_prompt_does_not_ask_for_task_registration():
    prompt, _ = build_requirement_extraction_request(
        "Build PC 25 triệu", CanonicalRequirementState()
    )
    prompt = prompt.casefold()
    assert "extract requested tasks separately" not in prompt
    assert "build, compare, answer or explain_saved_build" not in prompt


def test_requirement_draft_rejects_task_registration_fields():
    with pytest.raises(ValidationError, match="tasks"):
        RequirementDraft.model_validate({"items": [], "tasks": []})
