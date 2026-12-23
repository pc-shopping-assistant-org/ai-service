"""Small native tool inputs. Application DTOs remain the validation authority."""

import re
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BeforeValidator, Field, StrictInt

from ai_service.capabilities.assistant.requirements.compiler import (
    SUBJECT_PREDICATE_REGISTRY,
)
from ai_service.capabilities.assistant.requirements.contracts import (
    QuantityValue,
    Subject,
    TextValue,
)
from ai_service.capabilities.assistant.source_quotes import (
    QuotedDraftItem,
    QuotedRequirementDraft,
)
from ai_service.capabilities.assistant.stateful_contracts import (
    Contract,
    QuantityUnit,
    Text,
)

from .contracts import CatalogFields, ProductReview, WebExcerpt
from .submissions import ResultSelection, SubmitResults

_QUANTITY_PREDICATES = frozenset(
    {"capacity", "wattage", "vram", "vram_gb", "budget", "accessory_budget", "fps"}
)
_TEXT_ONLY_PREDICATES = frozenset({"use_case", "objective", "scope"})
_GOAL_PREDICATES = frozenset({"budget", "accessory_budget", "use_case", "objective"})
_COMPACT_UNIT_MAP: dict[str, QuantityUnit] = {
    "gb": "GB",
    "tb": "TB",
    "gib": "GiB",
    "tib": "TiB",
    "w": "W",
    "fps": "FPS",
    "vnd": "VND",
    "vnđ": "VND",
    "đ": "VND",
}
_COMPACT_QUANTITY_RE = re.compile(
    r"^([0-9]+)\s*(gb|tb|gib|tib|w|fps|vnd|vnđ|đ)$", re.IGNORECASE
)


def _empty_uuid_to_none(value: object) -> object:
    if isinstance(value, str) and value.strip().lower() in {"", "null", "none"}:
        return None
    return value


def _empty_text_to_none(value: object) -> object:
    if isinstance(value, str) and not value.strip():
        return None
    return value


def _explanation_text(value: object) -> object:
    """A tool-call string that arrives double-escaped (literal backslash-n, no real newline).

    The model serialized its Markdown line breaks twice, so the characters ``\\`` ``n`` would be
    shown to the user. A string that already has a real newline is left exactly as written.
    """
    if isinstance(value, str) and "\\n" in value and "\n" not in value:
        value = value.replace("\\r\\n", "\n").replace("\\n", "\n")
    return _empty_text_to_none(value)


OptionalUUID = Annotated[UUID | None, BeforeValidator(_empty_uuid_to_none)]
OptionalText = Annotated[Text | None, BeforeValidator(_empty_text_to_none)]
ExplanationText = Annotated[Text | None, BeforeValidator(_explanation_text)]
OptionalQuantityUnit = Annotated[
    QuantityUnit | None, BeforeValidator(_empty_uuid_to_none)
]
OptionalTarget = Annotated[
    Literal["REQUIREMENT", "GOAL", "RESOURCE"] | None,
    BeforeValidator(_empty_uuid_to_none),
]


class RequirementContractError(ValueError):
    """Static, model-safe explanation of a malformed requirement item (no user text)."""


class RequirementInput(Contract):
    subject: Subject = Field(
        description="SETUP (budget/objective), WORKLOAD (use_case), component, or accessory.",
    )
    predicate: str = Field(
        pattern=r"^[a-z][a-z0-9_]{0,63}$",
        description=(
            "Valid predicates by subject: "
            f"SETUP=[{', '.join(SUBJECT_PREDICATE_REGISTRY['SETUP'])}]; "
            f"WORKLOAD=[{', '.join(SUBJECT_PREDICATE_REGISTRY['WORKLOAD'])}]; "
            f"Accessory=[{', '.join(SUBJECT_PREDICATE_REGISTRY['ACCESSORY'])}]; "
            f"Component=[{', '.join(SUBJECT_PREDICATE_REGISTRY['COMPONENT'])}]."
        ),
    )
    value: StrictInt | str | None = None
    unit: OptionalQuantityUnit = None
    quote: Text = Field(
        description="Verbatim span from the latest user message (never from saved_build)."
    )
    target: OptionalTarget = None
    operation: Literal["SET", "CLEAR"] = "SET"
    target_id: OptionalUUID = Field(
        default=None,
        description="Existing requirement ID from context when updating or clearing.",
    )
    operator: Literal["EQ", "GTE", "LTE", "NEQ"] = Field(
        default="EQ",
        description="EQ, GTE, LTE, or NEQ (exclude/swap).",
    )
    strength: Literal["HARD", "SOFT"] = "HARD"

    def quoted(self) -> QuotedDraftItem:
        value = self.value
        unit = self.unit
        # Provider tool schemas may encode the numeric branch of a union as text
        # (e.g. "650" with unit="W", or compact "650W" / "32GB" on quantity predicates).
        if unit is not None and isinstance(value, str):
            stripped = value.strip()
            if re.fullmatch(r"[0-9]+", stripped):
                value = int(stripped)
            elif match := re.fullmatch(
                rf"([0-9]+)\s*{re.escape(unit)}", stripped, re.IGNORECASE
            ):
                value = int(match.group(1))
        elif (
            unit is None
            and isinstance(value, str)
            and self.predicate in _QUANTITY_PREDICATES
        ):
            if match := _COMPACT_QUANTITY_RE.fullmatch(value.strip()):
                value = int(match.group(1))
                unit = _COMPACT_UNIT_MAP[match.group(2).casefold()]
        if value is None and unit is not None:
            unit = None
        if (
            unit is not None
            and not isinstance(value, int)
            and self.predicate in _TEXT_ONLY_PREDICATES
        ):
            # Some providers fill the optional unit on text values (use_case + FPS). These
            # predicates never hold a quantity, so a unit carries no meaning: drop it, keep the value.
            unit = None
        if unit is not None and not isinstance(value, int):
            raise RequirementContractError(
                "Only a numeric quantity can have a unit; omit unit for text values."
            )
        projected = (
            {"kind": "QUANTITY", "amount": value, "unit": unit}
            if unit is not None
            else {"kind": "UNRESOLVED_QUANTITY", "amount": value}
            if isinstance(value, int)
            else {"kind": "TEXT", "text": value}
            if value is not None
            else None
        )
        if (
            self.subject == "SETUP"
            and self.predicate in (
                *SUBJECT_PREDICATE_REGISTRY["WORKLOAD"],
                *SUBJECT_PREDICATE_REGISTRY["COMPONENT"],
            )
            and self.predicate not in SUBJECT_PREDICATE_REGISTRY["SETUP"]
        ):
            hint = (
                ' Use subject="WORKLOAD" for predicate="use_case".'
                if self.predicate == "use_case"
                else ""
            )
            raise RequirementContractError(
                f"Invalid subject/predicate pair SETUP.{self.predicate}; "
                f"SETUP accepts [{', '.join(SUBJECT_PREDICATE_REGISTRY['SETUP'])}].{hint}"
            )
        if (
            self.subject == "WORKLOAD"
            and self.predicate in (
                *SUBJECT_PREDICATE_REGISTRY["SETUP"],
                *SUBJECT_PREDICATE_REGISTRY["COMPONENT"],
            )
            and self.predicate not in SUBJECT_PREDICATE_REGISTRY["WORKLOAD"]
        ):
            hint = (
                ' Use subject="SETUP" for budget/accessory_budget.'
                if self.predicate in ("budget", "accessory_budget")
                else ""
            )
            raise RequirementContractError(
                f"Invalid subject/predicate pair WORKLOAD.{self.predicate}; "
                f"WORKLOAD accepts [{', '.join(SUBJECT_PREDICATE_REGISTRY['WORKLOAD'])}].{hint}"
            )
        operator = (
            "LTE"
            if "operator" not in self.model_fields_set
            and self.subject == "SETUP"
            and self.predicate in ("budget", "accessory_budget")
            else self.operator
        )
        target: Literal["REQUIREMENT", "GOAL", "RESOURCE"] = (
            self.target
            if self.target is not None
            else ("GOAL" if self.predicate in _GOAL_PREDICATES else "REQUIREMENT")
        )
        return QuotedDraftItem.model_validate(
            self.model_dump(exclude={"value", "unit"})
            | {"operator": operator, "target": target, "value": projected}
        )

    @classmethod
    def from_quoted(cls, item: QuotedDraftItem) -> "RequirementInput":
        value = item.value
        return cls.model_validate(
            item.model_dump(exclude={"value"})
            | {
                "value": value.text
                if isinstance(value, TextValue)
                else value.amount
                if value
                else None,
                "unit": value.unit if isinstance(value, QuantityValue) else None,
            }
        )


class RequirementProposalInput(Contract):
    items: list[RequirementInput] = Field(min_length=1, max_length=100)
    source_text: OptionalText = Field(default=None, max_length=4000)
    continuation_task_id: OptionalUUID = Field(
        default=None,
        description="pending.task_message_id if continuing pending PC build.",
    )

    def quoted(self) -> QuotedRequirementDraft:
        return QuotedRequirementDraft(items=[item.quoted() for item in self.items])


class EvidenceResultInput(Contract):
    explanation: ExplanationText = Field(
        default=None,
        max_length=4000,
        description=(
            "REQUIRED user-facing consultation answer in clean Markdown in the user's language: "
            "directly answer the question, explain why each recommended product or build fits, "
            "highlight verified strengths/tradeoffs, and suggest clear next steps. Mention products "
            "naturally by exact catalog name (the UI renders verified product cards, prices, and build "
            "tables automatically—do not dump a bare price list, emit HTML tags, write raw internal "
            "field names like refresh_hz/in_stock, speculate unverified features from price, compare "
            "incompatible units like hours vs mAh, or include raw URLs)."
        ),
    )
    specs: CatalogFields = Field(
        default_factory=list,
        description=(
            "Optional technical specification keys to display for cited products "
            "(use N:key per product where N is 1-based in refs; use N: only when a "
            "user-requested spec is missing). Leave [] for recommendations, general "
            "consultations, or when only price/stock are needed."
        ),
    )
    refs: list[Text] = Field(
        default_factory=list,
        max_length=100,
        description=(
            "Selected evidence_ref strings for products/sources actually relevant to "
            "your answer (avoid citing unrelated search candidates; for web sources, "
            "pass passage refs like 'web:...#p1')."
        ),
    )
    build_ref: OptionalUUID = Field(
        default=None,
        description="UUID from build_result.build_ref when submitting a PC build.",
    )
    calls: list[Text] = Field(
        default_factory=list,
        max_length=20,
        description="Optional supporting tool_call_id values (not tool names).",
    )
    task_index: StrictInt | None = Field(default=0, ge=0, lt=8)
    text: OptionalText = Field(default=None, max_length=8000)
    explanation_refs: list[Text] | None = Field(default=None, max_length=100)


class ResultInput(EvidenceResultInput):
    quotes: list[WebExcerpt] = Field(
        default_factory=list,
        max_length=8,
        description="Optional verbatim substrings; prefer passing 'web:...#p1' passage refs in `refs` instead.",
    )
    review: ProductReview | None = None

    def selection(self) -> ResultSelection:
        return ResultSelection(
            specs=self.specs,
            text=self.text or self.explanation or "Submitted",
            evidence_refs=self.refs,
            build_ref=self.build_ref,
            supporting_tool_call_ids=self.calls,
            task_index=self.task_index,
            web_excerpts=self.quotes,
            explanation=self.explanation,
            explanation_evidence_refs=self.explanation_refs,
            review=self.review,
        )

    @classmethod
    def from_selection(cls, selected: ResultSelection) -> "ResultInput":
        return cls(
            specs=selected.specs,
            text=selected.text,
            refs=selected.evidence_refs,
            build_ref=selected.build_ref,
            calls=selected.supporting_tool_call_ids,
            task_index=selected.task_index,
            quotes=selected.web_excerpts,
            explanation=selected.explanation,
            explanation_refs=selected.explanation_evidence_refs,
            review=selected.review,
        )


class ResultSubmissionInput(Contract):
    results: list[ResultInput] = Field(min_length=1, max_length=8)

    def submission(self) -> SubmitResults:
        auto_index = len(self.results) > 1 and all(
            "task_index" not in item.model_fields_set for item in self.results
        )
        return SubmitResults(
            results=[
                item.selection().model_copy(update={"task_index": idx})
                if auto_index
                else item.selection()
                for idx, item in enumerate(self.results)
            ]
        )


class EvidenceSubmissionInput(Contract):
    """Catalog/build submissions need no web quotation fields."""

    results: list[EvidenceResultInput] = Field(min_length=1, max_length=8)
