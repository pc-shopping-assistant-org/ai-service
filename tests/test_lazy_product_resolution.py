"""Phase 6E: eager product resolution must not decide a COMPARE on its own.

The eager catalog lookup (`resolve`) is a literal substring match. It both over-matches
("Ryzen 5 7600X" also finds the 7600X3D) and under-matches ("RX 7600 Challenger" is not a
substring of "Radeon RX 7600 Challenger"). A miss must not block ReAct from collecting valid
evidence, and only a product that truly cannot be determined may end as a clarification.
"""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from agent_task_proposals import WithTaskProposals
from test_flexible_graph import ReadModel
from test_flexible_publication import base_snapshot
from test_react_graph import Budget
from test_react_tools import context

from ai_service.application.ports.stateful_conversation import (
    AcceptedConversationSnapshot,
)
from ai_service.capabilities.assistant.react.actions import FlexibleDecision
from ai_service.capabilities.assistant.react.contracts import ProductEvidence
from ai_service.capabilities.assistant.react.snapshot_publication import (
    FlexiblePublicationInput,
)
from ai_service.capabilities.assistant.react.task_resolution import resolve_tasks
from ai_service.capabilities.assistant.react.tools import ToolDispatcher
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.capabilities.assistant.requirements.tasks import (
    TaskDraft,
    TaskDraftBatch,
)
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.infrastructure.graph.flexible import build_flexible_graph

MESSAGE = "So sánh ASRock RX 7600 Challenger với Colorful RTX 5060 Gaming DUO"
FIRST, SECOND = "ASRock RX 7600 Challenger", "Colorful RTX 5060 Gaming DUO"


def product(name, **specs):
    return ProductEvidence(
        product_id=uuid4(),
        name=name,
        price_vnd=7_990_000,
        specifications={"vram_gb": 8, **specs},
        evidence_ref=f"catalog:{uuid4()}",
        retrieved_at=datetime.now(UTC),
    )


def compare(message=MESSAGE, quotes=(FIRST, SECOND)):
    subjects = []
    for quote in quotes:
        start = message.index(quote)
        subjects.append({"start": start, "end": start + len(quote), "quote": quote})
    return TaskDraft(
        kind="COMPARE",
        start=0,
        end=len(message),
        quote=message,
        subjects=subjects,
    )


class Store:
    """Eager `resolve` is the literal substring match of production; tools search by name."""

    def __init__(self, products, eager=None):
        self.products = products
        self.eager = eager
        self.resolve_calls = self.search_calls = self.get_calls = 0

    async def resolve(self, mention):
        self.resolve_calls += 1
        if self.eager is not None:
            return self.eager.get(mention, [])
        needle = mention.casefold()
        return [p for p in self.products if needle in p.name.casefold()]

    async def search(self, query, limit):
        self.search_calls += 1
        return self.products[:limit]

    async def get(self, product_id):
        self.get_calls += 1
        return next((p for p in self.products if p.product_id == product_id), None)


class Extractor:
    def __init__(self, task):
        self.task = task

    async def extract_tasks(self, message):
        return TaskDraftBatch(tasks=[self.task])


class CompareThenAnswer(ReadModel):
    """Reads with compare_products(queries), then submits whatever the ledger proved."""

    def __init__(self, then=None, call=None):
        super().__init__()
        self.feedback = []
        self.then = then
        self.call = call or {
            "name": "compare_products",
            "arguments": {"queries": [FIRST, SECOND]},
        }

    async def decide(self, message, transcript, allowed, repair, context=None):
        if repair is not None:
            self.feedback.append(repair)
            if self.then is not None:
                return self.then
        if not transcript:
            return FlexibleDecision(
                action={
                    "kind": "CALL_TOOL",
                    "call": {"call_id": "compare-1", **self.call},
                }
            )
        refs = transcript[-1].result.evidence_refs
        if not refs:
            return FlexibleDecision(
                action={"kind": "FINAL_ANSWER", "answer": {"text": "untrusted prose"}}
            )
        return FlexibleDecision(
            action={
                "kind": "FINAL_ANSWER",
                "answer": {
                    "text": "untrusted prose",
                    "evidence_refs": refs,
                    "explanation": {
                        "text": "So sánh giá và cấu hình giữa hai sản phẩm đã chọn.",
                        "evidence_refs": refs,
                    },
                },
            }
        )


def run(model, store, task=None):
    task = task or compare()
    ctx = context()
    graph = build_flexible_graph(
        WithTaskProposals(model, Extractor(task)),
        ToolDispatcher(store, PCBuildApplicationService()),
        ctx,
        [],
        Budget(),
        conversation_revision=0,
        task_catalog=store,
        publication=FlexiblePublicationInput(
            accepted=base_snapshot(ctx),
            task_message_id=uuid4(),
            task_message=task.quote,
            request_message=task.quote,
        ),
    )
    return graph.ainvoke({"message": task.quote})


async def finish(model, store, task=None):
    state = await run(model, store, task)
    return state, AcceptedConversationSnapshot.model_validate(
        state["accepted_snapshot"]
    )


def catalog_for_510():
    return [
        product("Card màn hình ASRock Radeon RX 7600 Challenger 8GB GDDR6 OC"),
        product("Card Màn Hình Colorful GeForce RTX 5060 Gaming DUO 8GB-V"),
        product("Card màn hình Colorful GeForce RTX 5060 NB DUO 8GB-V"),
    ]


@pytest.mark.asyncio
async def test_eager_miss_does_not_block_a_valid_comparison_read_by_react():
    """S3-510: both names are real products; the substring lookup finds neither."""
    store = Store(catalog_for_510())
    assert not await store.resolve(FIRST) and not await store.resolve(SECOND)
    store.resolve_calls = 0
    state, snapshot = await finish(CompareThenAnswer(), store)
    assert snapshot.flexible.status == "COMPLETED"
    assert snapshot.flexible.answer
    outcome = snapshot.flexible.task_outcomes[0]
    assert outcome.task.kind == "COMPARE"
    assert set(outcome.task.product_ids) == {
        store.products[0].product_id,
        store.products[1].product_id,
    }
    # The lazy path reuses the ledger: eager lookup once per subject, no extra reads.
    assert store.resolve_calls == 2
    assert not state["task_resolution"]["pending"]


@pytest.mark.asyncio
async def test_wrongly_picked_variant_does_not_settle_a_named_product():
    """The tool picked the first same-model variant; "Gaming DUO" is not "NB DUO"."""
    store = Store(
        [catalog_for_510()[0], catalog_for_510()[2]],
    )
    model = CompareThenAnswer(
        then=FlexibleDecision(
            action={
                "kind": "ASK_CLARIFICATION",
                "question": "Which products?",
                "missing_fields": ["NOT_FOUND"],
            }
        )
    )
    _, snapshot = await finish(model, store)
    assert snapshot.flexible.status == "WAITING_INPUT"
    assert snapshot.flexible.answer is None
    assert model.feedback and model.feedback[0].code == "TASK_INCOMPLETE"


@pytest.mark.asyncio
async def test_task_incomplete_feedback_names_the_open_subject():
    store = Store([catalog_for_510()[0]])
    model = CompareThenAnswer(
        call={"name": "search_catalog", "arguments": {"query": FIRST}},
        then=FlexibleDecision(
            action={
                "kind": "ASK_CLARIFICATION",
                "question": "Which products?",
                "missing_fields": ["NOT_FOUND"],
            }
        )
    )
    await finish(model, store)
    fields = model.feedback[0].missing_fields
    assert any(SECOND in field and "NOT_FOUND" in field for field in fields)
    assert not any(FIRST in field for field in fields)


@pytest.mark.asyncio
async def test_genuinely_ambiguous_variants_end_as_clarification_with_candidates():
    """Tray and boxed share one model: no read of one of them can pick for the user."""
    tray = product("CPU Intel Core i5-12400F TRAY NEW")
    boxed = product("CPU Intel Core i5-12400F Box")
    ryzen = product("CPU AMD Ryzen 5 7600X")
    quotes = ("Core i5-12400F", "Ryzen 5 7600X")
    message = "So sánh Core i5-12400F với Ryzen 5 7600X"
    task = compare(message, quotes)
    store = Store([tray, boxed, ryzen])

    class Model(CompareThenAnswer):
        async def decide(self, message, transcript, allowed, repair, context=None):
            if not transcript and repair is None:
                return FlexibleDecision(
                    action={
                        "kind": "CALL_TOOL",
                        "call": {
                            "call_id": "compare-1",
                            "name": "compare_products",
                            "arguments": {"queries": list(quotes)},
                        },
                    }
                )
            if repair is None:
                return await super().decide(message, transcript, allowed, repair, context)
            self.feedback.append(repair)
            return FlexibleDecision(
                action={
                    "kind": "ASK_CLARIFICATION",
                    "question": "Which?",
                    "missing_fields": ["AMBIGUOUS"],
                }
            )

    model = Model()
    _, snapshot = await finish(model, store, task)
    assert snapshot.flexible.status == "WAITING_INPUT"
    assert snapshot.flexible.answer is None
    assert [i.reason for i in snapshot.flexible.pending_task_resolution.resolution.pending] == [
        "AMBIGUOUS"
    ]
    hints = " ".join(model.feedback[0].missing_fields)
    assert "Core i5-12400F" in hints and "TRAY" in hints and "Box" in hints
    assert "Ryzen" not in hints


@pytest.mark.asyncio
async def test_unique_exact_match_is_unchanged_and_reads_nothing_extra():
    store = Store(catalog_for_510())
    task = compare(
        "So sánh ASRock Radeon RX 7600 Challenger 8GB GDDR6 OC với Colorful GeForce "
        "RTX 5060 Gaming DUO 8GB-V",
        (
            "ASRock Radeon RX 7600 Challenger 8GB GDDR6 OC",
            "Colorful GeForce RTX 5060 Gaming DUO 8GB-V",
        ),
    )
    result = await resolve_tasks(
        [task], task.quote, CanonicalRequirementState(), store
    )
    assert not result.pending
    assert result.requirements[0].product_ids == [
        store.products[0].product_id,
        store.products[1].product_id,
    ]
    assert store.search_calls == store.get_calls == 0


@pytest.mark.asyncio
async def test_substring_over_match_is_narrowed_by_the_model_identity():
    """S3-509: "Ryzen 5 7600X" is a substring of the 7600X3D, which is another model."""
    x = product("CPU AMD Ryzen 5 7600X 4.7GHz")
    x3d = product("CPU AMD Ryzen 5 7600X3D 4.1GHz")
    task = compare(
        "So sánh Ryzen 5 7600X với Ryzen 7 7800X3D", ("Ryzen 5 7600X", "Ryzen 7 7800X3D")
    )
    other = product("CPU AMD Ryzen 7 7800X3D")
    store = Store([x, x3d, other])
    result = await resolve_tasks(
        [task], task.quote, CanonicalRequirementState(), store
    )
    assert not result.pending
    assert result.requirements[0].product_ids == [x.product_id, other.product_id]


@pytest.mark.asyncio
async def test_same_model_variants_stay_ambiguous_after_narrowing():
    tray, boxed = product("CPU Intel Core i5-12400F TRAY"), product("CPU Intel Core i5-12400F Box")
    task = compare("So sánh Core i5-12400F với RTX 4070", ("Core i5-12400F", "RTX 4070"))
    gpu = product("Card đồ họa MSI RTX 4070")
    result = await resolve_tasks(
        [task], task.quote, CanonicalRequirementState(), Store([tray, boxed, gpu])
    )
    assert result.requirements == []
    assert [(p.reason, len(p.candidates)) for p in result.pending] == [("AMBIGUOUS", 2)]


@pytest.mark.asyncio
async def test_a_subject_without_a_model_identity_is_never_narrowed():
    a, b = product("Chuột Logitech G102 đen"), product("Chuột Logitech G102 trắng")
    task = compare("So sánh chuột Logitech G102 với RTX 4070", ("chuột Logitech G102", "RTX 4070"))
    gpu = product("Card đồ họa MSI RTX 4070")
    result = await resolve_tasks(
        [task], task.quote, CanonicalRequirementState(), Store([a, b, gpu])
    )
    assert [(p.reason, len(p.candidates)) for p in result.pending] == [("AMBIGUOUS", 2)]
