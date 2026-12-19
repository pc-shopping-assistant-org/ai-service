"""Phase 6E: a comparison named in words registers its mentions, not product ids.

The catalog lookup (`resolve`) is a literal substring match: it over-matches ("U2424H" is
inside "U2424HE") and under-matches ("RX 7600 Challenger" is not inside "Radeon RX 7600
Challenger"). It must not gate the agent. It is consulted only when the agent asks the user
to choose, and the answer is checked against the mentions by what the agent really read.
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
from ai_service.capabilities.assistant.react.contracts import (
    CompletionRequirement,
    ProductEvidence,
)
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
from ai_service.capabilities.assistant.stateful_contracts import TaskProductSelectionV1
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
async def test_textual_comparison_registers_mentions_without_any_catalog_lookup():
    store = Store(catalog_for_510())
    result = await resolve_tasks(
        [compare()], MESSAGE, CanonicalRequirementState(), store, defer=True
    )
    assert not result.pending and not result.bindings
    assert result.requirements[0].kind == "COMPARE"
    assert result.requirements[0].subjects == [FIRST, SECOND]
    assert result.requirements[0].product_ids == []
    assert store.resolve_calls == store.search_calls == store.get_calls == 0


@pytest.mark.asyncio
async def test_a_user_choice_or_edit_still_binds_through_the_lookup():
    store = Store(catalog_for_510())
    chosen = store.products[0]
    result = await resolve_tasks(
        [compare()],
        MESSAGE,
        CanonicalRequirementState(),
        Store([chosen, product("Card ASRock Radeon RX 7600 Challenger 8GB bản khác")], eager={
            FIRST: [chosen],
            SECOND: [store.products[1]],
        }),
        selections=[
            TaskProductSelectionV1(
                task_index=0, subject_index=0, product_id=chosen.product_id
            )
        ],
        defer=True,
    )
    assert result.requirements[0].product_ids == [
        chosen.product_id,
        store.products[1].product_id,
    ]
    assert not result.requirements[0].subjects


def test_a_requirement_names_products_or_mentions_never_both():
    with pytest.raises(ValueError, match="2..5"):
        CompletionRequirement(kind="COMPARE", subjects=["one"])
    with pytest.raises(ValueError, match="subjects"):
        CompletionRequirement(
            kind="COMPARE", subjects=["a", "b"], product_ids=[uuid4(), uuid4()]
        )
    with pytest.raises(ValueError, match="subjects"):
        CompletionRequirement(kind="ANSWER", subjects=["a", "b"])


@pytest.mark.asyncio
async def test_substring_miss_does_not_block_a_comparison_the_agent_read():
    """S3-510: both names are real products; the substring lookup finds neither."""
    store = Store(catalog_for_510())
    assert not await store.resolve(FIRST) and not await store.resolve(SECOND)
    store.resolve_calls = 0
    state, snapshot = await finish(CompareThenAnswer(), store)
    assert snapshot.flexible.status == "COMPLETED"
    outcome = snapshot.flexible.task_outcomes[0]
    assert outcome.task.kind == "COMPARE" and outcome.task.subjects == [FIRST, SECOND]
    # The lookup never ran: the agent's own reads were the only catalog I/O.
    assert store.resolve_calls == 0
    assert not state["task_resolution"]["pending"]


@pytest.mark.asyncio
async def test_substring_over_match_does_not_block_either():
    """S3-509: "Ryzen 5 7600X" is a substring of the 7600X3D; the agent reads the 7600X."""
    x, x3d = product("CPU AMD Ryzen 5 7600X"), product("CPU AMD Ryzen 5 7600X3D")
    rtx = product("Card MSI GeForce RTX 4070")
    quotes = ("Ryzen 5 7600X", "RTX 4070")
    message = "So sánh Ryzen 5 7600X với RTX 4070"
    store = Store([x, x3d, rtx])
    model = CompareThenAnswer(
        call={"name": "compare_products", "arguments": {"queries": list(quotes)}}
    )
    _, snapshot = await finish(model, store, compare(message, quotes))
    assert snapshot.flexible.status == "COMPLETED"
    assert store.resolve_calls == 0


@pytest.mark.asyncio
async def test_a_mention_with_a_model_number_needs_a_product_that_carries_it():
    """compare_products found an RTX 4060 for both mentions' worth of reads: 4070 is open."""
    rtx4060, rtx4090 = product("Card ASUS RTX 4060"), product("Card MSI RTX 4090")
    message = "So sánh RTX 4060 với RTX 4070"
    quotes = ("RTX 4060", "RTX 4070")
    store = Store([rtx4060, rtx4090])
    model = CompareThenAnswer(
        call={"name": "search_catalog", "arguments": {"query": "RTX"}},
        then=FlexibleDecision(
            action={
                "kind": "ASK_CLARIFICATION",
                "question": "Which products?",
                "missing_fields": ["NOT_FOUND"],
            }
        ),
    )
    _, snapshot = await finish(model, store, compare(message, quotes))
    assert model.feedback[0].code == "TASK_INCOMPLETE"
    assert model.feedback[0].missing_fields == ["NOT_COVERED: RTX 4070"]
    assert snapshot.flexible.status == "WAITING_INPUT"


@pytest.mark.asyncio
async def test_two_mentions_cannot_be_stood_on_by_one_product():
    one = product("Card ASUS RTX 4060")
    message = "So sánh RTX 4060 với Card ASUS"
    quotes = ("RTX 4060", "Card ASUS")
    store = Store([one, product("Card MSI RTX 4090")])
    model = CompareThenAnswer(
        call={"name": "get_product_details", "arguments": {"product_id": str(one.product_id)}},
        then=FlexibleDecision(
            action={
                "kind": "ASK_CLARIFICATION",
                "question": "Which?",
                "missing_fields": ["NOT_FOUND"],
            }
        ),
    )
    await finish(model, store, compare(message, quotes))
    assert model.feedback[0].code == "TASK_INCOMPLETE"
    assert any("NOT_COVERED" in field for field in model.feedback[0].missing_fields)


@pytest.mark.asyncio
async def test_asking_looks_the_mentions_up_once_and_offers_the_real_candidates():
    """Only when the agent needs the user to choose is the lookup consulted."""
    tray, boxed = product("CPU Intel Core i5-12400F TRAY"), product("CPU Intel Core i5-12400F Box")
    ryzen = product("CPU AMD Ryzen 5 7600X")
    quotes = ("Core i5-12400F", "Ryzen 5 7600X")
    message = "So sánh Core i5-12400F với Ryzen 5 7600X"
    store = Store([tray, boxed, ryzen])

    class Asks(CompareThenAnswer):
        async def decide(self, message, transcript, allowed, repair, context=None):
            return FlexibleDecision(
                action={
                    "kind": "ASK_CLARIFICATION",
                    "question": "Which?",
                    "missing_fields": ["AMBIGUOUS"],
                }
            )

    _, snapshot = await finish(Asks(), store, compare(message, quotes))
    assert snapshot.flexible.status == "WAITING_INPUT"
    pending = snapshot.flexible.pending_task_resolution.resolution.pending
    assert [(p.reason, len(p.candidates)) for p in pending] == [("AMBIGUOUS", 2)]
    assert store.resolve_calls == 2


@pytest.mark.asyncio
async def test_asking_about_products_that_resolve_uniquely_is_refused():
    a, b = product("Card ASUS RTX 4060"), product("Card MSI RTX 4070")
    quotes = ("RTX 4060", "RTX 4070")
    message = "So sánh RTX 4060 với RTX 4070"
    store = Store([a, b])
    asked = []

    class AsksThenReads(CompareThenAnswer):
        reading = False

        async def decide(self, message, transcript, allowed, repair, context=None):
            if repair is not None:
                asked.append(repair)
                self.reading = True
            if self.reading:
                return await super().decide(message, transcript, allowed, None, context)
            return FlexibleDecision(
                action={
                    "kind": "ASK_CLARIFICATION",
                    "question": "Which?",
                    "missing_fields": ["AMBIGUOUS"],
                }
            )

    model = AsksThenReads(
        call={"name": "compare_products", "arguments": {"queries": list(quotes)}}
    )
    _, snapshot = await finish(model, store, compare(message, quotes))
    assert asked and asked[0].code == "TASK_INCOMPLETE"
    assert snapshot.flexible.status == "COMPLETED"
    outcome = snapshot.flexible.task_outcomes[0]
    assert set(outcome.task.product_ids) == {a.product_id, b.product_id}
