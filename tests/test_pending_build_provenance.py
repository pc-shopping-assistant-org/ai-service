"""A pending BUILD continues directly only if the runtime recorded that BUILD authority held.

The proof is a digest written by accepted_snapshot_for, bound to the pending task, the
conversation and the requirement revision. Legacy, altered or stale pendings fall back to
staging instead of regaining direct authority from wording or from continuation_task_id alone.
"""

from uuid import uuid4

from test_p0_continuation_and_multitask import (
    _pending_build_clarification_snapshot,
    context,
)

from ai_service.capabilities.assistant.react.action_policy import (
    RequestIntent,
    RouteClause,
    TurnRoute,
)
from ai_service.capabilities.assistant.react.published_state import (
    build_authority_digest,
)
from ai_service.capabilities.assistant.react.snapshot_publication import (
    FlexiblePublicationInput,
)
from ai_service.capabilities.assistant.react.turn_contracts import TurnRequestV2

REPLY = "Dưới 20 triệu"
# A pending reply only continues when the stored route says it answers the pending question.
CONTINUE = TurnRoute(
    clauses=[RouteClause(kind=RequestIntent.BUILD, quote=REPLY)],
    slots=[],
    sources=[],
    mutation_intent=True,
    requires_clarification=False,
    pending_relation="CONTINUE",
).model_dump(mode="json")


def binding(accepted, ctx):
    request = TurnRequestV2(
        conversation_id=ctx.conversation_id,
        request_id=uuid4(),
        expected_revision=1,
        message=REPLY,
    )
    return FlexiblePublicationInput.for_request(accepted, request, owner=ctx.account_id)


def test_runtime_stamped_pending_is_a_continuation_target():
    ctx = context()
    accepted, task_id = _pending_build_clarification_snapshot(ctx)
    assert binding(accepted, ctx).pending_build_continuation_task_id(route=CONTINUE) == task_id


def test_legacy_pending_without_provenance_is_never_continued_directly():
    ctx = context()
    accepted, _ = _pending_build_clarification_snapshot(ctx, provenance=False)
    bound = binding(accepted, ctx)
    assert accepted.flexible.build_authority is None
    assert bound.pending_build_continuation_task_id(route=CONTINUE) is None
    assert not bound.authorizes_build(
        admitted_continuation=True, resolution_reply=True, side_read=False, route=CONTINUE,
    )


def test_provenance_copied_to_another_task_message_or_revision_is_rejected():
    ctx = context()
    accepted, task_id = _pending_build_clarification_snapshot(ctx)
    pending = accepted.flexible
    other_message = pending.model_copy(update={"task_message": "Một yêu cầu khác"})
    stale_revision = pending.model_copy(
        update={
            "build_authority": build_authority_digest(
                pending.conversation_id,
                pending.task_message_id,
                pending.task_message,
                accepted.requirement_state.revision + 1,
            )
        }
    )
    other_task = pending.model_copy(update={"task_message_id": uuid4()})
    for forged in (other_message, stale_revision, other_task):
        altered = accepted.model_copy(update={"flexible": forged})
        assert binding(altered, ctx).pending_build_continuation_task_id(route=CONTINUE) is None
    assert task_id == pending.task_message_id


def test_absent_provenance_leaves_existing_snapshot_hashes_unchanged():
    ctx = context()
    accepted, _ = _pending_build_clarification_snapshot(ctx, provenance=False)
    assert "build_authority" not in accepted.flexible.model_dump(mode="json")
