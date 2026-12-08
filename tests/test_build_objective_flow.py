"""End-to-end tests for requested build objective across compiler, optimizer, policy, verifier, and projection."""

from uuid import uuid4

from test_requirement_pipeline import rows
from test_unranked_builds import without_scores

from ai_service.capabilities.assistant.react.contracts import BuildResult
from ai_service.capabilities.assistant.requirements.build import (
    grounded_summary,
    optimize_requirements,
    verify_receipt,
)
from ai_service.capabilities.assistant.requirements.compiler import compile_requirements
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
    Evidence,
    QuantityValue,
    Requirement,
    TextValue,
)
from ai_service.capabilities.assistant.requirements.diagnostics import (
    CompilationReason,
    CompilationStatus,
)
from ai_service.capabilities.assistant.requirements.verifier import verify_satisfaction
from ai_service.capabilities.pc_builder.application.recommendation_policy import (
    RecommendationReason,
    choose_recommended_build,
)
from ai_service.capabilities.pc_builder.application.service import (
    BuildApplicationResult,
    PCBuildApplicationService,
)
from ai_service.capabilities.pc_builder.schemas import (
    BuildObjective,
    OptimizationResult,
    RankingStatus,
    UseCaseProfile,
)
from ai_service.infrastructure.providers.tool_projection import project_build_result


def _evidence(quote: str) -> Evidence:
    return Evidence(message_id=uuid4(), start=0, end=max(1, len(quote)), quote=quote)


def _goal(
    subject: str,
    predicate: str,
    value: QuantityValue | TextValue,
    *,
    operator: str = "EQ",
    strength: str = "HARD",
    quote: str = "req",
) -> Requirement:
    return Requirement(
        id=uuid4(),
        subject=subject,
        predicate=predicate,
        operator=operator,
        value=value,
        strength=strength,
        evidence=_evidence(quote),
    )


def _state_with_objective(
    objective_value: str,
    *,
    budget: int = 35_000_000,
    strength: str = "HARD",
) -> CanonicalRequirementState:
    g_budget = _goal(
        "SETUP",
        "budget",
        QuantityValue(amount=budget, unit="VND"),
        operator="LTE",
        quote="35 triệu",
    )
    g_uc = _goal(
        "WORKLOAD",
        "use_case",
        TextValue(text=UseCaseProfile.GAMING_1440P.value),
        quote="gaming 1440p",
    )
    g_obj = _goal(
        "SETUP",
        "objective",
        TextValue(text=objective_value),
        strength=strength,
        quote=objective_value,
    )
    return CanonicalRequirementState(
        goals={g_budget.id: g_budget, g_uc.id: g_uc, g_obj.id: g_obj}
    )


def test_compiler_rejects_unknown_and_conflicting_objectives(realistic_catalog):
    catalog = rows(realistic_catalog)
    unknown_state = _state_with_objective("ULTRA_MAX")
    compiled_unknown = compile_requirements(unknown_state, catalog)
    assert not compiled_unknown.ready
    assert any(
        m.status == CompilationStatus.UNSUPPORTED
        and m.reason == CompilationReason.UNKNOWN_OBJECTIVE
        for m in compiled_unknown.mapping
    )

    state = _state_with_objective("PERFORMANCE")
    g_conflict = _goal(
        "WORKLOAD",
        "objective",
        TextValue(text="UPGRADE_FRIENDLY"),
        quote="dễ nâng cấp",
    )
    state.goals[g_conflict.id] = g_conflict
    compiled_conflict = compile_requirements(state, catalog)
    assert not compiled_conflict.ready
    assert any(
        m.status == CompilationStatus.CONFLICT
        and m.reason == CompilationReason.CONFLICTING_OBJECTIVE
        for m in compiled_conflict.mapping
    )


def test_ranked_build_honors_requested_objective_end_to_end(realistic_catalog):
    catalog = rows(realistic_catalog)
    state = _state_with_objective("PERFORMANCE")
    receipt = optimize_requirements(state, catalog, PCBuildApplicationService())
    assert receipt.outcome == "BUILT"
    assert receipt.build is not None
    assert receipt.build.ranking_status == RankingStatus.RANKED
    assert receipt.build.objective == BuildObjective.PERFORMANCE
    assert receipt.recommendation_reason == RecommendationReason.USER_SELECTED

    report = verify_receipt(state, receipt, catalog)
    assert report is not None and report.hard_satisfied
    assert all(item.satisfied for item in report.results)
    summary = grounded_summary(receipt, report)
    assert "Chưa đủ dữ liệu để xếp hạng" not in summary


def test_ranked_fallback_when_requested_objective_cannot_be_ranked_discloses_and_shows_build(
    realistic_catalog,
):
    """Acceptance test: valid ranked build exists under another objective -> return it with explicit disclosure."""
    catalog = rows(realistic_catalog)
    state = _state_with_objective("PERFORMANCE", strength="HARD")
    compiled = compile_requirements(state, catalog)
    assert compiled.ready and compiled.optimizer_input is not None
    assert compiled.optimizer_input.requested_objective == BuildObjective.PERFORMANCE

    base_service = PCBuildApplicationService()
    full_result = base_service.build_pc(
        compiled.optimizer_input.constraints,
        compiled.optimizer_input.candidates,
        BuildObjective.BALANCED,
    )
    balanced_only = OptimizationResult(
        target_budget_vnd=full_result.optimization.target_budget_vnd,
        use_case=full_result.optimization.use_case,
        builds={
            BuildObjective.BALANCED: full_result.optimization.builds[
                BuildObjective.BALANCED
            ]
        },
        candidates_evaluated=full_result.optimization.candidates_evaluated,
        pruned_count=full_result.optimization.pruned_count,
        search_trace=full_result.optimization.search_trace,
    )

    class PartialRankedService(PCBuildApplicationService):
        def build_pc(self, constraints, candidates, requested_objective=None):
            rec = choose_recommended_build(balanced_only, requested_objective)
            return BuildApplicationResult(optimization=balanced_only, recommendation=rec)

    receipt = optimize_requirements(state, catalog, PartialRankedService())
    assert receipt.outcome == "BUILT"
    assert receipt.build is not None
    assert receipt.build.objective == BuildObjective.BALANCED
    assert (
        receipt.recommendation_reason
        == RecommendationReason.REQUESTED_OBJECTIVE_UNAVAILABLE
    )

    # Verifier marks objective honestly as OBJECTIVE_NOT_RANKED while allowing valid fallback build
    report = verify_receipt(state, receipt, catalog)
    assert report is not None and report.hard_satisfied
    obj_checks = [item for item in report.results if item.reason == "OBJECTIVE_NOT_RANKED"]
    assert len(obj_checks) == 1 and obj_checks[0].satisfied is False

    # Summary discloses clearly that PERFORMANCE could not be ranked and shows the BALANCED build
    summary = grounded_summary(receipt, report)
    assert "PERFORMANCE" in summary
    assert "BALANCED" in summary
    assert "**Tổng chi phí linh kiện:**" in summary

    # Projection informs the LLM of requested_objective + REQUESTED_OBJECTIVE_UNAVAILABLE
    projected = project_build_result(
        BuildResult(build_ref=uuid4(), receipt=receipt, satisfaction=report)
    )
    assert projected["requested_objective"] == "PERFORMANCE"
    assert projected["recommendation_reason"] == "REQUESTED_OBJECTIVE_UNAVAILABLE"
    assert projected["build"]["objective"] == "BALANCED"

    # Safety check: wrong objective WITHOUT REQUESTED_OBJECTIVE_UNAVAILABLE is still rejected!
    buggy_receipt = receipt.model_copy(
        update={"recommendation_reason": RecommendationReason.PROFILE_DEFAULT}
    )
    assert buggy_receipt.build is not None and buggy_receipt.observed_use_case is not None
    buggy_report = verify_satisfaction(
        state,
        buggy_receipt.compilation,
        buggy_receipt.build,
        catalog,
        observed_use_case=buggy_receipt.observed_use_case,
        recommendation_reason=buggy_receipt.recommendation_reason,
    )
    assert not buggy_report.hard_satisfied


def test_unranked_build_with_requested_objective_preserves_unranked_status_and_discloses(
    realistic_catalog,
):
    catalog = rows(without_scores(realistic_catalog))
    state = _state_with_objective("UPGRADE_FRIENDLY", strength="SOFT")
    receipt = optimize_requirements(state, catalog, PCBuildApplicationService())
    assert receipt.outcome == "BUILT"
    assert receipt.build is not None
    assert receipt.build.ranking_status == RankingStatus.UNRANKED
    assert receipt.build.objective is None
    assert receipt.recommendation_reason == RecommendationReason.FEASIBLE_UNRANKED

    report = verify_receipt(state, receipt, catalog)
    assert report is not None and report.hard_satisfied
    summary = grounded_summary(receipt, report)
    assert "UPGRADE_FRIENDLY" in summary
    assert "chưa đủ dữ liệu" in summary.lower()
    assert "Ưu tiên chưa đáp ứng" not in summary

    projected = project_build_result(
        BuildResult(build_ref=uuid4(), receipt=receipt, satisfaction=report)
    )
    assert projected["requested_objective"] == "UPGRADE_FRIENDLY"
    assert projected["recommendation_reason"] == "FEASIBLE_WITHOUT_RANKING"
    assert projected["build"]["ranking_status"] == "UNRANKED"
