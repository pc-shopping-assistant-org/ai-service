"""Application policy selecting a ranked recommendation or an unranked feasible build.

Pure application logic, versioned and isolated from the core combinatorial optimizer.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ai_service.capabilities.pc_builder.schemas import (
    BuildObjective,
    OptimizationResult,
    SelectedBuild,
)

RECOMMENDATION_POLICY_VERSION = "v2"


class RecommendationPolicyError(RuntimeError):
    """Raised when policy evaluation fails due to missing or invalid policy configuration."""


class RecommendationReason(StrEnum):
    """Reason code explaining why a particular build was selected as the recommendation."""

    USER_SELECTED = "USER_SELECTED_OBJECTIVE"
    REQUESTED_OBJECTIVE_UNAVAILABLE = "REQUESTED_OBJECTIVE_UNAVAILABLE"
    PROFILE_DEFAULT = "PROFILE_DEFAULT_OBJECTIVE"
    DEFAULT_UNAVAILABLE = "DEFAULT_OBJECTIVE_UNAVAILABLE"
    FEASIBLE_UNRANKED = "FEASIBLE_WITHOUT_RANKING"


@dataclass(frozen=True, slots=True)
class RecommendationDecision:
    """The chosen recommendation decision with provenance and policy version."""

    objective: BuildObjective | None
    build: SelectedBuild
    reason_code: RecommendationReason
    policy_version: str


from ai_service.capabilities.pc_builder.profiles import DEFAULT_OBJECTIVE_BY_PROFILE

FALLBACK_OBJECTIVE_ORDER: tuple[BuildObjective, ...] = (
    BuildObjective.BALANCED,
    BuildObjective.PERFORMANCE,
    BuildObjective.UPGRADE_FRIENDLY,
)


def choose_recommended_build(
    result: OptimizationResult,
    requested_objective: BuildObjective | None = None,
) -> RecommendationDecision:
    """Choose a recommendation using policy v2, with an explicit unranked fallback.

    Rules:
    1. If only an unranked feasible result exists, return it without assigning an objective.
    2. If the user explicitly requested an objective, select it when available.
       If the requested objective could not be ranked but other ranked builds exist,
       fall back deterministically (profile default -> FALLBACK_OBJECTIVE_ORDER)
       and mark reason_code as REQUESTED_OBJECTIVE_UNAVAILABLE for explicit disclosure.
    3. Otherwise, look up the profile's configured default objective.
    4. If the default objective is not feasible in the result, fall back deterministically in order:
       FALLBACK_OBJECTIVE_ORDER (BALANCED -> PERFORMANCE -> UPGRADE_FRIENDLY).
    5. If no feasible builds exist at all, raise ValueError.
    """
    if not result.builds and result.feasible_build is not None:
        return RecommendationDecision(
            objective=None,
            build=result.feasible_build,
            reason_code=RecommendationReason.FEASIBLE_UNRANKED,
            policy_version=RECOMMENDATION_POLICY_VERSION,
        )
    if requested_objective is not None:
        build = result.builds.get(requested_objective)
        if build is not None:
            return RecommendationDecision(
                objective=requested_objective,
                build=build,
                reason_code=RecommendationReason.USER_SELECTED,
                policy_version=RECOMMENDATION_POLICY_VERSION,
            )
        default_objective = DEFAULT_OBJECTIVE_BY_PROFILE.get(result.use_case)
        fallback_order: list[BuildObjective] = []
        if default_objective is not None:
            fallback_order.append(default_objective)
        for candidate_objective in FALLBACK_OBJECTIVE_ORDER:
            if candidate_objective not in fallback_order:
                fallback_order.append(candidate_objective)
        for candidate_objective in fallback_order:
            candidate = result.builds.get(candidate_objective)
            if candidate is not None:
                return RecommendationDecision(
                    objective=candidate_objective,
                    build=candidate,
                    reason_code=RecommendationReason.REQUESTED_OBJECTIVE_UNAVAILABLE,
                    policy_version=RECOMMENDATION_POLICY_VERSION,
                )
        raise ValueError(
            f"No feasible build for requested objective '{requested_objective.value}'"
        )

    default_objective = DEFAULT_OBJECTIVE_BY_PROFILE.get(result.use_case)
    if default_objective is None:
        raise RecommendationPolicyError(
            f"No recommendation policy configured for use-case '{result.use_case.value}' "
            f"(policy={RECOMMENDATION_POLICY_VERSION})"
        )

    build = result.builds.get(default_objective)
    if build is not None:
        return RecommendationDecision(
            objective=default_objective,
            build=build,
            reason_code=RecommendationReason.PROFILE_DEFAULT,
            policy_version=RECOMMENDATION_POLICY_VERSION,
        )

    # Deterministic fallback order — never depends on dict iteration order
    for candidate_objective in FALLBACK_OBJECTIVE_ORDER:
        candidate = result.builds.get(candidate_objective)
        if candidate is not None:
            return RecommendationDecision(
                objective=candidate_objective,
                build=candidate,
                reason_code=RecommendationReason.DEFAULT_UNAVAILABLE,
                policy_version=RECOMMENDATION_POLICY_VERSION,
            )

    raise ValueError("Optimization result contains no feasible builds.")
