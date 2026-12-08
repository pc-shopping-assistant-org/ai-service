"""Build application stages; no graph, provider, HTTP or publication side effects."""

from typing import Literal, Protocol
from uuid import UUID

from pydantic import Field

from ai_service.capabilities.assistant.conversation_core import Digest
from ai_service.capabilities.assistant.provenance import CatalogRowV1, canonical_hash
from ai_service.capabilities.assistant.public_contracts import PublicClarificationV1
from ai_service.capabilities.assistant.stateful_contracts import Contract
from ai_service.capabilities.pc_builder.application.recommendation_policy import (
    RecommendationReason,
)
from ai_service.capabilities.pc_builder.application.service import (
    PCBuildApplicationService,
)
from ai_service.capabilities.pc_builder.errors import (
    CaseSupportMetadataError,
    NoFeasibleBuildError,
)
from ai_service.capabilities.pc_builder.schemas import (
    OptimizerSearchTrace,
    RankingStatus,
    SelectedBuild,
    UseCaseProfile,
)

from .compiler import Compilation, compile_requirements
from .contracts import CanonicalRequirementState
from .diagnostics import CompilationStatus
from .resolver import ChoiceDraft, RequirementDraft
from .verifier import SatisfactionReport, verify_satisfaction


class RequirementExtractor(Protocol):
    async def extract(
        self, message: str, state: CanonicalRequirementState
    ) -> RequirementDraft: ...


class RequirementCatalog(Protocol):
    async def load(
        self, draft: RequirementDraft, state: CanonicalRequirementState
    ) -> list[CatalogRowV1]: ...


class ClarificationExtractor(Protocol):
    async def choose(
        self, message: str, options: PublicClarificationV1
    ) -> ChoiceDraft: ...


class BuildReceipt(Contract):
    compilation: Compilation
    outcome: Literal["BUILT", "INFEASIBLE", "CLARIFICATION", "UNSUPPORTED", "CONFLICT"]
    build: SelectedBuild | None = None
    observed_use_case: UseCaseProfile | None = None
    recommendation_reason: RecommendationReason | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    search_trace: OptimizerSearchTrace | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    search_policy_hash: Digest | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class BuildExplainer(Protocol):
    async def explain(self, receipt: BuildReceipt) -> str: ...


def optimize_requirements(
    state: CanonicalRequirementState,
    catalog: list[CatalogRowV1],
    service: PCBuildApplicationService,
    *,
    preferred_variant_ids: set[UUID] | None = None,
) -> BuildReceipt:
    compiled = compile_requirements(
        state, catalog, preferred_variant_ids=preferred_variant_ids
    )
    normalized = compiled.optimizer_input
    if not compiled.ready or normalized is None:
        statuses = {m.status for m in compiled.mapping}
        outcome: Literal["CLARIFICATION", "UNSUPPORTED", "CONFLICT"] = (
            "CONFLICT"
            if CompilationStatus.CONFLICT in statuses
            else "UNSUPPORTED"
            if CompilationStatus.UNSUPPORTED in statuses
            else "CLARIFICATION"
        )
        return BuildReceipt(compilation=compiled, outcome=outcome)
    policy_hash = canonical_hash(service.configuration_snapshot())
    try:
        result = service.build_pc(
            normalized.constraints,
            normalized.candidates,
            normalized.requested_objective,
        )
    except (NoFeasibleBuildError, CaseSupportMetadataError) as exc:
        return BuildReceipt(
            compilation=compiled,
            outcome="INFEASIBLE",
            observed_use_case=normalized.constraints.use_case.value,
            search_trace=exc.result.search_trace if exc.result is not None else None,
            search_policy_hash=policy_hash,
        )
    return BuildReceipt(
        compilation=compiled,
        outcome="BUILT",
        build=result.recommendation.build,
        observed_use_case=result.optimization.use_case,
        recommendation_reason=result.recommendation.reason_code,
        search_trace=result.optimization.search_trace,
        search_policy_hash=policy_hash,
    )


def verify_receipt(
    state: CanonicalRequirementState, receipt: BuildReceipt, catalog: list[CatalogRowV1]
) -> SatisfactionReport | None:
    if receipt.outcome != "BUILT":
        return None
    if receipt.build is None or receipt.observed_use_case is None:
        raise ValueError("Completed optimizer result is incomplete")
    report = verify_satisfaction(
        state,
        receipt.compilation,
        receipt.build,
        catalog,
        observed_use_case=receipt.observed_use_case,
        recommendation_reason=receipt.recommendation_reason,
    )
    if not report.hard_satisfied:
        raise ValueError("Optimizer output failed canonical requirement satisfaction")
    return report


def grounded_summary(
    receipt: BuildReceipt,
    report: SatisfactionReport | None,
    *,
    include_parts: bool = True,
) -> str:
    if receipt.outcome != "BUILT":
        reasons = sorted(
            {
                m.reason
                for m in receipt.compilation.mapping
                if m.status != CompilationStatus.APPLIED
            }
        )
        return f"{receipt.outcome}: " + (
            ", ".join(reasons) or "Không tìm được cấu hình thỏa các yêu cầu đã hỗ trợ."
        )
    if report is None or not report.hard_satisfied or receipt.build is None:
        raise ValueError("Cannot explain an unverified build")
    setup = receipt.compilation.setup
    total = receipt.build.total_price + (setup.spending if setup else 0)
    lines = [f"**Tổng chi phí linh kiện:** {total:,} VND."]
    requested_objective = (
        receipt.compilation.optimizer_input.requested_objective
        if receipt.compilation.optimizer_input is not None
        else None
    )
    if receipt.build.ranking_status == RankingStatus.UNRANKED:
        if requested_objective is not None:
            lines.append(
                f"*Lưu ý:* Chưa đủ dữ liệu để xếp hạng theo mục tiêu {requested_objective.value} hoặc khẳng định hiệu năng; cấu hình đáp ứng ngân sách và các kiểm tra tương thích đã mô hình hóa."
            )
        else:
            lines.append(
                "*Lưu ý:* Cấu hình đáp ứng ngân sách và các kiểm tra tương thích đã mô hình hóa; chưa đủ dữ liệu để xếp hạng hoặc khẳng định hiệu năng."
            )
    elif (
        receipt.recommendation_reason
        == RecommendationReason.REQUESTED_OBJECTIVE_UNAVAILABLE
        and requested_objective is not None
    ):
        actual_label = (
            receipt.build.objective.value
            if receipt.build.objective is not None
            else "khả dụng"
        )
        lines.append(
            f"*Lưu ý:* Chưa đủ dữ liệu để xếp hạng theo mục tiêu {requested_objective.value}; đang hiển thị cấu hình hợp lệ đã xếp hạng theo mục tiêu {actual_label}."
        )
    if include_parts:
        for slot, part in sorted(receipt.build.parts.items()):
            capacity = (
                f" ({part.capacity_gb} GB)" if part.capacity_gb is not None else ""
            )
            lines.append(
                f"- **{slot.value}**: {part.name}{capacity} — {receipt.build.spending_prices[slot]:,} VND"
            )
        if setup:
            lines.extend(
                f"- **{item.row.component.category.value}**: {item.row.component.name} — {item.spending:,} VND"
                for item in setup.accessories
            )
    mappings = {item.requirement_id: item for item in receipt.compilation.mapping}
    for result in report.results:
        if (
            result.strength == "SOFT"
            and not result.satisfied
            and result.reason != "OBJECTIVE_NOT_RANKED"
        ):
            mapping = mappings[result.requirement_id]
            lines.append(
                f"- *Ưu tiên chưa đáp ứng: {mapping.subject} ({mapping.predicate}); chưa thỏa hoặc thiếu dữ liệu.*"
            )
    return "\n".join(lines)
