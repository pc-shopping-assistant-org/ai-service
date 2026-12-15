"""Render build blockers using compiler diagnostics and canonical catalog data."""

from ai_service.application.ports.hardware import ComponentCategory
from ai_service.capabilities.assistant.provenance import CatalogRowV1
from ai_service.capabilities.assistant.requirements.catalog_policy import (
    build_clarification_items,
)
from ai_service.capabilities.assistant.requirements.compiler import (
    Mapping,
    compile_requirements,
)
from ai_service.capabilities.assistant.requirements.contracts import (
    CanonicalRequirementState,
)
from ai_service.capabilities.assistant.requirements.diagnostics import (
    CompilationReason,
    CompilationStatus,
)

from .actions import AskClarificationAction

INPUT_QUESTIONS: dict[CompilationReason, str] = {
    CompilationReason.BUDGET_REQUIRED: "Bạn dự kiến ngân sách khoảng bao nhiêu cho bộ PC này?",
    CompilationReason.USE_CASE_REQUIRED: "Bạn dùng PC chủ yếu để làm gì (chơi game, đồ họa, lập trình...)?",
    CompilationReason.ACCESSORY_BUDGET_REQUIRED: "Bạn dự kiến dành tối đa bao nhiêu cho phần phụ kiện?",
    CompilationReason.ACCESSORY_REQUIREMENTS_REQUIRED: "Bạn muốn thêm những phụ kiện nào cho bộ setup này?",
}
SPEC_LABELS: dict[tuple[str, str], str] = {
    (ComponentCategory.RAM, "capacity"): "dung lượng RAM",
    (ComponentCategory.STORAGE, "capacity"): "dung lượng ổ lưu trữ",
    (ComponentCategory.STORAGE, "media"): "loại ổ lưu trữ",
}
CHOICE_QUESTIONS: dict[CompilationReason, str] = {
    CompilationReason.ACCESSORY_SCOPE_CONFIRMATION: "Bạn muốn tính chung phụ kiện vào ngân sách bộ PC hay tách riêng?",
    CompilationReason.ACCESSORY_BUDGET_EXCEEDED: (
        "Các phụ kiện phù hợp hiện vượt mức chi đã đặt. Bạn muốn nới nhẹ ngân sách "
        "hay xem lại danh sách phụ kiện?"
    ),
    CompilationReason.ACCESSORY_UNAVAILABLE_OR_METADATA_MISSING: (
        "Mình chưa xác nhận được phụ kiện phù hợp với yêu cầu này. "
        "Bạn có muốn xem các lựa chọn khác không?"
    ),
    CompilationReason.VARIANT_NOT_RESOLVED: (
        "Mình chưa tìm thấy đúng mẫu linh kiện bạn chọn trong kho hiện tại. "
        "Bạn có muốn chọn sang mẫu khác không?"
    ),
    CompilationReason.UNRESOLVED_REQUIREMENTS: "Bạn có thể nói rõ hơn phần yêu cầu còn thiếu giúp mình không?",
}


def unsupported_in(mapping: list[Mapping]) -> list[Mapping]:
    """Requirements the compiler can never apply, independent of catalog contents."""
    return [item for item in mapping if item.status == CompilationStatus.UNSUPPORTED]


def unsupported_requirements(
    state: CanonicalRequirementState, catalog: list[CatalogRowV1]
) -> list[Mapping]:
    """Admission-time check; the only caller that has no compilation yet."""
    return unsupported_in(compile_requirements(state, catalog).mapping)


def _label(item: Mapping) -> str:
    return f"{item.subject}.{item.predicate}"


def unsupported_repair_hints(items: list[Mapping]) -> list[str]:
    hints: list[str] = []
    for item in items[:6]:
        if item.predicate == "use_case" and item.subject != "WORKLOAD":
            hints.append(
                f"propose_requirements: {_label(item)} cannot be applied by the PC builder "
                f"({item.reason.value}). Call propose_requirements again with every item "
                "and its original quote preserved, changing only this item's subject to "
                "WORKLOAD (WORKLOAD.use_case)."
            )
        else:
            hints.append(
                f"propose_requirements: {_label(item)} cannot be applied by the PC builder "
                f"({item.reason.value}). Call propose_requirements again with every item "
                "and its original quote preserved. Change only this item's subject or "
                "predicate, and only if the user's wording maps to a supported one; if "
                "none does, repeat it unchanged and the user will be asked."
            )
    return hints


def unsupported_limitation(items: list[Mapping]) -> AskClarificationAction:
    labels = ", ".join(dict.fromkeys(_label(item) for item in items))
    return AskClarificationAction(
        question=(
            f"Hiện mình chưa hỗ trợ ràng buộc sau khi dựng cấu hình: {labels}. "
            "Bạn muốn bỏ yêu cầu này hay diễn đạt lại theo cách khác "
            "(ví dụ chọn một phụ kiện cụ thể hoặc để mình gợi ý)?"
        ),
        missing_fields=sorted({item.reason.value for item in items}),
    )


def build_clarification(
    state: CanonicalRequirementState,
    catalog: list[CatalogRowV1],
    *,
    catalog_ready: bool,
    selected_reasons: set[str] | None = None,
) -> AskClarificationAction | None:
    items = build_clarification_items(state, catalog, catalog_ready=catalog_ready)
    if selected_reasons is not None:
        items = [item for item in items if item.reason in selected_reasons]
    if not items:
        return None

    reasons = sorted({item.reason for item in items})
    questions = [text for reason, text in INPUT_QUESTIONS.items() if reason in reasons]
    if not questions and CompilationReason.PIN_UNAVAILABLE in reasons:
        unavailable = {
            variant_id
            for item in items
            if item.reason == CompilationReason.PIN_UNAVAILABLE
            for variant_id in item.target_bindings
        }
        part = next(
            (row.component.name for row in catalog if row.variant_id in unavailable),
            None,
        )
        label = part or "Linh kiện bạn muốn giữ"
        questions.append(
            f"{label} hiện hết hàng. Bạn có muốn mình gợi ý mẫu thay thế tương đương không?"
        )
    if not questions and CompilationReason.METADATA_INSUFFICIENT in reasons:
        label = next(
            (
                SPEC_LABELS[(item.subject, item.predicate)]
                for item in items
                if item.reason == CompilationReason.METADATA_INSUFFICIENT
                and item.subject is not None
                and item.predicate is not None
                and (item.subject, item.predicate) in SPEC_LABELS
            ),
            "thông số linh kiện bạn yêu cầu",
        )
        questions.append(
            f"Kho sản phẩm hiện chưa đủ thông số để xác minh {label}. "
            "Bạn có muốn xem các mẫu đã có đủ thông số không?"
        )
    if not questions:
        questions.append(
            next(
                (
                    text
                    for reason, text in CHOICE_QUESTIONS.items()
                    if reason in reasons
                ),
                "Mình cần làm rõ thêm một chút để lên cấu hình đúng ý bạn hơn — bạn chia sẻ thêm giúp mình nhé!",
            )
        )
    return AskClarificationAction(
        question=" ".join(questions),
        missing_fields=[reason.value for reason in reasons],
    )
