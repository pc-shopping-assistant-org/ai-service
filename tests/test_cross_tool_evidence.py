"""A routed need is met by any valid evidence for its subject, not by one named tool (unrun)."""

import pytest
from test_route_coverage import with_route
from test_turn_evidence import source

from ai_service.capabilities.assistant.react.contracts import AnswerCandidate
from ai_service.capabilities.assistant.react.evidence_requirements import (
    require_evidence,
)
from ai_service.capabilities.assistant.react.outcomes import AnswerValidationError


def check(message, kind, quote, domain, sources=()):
    ctx = with_route(message, (kind, message, list(sources)))
    page, excerpt = source(ctx, quote, domain)
    candidate = AnswerCandidate(text="Kết quả", evidence_refs=["page"], web_excerpts=[excerpt])
    return require_evidence(message, ctx, [page.result], [candidate])


def test_a_page_of_another_tool_meets_a_hardware_need_for_the_same_model():
    check("i5-12400 có bao nhiêu luồng?", "HARDWARE", "i5-12400: 12 threads", "www.intel.com")


def test_a_page_of_another_tool_about_another_model_does_not():
    with pytest.raises(AnswerValidationError):
        check("i5-12400 có bao nhiêu luồng?", "HARDWARE", "i7-13700: 24 threads", "www.intel.com")


def test_a_compatibility_need_naming_two_models_needs_a_page_naming_both():
    message = "i5-12400 có tương thích B660 không?"
    check(message, "COMPATIBILITY", "i5-12400 is compatible with B660 boards", "www.intel.com")
    with pytest.raises(AnswerValidationError):
        check(message, "COMPATIBILITY", "i5-12400 is compatible with boards", "www.intel.com")


def test_an_official_need_is_not_met_by_an_independent_site():
    message = "Theo Intel, i5-12400 có bao nhiêu luồng?"
    check(message, "HARDWARE", "i5-12400: 12 threads", "www.intel.com", sources=["MANUFACTURER"])
    with pytest.raises(AnswerValidationError):
        check(message, "HARDWARE", "i5-12400: 12 threads", "tech.example.org",
              sources=["MANUFACTURER"])


def test_a_driver_page_must_cover_the_requested_os():
    message = "Driver RTX 4070 cho Windows 11"
    with pytest.raises(AnswerValidationError):
        check(message, "DRIVER", "RTX 4070 driver download for Linux", "www.nvidia.com",
              sources=["MANUFACTURER"])
