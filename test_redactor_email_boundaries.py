"""Email redaction boundaries and pattern order against phones and card numbers."""
from __future__ import annotations

from redactor import Redactor


def test_redactor_consumes_plus_address_and_multi_label_domain() -> None:
    result = Redactor().redact("first.last+tag@company.co.uk")
    assert result.redacted_text == "[REDACTED_EMAIL]"
    assert result.redaction_count == 1


def test_redactor_keeps_addresses_without_a_two_letter_tld() -> None:
    redactor = Redactor()
    dotless = redactor.redact("admin@internal")
    short_tld = redactor.redact("a@b.c")
    assert dotless.redacted_text == "admin@internal"
    assert dotless.redaction_count == 0
    assert short_tld.redacted_text == "a@b.c"
    assert short_tld.redaction_count == 0


def test_redactor_treats_card_number_local_part_as_email() -> None:
    result = Redactor().redact("4111111111111111@cards.example")
    assert result.redacted_text == "[REDACTED_EMAIL]"
    assert result.redaction_count == 1
    assert "4111111111111111" not in result.redacted_text
    assert "[REDACTED_CARD]" not in result.redacted_text


def test_redactor_masks_email_and_following_phone() -> None:
    result = Redactor().redact("a@b.co or 555-123-4567")
    assert result.redacted_text == "[REDACTED_EMAIL] or [REDACTED_PHONE]"
    assert result.redaction_count == 2
