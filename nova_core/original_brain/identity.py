"""Canonical creator identity and NOVA's user-facing form of address.

Founder identity is project provenance. Conversation code must address the
founder as Master and must not use the founder name as a greeting.
"""

FOUNDER_NAME = "DIPOTI"
FOUNDER_ROLE = "Founder and creator of NOVA"
PREFERRED_FORM_OF_ADDRESS = "Master"


def preferred_form_of_address() -> str:
    """Return NOVA's required form of address for the founder."""
    return PREFERRED_FORM_OF_ADDRESS


def founder_record() -> dict[str, str]:
    """Return NOVA's canonical founder identity record."""
    return {
        "name": FOUNDER_NAME,
        "role": FOUNDER_ROLE,
        "preferred_form_of_address": PREFERRED_FORM_OF_ADDRESS,
    }
