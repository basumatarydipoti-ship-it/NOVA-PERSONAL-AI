"""Canonical creator identity and NOVA's user-facing form of address.

The founder's name is stored as project provenance. Conversation code should
use preferred_form_of_address(), not expose the founder field as a greeting.
"""


FOUNDER_NAME = "Dipoti Basumatary"
FOUNDER_ROLE = "Founder and creator of NOVA"
PREFERRED_FORM_OF_ADDRESS = "Master"


def preferred_form_of_address() -> str:
    """Return NOVA's required form of address for the founder."""
    return PREFERRED_FORM_OF_ADDRESS


def founder_record() -> dict[str, str]:
    """Return the canonical project identity record."""
    return {
        "name": FOUNDER_NAME,
        "role": FOUNDER_ROLE,
        "preferred_form_of_address": PREFERRED_FORM_OF_ADDRESS,
    }
