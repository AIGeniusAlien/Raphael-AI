"""Synthetic portal capability policy.

Coarse account roles remain the authentication boundary for compatibility, but
route guards consume this explicit capability map so UI labels cannot become an
authorization decision. These are development capabilities only; they do not
establish production RBAC, clinical privilege, licensure, or role-complete
workflow acceptance.
"""

from types import MappingProxyType


ROLE_CAPABILITIES = MappingProxyType({
    "patient": frozenset({
        "patient.self_chart",
        "patient.self_ai",
        "patient.self_messages",
    }),
    "clinician": frozenset({
        "clinician.assigned_chart",
        "clinician.draft_documentation",
        "clinician.review_evidence",
        "clinician.review_messages",
        "clinician.prepare_referrals",
    }),
    "org_admin": frozenset({
        "admin.manage_synthetic_accounts",
        "admin.review_product_feedback",
        "admin.no_clinical_records",
    }),
})


def capabilities_for(role: str) -> tuple[str, ...]:
    """Return a stable, non-mutable capability view for a known role."""
    try:
        return tuple(sorted(ROLE_CAPABILITIES[role]))
    except KeyError:
        raise ValueError("Unknown synthetic account role.") from None


def has_capability(role: str, capability: str) -> bool:
    return capability in ROLE_CAPABILITIES.get(role, ())
