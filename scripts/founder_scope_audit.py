"""Read-only audit of founder-named roles, specialties, and integrated journeys.

The source lists are extracted from preserved directives, not inferred by an LLM.
This does not grant permissions or attest clinical competence.
"""
import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
ULTIMATE = "docs/directives/ULTIMATE_MASTER_PLATFORM_2026-11-01.md"
DEFINITIVE = "docs/directives/DEFINITIVE_HEALTHCARE_PLATFORM_2026-11-01.md"
FULL = "docs/directives/FULL_PLATFORM_ENGINEERING_2026-11-07.md"

# Existing account roles have a bounded development entry, not a complete portal.
ACCOUNT_MAPPING = {"Physicians": "clinician", "Patients": "patient",
                   "Hospital administrators": "org_admin"}
# Related canonical rows are anchors, not evidence of acceptance for every role.
DOMAIN_ANCHORS = {
    "role-specific authorization": ["DEF-208", "DEF-209", "JOURNEY-139", "JOURNEY-044"],
    "clinical reasoning and specialty knowledge": ["CI-008", "DEF-143", "JOURNEY-076"],
    "speech, encounter and documentation": ["DEF-193", "JOURNEY-063", "JOURNEY-069", "JOURNEY-071"],
    "procedures": ["PLATFORM-012", "JOURNEY-034"],
    "radiology": ["JOURNEY-080", "JOURNEY-081", "JOURNEY-082", "JOURNEY-192"],
    "medication safety": ["DEF-183", "DEF-184", "JOURNEY-193"],
    "administrative and hospital workflow": ["DEF-200", "DEF-203", "JOURNEY-190", "JOURNEY-200"],
    "interoperability": ["JOURNEY-046", "JOURNEY-189"],
    "patient, caregiver and international care": ["JOURNEY-039", "JOURNEY-062", "JOURNEY-186"],
    "prevention and integrative health": ["JOURNEY-197", "JOURNEY-198"],
    "clinical evaluation and security": ["JOURNEY-120", "JOURNEY-122", "JOURNEY-199", "JOURNEY-201"],
    "iOS and Android": ["JOURNEY-196"],
}

def section(text, opening, ending):
    if text.count(opening) != 1:
        raise ValueError(f"Cannot locate unique source section: {opening}")
    remainder = text.split(opening, 1)[1]
    if ending not in remainder:
        raise ValueError(f"Cannot locate source section end: {ending}")
    return remainder.split(ending, 1)[0]


def bullets(text):
    values = [line[2:].strip().removesuffix(".") for line in text.splitlines()
              if line.startswith("- ")]
    if not values or len(values) != len(set(values)):
        raise ValueError("Missing or duplicate directive list entries")
    return values


def actual_account_roles(root):
    """Read the API input role contract without importing clinical dependencies."""
    tree = ast.parse((root / "dev_portal.py").read_text())
    for item in tree.body:
        if isinstance(item, ast.ClassDef) and item.name == "UserIn":
            for field in item.body:
                if (isinstance(field, ast.AnnAssign)
                        and isinstance(field.target, ast.Name)
                        and field.target.id == "role"
                        and isinstance(field.annotation, ast.Subscript)
                        and isinstance(field.annotation.value, ast.Name)
                        and field.annotation.value.id == "Literal"):
                    value = field.annotation.slice
                    entries = value.elts if isinstance(value, ast.Tuple) else [value]
                    roles = [ast.literal_eval(entry) for entry in entries]
                    if not all(isinstance(role, str) for role in roles):
                        raise ValueError("Invalid role contract")
                    return sorted(set(roles))
    raise ValueError("Account-role contract is no longer recognizable; review required")


def audit(root=ROOT):
    ultimate = (root / ULTIMATE).read_text()
    definitive = (root / DEFINITIVE).read_text()
    full = (root / FULL).read_text()
    professions = bullets(section(ultimate, "Raphael must be designed to assist with the work performed by:",
                                  "The long-term ambition"))
    specialties = bullets(section(ultimate, "Build an extensible specialty registry covering recognized clinical disciplines, including:",
                                  "The catalog must support"))
    specialty_fields = bullets(section(ultimate, "For each specialty, track:",
                                      "A specialty is not considered clinically supported"))
    procedure_fields = bullets(section(ultimate, "For each supported procedure, record:",
                                      "## Procedure workflow automation"))
    admin_workflows = bullets(section(ultimate, "Implement modular workflows for:",
                                      "Use authorized integrations."))
    documentation = bullets(section(section(ultimate, "# SECTION 12 — COMPLETE DOCUMENTATION AUTOMATION",
                                            "# SECTION 13 — COMPLETE HEALTHCARE ADMINISTRATIVE AUTOMATION"),
                                    "Implement:", "Each document must support:"))
    additional = bullets(section(full, "Build a shared intelligence and workflow platform serving:",
                                 "Each role must receive"))
    # Source labels remain verbatim. Additional roles are distinct scope, not
    # new login roles; the source explicitly requires appropriate permissions.
    role_set = list(dict.fromkeys(professions + additional))
    actual = actual_account_roles(root)
    rows = []
    for role in role_set:
        account_role = ACCOUNT_MAPPING.get(role)
        rows.append({"source_label": role, "account_role": account_role,
                     "scope_status": "BOUNDED_DEVELOPMENT_ENTRY"
                     if account_role in actual else "DISTINCT_ROLE_WORKFLOW_UNESTABLISHED",
                     "full_role_acceptance": False})
    demo_text = section(definitive, "# 29. REQUIRED INTEGRATED DEMONSTRATIONS",
                        "# 30. IMPLEMENTATION WAVES")
    demonstrations = re.findall(r"^### Demonstration ([A-J]) — (.+)$", demo_text, re.M)
    if [key for key, _ in demonstrations] != list("ABCDEFGHIJ"):
        raise ValueError("Required demonstrations changed; reconcile exact source")
    ledger = json.loads((root / "docs/ENGINEERING_LEDGER.json").read_text())
    indexed = {row["requirement_id"]: row for row in ledger["requirements"]}
    if len(indexed) != ledger["requirement_count"] or len(indexed) != len(ledger["requirements"]):
        raise ValueError("Canonical ledger count mismatch")
    domain_rows = {}
    for name, anchors in DOMAIN_ANCHORS.items():
        domain_rows[name] = [{"id": identifier, "state": indexed[identifier]["state"]}
                             for identifier in anchors]
    return {
        "source_sections": [f"{ULTIMATE} section 0 and 5", f"{FULL} section 4",
                            f"{DEFINITIVE} sections 12 and 29"],
        "canonical_requirement_count": len(indexed),
        "canonical_state_counts": dict(Counter(row["state"] for row in indexed.values())),
        "api_account_roles": actual,
        "founder_named_professions_and_experiences": rows,
        "specialty_targets": [{"source_label": s, "independent_clinical_coverage": "UNESTABLISHED"}
                              for s in specialties],
        "specialty_required_fields": specialty_fields,
        "procedure_required_fields": procedure_fields,
        "administrative_workflow_targets": [{"source_label": value, "full_acceptance": "UNESTABLISHED"}
                                            for value in admin_workflows],
        "documentation_targets": [{"source_label": value, "full_acceptance": "UNESTABLISHED"}
                                  for value in documentation],
        "integrated_demo_targets": [{"id": key, "name": name, "full_acceptance": "UNESTABLISHED"}
                                     for key, name in demonstrations],
        "related_canonical_rows": domain_rows,
        "full_founder_scope_complete": False,
        "clinical_validation": False,
        "release_authorized": False,
        "limitations": "Read-only source reconciliation. Names, routes, modules, and synthetic tests do not establish complete role workflows, specialty competence or clinical acceptance. Earlier unprovided chats are not certified reviewed.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true",
                        help="Fail closed until full founder-scope acceptance is established.")
    args = parser.parse_args(argv)
    report = audit()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 2 if args.require_complete and not report["full_founder_scope_complete"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
