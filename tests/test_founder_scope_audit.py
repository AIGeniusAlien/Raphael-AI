import unittest
from scripts.founder_scope_audit import audit, bullets, section


class FounderScopeAuditTests(unittest.TestCase):
    def test_explicit_roles_not_implied_by_generic_clinician_account(self):
        result = audit()
        self.assertEqual(result["api_account_roles"], ["clinician", "org_admin", "patient"])
        roles = {row["source_label"]: row for row in result["founder_named_professions_and_experiences"]}
        for label in ("Nurses", "Pharmacists", "Laboratory professionals", "Insurance authorization teams",
                      "Authorized caregivers", "Researchers", "Approved external healthcare partners"):
            self.assertEqual(roles[label]["scope_status"], "DISTINCT_ROLE_WORKFLOW_UNESTABLISHED")
            self.assertFalse(roles[label]["full_role_acceptance"])
        self.assertEqual(roles["Physicians"]["scope_status"], "BOUNDED_DEVELOPMENT_ENTRY")

    def test_specialty_names_never_equate_to_competence(self):
        result = audit()
        specialties = {row["source_label"]: row for row in result["specialty_targets"]}
        self.assertGreaterEqual(len(specialties), 52)
        self.assertIn("Dentistry and oral/maxillofacial specialties where applicable", specialties)
        self.assertIn("Interventional radiology", specialties)
        self.assertTrue(all(row["independent_clinical_coverage"] == "UNESTABLISHED" for row in specialties.values()))
        self.assertEqual(len(result["integrated_demo_targets"]), 10)
        self.assertIn("Expert review status", result["specialty_required_fields"])
        self.assertIn("Validation status", result["procedure_required_fields"])
        self.assertIn("Insurance verification integration",
                      [row["source_label"] for row in result["administrative_workflow_targets"]])
        self.assertIn("Nursing documentation drafts",
                      [row["source_label"] for row in result["documentation_targets"]])
        self.assertFalse(result["full_founder_scope_complete"])
        self.assertFalse(result["clinical_validation"])
        self.assertFalse(result["release_authorized"])

    def test_drift_is_rejected(self):
        with self.assertRaises(ValueError):
            section("A A B", "A", "B")
        with self.assertRaises(ValueError):
            bullets("- Nurse.\n- Nurse.")
        result = audit()
        self.assertGreaterEqual(result["canonical_requirement_count"], 1169)
        self.assertEqual(sum(result["canonical_state_counts"].values()), result["canonical_requirement_count"])
