"""Synthetic authenticated trial identity quarantine; no live provider requests."""
import unittest
from unittest.mock import patch
from fastapi import HTTPException
from sqlalchemy import text
from dev_knowledge import init_knowledge_schema, search_evidence
from tests import test_evidence_monitoring_api as fixture
from tests import test_pubmed_identity_hold_api as term_fixture

ROOT = fixture.ROOT
CANONICAL = "https://clinicaltrials.gov/study/NCT00000001"
LEGACY = "https://www.clinicaltrials.gov/ct2/show/NCT00000001?term=synthetic"
API = "https://clinicaltrials.gov/api/v2/studies/NCT00000001"


class TrialIdentityAPITests(unittest.TestCase):
    setUp = fixture.MonitoringAPITests.setUp
    login = fixture.MonitoringAPITests.login
    candidate = fixture.MonitoringAPITests.candidate
    intake = fixture.MonitoringAPITests.intake
    approve = fixture.MonitoringAPITests.approve
    observe = fixture.MonitoringAPITests.observe
    history = fixture.MonitoringAPITests.history
    hits = fixture.MonitoringAPITests.hits
    source = fixture.MonitoringAPITests.source
    initial = fixture.MonitoringAPITests.initial
    term = term_fixture.PubMedIdentityHoldAPITests.term

    def manual(self, url, *, approved=True):
        pending = self.intake({"url": url}, linked=False, content="Violet calibrator synthetic trial alias excerpt.")
        if approved:
            self.approve(pending).raise_for_status()
        return self.source(pending)

    def changed(self, at="2026-03-01T00:00:00Z", status="SYNTHETIC_CHANGE"):
        return self.candidate(at, overall_status_reported=status)

    def test_confirmed_change_withdraws_exact_aliases_without_cross_tenant_or_adjacent_record_loss(self):
        primary, _ = self.initial()
        alias = self.manual(LEGACY)
        api = self.manual(API)
        adjacent = self.manual(CANONICAL.replace("00000001", "00000002"))
        pending = self.manual(CANONICAL+"?tab=results", approved=False)
        self.term(alias)
        self.assertTrue(self.client.get(ROOT+"/terms/coverage").json()["facets"])
        alias_hit = next(item for item in self.hits() if item["source_id"] == alias["id"])
        self.login("outsider", "beta")
        separate = self.manual(LEGACY)
        self.login()
        changed = self.changed()
        self.assertFalse(self.source(alias)["trial_quarantine_requirement"]["requires_current_discovery_provenance"])
        self.assertEqual(self.observe(primary, changed, confirm_quarantine_if_changed=False).status_code, 422)
        self.assertEqual(self.source(alias)["status"], "approved")
        result = self.observe(primary, changed)
        result.raise_for_status()
        self.assertEqual(result.json()["identity_alias_withdrawals"], 2)
        self.assertEqual({item["source_id"] for item in self.hits()}, {adjacent["id"]})
        self.assertEqual({item["source_id"] for item in search_evidence(self.engine, "alpha", "violet")}, {adjacent["id"]})
        scoped = self.client.post(ROOT+"/search", json={"query":"violet", "discovery_scope":{
            "provider":"clinicaltrials", "topic":"gene_therapy"}})
        scoped.raise_for_status()
        self.assertEqual(scoped.json()["results"], [])
        inventory = self.client.get(ROOT+"/discovery/inventory")
        inventory.raise_for_status()
        counts = next(t["source_versions_by_status"] for p in inventory.json()["providers"]
                      if p["id"] == "clinicaltrials" for t in p["topics"] if t["id"] == "gene_therapy")
        self.assertEqual(counts["approved"], 0)
        self.assertEqual(counts["revoked"], 1)
        self.assertEqual(self.client.get(alias_hit["citation_path"]).status_code, 404)
        self.assertFalse(self.client.get(ROOT+"/terms/coverage").json()["facets"])
        for previous in (alias, api):
            after = self.source(previous)
            self.assertEqual(after["status"], "revoked")
            for field in ("url", "version", "version_sha256", "content_sha256", "reviewed_at"):
                self.assertEqual(after[field], previous[field])
            requirement = after["trial_quarantine_requirement"]
            self.assertTrue(requirement["approval_blocked"])
            self.assertEqual(requirement["canonical_trial_url"], CANONICAL)
            self.assertEqual(self.history(previous).json()["count"], 0)
        self.assertTrue(self.source(pending)["trial_quarantine_requirement"]["approval_blocked"])
        self.assertEqual(self.approve(pending).status_code, 409)
        self.assertEqual(self.approve(self.manual(LEGACY+"#new", approved=False)).status_code, 409)
        self.assertTrue(self.observe(primary, changed).json()["deduplicated"])
        with self.engine.begin() as c:
            self.assertEqual(c.execute(text("SELECT count(*) FROM dev_audit WHERE event='trial_identity_quarantine_withdrawal'")).scalar(), 2)
        self.login("outsider", "beta")
        self.assertEqual(self.source(separate)["status"], "approved")
        self.assertFalse(self.source(separate)["trial_quarantine_requirement"]["requires_current_discovery_provenance"])

    def test_replacement_requires_matching_or_newer_canonical_linked_snapshot(self):
        primary, _ = self.initial()
        stale = self.candidate("2026-02-01T00:00:00Z")
        changed = self.changed()
        conflict = self.changed(status="SYNTHETIC_CONFLICT")
        self.observe(primary, changed).raise_for_status()
        for record in (stale, conflict):
            pending = self.intake(record, content="Violet synthetic alternate excerpt.")
            self.assertTrue(self.source(pending)["trial_quarantine_requirement"]["approval_blocked"])
            self.assertEqual(self.approve(pending).status_code, 409)
        self.assertEqual(self.approve(self.manual(CANONICAL, approved=False)).status_code, 409)
        replacement = self.intake(changed)
        self.assertFalse(self.source(replacement)["trial_quarantine_requirement"]["approval_blocked"])
        self.approve(replacement).raise_for_status()
        self.assertEqual(self.hits()[0]["source_id"], replacement["id"])
        self.assertEqual(self.approve(self.manual(API, approved=False)).status_code, 409)
        newer = self.intake(self.changed("2026-04-01T00:00:00Z"), content="Violet newer reviewed excerpt.")
        self.approve(newer).raise_for_status()
        self.assertEqual(self.hits()[0]["source_id"], newer["id"])
        self.assertEqual(self.source(replacement)["status"], "superseded")

    def test_unchanged_or_unconfirmed_metadata_does_not_create_hold(self):
        primary, _ = self.initial()
        alias = self.manual(LEGACY)
        self.observe(primary, self.candidate("2026-02-01T00:00:00Z")).raise_for_status()
        self.changed()
        init_knowledge_schema(self.engine)
        self.assertEqual(self.source(alias)["status"], "approved")
        self.assertFalse(self.source(alias)["trial_quarantine_requirement"]["requires_current_discovery_provenance"])
        self.assertEqual(self.manual(API)["status"], "approved")

    def test_reconcile_preupgrade_quarantine_idempotently_without_rewriting_history(self):
        primary, _ = self.initial()
        alias = self.manual(LEGACY)
        with patch("dev_knowledge._withdraw_trial_aliases", return_value=0):
            self.observe(primary, self.changed()).raise_for_status()
        self.assertEqual(self.source(alias)["status"], "approved")
        init_knowledge_schema(self.engine)
        init_knowledge_schema(self.engine)
        after = self.source(alias)
        self.assertEqual(after["status"], "revoked")
        for field in ("url", "version_sha256", "content_sha256", "reviewed_at"):
            self.assertEqual(after[field], alias[field])
        self.assertEqual(self.history(primary).json()["count"], 1)
        self.assertEqual(self.history(alias).json()["count"], 0)
        with self.engine.begin() as c:
            self.assertEqual(c.execute(text("SELECT actor_id,resource_id FROM dev_audit WHERE event='trial_identity_quarantine_reconciled'")).all(), [(None, alias["id"])])

    def test_corrupt_relevant_quarantine_aborts_reconciliation(self):
        primary, _ = self.initial()
        alias = self.manual(LEGACY)
        with patch("dev_knowledge._withdraw_trial_aliases", return_value=0):
            self.observe(primary, self.changed()).raise_for_status()
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_evidence_observations SET version_sha256=:h WHERE source_id=:s"),
                      {"h":"0"*64, "s":primary["id"]})
        with self.assertRaises(HTTPException):
            init_knowledge_schema(self.engine)
        with self.engine.begin() as c:
            self.assertEqual(c.execute(text("SELECT status FROM dev_evidence_sources WHERE id=:s"), {"s":alias["id"]}).scalar(), "approved")
            self.assertEqual(c.execute(text("SELECT count(*) FROM dev_audit WHERE event='trial_identity_quarantine_reconciled'")).scalar(), 0)
        self.assertEqual(self.client.get(f"{ROOT}/sources/{alias['id']}").status_code, 409)

    def test_receipt_stays_bound_to_canonical_url(self):
        record = self.changed()
        body={"title":"Synthetic", "url":LEGACY, "content":"Violet synthetic alias.", "org":"Synthetic",
              "permission_attested":True, "license_declaration":"Test-owned fixture.",
              "discovery_receipt":record["discovery_receipt"]}
        self.assertEqual(self.client.post(ROOT+"/sources",json=body).status_code,409)
