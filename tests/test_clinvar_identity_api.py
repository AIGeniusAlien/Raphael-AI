"""Synthetic review-gated ClinVar identity integration; no live source requests."""
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from sqlalchemy import text
from dev_knowledge import init_knowledge_schema
from tests import test_clinvar_version_api as fixtures
from tests import test_pubmed_identity_hold_api as term_fixture

ROOT = fixtures.ROOT
CANONICAL = "https://www.ncbi.nlm.nih.gov/clinvar/variation/123/"
ALIAS = "https://ncbi.nlm.nih.gov/clinvar/variation/123?view=details"
VCV = "https://www.ncbi.nlm.nih.gov/clinvar/variation/VCV000000123.2/"


class ClinVarIdentityAPITests(unittest.TestCase):
    setUp = fixtures.ClinVarVersionAPITests.setUp
    login = fixtures.ClinVarVersionAPITests.login
    intake = fixtures.ClinVarVersionAPITests.intake
    approve = fixtures.ClinVarVersionAPITests.approve
    observe = fixtures.ClinVarVersionAPITests.observe
    history = fixtures.ClinVarVersionAPITests.history
    hits = fixtures.ClinVarVersionAPITests.hits
    source = fixtures.ClinVarVersionAPITests.source
    clock = fixtures.ClinVarVersionAPITests.clock
    summary = fixtures.ClinVarVersionAPITests.summary
    enrich = fixtures.ClinVarVersionAPITests.enrich
    term = term_fixture.PubMedIdentityHoldAPITests.term

    def manual(self, url, *, approved=True):
        pending = self.intake({"url": url}, linked=False, content="Violet calibrator synthetic source fixture.")
        if approved:
            self.approve(pending).raise_for_status()
        return self.source(pending)

    def enriched(self):
        result = self.enrich(self.summary())
        result.raise_for_status()
        return result.json()["records"][0]

    def test_explicit_version_review_atomically_withdraws_aliases_and_blocks_downgrade(self):
        alias = self.manual(ALIAS)
        accession = self.manual(VCV)
        adjacent = self.manual(CANONICAL.replace("123", "1234"))
        pending_alias = self.manual(CANONICAL.rstrip("/"), approved=False)
        self.term(alias)
        self.assertTrue(self.client.get(ROOT+"/terms/coverage").json()["facets"])
        hit = next(item for item in self.hits() if item["source_id"] == alias["id"])
        self.login("outsider", "beta")
        separate = self.manual(ALIAS)
        self.login()
        enriched = self.enriched()
        pending = self.intake(enriched)
        self.assertFalse(self.source(alias)["clinvar_version_requirement"]["requires_version_provenance"])
        self.assertEqual(self.source(alias)["status"], "approved")
        result = self.approve(pending)
        result.raise_for_status()
        self.assertEqual(result.json()["identity_alias_withdrawals"], 2)
        self.assertEqual(self.source(pending)["status"], "approved")
        for previous in (alias, accession):
            after = self.source(previous)
            self.assertEqual(after["status"], "revoked")
            for field in ("url", "version", "version_sha256", "content_sha256", "reviewed_at"):
                self.assertEqual(after[field], previous[field])
            requirement = after["clinvar_version_requirement"]
            self.assertEqual(requirement["canonical_clinvar_url"], CANONICAL)
            self.assertTrue(requirement["approval_blocked"])
            self.assertEqual(self.history(previous).json()["count"], 0)
        self.assertEqual(self.client.get(hit["citation_path"]).status_code, 404)
        self.assertFalse(self.client.get(ROOT+"/terms/coverage").json()["facets"])
        self.assertTrue(self.source(pending_alias)["clinvar_version_requirement"]["approval_blocked"])
        self.assertEqual(self.approve(pending_alias).status_code, 409)
        self.assertEqual(self.approve(self.manual(ALIAS+"#new", approved=False)).status_code, 409)
        self.assertEqual({item["source_id"] for item in self.hits()}, {pending["id"], adjacent["id"]})
        self.assertEqual(self.approve(pending).json()["identity_alias_withdrawals"], 0)
        with self.engine.begin() as c:
            self.assertEqual(c.execute(text("SELECT count(*) FROM dev_audit WHERE event='clinvar_identity_version_withdrawal'")).scalar(), 2)
        self.login("outsider", "beta")
        self.assertEqual(self.source(separate)["status"], "approved")
        self.assertFalse(self.source(separate)["clinvar_version_requirement"]["requires_version_provenance"])

    def test_confirmed_upgrade_observation_blocks_aliases_even_before_replacement_review(self):
        summary = self.summary()
        primary = self.intake(summary)
        self.approve(primary).raise_for_status()
        alias = self.manual(VCV)
        enriched = self.enrich(summary).json()["records"][0]
        self.assertEqual(self.observe(primary, enriched, confirm_quarantine_if_changed=False).status_code, 422)
        self.assertEqual(self.source(alias)["status"], "approved")
        result = self.observe(primary, enriched)
        result.raise_for_status()
        self.assertEqual(result.json()["identity_alias_withdrawals"], 1)
        self.assertEqual(self.source(alias)["status"], "revoked")
        self.assertEqual(self.hits(), [])
        self.assertEqual(self.approve(self.manual(ALIAS, approved=False)).status_code, 409)
        self.assertTrue(self.observe(primary, enriched).json()["deduplicated"])
        replacement = self.intake(enriched, content="Violet synthetic replacement.")
        self.approve(replacement).raise_for_status()
        self.assertEqual(self.source(replacement)["status"], "approved")

    def test_exact_receipt_does_not_accept_alias(self):
        candidate = self.enriched()
        response = self.client.post(ROOT+"/sources", json={
            "title": "Synthetic alias", "url": VCV, "content": "Violet synthetic excerpt.",
            "org": "Synthetic", "permission_attested": True, "license_declaration": "Test-owned fixture.",
            "discovery_receipt": candidate["discovery_receipt"]})
        self.assertEqual(response.status_code, 409)

    def test_startup_reconciles_existing_alias_without_rehash_or_forged_human_review(self):
        alias = self.manual(ALIAS)
        hit = self.hits()[0]
        source = self.intake(self.enriched())
        with patch("dev_knowledge._withdraw_clinvar_aliases", return_value=0):
            self.approve(source).raise_for_status()
        self.assertEqual(self.source(alias)["status"], "approved")
        self.assertEqual(self.client.post(ROOT+"/search", json={"query":"violet", "top_k":1}).status_code,409)
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,409)
        init_knowledge_schema(self.engine)
        init_knowledge_schema(self.engine)
        self.assertEqual(self.source(source)["status"], "approved")
        after = self.source(alias)
        self.assertEqual(after["status"], "revoked")
        for field in ("url", "version_sha256", "content_sha256", "reviewed_at"):
            self.assertEqual(after[field], alias[field])
        with self.engine.begin() as c:
            log = c.execute(text("SELECT actor_id,resource_id FROM dev_audit WHERE event='clinvar_identity_version_reconciled'")).all()
            self.assertEqual(log, [(None, alias["id"])])

    def test_corrupt_relevant_provenance_aborts_startup_transaction(self):
        alias = self.manual(ALIAS)
        source = self.intake(self.enriched())
        with patch("dev_knowledge._withdraw_clinvar_aliases", return_value=0):
            self.approve(source).raise_for_status()
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_evidence_discovery SET snapshot_json='{}' WHERE source_id=:s"), {"s": source["id"]})
        with self.assertRaises(HTTPException):
            init_knowledge_schema(self.engine)
        with self.engine.begin() as c:
            self.assertEqual(c.execute(text("SELECT status FROM dev_evidence_sources WHERE id=:s"), {"s": alias["id"]}).scalar(), "approved")
            self.assertEqual(c.execute(text("SELECT count(*) FROM dev_audit WHERE event='clinvar_identity_version_reconciled'")).scalar(), 0)

    def test_summary_only_review_does_not_change_alias_policy(self):
        alias = self.manual(ALIAS)
        summary = self.intake(self.summary())
        self.approve(summary).raise_for_status()
        init_knowledge_schema(self.engine)
        self.assertEqual(self.source(alias)["status"], "approved")
        self.assertFalse(self.source(alias)["clinvar_version_requirement"]["requires_version_provenance"])
        self.assertEqual(self.manual(VCV)["status"], "approved")

    def test_older_or_conflicting_enriched_receipt_cannot_replace_reviewed_snapshot(self):
        from datetime import datetime, timezone
        from types import SimpleNamespace
        candidate = self.summary()
        def enriched_at(day, version):
            with patch("pubmed.research_registries.datetime",
                       SimpleNamespace(now=lambda tz: datetime(2026, 2, day, tzinfo=timezone.utc))):
                response = self.enrich(candidate, version=version)
                response.raise_for_status()
                return response.json()["records"][0]
        stale = enriched_at(1, "1")
        latest = enriched_at(2, "2")
        conflict = enriched_at(2, "3")
        source = self.intake(latest)
        self.approve(source).raise_for_status()
        for record in (stale, conflict):
            replacement = self.intake(record, content="Violet synthetic alternate version.")
            self.assertTrue(self.source(replacement)["clinvar_version_requirement"]["approval_blocked"])
            self.assertEqual(self.approve(replacement).status_code, 409)
        self.assertEqual(self.source(source)["status"], "approved")
        matching = self.intake(latest, content="Violet updated synthetic excerpt.")
        self.approve(matching).raise_for_status()

    def test_startup_reconciles_preupgrade_confirmed_enriched_observation(self):
        summary = self.summary()
        primary = self.intake(summary)
        self.approve(primary).raise_for_status()
        alias = self.manual(VCV)
        enriched = self.enrich(summary).json()["records"][0]
        with patch("dev_knowledge._withdraw_clinvar_aliases", return_value=0):
            self.observe(primary, enriched).raise_for_status()
        self.assertEqual(self.source(alias)["status"], "approved")
        init_knowledge_schema(self.engine)
        self.assertEqual(self.source(alias)["status"], "revoked")
        self.assertEqual(self.history(primary).json()["count"], 1)
        self.assertEqual(self.history(alias).json()["count"], 0)
        self.assertEqual(self.approve(self.manual(ALIAS, approved=False)).status_code, 409)
