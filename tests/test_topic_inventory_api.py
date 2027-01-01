"""Authenticated synthetic topic inventory and approved-only scoped FTS."""
import os
import unittest
from unittest.mock import AsyncMock, patch

from sqlalchemy import text
from tests import test_evidence_monitoring_api as base
from tests import test_registry_exact_check_api as registry
from tests.test_discovery_provenance import discovery

ROOT = base.ROOT


class DiscoveryInventoryAPITests(unittest.TestCase):
    setUp = base.MonitoringAPITests.setUp
    login = base.MonitoringAPITests.login
    intake = base.MonitoringAPITests.intake
    approve = base.MonitoringAPITests.approve
    observe = base.MonitoringAPITests.observe
    source = base.MonitoringAPITests.source
    clock = registry.RegistryExactAPITests.clock

    def candidate(self, provider, topic, identifier, at="2026-01-01T00:00:00Z", **record_fields):
        target = {"pubmed": "pubmed.discovery.discover",
                  "clinvar": "pubmed.research_registries.discover_clinvar",
                  "clinicaltrials": "pubmed.research_registries.discover_trials"}[provider]
        result = discovery(provider, topic, identifier, **record_fields)
        result["retrieved_at"] = at
        with self.clock(), patch.dict(os.environ, {"RAPHAEL_ENABLE_PUBLIC_DISCOVERY": "1"}), patch(
                target, new=AsyncMock(return_value=result)):
            response = self.client.post(ROOT+"/discovery/"+provider, json={"specialty": topic})
            self.assertEqual(response.status_code, 200, response.text)
            return response.json()["records"][0]

    def inventory(self):
        with patch.dict(os.environ, {"RAPHAEL_ENABLE_PUBLIC_DISCOVERY": "0"}):
            response = self.client.get(ROOT+"/discovery/inventory")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertFalse(data["clinical_coverage"])
        self.assertEqual(data["external_connectors"], "not invoked")
        return data

    def topic(self, provider, topic):
        data = self.inventory()
        return next(t for p in data["providers"] if p["id"] == provider for t in p["topics"] if t["id"] == topic)

    def counts(self, provider, topic):
        return self.topic(provider, topic)["source_versions_by_status"]

    def search(self, provider=None, topic=None, **changes):
        body = {"query": "violet", **changes}
        if provider is not None:
            body["discovery_scope"] = {"provider": provider, "topic": topic}
        response = self.client.post(ROOT+"/search", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        if provider:
            self.assertEqual(response.json()["discovery_scope"], {"provider": provider, "topic": topic})
        return response.json()["results"]

    def test_new_registry_topics_remain_pending_until_exact_review_and_are_scoped(self):
        for provider, topic, identifier, other, fields in (
            ("clinicaltrials", "cardiology", "NCT00000001", "gene_therapy", {}),
            ("clinicaltrials", "prime_editing", "NCT00000002", "base_editing", {}),
            ("clinvar", "brca2", "123", "brca1",
             {"accession_reported":"VCV000000123", "vcv_accession_version_reported":"VCV000000123.2"}),
        ):
            with self.subTest(provider=provider, topic=topic):
                candidate=self.candidate(provider, topic, identifier, **fields)
                self.assertEqual(self.counts(provider, topic)["pending"], 0)
                source=self.intake(candidate)
                self.assertEqual(self.counts(provider, topic)["pending"], 1)
                self.assertEqual(self.search(provider, topic), [])
                failed=self.client.post(f"{ROOT}/sources/{source['id']}/approve",
                                        json={"version_sha256":"0"*64,"provenance_reviewed":True})
                self.assertEqual(failed.status_code,409)
                self.approve(source).raise_for_status()
                hits=self.search(provider, topic)
                self.assertEqual([h["source_id"] for h in hits], [source["id"]])
                self.assertEqual(self.search(provider, other), [])
                self.assertEqual(self.counts(provider, topic)["approved"], 1)
                self.assertEqual(self.client.get(hits[0]["citation_path"]).status_code,200)
                self.client.post(f"{ROOT}/sources/{source['id']}/revoke",json={}).raise_for_status()
                self.assertEqual(self.counts(provider, topic)["revoked"], 1)
                self.assertEqual(self.search(provider, topic), [])
                self.assertEqual(self.client.get(hits[0]["citation_path"]).status_code,404)

    def test_inventory_zero_manual_pending_approval_supersession_and_revocation(self):
        empty = self.inventory()
        self.assertEqual(sum(len(p["topics"]) for p in empty["providers"]), 128)
        self.assertEqual(empty["manual_source_versions_by_status"]["approved"], 0)
        manual = self.intake({"url": "https://example.org/synthetic"}, linked=False)
        self.approve(manual).raise_for_status()
        candidate = self.candidate("pubmed", "genomic_medicine", "123")
        self.assertEqual(self.counts("pubmed", "genomic_medicine")["pending"], 0)
        pending = self.intake(candidate)
        self.assertEqual(self.counts("pubmed", "genomic_medicine")["pending"], 1)
        self.assertEqual(self.search("pubmed", "genomic_medicine"), [])
        self.approve(pending).raise_for_status()
        self.assertEqual(self.counts("pubmed", "genomic_medicine")["approved"], 1)
        newer = self.intake(self.candidate("pubmed", "gene_therapy_research", "123",
                           at="2026-02-01T00:00:00Z"), content="Violet synthetic replacement.")
        self.approve(newer).raise_for_status()
        self.assertEqual(self.counts("pubmed", "genomic_medicine")["superseded"], 1)
        self.assertEqual(self.search("pubmed", "genomic_medicine"), [])
        hits = self.search("pubmed", "gene_therapy_research")
        self.assertEqual([hit["source_id"] for hit in hits], [newer["id"]])
        self.client.post(f"{ROOT}/sources/{newer['id']}/revoke", json={}).raise_for_status()
        self.assertEqual(self.counts("pubmed", "gene_therapy_research")["revoked"], 1)
        self.assertEqual(self.search("pubmed", "gene_therapy_research"), [])
        self.assertEqual(self.inventory()["manual_source_versions_by_status"]["approved"], 1)
        self.assertEqual(self.client.get(hits[0]["citation_path"]).status_code, 404)

    def test_scope_filters_before_limit_and_keeps_providers_and_tenants_separate(self):
        manual = self.intake({"url": "https://example.org/synthetic"}, linked=False)
        self.approve(manual).raise_for_status()
        trial = self.intake(self.candidate("clinicaltrials", "gene_therapy", "NCT00000001"))
        self.approve(trial).raise_for_status()
        clinvar = self.intake(self.candidate("clinvar", "hbb", "123",
                         accession_reported="VCV000000123", vcv_accession_version_reported="VCV000000123.2"))
        self.approve(clinvar).raise_for_status()
        pubmed = self.intake(self.candidate("pubmed", "gene_therapy_research", "456"))
        self.approve(pubmed).raise_for_status()
        pending = self.intake(self.candidate("clinicaltrials", "gene_therapy", "NCT00000002"))
        self.assertEqual(self.topic("clinvar", "hbb")["approved_efetch_version_sources"], 1)
        for provider, topic, expected in (("clinicaltrials", "gene_therapy", trial),
                                          ("clinvar", "hbb", clinvar),
                                          ("pubmed", "gene_therapy_research", pubmed)):
            hits = self.search(provider, topic, top_k=1)
            self.assertEqual([h["source_id"] for h in hits], [expected["id"]])
            citation = self.client.get(hits[0]["citation_path"]);citation.raise_for_status()
            self.assertEqual(citation.json()["discovery_provenance"]["topic"], topic)
        self.assertEqual({h["source_id"] for h in self.search()}, {manual["id"], trial["id"], clinvar["id"], pubmed["id"]})
        self.assertEqual(self.counts("clinicaltrials", "gene_therapy")["pending"], 1)
        trial_hit = self.search("clinicaltrials", "gene_therapy")[0]
        self.login("outsider", "beta")
        self.assertEqual(self.search("clinicaltrials", "gene_therapy"), [])
        self.assertEqual(self.counts("clinicaltrials", "gene_therapy")["approved"], 0)
        self.assertEqual(self.client.get(trial_hit["citation_path"]).status_code, 404)

    def test_observation_never_relabels_original_scope_and_quarantine_withdraws(self):
        source = self.intake(self.candidate("clinicaltrials", "gene_therapy", "NCT00000001"))
        self.approve(source).raise_for_status()
        candidate = self.candidate("clinicaltrials", "base_editing", "NCT00000001",
                                   at="2026-02-01T00:00:00Z", overall_status_reported="SYNTHETIC_CHANGED")
        self.assertEqual(self.counts("clinicaltrials", "base_editing")["pending"], 0)
        self.assertEqual(self.observe(source, candidate, confirm_quarantine_if_changed=False).status_code, 422)
        self.assertEqual(self.counts("clinicaltrials", "gene_therapy")["approved"], 1)
        self.observe(source, candidate).raise_for_status()
        self.assertEqual(self.counts("clinicaltrials", "gene_therapy")["revoked"], 1)
        self.assertEqual(self.counts("clinicaltrials", "base_editing")["revoked"], 0)
        self.assertEqual(self.search("clinicaltrials", "gene_therapy"), [])

    def test_invalid_scope_combination_and_role_guards(self):
        for scope in ({"provider": "clinvar", "topic": "gene_therapy"},
                      {"provider": "pubmed", "topic": "private free text"},
                      {"provider": "unknown", "topic": "hbb"},
                      {"provider": "clinvar", "topic": "hbb", "patient_id": 1}):
            self.assertEqual(self.client.post(ROOT+"/search", json={"query": "violet", "discovery_scope": scope}).status_code, 422)
        scoped = {"query": "violet", "use_terms": True, "discovery_scope": {"provider": "clinvar", "topic": "hbb"}}
        self.assertEqual(self.client.post(ROOT+"/search", json=scoped).status_code, 422)
        for account in ("patient", "admin"):
            self.login(account)
            self.assertEqual(self.client.get(ROOT+"/discovery/inventory").status_code, 403)
            self.assertEqual(self.client.post(ROOT+"/search", json={"query": "violet",
                "discovery_scope": {"provider": "clinvar", "topic": "hbb"}}).status_code, 403)

    def test_corrupt_snapshot_cannot_count_or_retrieve_and_bound_never_reports_partial_totals(self):
        source = self.intake(self.candidate("clinicaltrials", "gene_therapy", "NCT00000001"))
        self.approve(source).raise_for_status()
        other = self.intake(self.candidate("clinicaltrials", "gene_therapy", "NCT00000002"))
        with patch("dev_knowledge.MAX_LINKED_VERSIONS", 1):
            response = self.client.get(ROOT+"/discovery/inventory")
        self.assertEqual(response.status_code, 409)
        self.assertNotIn("providers", response.json())
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_evidence_discovery SET snapshot_sha256=:h WHERE source_id=:id"),
                      {"h": "0"*64, "id": source["id"]})
        self.assertEqual(self.client.get(ROOT+"/discovery/inventory").status_code, 409)
        response = self.client.post(ROOT+"/search", json={"query": "violet",
            "discovery_scope": {"provider": "clinicaltrials", "topic": "gene_therapy"}})
        self.assertEqual(response.status_code, 409)
        self.assertNotIn("results", response.json())

    def assert_inventory_blocked(self):
        for endpoint in ("/discovery/inventory", "/status"):
            response = self.client.get(ROOT+endpoint)
            self.assertEqual(response.status_code, 409, response.text)
            for key in ("providers", "approved_chunks", "source_versions_by_status"):
                self.assertNotIn(key, response.json())

    def test_shared_aggregate_and_integrity_reject_missing_snapshot_without_relabeling(self):
        manual = self.intake({"url": "https://example.org/synthetic"}, linked=False)
        linked = self.intake(self.candidate("clinvar", "hbb", "123"))
        self.approve(manual).raise_for_status()
        self.approve(linked).raise_for_status()
        inventory = self.inventory()
        status = self.client.get(ROOT+"/status").json()
        self.assertEqual(inventory["integrity_status"], "consistent")
        self.assertEqual(status["integrity_status"], "consistent")
        self.assertEqual(status["approved_chunks"], inventory["approved_chunks"])
        self.assertEqual(status["source_versions_by_status"], {"approved": 2})
        with self.engine.begin() as c:
            c.execute(text("DELETE FROM dev_evidence_discovery WHERE source_id=:id"), {"id": linked["id"]})
        self.assert_inventory_blocked()
        self.login("outsider", "beta")
        self.assertEqual(self.inventory()["approved_chunks"], 0)

    def test_corrupt_manual_chunk_and_workspace_budget_withhold_entire_inventory(self):
        source = self.intake({"url": "https://example.org/synthetic"}, linked=False)
        self.approve(source).raise_for_status()
        for limit in ("MAX_INVENTORY_VERSIONS", "MAX_INVENTORY_CHUNKS", "MAX_INVENTORY_BYTES"):
            with patch("dev_knowledge."+limit, 0):
                self.assert_inventory_blocked()
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_evidence_chunks SET body='altered synthetic text' WHERE source_id=:id"), {"id": source["id"]})
        self.assert_inventory_blocked()
        self.assertEqual(self.source(source)["status"], "approved")

    def test_index_missing_duplicate_changed_and_pending_membership(self):
        source = self.intake({"url": "https://example.org/synthetic"}, linked=False)
        self.approve(source).raise_for_status()
        pending = self.intake({"url": "https://example.org/pending"}, linked=False)
        mutations = [
            ("DELETE FROM dev_evidence_fts WHERE chunk_id IN (SELECT chunk_id FROM dev_evidence_chunks WHERE source_id=:id)", source["id"]),
            ("INSERT INTO dev_evidence_fts(chunk_id,title,body) SELECT ch.chunk_id,s.title,ch.body FROM dev_evidence_chunks ch JOIN dev_evidence_sources s ON s.id=ch.source_id WHERE s.id=:id", source["id"]),
            ("UPDATE dev_evidence_fts SET title='altered' WHERE chunk_id IN (SELECT chunk_id FROM dev_evidence_chunks WHERE source_id=:id)", source["id"]),
            ("INSERT INTO dev_evidence_fts(chunk_id,title,body) SELECT ch.chunk_id,s.title,ch.body FROM dev_evidence_chunks ch JOIN dev_evidence_sources s ON s.id=ch.source_id WHERE s.id=:id", pending["id"]),
        ]
        for sql, identifier in mutations:
            with self.subTest(sql=sql):
                with self.engine.begin() as c:
                    c.execute(text(sql), {"id": identifier})
                self.assert_inventory_blocked()
                with self.engine.begin() as c:
                    c.execute(text("DELETE FROM dev_evidence_fts WHERE chunk_id IN (SELECT chunk_id FROM dev_evidence_chunks WHERE source_id=:id)"), {"id": pending["id"]})
                self.approve(source).raise_for_status()
                self.assertEqual(self.inventory()["approved_chunks"], 1)

    def test_reactivated_trial_alias_cannot_report_as_approved(self):
        alias = self.intake({"url": "https://www.clinicaltrials.gov/ct2/show/NCT00000001"}, linked=False)
        self.approve(alias).raise_for_status()
        hit = self.search()[0]
        source = self.intake(self.candidate("clinicaltrials", "gene_therapy", "NCT00000001"))
        self.approve(source).raise_for_status()
        changed = self.candidate("clinicaltrials", "gene_therapy", "NCT00000001",
                                 at="2026-02-01T00:00:00Z", overall_status_reported="SYNTHETIC_CHANGED")
        self.observe(source, changed).raise_for_status()
        self.assertEqual(self.inventory()["approved_chunks"], 0)
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_evidence_sources SET status='approved' WHERE id=:id"), {"id": alias["id"]})
            c.execute(text("INSERT INTO dev_evidence_fts(chunk_id,title,body) SELECT ch.chunk_id,s.title,ch.body FROM dev_evidence_chunks ch JOIN dev_evidence_sources s ON s.id=ch.source_id WHERE s.id=:id"), {"id": alias["id"]})
        self.assert_inventory_blocked()
        self.assertEqual(self.client.post(ROOT+"/search", json={"query": "violet"}).status_code, 409)
        self.assertEqual(self.client.get(hit["citation_path"]).status_code, 409)

    def test_observation_budget_and_corrupt_latest_snapshot(self):
        source = self.intake(self.candidate("clinicaltrials", "gene_therapy", "NCT00000001"))
        self.approve(source).raise_for_status()
        next_record = self.candidate("clinicaltrials", "gene_therapy", "NCT00000001", at="2026-02-01T00:00:00Z")
        self.observe(source, next_record).raise_for_status()
        with patch("dev_knowledge.MAX_INVENTORY_OBSERVATIONS", 0):
            self.assert_inventory_blocked()
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_evidence_observations SET snapshot_sha256=:hash WHERE source_id=:id"),
                      {"hash": "0"*64, "id": source["id"]})
        self.assert_inventory_blocked()

    def test_source_body_and_review_tenant_are_checked(self):
        source = self.intake({"url": "https://example.org/synthetic"}, linked=False)
        self.approve(source).raise_for_status()
        with self.engine.begin() as c:
            reviewer = c.execute(text("SELECT reviewed_by FROM dev_evidence_sources WHERE id=:id"), {"id": source["id"]}).scalar()
            c.execute(text("UPDATE dev_evidence_sources SET reviewed_by=(SELECT id FROM dev_users WHERE tenant='beta' AND username='outsider') WHERE id=:id"), {"id": source["id"]})
        self.assert_inventory_blocked()
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_evidence_sources SET reviewed_by=:reviewer,body='altered synthetic excerpt' WHERE id=:id"),
                      {"reviewer": reviewer, "id": source["id"]})
        self.assert_inventory_blocked()
        response = self.client.post(f"{ROOT}/sources/{source['id']}/revoke", json={})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"], "revoked")

    def test_final_session_recheck_withholds_result_and_audit(self):
        for endpoint in ("/discovery/inventory", "/status"):
            with patch("dev_account.session_active", side_effect=[True, False]) as valid:
                response = self.client.get(ROOT+endpoint)
            self.assertEqual(response.status_code, 401, response.text)
            self.assertNotIn("approved_chunks", response.json())
            self.assertEqual(valid.call_count, 2)
        with self.engine.connect() as c:
            self.assertEqual(c.execute(text("SELECT count(*) FROM dev_audit WHERE event='read_discovery_inventory'")).scalar(), 0)

    def test_scoped_search_checks_matched_lineage_before_scope_excludes_deleted_snapshot(self):
        linked = self.intake(self.candidate("clinicaltrials", "gene_therapy", "NCT00000001"))
        self.approve(linked).raise_for_status()
        hit = self.search("clinicaltrials", "gene_therapy")[0]
        with self.engine.begin() as c:
            c.execute(text("DELETE FROM dev_evidence_discovery WHERE source_id=:id"), {"id": linked["id"]})
        response = self.client.post(ROOT+"/search", json={"query":"violet","discovery_scope":{
            "provider":"clinicaltrials","topic":"gene_therapy"}})
        self.assertEqual(response.status_code, 409, response.text)
        self.assertNotIn("results", response.json())
        self.assertEqual(self.client.get(hit["citation_path"]).status_code, 409)
