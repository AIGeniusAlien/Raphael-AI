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

    def test_inventory_zero_manual_pending_approval_supersession_and_revocation(self):
        empty = self.inventory()
        self.assertEqual(sum(len(p["topics"]) for p in empty["providers"]), 64)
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
