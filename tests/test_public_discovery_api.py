"""Authenticated synthetic development integration for metadata-only discovery."""
import os
import unittest
from unittest.mock import AsyncMock, patch
from sqlalchemy import text

from tests import test_dev_knowledge as fixture


class DiscoveryAPITests(unittest.TestCase):
    setUp = fixture.KnowledgeTests.setUp
    login = fixture.KnowledgeTests.login

    def test_clinician_catalog_opt_in_fixed_topics_and_cross_provider_cooldown(self):
        path = "/api/dev/knowledge/discovery"
        catalog = self.client.get(path + "/catalog").json()
        self.assertEqual(len(catalog["specialties"]), 56)
        self.assertEqual({p["id"] for p in catalog["providers"]}, {"pubmed", "clinvar", "clinicaltrials"})
        with patch.dict(os.environ, {"RAPHAEL_ENABLE_PUBLIC_DISCOVERY": "0"}), patch(
                "pubmed.discovery.discover", new_callable=AsyncMock) as provider:
            self.assertEqual(self.client.post(path+"/pubmed", json={"specialty":"genomic_medicine"}).status_code, 503)
            provider.assert_not_awaited()
        with patch.dict(os.environ, {"RAPHAEL_ENABLE_PUBLIC_DISCOVERY": "1"}), patch(
                "pubmed.discovery.discover", new=AsyncMock(return_value={"records":[], "clinical_evidence":False, "indexed":False})) as provider, patch(
                "pubmed.research_registries.discover_clinvar", new_callable=AsyncMock) as clinvar:
            for route, body in (("pubmed", {"specialty":"genomic_medicine","patient_id":42}),
                                ("pubmed", {"specialty":"patient-specific text"}),
                                ("clinvar", {"specialty":"NCT00000001"}),
                                ("clinicaltrials", {"specialty":"gene_therapy", "limit":True}),
                                ("unknown", {"specialty":"gene_therapy"})):
                self.assertEqual(self.client.post(path+"/"+route, json=body).status_code, 422)
            self.assertEqual(self.client.post(path+"/pubmed", json={"specialty":"genomic_medicine"}).status_code, 200)
            self.assertEqual(self.client.post(path+"/clinvar", json={"specialty":"hbb"}).status_code, 429)
            provider.assert_awaited_once_with("genomic_medicine", 10)
            clinvar.assert_not_awaited()
            self.assertEqual(self.client.get("/api/dev/knowledge/sources").json(), [])
            self.login("patient")
            self.assertEqual(self.client.get(path+"/catalog").status_code, 403)
            self.assertEqual(self.client.post(path+"/clinvar", json={"specialty":"hbb"}).status_code, 403)
            self.login("admin")
            self.assertEqual(self.client.post(path+"/clinicaltrials", json={"specialty":"gene_therapy"}).status_code, 403)

    def test_successful_trials_discovery_does_not_create_evidence(self):
        path = "/api/dev/knowledge/discovery/clinicaltrials"
        candidate = {"provider":"clinicaltrials", "records":[{"id":"NCT00000001"}], "clinical_evidence":False, "indexed":False}
        with patch.dict(os.environ, {"RAPHAEL_ENABLE_PUBLIC_DISCOVERY": "1"}), patch(
                "pubmed.research_registries.discover_trials", new=AsyncMock(return_value=candidate)) as provider:
            r = self.client.post(path, json={"specialty":"gene_therapy", "limit":2})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json(), candidate)
            provider.assert_awaited_once_with("gene_therapy", 2)
            self.assertEqual(self.client.get("/api/dev/knowledge/sources").json(), [])
            self.assertEqual(self.client.post("/api/dev/knowledge/search", json={"query":"NCT00000001"}).json()["results"], [])
            with self.engine.connect() as c:
                self.assertEqual(c.execute(text("SELECT COUNT(*) FROM dev_evidence_chunks")).scalar(), 0)
                self.assertEqual(c.execute(text("SELECT COUNT(*) FROM dev_audit WHERE event='clinicaltrials_bibliographic_discovery'")).scalar(), 1)

    def test_session_revocation_during_read_discards_result(self):
        async def revoke(*args):
            with self.engine.begin() as c:
                c.execute(text("DELETE FROM dev_sessions"))
            return {"records":[{"id":"111"}], "indexed":False}
        with patch.dict(os.environ, {"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}), patch(
                "pubmed.research_registries.discover_clinvar", new=AsyncMock(side_effect=revoke)):
            r = self.client.post("/api/dev/knowledge/discovery/clinvar", json={"specialty":"hbb"})
            self.assertEqual(r.status_code, 401)
            self.assertNotIn("records", r.json())

    def test_provider_failure_generic_and_fail_closed(self):
        with patch.dict(os.environ, {"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}), patch(
                "pubmed.research_registries.discover_clinvar", new=AsyncMock(side_effect=RuntimeError("synthetic provider secret"))):
            r = self.client.post("/api/dev/knowledge/discovery/clinvar", json={"specialty":"hbb"})
            self.assertEqual(r.status_code, 503)
            self.assertNotIn("synthetic provider secret", r.text)
            self.assertEqual(self.client.get("/api/dev/knowledge/sources").json(), [])
