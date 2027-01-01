"""Authenticated synthetic development integration for metadata-only discovery."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from sqlalchemy import text

from tests import test_dev_knowledge as fixture
from tests.test_discovery_provenance import discovery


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
                "pubmed.discovery.discover", new=AsyncMock(return_value=dict(discovery("pubmed","genomic_medicine","123"), records=[]))) as provider, patch(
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
        candidate = discovery()
        with patch.dict(os.environ, {"RAPHAEL_ENABLE_PUBLIC_DISCOVERY": "1"}), patch(
                "pubmed.research_registries.discover_trials", new=AsyncMock(return_value=candidate)) as provider:
            r = self.client.post(path, json={"specialty":"gene_therapy", "limit":2})
            self.assertEqual(r.status_code, 200)
            returned = r.json()
            self.assertEqual(returned["provider"], candidate["provider"])
            self.assertEqual(returned["records"][0]["metadata_sha256"], candidate["records"][0]["metadata_sha256"])
            self.assertEqual(len(returned["records"][0]["discovery_receipt"]), 43)
            provider.assert_awaited_once_with("gene_therapy", 2)
            self.assertEqual(self.client.get("/api/dev/knowledge/sources").json(), [])
            self.assertEqual(self.client.post("/api/dev/knowledge/search", json={"query":"NCT00000001"}).json()["results"], [])
            with self.engine.connect() as c:
                self.assertEqual(c.execute(text("SELECT COUNT(*) FROM dev_evidence_chunks")).scalar(), 0)
                self.assertEqual(c.execute(text("SELECT COUNT(*) FROM dev_audit WHERE event='clinicaltrials_bibliographic_discovery'")).scalar(), 1)

    def test_mismatched_fixed_query_cannot_mint_or_stage_receipt(self):
        for tick,(provider,topic,identifier,target) in enumerate((
                ("pubmed","cardiology","123","pubmed.discovery.discover"),
                ("clinvar","brca2","123","pubmed.research_registries.discover_clinvar"),
                ("clinicaltrials","cardiology","NCT00000001","pubmed.research_registries.discover_trials")),1):
            data=discovery(provider,topic,identifier)
            data["query"]="Synthetic unrelated query"
            with patch("dev_knowledge.time",SimpleNamespace(monotonic=lambda:tick*10)),patch.dict(
                    os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch(
                    target,new=AsyncMock(return_value=data)) as connector:
                response=self.client.post("/api/dev/knowledge/discovery/"+provider,json={"specialty":topic})
                connector.assert_awaited_once_with(topic,10)
                self.assertEqual(response.status_code,503,response.text)
                self.assertNotIn("Synthetic unrelated query",response.text)
                self.assertNotIn("discovery_receipt",response.text)
        self.assertEqual(self.client.get("/api/dev/knowledge/sources").json(),[])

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

    def get_candidate(self, provider="clinicaltrials", topic="gene_therapy", identifier="NCT00000001"):
        target = {"clinicaltrials":"pubmed.research_registries.discover_trials",
                  "clinvar":"pubmed.research_registries.discover_clinvar",
                  "pubmed":"pubmed.discovery.discover"}[provider]
        with patch.dict(os.environ, {"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}), patch(
                target, new=AsyncMock(return_value=discovery(provider,topic,identifier))):
            r=self.client.post("/api/dev/knowledge/discovery/"+provider,json={"specialty":topic})
            self.assertEqual(r.status_code,200,r.text)
            return r.json()["records"][0]

    def intake_payload(self, record, **updates):
        return {"title":"Synthetic excerpt","url":record["url"],"content":"Violet synthetic calibrator excerpt, not medical evidence.",
                "org":"Synthetic fixture","permission_attested":True,"license_declaration":"Test-owned synthetic fixture.",
                "discovery_receipt":record["discovery_receipt"],**updates}

    def test_linked_intake_is_pending_version_bound_and_resolves_provenance(self):
        item=self.get_candidate("clinvar","hbb","123")
        path="/api/dev/knowledge/sources"
        body=self.intake_payload(item)
        with self.engine.connect() as c:
            self.assertEqual(c.execute(text("SELECT COUNT(*) FROM dev_evidence_discovery")).scalar(),0)
        r=self.client.post(path,json=body);self.assertEqual(r.status_code,200,r.text)
        source=r.json();self.assertEqual(source["status"],"pending")
        self.assertEqual(source["discovery_provenance"]["record"]["metadata_sha256"],item["metadata_sha256"])
        self.assertNotIn(item["discovery_receipt"],r.text)
        self.assertEqual(self.client.post(path,json=body).json()["id"],source["id"])
        self.assertEqual(self.client.post("/api/dev/knowledge/search",json={"query":"violet"}).json()["results"],[])
        review=path+"/"+str(source["id"])+"/approve"
        for payload in ({},{"version_sha256":"0"*64,"provenance_reviewed":True},
                        {"version_sha256":source["version_sha256"],"provenance_reviewed":False}):
            self.assertEqual(self.client.post(review,json=payload).status_code,409)
        confirmation={"version_sha256":source["version_sha256"],"provenance_reviewed":True}
        self.assertEqual(self.client.post(review,json=confirmation).status_code,200)
        hit=self.client.post("/api/dev/knowledge/search",json={"query":"violet"}).json()["results"][0]
        self.assertEqual(hit["discovery_provenance"],source["discovery_provenance"])
        # Existing model/patient retrieval callers must not get registry metadata.
        from dev_knowledge import search_evidence
        model_hit=search_evidence(self.engine,"alpha","violet")[0]
        self.assertNotIn("discovery_provenance",model_hit)
        self.assertNotIn("metadata_sha256",str(model_hit))
        self.assertEqual(self.client.get(hit["citation_path"]).json()["discovery_provenance"],source["discovery_provenance"])
        self.client.post(path+"/"+str(source["id"])+"/revoke",json={}).raise_for_status()
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,404)
        self.assertEqual(self.client.post(review,json=confirmation).status_code,409)
        self.assertEqual(self.client.get(path+"/"+str(source["id"])).json()["discovery_provenance"],source["discovery_provenance"])

    def test_receipt_cannot_be_forged_rebound_or_shared_across_sessions(self):
        item=self.get_candidate()
        path="/api/dev/knowledge/sources"
        for body in (self.intake_payload(item,discovery_receipt="x"*43),
                     self.intake_payload(item,url="https://example.org/other"),
                     self.intake_payload(item,permission_attested=False),
                     self.intake_payload(item,discovery_provenance={"arbitrary":"fake"})):
            self.assertIn(self.client.post(path,json=body).status_code,(409,422))
        self.login("outsider","beta")
        self.assertEqual(self.client.post(path,json=self.intake_payload(item)).status_code,409)
        self.login()
        self.assertEqual(self.client.post(path,json=self.intake_payload(item)).status_code,409)
        self.assertEqual(self.client.get(path).json(),[])

    def test_manual_intake_stays_compatible_and_linked_version_cannot_roll_back(self):
        item=self.get_candidate("pubmed","genomic_medicine","123")
        path="/api/dev/knowledge/sources"
        body=self.intake_payload(item)
        first=self.client.post(path,json=body).json()
        manual=dict(body);manual.pop("discovery_receipt")
        second=self.client.post(path,json=manual).json()
        self.assertIsNone(second["discovery_provenance"])
        self.assertNotEqual(first["version_sha256"],second["version_sha256"])
        self.client.post(path+"/"+str(second["id"])+"/approve",json={}).raise_for_status()
        self.assertEqual(self.client.post(path+"/"+str(first["id"])+"/approve",json={
            "version_sha256":first["version_sha256"],"provenance_reviewed":True}).status_code,409)

    def test_corrupted_snapshot_fails_review_without_indexing(self):
        item=self.get_candidate()
        path="/api/dev/knowledge/sources"
        response=self.client.post(path,json=self.intake_payload(item))
        response.raise_for_status()
        source=response.json()
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_evidence_discovery SET snapshot_json='{}' WHERE source_id=:id"),{"id":source["id"]})
        self.assertEqual(self.client.post(path+"/"+str(source["id"])+"/approve",json={
            "version_sha256":source["version_sha256"],"provenance_reviewed":True}).status_code,409)
        self.assertEqual(self.client.post("/api/dev/knowledge/search",json={"query":"violet"}).json()["results"],[])
        with self.engine.connect() as c:
            self.assertEqual(c.execute(text("SELECT status FROM dev_evidence_sources WHERE id=:id"),{"id":source["id"]}).scalar(),"pending")
