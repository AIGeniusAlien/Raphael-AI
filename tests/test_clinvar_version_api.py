"""Authenticated version provenance workflow, synthetic providers only."""
import os
from sqlalchemy import text
import unittest
from unittest.mock import AsyncMock, patch

from tests import test_registry_exact_check_api as fixtures

ROOT=fixtures.ROOT
from tests.test_clinvar_version import xml
from tests.test_registry_exact_check import clinvar_item
from pubmed import research_registries as registries
from pubmed.provenance import canonical_json, sha256


class ClinVarVersionAPITests(unittest.TestCase):
    setUp=fixtures.RegistryExactAPITests.setUp
    login=fixtures.RegistryExactAPITests.login
    intake=fixtures.RegistryExactAPITests.intake
    approve=fixtures.RegistryExactAPITests.approve
    observe=fixtures.RegistryExactAPITests.observe
    history=fixtures.RegistryExactAPITests.history
    hits=fixtures.RegistryExactAPITests.hits
    source=fixtures.RegistryExactAPITests.source
    clock=fixtures.RegistryExactAPITests.clock
    check=fixtures.RegistryExactAPITests.check

    def summary(self,at="2026-01-01T00:00:00Z"):
        record=registries.clinvar_record("123",clinvar_item(accession="VCV000000123"))
        data=registries.envelope("clinvar","hbb","Synthetic",registries.CLINVAR_TOPICS["hbb"][1],[record],[],"Synthetic")
        data["retrieved_at"]=at
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch.object(
                registries,"discover_clinvar",new=AsyncMock(return_value=data)):
            r=self.client.post(ROOT+"/discovery/clinvar",json={"specialty":"hbb"})
            self.assertEqual(r.status_code,200,r.text)
            return r.json()["records"][0]

    def enrich(self,candidate,version="2",**changes):
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch.object(
                registries,"esummary_clinvar",new=AsyncMock(return_value={
                    "result":{"123":clinvar_item(accession="VCV000000123")}})),patch.object(
                registries,"efetch_clinvar_xml",new=AsyncMock(return_value=xml(version))) as fetch:
            r=self.client.post(ROOT+"/discovery/clinvar/version-candidate",json={
                "discovery_receipt":candidate["discovery_receipt"],**changes})
            if r.status_code==200:fetch.assert_awaited_once_with("123")
            else:fetch.assert_not_awaited()
            return r

    def approved(self):
        candidate=self.summary()
        enriched=self.enrich(candidate);enriched.raise_for_status()
        record=enriched.json()["records"][0]
        pending=self.intake(record)
        self.assertEqual(pending["status"],"pending");self.assertEqual(self.hits(),[])
        self.approve(pending).raise_for_status()
        return self.source(pending),candidate

    def test_enrichment_pending_review_and_exact_version_observation(self):
        source,summary=self.approved()
        provenance=source["discovery_provenance"]
        self.assertEqual(provenance["record"]["vcv_accession_version_reported"],"VCV000000123.2")
        origin=provenance["discovery_origin"]
        self.assertEqual(origin["snapshot"]["query"],"HBB[gene]")
        self.assertEqual(origin["snapshot"]["record"]["metadata_sha256"],summary["metadata_sha256"])
        self.assertEqual(origin["snapshot"]["topic"],"hbb")
        self.assertEqual(origin["snapshot_sha256"],sha256(canonical_json(origin["snapshot"])))
        self.assertNotIn(summary["discovery_receipt"],canonical_json(provenance))
        self.assertEqual(self.observe(source,self.summary("2026-12-31T23:59:59Z")).status_code,409)
        hit=self.hits()[0]
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch.object(
                registries,"esummary_clinvar",new=AsyncMock(return_value={
                    "result":{"123":clinvar_item(accession="VCV000000123")}})),patch.object(
                registries,"efetch_clinvar_xml",new=AsyncMock(return_value=xml("3"))) as fetch:
            r=self.check(source);r.raise_for_status();fetch.assert_awaited_once_with("123")
            self.assertTrue(r.json()["observation_only"])
        candidate=r.json()["records"][0]
        self.assertEqual(candidate["vcv_accession_version_reported"],"VCV000000123.3")
        self.assertEqual(self.source(source)["status"],"approved")
        self.assertEqual(self.enrich(candidate).status_code,409)
        self.observe(source,candidate).raise_for_status()
        self.assertEqual(self.source(source)["status"],"revoked")
        self.assertEqual(self.hits(),[])
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,404)

    def test_no_summary_or_manual_downgrade_after_review(self):
        source,summary=self.approved()
        for linked in (True,False):
            pending=self.intake(summary,linked=linked,content="Violet synthetic replacement "+str(linked))
            self.assertEqual(self.approve(pending).status_code,409)
        self.assertEqual(self.source(source)["status"],"approved")

    def test_guards_scope_role_extra_fields_and_disabled(self):
        candidate=self.summary()
        self.assertEqual(self.enrich(candidate,identifier="456").status_code,422)
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"0"}):
            self.assertEqual(self.client.post(ROOT+"/discovery/clinvar/version-candidate",json={
                "discovery_receipt":candidate["discovery_receipt"]}).status_code,503)
        self.login("outsider","beta")
        self.assertEqual(self.enrich(candidate).status_code,409)
        self.login("patient")
        self.assertEqual(self.enrich(candidate).status_code,403)

    def test_upgrade_observation_quarantine_requires_enriched_replacement(self):
        summary=self.summary()
        source=self.intake(summary);self.approve(source).raise_for_status()
        enriched=self.enrich(summary).json()["records"][0]
        self.observe(source,enriched).raise_for_status()
        self.assertEqual(self.source(source)["status"],"revoked")
        pending=self.intake(self.summary("2026-12-31T23:59:59Z"),content="Synthetic summary-only replacement.")
        self.assertEqual(self.approve(pending).status_code,409)
        replacement=self.intake(enriched,content="Synthetic enriched replacement.")
        self.approve(replacement).raise_for_status()

    def test_mismatched_exact_mode_never_mints_enrichment_receipt(self):
        candidate=self.summary()
        data=registries.envelope("clinvar","hbb","Synthetic","HBB[gene]",
            [registries.fingerprint({**{k:v for k,v in candidate.items()
                      if k not in {"metadata_sha256","discovery_receipt"}},
                      "vcv_accession_version_reported":"VCV000000123.2"})],[],"Synthetic")
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch.object(
                registries,"recheck_clinvar_version",new=AsyncMock(return_value=data)):
            r=self.client.post(ROOT+"/discovery/clinvar/version-candidate",json={
                "discovery_receipt":candidate["discovery_receipt"]})
            self.assertEqual(r.status_code,503,r.text)
            self.assertNotIn("discovery_receipt",r.text)
        self.assertEqual(self.client.get(ROOT+"/sources").json(),[])

    def test_mid_request_opt_out_or_session_revocation_does_not_issue_candidate(self):
        candidate=self.summary()
        async def disable(*args):
            os.environ["RAPHAEL_ENABLE_PUBLIC_DISCOVERY"]="0"
            return xml()
        async def revoke(*args):
            with self.engine.begin() as c:
                c.execute(text("DELETE FROM dev_sessions"))
            return xml()
        for effect,status in ((disable,503),(revoke,401)):
            with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch.object(
                    registries,"esummary_clinvar",new=AsyncMock(return_value={
                        "result":{"123":clinvar_item(accession="VCV000000123")}})),patch.object(
                    registries,"efetch_clinvar_xml",new=AsyncMock(side_effect=effect)):
                response=self.client.post(ROOT+"/discovery/clinvar/version-candidate",json={
                    "discovery_receipt":candidate["discovery_receipt"]})
                self.assertEqual(response.status_code,status,response.text)
                self.assertNotIn("discovery_receipt",response.text)
        self.login()
        self.assertEqual(self.hits(),[])
