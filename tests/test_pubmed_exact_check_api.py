"""Authenticated synthetic exact-source acceptance; provider transport mocked."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from sqlalchemy import text

from tests import test_evidence_monitoring_api as shared
from tests.test_pubmed_exact_check import summary
from tests.test_discovery_provenance import fixed_query
from pubmed.discovery import publication_record
from pubmed.research_registries import envelope

ROOT=shared.ROOT


class ExactPubMedAPITests(unittest.TestCase):
    setUp=shared.MonitoringAPITests.setUp
    login=shared.MonitoringAPITests.login
    intake=shared.MonitoringAPITests.intake
    approve=shared.MonitoringAPITests.approve
    observe=shared.MonitoringAPITests.observe
    history=shared.MonitoringAPITests.history
    hits=shared.MonitoringAPITests.hits
    source=shared.MonitoringAPITests.source

    def clock(self):
        self.tick=getattr(self,"tick",0)+10
        return patch("dev_knowledge.time",SimpleNamespace(monotonic=lambda:self.tick))

    def discovery(self, at="2026-01-01T00:00:00Z"):
        record=publication_record("123",summary())
        data=envelope("pubmed","genomic_medicine","Genomic medicine",fixed_query("pubmed","genomic_medicine"),[record],[],"Synthetic")
        data["retrieved_at"]=at
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch(
                "pubmed.discovery.discover",new=AsyncMock(return_value=data)):
            r=self.client.post(ROOT+"/discovery/pubmed",json={"specialty":"genomic_medicine"})
            self.assertEqual(r.status_code,200,r.text)
            return r.json()["records"][0]

    def initial(self):
        source=self.intake(self.discovery())
        self.approve(source).raise_for_status()
        return self.source(source)

    def check(self,source,**changes):
        return self.client.post(f"{ROOT}/sources/{source['id']}/pubmed-check",json={
            "version_sha256":source["version_sha256"],**changes})

    def lookup(self,source,types=None):
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch(
                "pubmed.discovery.esummary_pubmed",new=AsyncMock(return_value={"result":{"123":summary(types=types)}})) as provider:
            r=self.check(source)
            provider.assert_awaited_once_with(["123"])
            self.assertEqual(r.status_code,200,r.text)
            self.assertTrue(r.json()["observation_only"])
            return r.json()["records"][0]

    def test_concern_receipt_requires_explicit_quarantine_and_is_not_intake_capability(self):
        source=self.initial()
        hit=self.hits()[0]
        record=self.lookup(source,["Review","Retracted Publication"])
        self.assertEqual(record["publication_type_concerns_reported"],["Retracted Publication"])
        self.assertEqual(self.history(source).json()["count"],0)
        self.assertEqual(self.source(source)["status"],"approved")
        forged_intake={"title":"Synthetic","url":record["url"],"content":"Violet synthetic test material only.",
                       "org":"Synthetic","license_declaration":"Test-owned synthetic fixture.","permission_attested":True,
                       "discovery_receipt":record["discovery_receipt"]}
        self.assertEqual(self.client.post(ROOT+"/sources",json=forged_intake).status_code,409)
        self.assertEqual(self.observe(source,record,confirm_quarantine_if_changed=False).status_code,422)
        self.assertEqual(len(self.hits()),1)
        self.observe(source,record).raise_for_status()
        self.assertEqual(self.source(source)["status"],"revoked")
        self.assertEqual(self.hits(),[])
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,404)
        self.assertEqual(self.history(source).json()["observations"][0]["snapshot"]["record"]["publication_type_concerns_reported"],
                         ["Retracted Publication"])

    def test_unchanged_exact_receipt_cannot_be_rebound_to_replacement_version(self):
        source=self.initial()
        record=self.lookup(source)
        updated=self.intake(self.discovery("2026-02-01T00:00:00Z"),content="Violet synthetic replacement excerpt.")
        self.approve(updated).raise_for_status()
        self.assertEqual(self.observe(updated,record).status_code,409)
        self.assertEqual(self.history(updated).json()["count"],0)
        self.assertEqual(self.source(updated)["status"],"approved")
        self.assertEqual(self.source(source)["status"],"superseded")

    def test_disabled_wrong_role_version_tenant_or_provider_do_not_request_external_metadata(self):
        source=self.initial()
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"0"}),patch(
                "pubmed.discovery.esummary_pubmed",new_callable=AsyncMock) as provider:
            self.assertEqual(self.check(source).status_code,503)
            provider.assert_not_awaited()
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch(
                "pubmed.discovery.esummary_pubmed",new_callable=AsyncMock) as provider:
            self.assertEqual(self.check(source,version_sha256="0"*64).status_code,409)
            self.assertEqual(self.check(source,pmid="456").status_code,422)
            manual=self.intake({"url":"https://example.org/synthetic"},linked=False)
            self.approve(manual).raise_for_status()
            self.assertEqual(self.check(manual).status_code,409)
            self.login("outsider","beta")
            self.assertEqual(self.check(source).status_code,404)
            self.login("patient")
            self.assertEqual(self.check(source).status_code,403)
            provider.assert_not_awaited()

    def test_missing_result_never_withdraws_and_cooldown_is_shared(self):
        source=self.initial()
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch(
                "pubmed.discovery.esummary_pubmed",new=AsyncMock(return_value={"result":{}})) as provider:
            self.assertEqual(self.check(source).status_code,503)
            self.assertEqual(self.check(source).status_code,429)
            self.assertEqual(self.client.post(ROOT+"/discovery/pubmed",json={"specialty":"genomic_medicine"}).status_code,429)
            provider.assert_awaited_once_with(["123"])
        self.assertEqual(self.history(source).json()["count"],0)
        self.assertEqual(self.source(source)["status"],"approved")

    def test_disabling_discovery_during_lookup_discards_result(self):
        source=self.initial()
        async def disabled(*args):
            os.environ["RAPHAEL_ENABLE_PUBLIC_DISCOVERY"]="0"
            return {"result":{"123":summary(types=["Retracted Publication"])}}
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch(
                "pubmed.discovery.esummary_pubmed",new=AsyncMock(side_effect=disabled)):
            r=self.check(source)
            self.assertEqual(r.status_code,503)
            self.assertNotIn("discovery_receipt",r.text)
        self.assertEqual(self.history(source).json()["count"],0)
        self.assertEqual(self.source(source)["status"],"approved")

    def test_session_revoked_during_exact_lookup_discards_receipt(self):
        source=self.initial()
        async def revoke_session(*args):
            with self.engine.begin() as c:
                c.execute(text("DELETE FROM dev_sessions"))
            return {"result":{"123":summary(types=["Retraction Notice"])}}
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch(
                "pubmed.discovery.esummary_pubmed",new=AsyncMock(side_effect=revoke_session)):
            r=self.check(source)
            self.assertEqual(r.status_code,401)
            self.assertNotIn("discovery_receipt",r.text)
        self.login()
        self.assertEqual(self.history(source).json()["count"],0)
        self.assertEqual(self.source(source)["status"],"approved")
