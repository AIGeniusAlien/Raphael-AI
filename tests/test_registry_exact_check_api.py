"""Authenticated synthetic registry observation integration; no provider calls."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from sqlalchemy import text

from tests import test_evidence_monitoring_api as shared
from tests.test_registry_exact_check import clinvar_item, trial_item
from pubmed import research_registries as registries

ROOT=shared.ROOT


class RegistryExactAPITests(unittest.TestCase):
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

    def initial(self,provider, at="2026-01-01T00:00:00Z", content="Violet synthetic calibration excerpt."):
        if provider=="clinvar":
            topic="hbb";record=registries.clinvar_record("123",clinvar_item());connector="discover_clinvar"
        else:
            topic="gene_therapy";record=registries.trial_record(trial_item());connector="discover_trials"
        data=registries.envelope(provider,topic,"Synthetic",registries.CLINVAR_TOPICS[topic][1] if provider=="clinvar" else registries.TRIAL_TOPICS[topic][1],[record],[],"Synthetic")
        data["retrieved_at"]=at
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch.object(
                registries,connector,new=AsyncMock(return_value=data)):
            r=self.client.post(ROOT+"/discovery/"+provider,json={"specialty":topic})
            self.assertEqual(r.status_code,200,r.text)
        source=self.intake(r.json()["records"][0],content=content)
        self.approve(source).raise_for_status()
        return self.source(source)

    def check(self,source,route="registry-check",**changes):
        return self.client.post(f"{ROOT}/sources/{source['id']}/{route}",json={"version_sha256":source["version_sha256"],**changes})

    def lookup(self,source,*,changed=False):
        provider=source["discovery_provenance"]["provider"]
        if provider=="clinvar":
            name="esummary_clinvar";args=["123"]
            value={"result":{"123":clinvar_item(accession="VCV000000123.2" if changed else "VCV000000123.1")}}
        else:
            name="_trial_exact_json";args="NCT00000001"
            value=trial_item(overallStatus="SYNTHETIC_CHANGED" if changed else "UNKNOWN")
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch.object(
                registries,name,new=AsyncMock(return_value=value)) as mock:
            r=self.check(source);mock.assert_awaited_once_with(args)
            self.assertEqual(r.status_code,200,r.text)
            self.assertTrue(r.json()["observation_only"])
            return r.json()["records"][0]

    def test_clinvar_changed_version_requires_explicit_quarantine_and_revokes_citation(self):
        source=self.initial("clinvar");hit=self.hits()[0]
        candidate=self.lookup(source,changed=True)
        self.assertEqual(candidate["accession_reported"],"VCV000000123.2")
        self.assertEqual(self.history(source).json()["count"],0)
        self.assertEqual(self.source(source)["status"],"approved")
        self.assertEqual(self.observe(source,candidate,confirm_quarantine_if_changed=False).status_code,422)
        self.observe(source,candidate).raise_for_status()
        self.assertEqual(self.source(source)["status"],"revoked")
        self.assertEqual(self.hits(),[])
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,404)

    def test_trial_matching_metadata_does_not_reapprove_and_receipt_cannot_intake_or_rebind(self):
        source=self.initial("clinicaltrials")
        candidate=self.lookup(source)
        self.assertEqual(candidate["metadata_sha256"],source["discovery_provenance"]["record"]["metadata_sha256"])
        body={"title":"Synthetic","url":candidate["url"],"content":"Test fixture.","org":"Synthetic",
              "license_declaration":"Test-owned fixture.","permission_attested":True,"discovery_receipt":candidate["discovery_receipt"]}
        self.assertEqual(self.client.post(ROOT+"/sources",json=body).status_code,409)
        self.observe(source,candidate).raise_for_status()
        self.assertEqual(self.source(source)["reviewed_at"],source["reviewed_at"])
        replacement=self.initial("clinicaltrials",at="2026-02-01T00:00:00Z",content="Violet replacement.")
        self.assertEqual(self.observe(replacement,candidate).status_code,409)
        self.assertEqual(self.source(replacement)["status"],"approved")

    def test_exact_trial_mislabeled_as_search_cannot_issue_observation(self):
        source=self.initial("clinicaltrials")
        data=registries.envelope("clinicaltrials","gene_therapy","Synthetic",
            registries.TRIAL_TOPICS["gene_therapy"][1],[registries.trial_record(trial_item())],[],"Synthetic")
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch.object(
                registries,"recheck_trials",new=AsyncMock(return_value=data)) as connector:
            response=self.check(source)
            connector.assert_awaited_once_with("NCT00000001","gene_therapy")
            self.assertEqual(response.status_code,503,response.text)
            self.assertNotIn("discovery_receipt",response.text)
        self.assertEqual(self.history(source).json()["count"],0)
        self.assertEqual(self.source(source)["status"],"approved")
        self.assertEqual(len(self.hits()),1)

    def test_trial_changed_status_is_not_automatically_quarantined(self):
        source=self.initial("clinicaltrials")
        candidate=self.lookup(source,changed=True)
        self.assertEqual(self.history(source).json()["count"],0)
        self.assertEqual(self.source(source)["status"],"approved")
        self.observe(source,candidate).raise_for_status()
        self.assertEqual(self.source(source)["status"],"revoked")

    def test_guards_wrong_route_version_role_tenant_disabled_and_free_text(self):
        source=self.initial("clinvar")
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"0"}),patch.object(
                registries,"esummary_clinvar",new_callable=AsyncMock) as provider:
            self.assertEqual(self.check(source).status_code,503);provider.assert_not_awaited()
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch.object(
                registries,"esummary_clinvar",new_callable=AsyncMock) as provider:
            self.assertEqual(self.check(source,route="pubmed-check").status_code,409)
            self.assertEqual(self.check(source,version_sha256="0"*64).status_code,409)
            self.assertEqual(self.check(source,identifier="456").status_code,422)
            self.login("outsider","beta");self.assertEqual(self.check(source).status_code,404)
            self.login("patient");self.assertEqual(self.check(source).status_code,403)
            provider.assert_not_awaited()

    def test_unavailable_trial_does_not_change_status_and_shares_cooldown(self):
        source=self.initial("clinicaltrials")
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch.object(
                registries,"_trial_exact_json",new=AsyncMock(return_value={})) as provider:
            self.assertEqual(self.check(source).status_code,503)
            self.assertEqual(self.client.post(ROOT+"/discovery/clinvar",json={"specialty":"hbb"}).status_code,429)
            provider.assert_awaited_once_with("NCT00000001")
        self.assertEqual(self.source(source)["status"],"approved")
        self.assertEqual(self.history(source).json()["count"],0)

    def test_mid_request_session_revocation_or_opt_out_discards_receipt(self):
        source=self.initial("clinvar")
        async def disable(*args):
            os.environ["RAPHAEL_ENABLE_PUBLIC_DISCOVERY"]="0"
            return {"result":{"123":clinvar_item()}}
        async def revoke(*args):
            with self.engine.begin() as c:c.execute(text("DELETE FROM dev_sessions"))
            return {"result":{"123":clinvar_item()}}
        for effect,code in ((disable,503),(revoke,401)):
            with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch.object(
                    registries,"esummary_clinvar",new=AsyncMock(side_effect=effect)):
                r=self.check(source);self.assertEqual(r.status_code,code,r.text)
                self.assertNotIn("discovery_receipt",r.text)
        self.login()
        self.assertEqual(self.source(source)["status"],"approved")
        self.assertEqual(self.history(source).json()["count"],0)

    def test_revoked_source_during_lookup_cannot_receive_receipt(self):
        source=self.initial("clinicaltrials")
        async def revoke_source(*args):
            from dev_knowledge import _withdraw_source
            with self.engine.begin() as c:
                _withdraw_source(c,source["id"])
            return trial_item()
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch.object(
                registries,"_trial_exact_json",new=AsyncMock(side_effect=revoke_source)):
            r=self.check(source)
            self.assertEqual(r.status_code,409,r.text)
            self.assertNotIn("discovery_receipt",r.text)
        self.assertEqual(self.source(source)["status"],"revoked")
        self.assertEqual(self.history(source).json()["count"],0)
        self.assertEqual(self.hits(),[])
