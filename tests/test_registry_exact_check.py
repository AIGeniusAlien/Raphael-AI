"""Synthetic exact registry connector and observation-only receipt tests."""
import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from pubmed import research_registries as registries
from pubmed.provenance import DiscoveryReceipts


def clinvar_item(**changes):
    return {"uid":"123","title":"Synthetic variant metadata","accession":"VCV000000123.1",
            "clinical_significance":"UNTRUSTED TEST TEXT",**changes}


def trial_item(identifier="NCT00000001", **changes):
    return {"protocolSection":{
        "identificationModule":{"nctId":identifier,"briefTitle":"Synthetic research registration"},
        "statusModule":{"overallStatus":"UNKNOWN","lastUpdatePostDateStruct":{"date":"2025-01-01"},**changes}},
        "hasResults":False,"resultsSection":{"ignored":"synthetic"}}


class ExactRegistryTests(unittest.TestCase):
    def test_clinvar_exact_esummary_matches_ordinary_fingerprint_without_search_or_classification(self):
        response={"result":{"uids":["123"],"123":clinvar_item()}}
        with patch.object(registries,"esearch_clinvar",new=AsyncMock(return_value=["123"])) as search, patch.object(
                registries,"esummary_clinvar",new=AsyncMock(return_value=response)) as summary:
            ordinary=asyncio.run(registries.discover_clinvar("hbb"))
            search.reset_mock();summary.reset_mock()
            exact=asyncio.run(registries.recheck_clinvar("123","hbb"))
            search.assert_not_awaited();summary.assert_awaited_once_with(["123"])
        self.assertEqual(ordinary["records"],exact["records"])
        self.assertEqual(exact["records"][0]["accession_reported"],"VCV000000123.1")
        self.assertNotIn("clinical_significance",exact["records"][0])
        self.assertEqual(exact["records"][0]["review_status"],"not_assessed")
        self.assertFalse(exact["indexed"]);self.assertFalse(exact["clinical_evidence"])
        self.assertIsNone(registries.clinvar_record("123",clinvar_item(accession=None))["accession_reported"])

    def test_clinvar_wrong_uid_accession_ambiguous_missing_or_error_never_yields_observation(self):
        for payload in ({},{"result":{}},{"result":{"123":clinvar_item(uid="456")}},
                        {"result":{"123":clinvar_item(accession="VCV000000456.1")}},
                        {"result":{"123":clinvar_item(error="not available")}},
                        {"result":{"uids":["456"],"123":clinvar_item()}},
                        {"result":{"123":clinvar_item(),"456":clinvar_item(uid="456")}},
                        {"error":"failed","result":{"123":clinvar_item()}}):
            with patch.object(registries,"esummary_clinvar",new=AsyncMock(return_value=payload)):
                with self.assertRaises(ValueError):asyncio.run(registries.recheck_clinvar("123","hbb"))
        with patch.object(registries,"esummary_clinvar",new_callable=AsyncMock) as provider:
            for identifier,topic in (("../123","hbb"),("123","free text")):
                with self.assertRaises(ValueError):asyncio.run(registries.recheck_clinvar(identifier,topic))
            provider.assert_not_awaited()

    def test_trial_exact_matches_normal_metadata_and_only_fixed_fields(self):
        study=trial_item()
        with patch.object(registries,"_trial_json",new=AsyncMock(return_value={"studies":[study]})) as normal, patch.object(
                registries,"_trial_exact_json",new=AsyncMock(return_value=study)) as direct:
            ordinary=asyncio.run(registries.discover_trials("gene_therapy"))
            normal.reset_mock()
            exact=asyncio.run(registries.recheck_trials("NCT00000001","gene_therapy"))
            direct.assert_awaited_once_with("NCT00000001");normal.assert_not_awaited()
        self.assertEqual(ordinary["records"],exact["records"])
        self.assertNotIn("resultsSection",exact["records"][0])
        self.assertFalse(exact["clinical_evidence"]);self.assertFalse(exact["indexed"])

    def test_trial_exact_transport_refuses_redirect_404_and_oversize(self):
        calls=[]
        def handler(request):
            calls.append(request)
            return httpx.Response(200,json=trial_item())
        data=asyncio.run(registries._trial_exact_json("NCT00000001",transport=httpx.MockTransport(handler)))
        self.assertEqual(data,trial_item())
        r=calls[0]
        self.assertEqual((r.method,r.url.scheme,r.url.host,r.url.path),
                         ("GET","https","clinicaltrials.gov","/api/v2/studies/NCT00000001"))
        self.assertEqual(dict(r.url.params),{"fields":registries.TRIAL_FIELDS})
        for reply in (httpx.Response(302,headers={"Location":"https://example.invalid/"}),
                      httpx.Response(404),httpx.Response(200,content=b"x"*(registries.MAX_BODY+1))):
            seen=[]
            def rejected(request):
                seen.append(request);return reply
            with self.assertRaises((httpx.HTTPStatusError,ValueError)):
                asyncio.run(registries._trial_exact_json("NCT00000001",transport=httpx.MockTransport(rejected)))
            self.assertEqual(len(seen),1)

    def test_trial_missing_alias_malformed_or_invalid_identifier_never_implies_withdrawal(self):
        for study in ({},{"studies":[trial_item()]},{**trial_item(),"error":"failed"},{**trial_item(),"studies":[trial_item()]},trial_item("NCT00000002"),
                      trial_item(overallStatus=None),trial_item(lastUpdatePostDateStruct={"date":"2025-02-30"}),
                      {**trial_item(),"hasResults":"false"}):
            with patch.object(registries,"_trial_exact_json",new=AsyncMock(return_value=study)):
                with self.assertRaises(ValueError):asyncio.run(registries.recheck_trials("NCT00000001","gene_therapy"))
        with patch.object(registries,"_trial_exact_json",new_callable=AsyncMock) as provider:
            for identifier,topic in (("NCT00000001/../../","gene_therapy"),("NCT00000001","free text")):
                with self.assertRaises(ValueError):asyncio.run(registries.recheck_trials(identifier,topic))
            provider.assert_not_awaited()

    def test_both_receipts_observation_only_and_bound_to_version_and_session(self):
        scope=("synthetic",1,"session")
        binding=(23,"a"*64)
        records=[("clinvar","hbb",registries.clinvar_record("123",clinvar_item())),
                 ("clinicaltrials","gene_therapy",registries.trial_record(trial_item()))]
        for provider,topic,record in records:
            cache=DiscoveryReceipts()
            data=registries.envelope(provider,topic,"Synthetic","exact",[record],[],"Synthetic")
            issued=cache.issue(data,provider,topic,scope,1,expected_query=data["query"],observation_binding=binding)
            token=issued["records"][0]["discovery_receipt"]
            self.assertTrue(issued["observation_only"])
            for wrong in (None,(24,"a"*64),(23,"b"*64)):
                with self.assertRaises(ValueError):cache.resolve(token,scope,record["url"],observation_binding=wrong)
            with self.assertRaises(ValueError):cache.resolve(token,("synthetic",1,"other"),record["url"],observation_binding=binding)
            self.assertEqual(json.loads(cache.resolve(token,scope,record["url"],observation_binding=binding))["record"],record)
