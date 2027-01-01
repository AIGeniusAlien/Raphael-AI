"""Synthetic metadata contracts; no external requests, licenses or clinical claims."""
import asyncio
import hashlib
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from scripts.founder_scope_audit import audit
from pubmed.discovery import discover, catalog
from pubmed import client
from pubmed import research_registries as registries


class DiscoveryTests(unittest.TestCase):
    def test_every_founder_specialty_plus_genomics(self):
        labels = {item["label"] for item in catalog()}
        self.assertEqual(len(labels), 56)
        self.assertTrue({item["source_label"] for item in audit()["specialty_targets"]} <= labels)
        self.assertIn("Genomic medicine", labels)
        self.assertIn("Gene therapy / genome editing research", labels)
        self.assertTrue(all(item["coverage"] == "discovery_target_not_clinically_validated" for item in catalog()))

    def test_trials_catalog_covers_founder_disciplines_without_clinical_claims(self):
        topics = registries.TRIAL_TOPICS
        labels = {label.removesuffix(" research") for label, _ in topics.values()}
        self.assertTrue({t["source_label"] for t in audit()["specialty_targets"]} <= labels)
        self.assertEqual(len(topics), 60)
        self.assertEqual(topics["gene_therapy"][1], '"gene therapy"')
        self.assertEqual(topics["gene_editing"][1], '"gene editing"')
        self.assertEqual(topics["base_editing"][1], '"base editing"')
        self.assertEqual(topics["genomic_medicine"][1], '"genomic medicine"')
        self.assertEqual(topics["psychology_and_behavioral_health"][1],
                         '"behavioral health" OR "clinical psychology"')
        for topic, (_, query) in topics.items():
            with self.subTest(topic=topic), patch.object(registries, "_trial_json",
                    new=AsyncMock(return_value={"studies": []})) as request:
                result = asyncio.run(registries.discover_trials(topic, 2))
                request.assert_awaited_once_with(query, 2)
                self.assertEqual(result["specialty"], topic)
                self.assertEqual(result["query"], query)
                self.assertEqual(result["records"], [])
                self.assertFalse(result["clinical_evidence"])
                self.assertFalse(result["indexed"])

    def test_clinvar_expanded_fixed_gene_search_preserves_metadata_only_contract(self):
        self.assertEqual(len(registries.CLINVAR_TOPICS), 12)
        for topic in ("brca1","cftr","hbb","pah","brca2","ldlr","myh7",
                      "mlh1","msh2","smn1","gaa","f8"):
            with self.subTest(topic=topic), patch.object(registries, "esearch_clinvar",
                    new=AsyncMock(return_value=["123"])) as search, patch.object(
                    registries, "esummary_clinvar", new=AsyncMock(return_value={"result":{
                        "123":{"uid":"123","title":"Synthetic metadata",
                               "accession":"VCV000000123.2","clinical_significance":"not imported"}}})) as summary:
                result=asyncio.run(registries.discover_clinvar(topic, 1))
                search.assert_awaited_once_with(topic.upper()+"[gene]", retmax=1)
                summary.assert_awaited_once_with(["123"])
                self.assertEqual(result["specialty"],topic)
                self.assertFalse(result["indexed"])
                self.assertFalse(result["clinical_evidence"])
                self.assertEqual(result["records"][0]["review_status"], "not_assessed")
                self.assertNotIn("clinical_significance", result["records"][0])
                self.assert_fingerprint(result["records"][0])

    def test_expanded_topics_support_exact_registry_observation_not_intake(self):
        study={"protocolSection":{"identificationModule":{"nctId":"NCT00000001",
            "briefTitle":"Synthetic study"},"statusModule":{"overallStatus":"UNKNOWN"}}}
        with patch.object(registries,"_trial_exact_json",new=AsyncMock(return_value=study)) as exact:
            result=asyncio.run(registries.recheck_trials("NCT00000001","cardiology"))
            exact.assert_awaited_once_with("NCT00000001")
            self.assertEqual(result["specialty"],"cardiology")
            self.assertIn("Observation only",result["notice"])
            self.assertFalse(result["indexed"])
        with patch.object(registries,"esummary_clinvar",new=AsyncMock(return_value={"result":{
                "123":{"uid":"123","title":"Synthetic variant","accession":"VCV000000123"}}})) as exact:
            result=asyncio.run(registries.recheck_clinvar("123","ldlr"))
            exact.assert_awaited_once_with(["123"])
            self.assertEqual(result["specialty"],"ldlr")
            self.assertIn("Observation only",result["notice"])
            self.assertFalse(result["clinical_evidence"])

    def test_pubmed_correspondence_and_retraction_filter(self):
        response = {"result": {
            "1": {"uid": "1", "title": "Synthetic bibliography", "pubtype": ["Review"], "pubdate": "2025"},
            "2": {"uid": "2", "title": "Synthetic retracted", "pubtype": ["Retracted Publication"]},
            "3": {"uid": "3", "title": "Synthetic metadata missing category", "pubtype": []},
            "4": {"uid": "6", "title": "Mismatched identity", "pubtype": ["Review"]},
            "5": {"uid": "5", "title": "Synthetic concern", "pubtype": ["Expression of Concern"]},
        }}
        with patch("pubmed.discovery.esearch_pubmed", new=AsyncMock(return_value=list(response["result"]))) as search, patch(
                "pubmed.discovery.esummary_pubmed", new=AsyncMock(return_value=response)):
            result = asyncio.run(discover("genomic_medicine"))
            self.assertEqual(len(result["records"]), 1)
            self.assertEqual(result["records"][0]["url"], "https://pubmed.ncbi.nlm.nih.gov/1/")
            self.assertEqual(len(result["excluded"]), 4)
            self.assertFalse(result["clinical_evidence"])
            self.assertFalse(result["indexed"])
            self.assertIn("genomic medicine", search.call_args.args[0])
            self.assertEqual(result["provider"], "pubmed")
            self.assert_fingerprint(result["records"][0])
        with self.assertRaises(ValueError):
            asyncio.run(discover("untrusted patient text"))

    def assert_fingerprint(self, row):
        without_hash = {key: value for key, value in row.items() if key != "metadata_sha256"}
        expected = hashlib.sha256(json.dumps(without_hash, sort_keys=True, ensure_ascii=False,
                                            separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(row["metadata_sha256"], expected)

    def test_empty_and_malformed_search_metadata_distinct(self):
        with patch.object(client, "_get_json", new=AsyncMock(return_value={"esearchresult": {"idlist": []}})):
            self.assertEqual(asyncio.run(client.esearch_pubmed("synthetic")), [])
        for payload in ({}, {"esearchresult": {}}, {"esearchresult": {"idlist": ["1", "1"]}},
                        {"esearchresult": {"idlist": ["0"]}}, {"esearchresult": {"idlist": ["../2"]}}):
            with self.subTest(payload=payload), patch.object(client, "_get_json", new=AsyncMock(return_value=payload)):
                with self.assertRaises(ValueError):
                    asyncio.run(client.esearch_pubmed("synthetic"))

    def test_clinvar_fixed_gene_bounded_identity_version_and_no_classification(self):
        fixture = {"result": {
            "111": {"uid": "111", "title": "Synthetic variant record", "accession": "VCV000000111.2",
                    "germline_classification": {"description": "synthetic classification not rendered"}},
            "222": {"uid": "222", "title": "Synthetic record with no version"},
            "333": {"uid": "333", "title": "Synthetic mismatch", "accession": "VCV000000999.8"},
            "444": {"uid": "999", "title": "Synthetic UID mismatch", "accession": "VCV000000444.1"},
        }}
        with patch.object(client, "_get_json", new=AsyncMock(side_effect=[
            {"esearchresult": {"idlist": ["111", "222", "333", "444"]}}, fixture,
        ])) as provider:
            result = asyncio.run(registries.discover_clinvar("hbb"))
        calls = provider.await_args_list
        self.assertEqual(calls[0].args[1]["db"], "clinvar")
        self.assertEqual(calls[0].args[1]["term"], "HBB[gene]")
        self.assertEqual(calls[1].args[1]["id"], "111,222,333,444")
        self.assertEqual([row["id"] for row in result["records"]], ["111", "222"])
        self.assertEqual(result["records"][0]["accession_reported"], "VCV000000111.2")
        self.assertIsNone(result["records"][1]["accession_reported"])
        self.assertEqual(result["records"][0]["review_status"], "not_assessed")
        self.assertNotIn("germline_classification", result["records"][0])
        self.assertEqual(len(result["excluded"]), 2)
        self.assertFalse(result["indexed"])
        self.assert_fingerprint(result["records"][0])

    def test_trial_metadata_partial_malformed_duplicate_and_untrusted_url(self):
        row = {"protocolSection": {
            "identificationModule": {"nctId": "NCT00000001", "briefTitle": "Synthetic trial",
                                     "url": "https://example.invalid/not-authorized"},
            "statusModule": {"overallStatus": "RECRUITING", "lastUpdatePostDateStruct": {"date": "2025-06-01"}},
        }, "hasResults": False}
        unknown = {"protocolSection": {
            "identificationModule": {"nctId": "NCT00000002", "briefTitle": "Synthetic trial without date"},
            "statusModule": {"overallStatus": "UNKNOWN"},
        }}
        invalid = {"protocolSection": {"identificationModule": {"nctId": "javascript:bad", "briefTitle": "x"}}}
        with patch.object(registries, "_trial_json", new=AsyncMock(return_value={
                "studies": [row, row, unknown, invalid]})) as request:
            result = asyncio.run(registries.discover_trials("base_editing", 4))
        request.assert_awaited_once_with('"base editing"', 4)
        self.assertEqual(len(result["records"]), 2)
        self.assertEqual(len(result["excluded"]), 2)
        first, second = result["records"]
        self.assertEqual(first["url"], "https://clinicaltrials.gov/study/NCT00000001")
        self.assertFalse(first["has_results_reported"])
        self.assertIsNone(second["has_results_reported"])
        self.assertIsNone(second["last_update_post_date_reported"])
        self.assertFalse(result["clinical_evidence"])
        self.assertFalse(result["indexed"])
        self.assert_fingerprint(first)

    def test_invalid_calendar_date_and_fabricated_flag_excluded(self):
        def study(identifier, date, result):
            return {"protocolSection": {
                "identificationModule": {"nctId": identifier, "briefTitle": "Synthetic metadata"},
                "statusModule": {"overallStatus": "UNKNOWN", "lastUpdatePostDateStruct": {"date": date}},
            }, "hasResults": result}
        with patch.object(registries, "_trial_json", new=AsyncMock(return_value={"studies": [
                study("NCT00000001", "2025-02-30", False),
                study("NCT00000002", "2025-01", "true"),
                study("NCT00000003", "2025-01", True),
        ]})):
            result = asyncio.run(registries.discover_trials("gene_editing", 3))
        self.assertEqual(len(result["excluded"]), 2)
        self.assertEqual(result["records"][0]["last_update_post_date_reported"], "2025-01")

    def test_unknown_topics_and_invalid_limits_make_no_requests(self):
        with patch.object(registries, "_trial_json", new_callable=AsyncMock) as trial, patch.object(
                registries, "esearch_clinvar", new_callable=AsyncMock) as clinvar:
            for fn in (registries.discover_trials, registries.discover_clinvar):
                with self.assertRaises(ValueError):
                    asyncio.run(fn("a patient identifier", 10))
            with self.assertRaises(ValueError):
                asyncio.run(registries.discover_trials("gene_therapy", True))
            with self.assertRaises(ValueError):
                asyncio.run(registries.discover_clinvar("hbb", 21))
            trial.assert_not_awaited()
            clinvar.assert_not_awaited()

    def test_trial_transport_fixed_origin_and_does_not_follow_redirects(self):
        requests = []
        def handler(request):
            requests.append(request)
            return httpx.Response(302, headers={"Location": "https://example.invalid/"})
        with self.assertRaises(httpx.HTTPStatusError):
            asyncio.run(registries._trial_json('"gene therapy"', 3, transport=httpx.MockTransport(handler)))
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0].url.host, "clinicaltrials.gov")
        self.assertEqual(requests[0].url.path, "/api/v2/studies")
        self.assertEqual(requests[0].url.params["pageSize"], "3")
        self.assertEqual(requests[0].url.params["query.term"], '"gene therapy"')
        self.assertEqual(requests[0].url.params["fields"], registries.TRIAL_FIELDS)

    def test_trial_transport_rejects_oversized_or_invalid_body(self):
        for payload in (b"x" * (registries.MAX_BODY + 1), b"[]", b"not json"):
            with self.subTest(length=len(payload)), self.assertRaises(ValueError):
                asyncio.run(registries._trial_json('"gene therapy"', 1, transport=httpx.MockTransport(
                    lambda request: httpx.Response(200, content=payload))))
        with patch.object(registries, "_trial_json", new=AsyncMock(return_value={"studies": [{}, {}]})):
            with self.assertRaises(ValueError):
                asyncio.run(registries.discover_trials("gene_therapy", 1))
