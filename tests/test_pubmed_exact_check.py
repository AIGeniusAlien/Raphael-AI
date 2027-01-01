"""Synthetic source-specific PubMed check and receipt capability contracts."""
import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

from pubmed.discovery import discover, recheck_pubmed, publication_record
from pubmed.provenance import DiscoveryReceipts
from pubmed.research_registries import envelope


def summary(identifier="123", types=None, **changes):
    return {"uid":identifier, "title":"Synthetic bibliography", "pubdate":"2025",
            "pubtype":["Review"] if types is None else types, **changes}


class ExactPubMedTests(unittest.TestCase):
    def test_same_normal_record_fingerprint_and_only_exact_esummary_call(self):
        response={"result":{"uids":["123"],"123":summary()}}
        with patch("pubmed.discovery.esearch_pubmed",new=AsyncMock(return_value=["123"])) as search, patch(
                "pubmed.discovery.esummary_pubmed",new=AsyncMock(return_value=response)) as provider:
            ordinary=asyncio.run(discover("genomic_medicine"))
            search.reset_mock();provider.reset_mock()
            exact=asyncio.run(recheck_pubmed("123","genomic_medicine"))
            search.assert_not_awaited();provider.assert_awaited_once_with(["123"])
        self.assertEqual(ordinary["records"],exact["records"])
        self.assertEqual(exact["query"],"PubMed ESummary exact PMID 123")
        self.assertFalse(exact["clinical_evidence"]);self.assertFalse(exact["indexed"])
        self.assertIn("absence of a label is not proof",exact["notice"])
        self.assertEqual(publication_record("123",summary(title="Synthetic title mentioning retraction"))["status"],
                         "unreviewed_bibliographic_candidate")

    def test_current_and_legacy_concern_labels_are_excluded_from_discovery_but_observable(self):
        for label in ("Retracted Publication","Retraction of Publication","Retraction Notice",
                      "Notice of Retraction","Retraction Statement","Statement of Retraction","Expression of Concern"):
            response={"result":{"123":summary(types=["Review",label])}}
            with patch("pubmed.discovery.esearch_pubmed",new=AsyncMock(return_value=["123"])), patch(
                    "pubmed.discovery.esummary_pubmed",new=AsyncMock(return_value=response)):
                ordinary=asyncio.run(discover("genomic_medicine"))
                exact=asyncio.run(recheck_pubmed("123","genomic_medicine"))
            self.assertEqual(ordinary["records"],[])
            self.assertEqual(ordinary["excluded"][0]["reason"],"retraction_or_expression_of_concern")
            self.assertEqual(exact["records"][0]["publication_type_concerns_reported"],[label])
            self.assertEqual(exact["records"][0]["status"],"excluded_publication_type_concern")

    def test_unknown_or_mismatched_response_is_not_a_withdrawal_observation(self):
        for response in ({}, {"result":{}}, {"result":{"123":summary(identifier="456")}},
                         {"result":{"123":summary(types=[])}}, {"result":{"123":summary(error="not found")}},
                         {"result":{"uids":["456"],"123":summary()}}, {"result":{"123":summary(),"456":summary(identifier="456")}},
                         {"error":"failed","result":{"123":summary()}}):
            with patch("pubmed.discovery.esummary_pubmed",new=AsyncMock(return_value=response)):
                with self.assertRaises(ValueError):
                    asyncio.run(recheck_pubmed("123","genomic_medicine"))
        with patch("pubmed.discovery.esummary_pubmed",new_callable=AsyncMock) as provider:
            for identifier,topic in (("../123","genomic_medicine"),("123","patient supplied text")):
                with self.assertRaises(ValueError):
                    asyncio.run(recheck_pubmed(identifier,topic))
            provider.assert_not_awaited()

    def test_observation_only_receipts_require_exact_version_and_cannot_authorize_intake(self):
        cache=DiscoveryReceipts()
        scope=("tenant",1,"session")
        binding=(42,"a"*64)
        for types in (["Review"],["Retraction Notice"]):
            record=publication_record("123",summary(types=types))
            data=envelope("pubmed","genomic_medicine","Genomic medicine","exact PMID 123",[record],[],"Synthetic")
            if types!=["Review"]:
                with self.assertRaises(ValueError):
                    cache.issue(data,"pubmed","genomic_medicine",scope,1,expected_query=data["query"])
            issued=cache.issue(data,"pubmed","genomic_medicine",scope,1,expected_query=data["query"],observation_binding=binding)
            self.assertTrue(issued["observation_only"])
            token=issued["records"][0]["discovery_receipt"]
            for wrong in (None,(43,"a"*64),(42,"b"*64)):
                with self.assertRaises(ValueError):
                    cache.resolve(token,scope,record["url"],observation_binding=wrong)
            with self.assertRaises(ValueError):
                cache.resolve(token,("tenant",1,"other"),record["url"],observation_binding=binding)
            stored=cache.resolve(token,scope,record["url"],observation_binding=binding)
            self.assertEqual(json.loads(stored)["record"],record)
            self.assertNotIn(token,stored)
        ordinary=publication_record("123",summary())
        data=envelope("pubmed","genomic_medicine","Genomic medicine","topic",[ordinary],[],"Synthetic")
        result=cache.issue(data,"pubmed","genomic_medicine",scope,1,expected_query=data["query"])
        self.assertNotIn("observation_only",result)
        self.assertEqual(cache.resolve(result["records"][0]["discovery_receipt"],scope,ordinary["url"]),
                         cache.resolve(result["records"][0]["discovery_receipt"],scope,ordinary["url"],observation_binding=binding))
