"""Pure receipt tests use synthetic metadata; no source requests or patient data."""
import json
import unittest

from pubmed.provenance import DiscoveryReceipts, canonical_json, sha256, candidate_url
from pubmed.query_identity import pubmed_query
from pubmed.topic_scope import CATALOGS


def fixed_query(provider, topic):
    terms=CATALOGS[provider][1][topic][1]
    return pubmed_query(terms) if provider=="pubmed" else terms


def discovery(provider="clinicaltrials", topic="gene_therapy", identifier="NCT00000001", **updates):
    record = {"id": identifier, "title": "Synthetic registry research record", "url": candidate_url(provider, identifier),
              "status": "unreviewed_registry_candidate", **updates}
    record["metadata_sha256"] = sha256(canonical_json(record))
    return {"provider": provider, "specialty": topic, "query": fixed_query(provider,topic), "retrieved_at": "2026-12-31T00:00:00+00:00",
            "clinical_evidence": False, "indexed": False, "records": [record], "excluded": []}


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.cache = DiscoveryReceipts(capacity=2, ttl=10, clock=lambda:self.now)
        self.scope = ("alpha", 1, "session-a")

    def issue(self, result):
        return self.cache.issue(result, result["provider"], result["specialty"], self.scope, 10, expected_query=fixed_query(result["provider"],result["specialty"]))["records"][0]

    def test_snapshot_exact_and_receipt_not_persisted_in_snapshot(self):
        for provider, topic, identifier in (("pubmed", "genomic_medicine", "123"),
                ("clinvar", "hbb", "456"), ("clinicaltrials", "gene_therapy", "NCT00000001")):
            result = discovery(provider, topic, identifier)
            rec = self.issue(result)
            snapshot = self.cache.resolve(rec["discovery_receipt"], self.scope, rec["url"])
            self.assertEqual(json.loads(snapshot)["record"], result["records"][0])
            self.assertEqual(json.loads(snapshot)["provider"], provider)
            self.assertEqual(json.loads(snapshot)["verification"], "server_observed_metadata_only")
            self.assertNotIn(rec["discovery_receipt"], snapshot)

    def test_scope_url_expiry_and_eviction(self):
        rec = self.issue(discovery())
        token = rec["discovery_receipt"]
        for scope in (("beta", 1, "session-a"), ("alpha", 2, "session-a"), ("alpha", 1, "session-b")):
            with self.assertRaises(ValueError):
                self.cache.resolve(token, scope, rec["url"])
        with self.assertRaises(ValueError):
            self.cache.resolve(token, self.scope, "https://example.org/different")
        self.issue(discovery(identifier="NCT00000002"))
        latest = self.issue(discovery(identifier="NCT00000003"))
        with self.assertRaises(ValueError):
            self.cache.resolve(token, self.scope, rec["url"])
        self.now=10
        with self.assertRaises(ValueError):
            self.cache.resolve(latest["discovery_receipt"], self.scope, latest["url"])

    def test_invalid_envelope_and_identity_fail_without_any_receipt(self):
        for key, value in (("indexed", True), ("clinical_evidence", True), ("retrieved_at", "2026-12-31"),
                           ("query", ""), ("records", [{}])):
            result = discovery()
            result[key] = value
            with self.assertRaises(ValueError):
                self.issue(result)
        for change in ({"url": "https://example.org/forged"}, {"metadata_sha256": "0"*64}, {"discovery_receipt": "fake"}):
            result = discovery()
            result["records"][0].update(change)
            with self.assertRaises(ValueError):
                self.issue(result)
        result=discovery()
        result["records"].append(dict(result["records"][0]))
        with self.assertRaises(ValueError):
            self.issue(result)
        self.assertEqual(len(self.cache.entries), 0)

    def test_wrong_lookup_query_or_server_owned_fields_never_mint_receipts(self):
        for provider,topic,identifier in (("pubmed","cardiology","123"),
                ("clinvar","brca2","123"),("clinicaltrials","cardiology","NCT00000001")):
            result=discovery(provider,topic,identifier)
            for change in ({"query":"synthetic wrong query"}, {"observation_only":False},
                           {"receipt_ttl_seconds":999}, {"discovery_origin":{}}):
                with self.subTest(provider=provider,change=change), self.assertRaises(ValueError):
                    self.issue({**result, **change})
            self.assertEqual(len(self.cache.entries),0)
        result=discovery()
        with self.assertRaises(ValueError):
            self.cache.issue(result,"clinicaltrials","gene_therapy",self.scope,1,
                             expected_query='"cardiology"')
        self.assertEqual(len(self.cache.entries),0)

    def test_metadata_snapshot_hash_changes_when_observation_changes(self):
        result=discovery("clinvar","hbb","123",accession_reported="VCV000000123.1")
        first=self.issue(result)
        digest=sha256(self.cache.resolve(first["discovery_receipt"],self.scope,first["url"]))
        result=discovery("clinvar","hbb","123",accession_reported="VCV000000123.2")
        second=self.issue(result)
        self.assertNotEqual(digest,sha256(self.cache.resolve(second["discovery_receipt"],self.scope,second["url"])))
