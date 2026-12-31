"""Source-lineage policy tests; no real PubMed records or provider calls."""
import copy
import unittest

from pubmed.concern_review import exact_review_binding, independent_account, positive_quarantine
from pubmed.provenance import canonical_json, sha256
from tests.test_evidence_monitoring import snapshot


class ConcernReviewPolicyTests(unittest.TestCase):
    def setUp(self):
        self.url = "https://pubmed.ncbi.nlm.nih.gov/123/"
        self.original = snapshot("pubmed", "genomic_medicine", "123")
        self.candidate = snapshot("pubmed", "genomic_medicine", "123",
                                  at="2026-02-01T00:00:00Z",
                                  publication_type_concerns_reported=["Retraction Notice"])
        self.observation = {"snapshot": self.candidate, "version_sha256": "a"*64,
                            "snapshot_sha256": sha256(canonical_json(self.candidate)),
                            "observed_at": "2026-02-01T00:00:00+00:00",
                            "outcome": "metadata_changed_quarantined"}

    def test_positive_quarantine_requires_matching_lineage_and_actual_positive_metadata(self):
        self.assertTrue(positive_quarantine(self.original,self.observation,"a"*64,self.url))
        ordinary=snapshot("pubmed","genomic_medicine","123",at="2026-02-01T00:00:00Z",
                          publication_date_reported="2025")
        self.assertFalse(positive_quarantine(self.original,{**self.observation,"snapshot":ordinary},"a"*64,self.url))
        linked=snapshot("pubmed","genomic_medicine","123",at="2026-02-01T00:00:00Z",
                        linked_publication_notices_reported=[{"relation":"RetractionIn","pmid":"456","url":"https://pubmed.ncbi.nlm.nih.gov/456/"}])
        self.assertTrue(positive_quarantine(self.original,{**self.observation,"snapshot":linked},"a"*64,self.url))

    def test_bad_source_identity_version_time_or_metadata_integrity_fails_closed(self):
        for changes in ({"outcome":"metadata_unchanged"},{"observed_at":"2026-03-01T00:00:00+00:00"},
                        {"version_sha256":"b"*64},{"snapshot":self.original},
                        {"snapshot":snapshot("pubmed","genomic_medicine","456",at="2026-02-01T00:00:00Z")}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                positive_quarantine(self.original,{**self.observation,**changes},"a"*64,self.url)
        altered=copy.deepcopy(self.candidate)
        altered["record"]["title"]="Forged fixture"
        with self.assertRaises(ValueError):
            positive_quarantine(self.original,{**self.observation,"snapshot":altered},"a"*64,self.url)
        with self.assertRaises(ValueError):
            positive_quarantine(self.original,self.observation,"a"*64,"https://pubmed.ncbi.nlm.nih.gov/456/")

    def test_separate_account_must_differ_from_all_source_participants(self):
        self.assertTrue(independent_account(4,1,2,3))
        for actor in (1,2,3,True,None,0,-1,"4"):
            self.assertFalse(independent_account(actor,1,2,3))
        self.assertFalse(independent_account(4,1,2,None))
        self.assertTrue(independent_account(2,1,1,1))
        self.assertFalse(independent_account(4,1,2,3,[4]))
        self.assertTrue(independent_account(5,1,2,3,[4]))

    def test_review_is_bound_to_both_exact_hashes(self):
        self.assertTrue(exact_review_binding(self.observation,"a"*64,self.observation["snapshot_sha256"]))
        self.assertFalse(exact_review_binding(self.observation,"b"*64,self.observation["snapshot_sha256"]))
        self.assertFalse(exact_review_binding(self.observation,"a"*64,"b"*64))
