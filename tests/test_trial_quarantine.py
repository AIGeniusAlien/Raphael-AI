"""Pure synthetic trial-change lineage and replacement floor tests."""
import json
import unittest
from pubmed.provenance import DiscoveryReceipts
from pubmed.trial_quarantine import confirmed_trial_change, trial_replacement_matches
from tests.test_discovery_provenance import discovery

CANONICAL = "https://clinicaltrials.gov/study/NCT00000001"


class TrialQuarantineTests(unittest.TestCase):
    def snapshot(self, day, status="SYNTHETIC_BASELINE", identifier="NCT00000001"):
        result = discovery(identifier=identifier, overall_status_reported=status)
        result["retrieved_at"] = f"2026-01-{day:02}T00:00:00Z"
        cache = DiscoveryReceipts()
        scope = ("alpha", 1, "synthetic-session")
        record = cache.issue(result, "clinicaltrials", "gene_therapy", scope, 1,expected_query=result["query"])["records"][0]
        return json.loads(cache.resolve(record["discovery_receipt"], scope, record["url"]))

    def test_only_changed_newer_exact_metadata_establishes_floor(self):
        original = self.snapshot(1)
        changed = self.snapshot(2, "SYNTHETIC_CHANGED")
        time = "2026-01-02T00:00:00+00:00"
        at, fingerprint = confirmed_trial_change(original, changed, CANONICAL, time)
        self.assertEqual(at.isoformat(), time)
        self.assertEqual(fingerprint, changed["record"]["metadata_sha256"])
        for candidate in (self.snapshot(2), self.snapshot(1, "SYNTHETIC_CHANGED"),
                          self.snapshot(2, "SYNTHETIC_CHANGED", "NCT00000002")):
            with self.assertRaises(ValueError):
                confirmed_trial_change(original, candidate, CANONICAL, time)
        with self.assertRaises(ValueError):
            confirmed_trial_change(original, changed, CANONICAL, "2026-01-03T00:00:00+00:00")
        changed["record"]["overall_status_reported"] = "SYNTHETIC_TAMPERED"
        with self.assertRaises(ValueError):
            confirmed_trial_change(original, changed, CANONICAL, time)

    def test_replacement_is_canonical_and_fresh_without_claiming_registry_currency(self):
        original = self.snapshot(1)
        changed = self.snapshot(2, "SYNTHETIC_CHANGED")
        floor, fingerprint = confirmed_trial_change(original, changed, CANONICAL, "2026-01-02T00:00:00+00:00")
        self.assertTrue(trial_replacement_matches(CANONICAL, changed, CANONICAL, floor, {fingerprint}))
        self.assertTrue(trial_replacement_matches(CANONICAL, self.snapshot(3), CANONICAL, floor, {fingerprint, "other"}))
        for url, record, hashes in (
            (CANONICAL+"#alias", changed, {fingerprint}),
            (CANONICAL, None, {fingerprint}),
            (CANONICAL, original, {fingerprint}),
            (CANONICAL, self.snapshot(2, "SYNTHETIC_CONFLICT"), {fingerprint}),
            (CANONICAL, self.snapshot(3, identifier="NCT00000002"), {fingerprint}),
            (CANONICAL, changed, {fingerprint, "other"}),
        ):
            with self.subTest(url=url, hashes=hashes):
                self.assertFalse(trial_replacement_matches(url, record, CANONICAL, floor, hashes))
