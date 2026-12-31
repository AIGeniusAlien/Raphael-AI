"""Deterministic synthetic metadata comparison; never contacts a registry."""
import copy
from datetime import datetime, timezone
import unittest

from pubmed.monitoring import compare_observation, monitor_summary
from tests.test_discovery_provenance import discovery


def snapshot(provider="clinicaltrials", topic="gene_therapy", identifier="NCT00000001",
             at="2026-01-01T00:00:00+00:00", **updates):
    envelope = discovery(provider, topic, identifier, **updates)
    return {"schema": "raphael-discovery-provenance-v1", "provider": provider, "topic": topic,
            "query": envelope["query"], "retrieved_at": at, "record": envelope["records"][0],
            "verification": "server_observed_metadata_only"}


class MonitoringPolicyTests(unittest.TestCase):
    def test_later_matching_metadata_does_not_claim_clinical_currency(self):
        original = snapshot()
        later = snapshot(topic="base_editing", at="2026-03-01T00:00:00Z")
        self.assertEqual(compare_observation(original, later), ("metadata_unchanged", "2026-03-01T00:00:00+00:00"))
        summary = monitor_summary(original, later["retrieved_at"], "metadata_unchanged",
                                  now=datetime(2026, 3, 2, tzinfo=timezone.utc))
        self.assertEqual(summary["age_days"], 1)
        self.assertFalse(summary["clinical_currency_verified"])
        self.assertFalse(summary["recheck_due"])

    def test_changed_normalized_metadata_requires_quarantine_for_all_providers(self):
        for provider, topic, identifier, change in (
                ("pubmed", "genomic_medicine", "123", {"publication_date_reported": "2025"}),
                ("clinvar", "hbb", "456", {"accession_reported": "VCV000000456.2"}),
                ("clinicaltrials", "gene_therapy", "NCT00000001", {"overall_status_reported": "UNKNOWN"})):
            original = snapshot(provider, topic, identifier)
            later = snapshot(provider, topic, identifier, at="2026-03-01T00:00:00Z", **change)
            self.assertEqual(compare_observation(original, later)[0], "metadata_changed_quarantined")

    def test_identity_integrity_and_temporal_rollback_rejected(self):
        original = snapshot()
        for invalid in (snapshot(identifier="NCT00000002", at="2026-03-01T00:00:00Z"),
                        snapshot(at="2026-01-01T01:00:00+01:00"), snapshot(at="2025-12-31T00:00:00Z"),
                        snapshot(at="2026-03-01T00:00:00")):
            with self.assertRaises(ValueError):
                compare_observation(original, invalid)
        altered = snapshot(at="2026-03-01T00:00:00Z")
        altered["record"]["title"] = "forged"
        with self.assertRaises(ValueError):
            compare_observation(original, altered)
        with self.assertRaises(ValueError):
            compare_observation(original, snapshot(at="2026-03-01T00:00:00Z"), "2026-04-01T00:00:00Z")

    def test_operational_recheck_cadence_and_clock_anomaly(self):
        original = snapshot()
        before = copy.deepcopy(original)
        for day, expected in ((datetime(2026, 3, 31,tzinfo=timezone.utc),False),
                              (datetime(2026, 4, 1,tzinfo=timezone.utc),True)):
            summary=monitor_summary(original,now=day)
            self.assertEqual(summary["recheck_due"],expected)
            self.assertEqual(summary["last_outcome"],"initial_snapshot_only")
        self.assertEqual(original,before)
        anomaly=monitor_summary(original,now=datetime(2025,12,31,tzinfo=timezone.utc))
        self.assertIsNone(anomaly["age_days"])
        self.assertTrue(anomaly["recheck_due"])
