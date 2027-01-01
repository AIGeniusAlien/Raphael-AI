"""Exact synthetic history integrity; no clinical or external verification."""
import json
import unittest
from pubmed import quarantine_receipts as qr
from pubmed.provenance import canonical_json, sha256
from tests.test_discovery_provenance import discovery


class QuarantineReceiptTests(unittest.TestCase):
    def setUp(self):
        def snapshot(at, value):
            result = discovery(overall_status_reported=value)
            return canonical_json({"schema":"raphael-discovery-provenance-v1",
                "verification":"server_observed_metadata_only", "provider":"clinicaltrials",
                "record":result["records"][0],"retrieved_at":at})
        original = snapshot("2026-01-01T00:00:00+00:00","SYNTHETIC_A")
        candidate = snapshot("2026-02-01T00:00:00+00:00","SYNTHETIC_B")
        self.row = {"id":5,"source_id":3,"tenant":"alpha","source_status":"revoked",
            "outcome":qr.EVENT,"url":json.loads(original)["record"]["url"],
            "source_version_sha256":"a"*64,"version_sha256":"a"*64,
            "original_snapshot_json":original,"original_snapshot_sha256":sha256(original),
            "snapshot_json":candidate,"snapshot_sha256":sha256(candidate),
            "recorded_by":2,"reviewed_by":1,"recorder_tenant":"alpha","reviewer_tenant":"alpha",
            "reviewed_at":"2026-01-01T01:00:00+00:00","recorded_at":"2026-02-01T01:00:00+00:00",
            "observed_at":"2026-02-01T00:00:00+00:00"}
        self.anchor = {"id":8,"tenant":"alpha","resource_id":3,"actor_id":2,
                       "created_at":"2026-02-01T01:00:00+00:00"}
        self.event = {"tenant":"alpha","resource_id":5,"actor_id":2,"event":qr.RECEIPT_EVENT}
        self.payload = qr.payload(self.row,self.anchor,"confirmed_observation","b"*64)
        raw,pin = qr.encode(self.payload)
        self.receipt = {"source_id":3,"tenant":"alpha","quarantine_json":raw,"quarantine_sha256":pin}

    def test_exact_record_and_rehash_does_not_equal_original_pin(self):
        self.assertEqual(qr.verify(self.receipt),self.payload)
        snapshot=json.loads(self.row["snapshot_json"])
        record=snapshot["record"]
        record["overall_status_reported"]="SYNTHETIC_C"
        record["metadata_sha256"]=sha256(canonical_json({k:v for k,v in record.items() if k!="metadata_sha256"}))
        raw=canonical_json(snapshot)
        self.row.update(snapshot_json=raw,snapshot_sha256=sha256(raw))
        self.assertNotEqual(qr.payload(self.row,self.anchor,"confirmed_observation","b"*64),self.payload)
        with self.assertRaises(ValueError):
            qr.verify(dict(self.receipt,quarantine_json=self.receipt["quarantine_json"]+" "))

    def test_missing_duplicate_and_wrong_identity_membership(self):
        qr.reconcile([self.row],[self.anchor],[self.receipt],[self.event])
        for a,b,c,d in (([],[self.anchor],[],[self.event]),
                         ([self.row],[self.anchor],[],[self.event]),
                         ([self.row],[self.anchor],[self.receipt],[]),
                         ([self.row,self.row],[self.anchor],[self.receipt],[self.event]),
                         ([self.row],[self.anchor],[self.receipt],[dict(self.event,resource_id=6)])):
            with self.subTest(observations=len(a),anchors=len(b),receipts=len(c),events=len(d)):
                with self.assertRaises(ValueError):
                    qr.reconcile(a,b,c,d)

    def test_migration_cannot_replace_new_receipt_marker(self):
        qr.verify_event(self.payload,self.event)
        legacy=qr.payload(self.row,self.anchor,"legacy_audit_reconciled",None)
        qr.verify_event(legacy,dict(self.event,event=qr.LEGACY_EVENT,actor_id=None))
        with self.assertRaises(ValueError):
            qr.verify_event(legacy,self.event)
        with self.assertRaises(ValueError):
            qr.reconcile([self.row],[self.anchor],[],[self.event],legacy=True)
        qr.reconcile([self.row],[self.anchor],[],[],legacy=True)

    def test_source_and_audit_lineage_and_prior_approval_required(self):
        for field,value in (("source_status","approved"),("reviewer_tenant","beta"),("version_sha256","c"*64),
                            ("snapshot_sha256","0"*64)):
            with self.assertRaises(ValueError):
                qr.payload(dict(self.row,**{field:value}),self.anchor,"confirmed_observation","b"*64)
        with self.assertRaises(ValueError):
            qr.payload(self.row,dict(self.anchor,actor_id=4),"confirmed_observation","b"*64)
        with self.assertRaises(ValueError):
            qr.encode(dict(self.payload,review_approval_sha256=None))
