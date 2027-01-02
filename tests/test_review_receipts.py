"""Pure exact local approval receipt checks, synthetic metadata only."""
import unittest
from pubmed.review_receipts import approval_payload, encode, reconcile, state_digest, verify, verify_source, verify_historical_source


def source(**updates):
    return {"id": 17, "tenant": "synthetic", "url": "https://example.org/fixture", "version": 1,
            "version_sha256": "1"*64, "content_sha256": "2"*64, "snapshot_sha256": "3"*64,
            "created_by": 2, "created_at": "2027-01-01T00:00:00+00:00",
            "reviewed_by": 4, "reviewed_at": "2027-01-01T00:01:00+00:00",
            "status": "approved", **updates}


def receipt(value=None, state="approved"):
    value = value or source()
    raw, pin = encode(approval_payload(value))
    return {"source_id": value["id"], "tenant": value["tenant"], "approval_json": raw,
            "approval_sha256": pin, "state": state, "state_sha256": state_digest(pin, state)}


class ReceiptTests(unittest.TestCase):
    def test_exact_approval_hash_binds_version_snapshot_reviewer_and_source(self):
        row = receipt()
        verify_source(row, source())
        self.assertNotIn("body", verify(row))
        for change in ({"version_sha256": "0"*64}, {"snapshot_sha256": None},
                       {"reviewed_by": 5}, {"id": 18}, {"tenant": "other"},
                       {"status": "revoked"}, {"reviewed_at": "2027-01-01T00:02:00+00:00"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify_source(row, source(**change))

    def test_canonical_bytes_and_state_digest(self):
        row = receipt()
        for change in ({"approval_json": " " + row["approval_json"]},
                       {"approval_sha256": "0"*64}, {"state": "revoked"},
                       {"source_id": 18}, {"tenant": "other"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify({**row, **change})
        self.assertEqual(verify(receipt(state="superseded")), approval_payload(source()))

    def test_entire_membership_requires_approved_rows_and_audit_anchor(self):
        row = receipt()
        anchor = {"resource_id": 17, "actor_id": 4, "resource_type":"evidence_source"}
        reconcile([row], [source()], [anchor])
        for receipts, sources, anchors in (([row], [], [anchor]), ([], [source()], [anchor]),
                                            ([], [], [anchor]), ([row], [source()], []),
                                            ([row], [source()], [anchor, anchor]),
                                            ([row], [source(status="revoked")], [anchor])):
            with self.assertRaises(ValueError):
                reconcile(receipts, sources, anchors)
        reconcile([receipt(state="revoked")], [source(status="revoked")], [anchor])
        with self.assertRaises(ValueError):
            reconcile([receipt(state="revoked")], [source()], [anchor])

    def test_historical_receipt_pins_closed_version_and_legacy_exception_preserves_anchors(self):
        closed = source(status="revoked")
        anchor = {"resource_id":17,"actor_id":4,"resource_type":"evidence_source"}
        records = reconcile([receipt(closed,state="revoked")],[closed],[anchor],require_current=False)
        verify_historical_source(records[17],closed)
        for change in ({"snapshot_sha256":None},{"url":"https://example.org/alias"},
                       {"reviewed_at":None},{"status":"superseded"},{"version_sha256":"0"*64}):
            with self.assertRaises(ValueError):
                verify_historical_source(records[17],dict(closed,**change))
        self.assertEqual(reconcile([], [source()], [], require_current=False), {})
        with self.assertRaises(ValueError):
            reconcile([], [source()], [anchor], require_current=False)
        with self.assertRaises(ValueError):
            reconcile([], [], [anchor], require_current=False)

    def test_exact_audit_and_ordered_terminal_closure(self):
        from pubmed import review_receipts as lineage
        row = receipt()
        anchor = {"resource_id":17,"actor_id":4,"resource_type":lineage.approval_resource(row["approval_sha256"])}
        def closure(state, actor=4):
            at = "2027-01-01T00:03:00+00:00"
            return {"resource_id":17,"actor_id":actor,"created_at":at,
                    "resource_type":lineage.closure_resource(row["approval_sha256"],state,actor,at)}
        superseded, revoked = closure("superseded"), closure("revoked",None)
        reconcile([row],[source()],[anchor])
        reconcile([receipt(state="revoked")],[source(status="revoked")],[anchor],[superseded,revoked])
        for closed, events in ((row,[revoked]), (receipt(state="revoked"),[]),
                               (receipt(state="revoked"),[revoked,superseded]),
                               (receipt(state="revoked"),[revoked,revoked]),
                               (receipt(state="revoked"),[dict(revoked,actor_id=5)]),
                               (receipt(state="revoked"),[dict(revoked,resource_id=18)])):
            with self.subTest(state=closed["state"],events=events), self.assertRaises(ValueError):
                reconcile([closed],[source(status=closed["state"])],[anchor],events)
        with self.assertRaises(ValueError):
            reconcile([],[],[],[revoked])
