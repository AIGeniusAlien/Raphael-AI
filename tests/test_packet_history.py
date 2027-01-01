import json
import unittest

from pubmed.packet_history import (
    encode_manifest, verify_manifest, summary, audit_resource, reconcile_history,
    PINNED, LEGACY, LEGACY_RESOURCE, MAX_PACKET_HISTORY,
)


def item(id=1, **changes):
    return {"source_id": id, "version": 1, "version_sha256": "a"*64,
            "snapshot_sha256": None, "status_at_intake": "pending", "deduplicated": False,
            **changes}


def row(items):
    raw, digest = encode_manifest(3, "synthetic", 2, "2027-01-01T00:00:00+00:00", items)
    return {"id": 3, "actor_id": 2, "tenant": "synthetic", "created_at": "2027-01-01T00:00:00+00:00",
            "manifest_json": raw, "manifest_sha256": digest}


class PacketManifestTests(unittest.TestCase):
    def test_manifest_is_ordered_and_binds_header(self):
        items = [item(1), item(2, deduplicated=True, status_at_intake="revoked", snapshot_sha256="b"*64)]
        stored = row(items)
        self.assertEqual(verify_manifest(stored), items)
        self.assertNotEqual(row(items[::-1])["manifest_sha256"], stored["manifest_sha256"])
        self.assertEqual(summary(stored, items)["created_pending"], 1)
        for changes in ({"id": 4}, {"tenant": "other"}, {"actor_id": 4}, {"created_at": "changed"},
                        {"manifest_sha256": "0"*64}, {"manifest_json": stored["manifest_json"]+" "}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                verify_manifest({**stored, **changes})

    def test_reject_malformed_items_and_noncanonical_headers(self):
        for items in ([], [item()]*2, [item(True)], [item(version=True)], [item(version_sha256="bad")],
                      [item(snapshot_sha256="bad")], [item(status_at_intake="approved")],
                      [item(deduplicated=1)], [item(extra="secret")], [item(i) for i in range(1,14)]):
            with self.subTest(items=items), self.assertRaises(ValueError):
                row(items)
        stored = row([item()])
        parsed = json.loads(stored["manifest_json"])
        parsed["schema"] = 2
        with self.assertRaises(ValueError):
            verify_manifest({**stored, "manifest_json": json.dumps(parsed)})

class PacketAuditTests(unittest.TestCase):
    def setUp(self):
        self.header = row([item(1), item(2)])
        self.anchor = {"resource_id": self.header["id"], "actor_id": self.header["actor_id"],
                       "resource_type": audit_resource(self.header["manifest_sha256"])}

    def test_exact_anchor_distinguishes_legacy_without_fabricating_pin(self):
        self.assertEqual(reconcile_history([self.header], [self.anchor]), {3: PINNED})
        legacy = {**self.anchor, "resource_type": LEGACY_RESOURCE}
        self.assertEqual(reconcile_history([self.header], [legacy]), {3: LEGACY})

    def test_rehashed_valid_manifest_and_missing_or_duplicate_history_rejected(self):
        reordered = row([item(2), item(1)])
        self.assertEqual(verify_manifest(reordered), [item(2), item(1)])
        for headers, anchors in (
            ([reordered], [self.anchor]), ([], [self.anchor]), ([self.header], []),
            ([self.header], [self.anchor, self.anchor]),
            ([self.header], [{**self.anchor, "actor_id": 5}]),
            ([self.header], [{**self.anchor, "resource_type": "unexpected"}]),
            ([self.header] * (MAX_PACKET_HISTORY + 1), [self.anchor]),
            ([self.header], [self.anchor] * (MAX_PACKET_HISTORY + 1)),
        ):
            with self.subTest(headers=len(headers), anchors=len(anchors)), self.assertRaises(ValueError):
                reconcile_history(headers, anchors)
