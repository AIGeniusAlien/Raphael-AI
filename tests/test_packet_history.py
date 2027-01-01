import json
import unittest

from pubmed.packet_history import encode_manifest, verify_manifest, summary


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
