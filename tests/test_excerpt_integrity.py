"""Pure synthetic tests for the existing immutable evidence hash contract."""
import hashlib
import json
import unittest

from pubmed.excerpt_integrity import chunks, chunk_id, digest, verified_chunks, verify_chunk, version_digest


def fixture(linked=False):
    values = dict(title="Synthetic \u03bb fixture", url="https://example.org/fixture",
                  content="Synthetic violet fixture. " * 130 + "\n Second synthetic line.",
                  license_declaration="Synthetic fixture reuse permission only.",
                  permission_attested=True, tier="D", source_type="manually_supplied_excerpt",
                  org="Synthetic \u03bb", jurisdiction="Unspecified", source_date=None, evidence_strength=None)
    snapshot = '{"schema":"synthetic"}' if linked else None
    snapshot_hash = digest(snapshot) if linked else None
    old_payload = {**values, "discovery_snapshot_sha256": snapshot_hash} if linked else values
    old_hash = hashlib.sha256(json.dumps(old_payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    row = {**values, "tenant":"alpha", "permission_attested":1, "body":values["content"],
           "content_sha256":digest(values["content"]), "version_sha256":old_hash,
           "snapshot_json":snapshot, "snapshot_sha256":snapshot_hash}
    del row["content"]
    return values, row


class ExcerptIntegrityTests(unittest.TestCase):
    def test_manual_and_linked_preserve_serialization_and_chunk_ids(self):
        for linked in (False, True):
            values, row = fixture(linked)
            self.assertEqual(version_digest(values, row["snapshot_sha256"]), row["version_sha256"])
            expected = verified_chunks(row)
            self.assertGreater(len(expected), 2)
            self.assertEqual(expected, chunks(values["content"]))
            for ordinal, body in enumerate(expected):
                old_id = hashlib.sha256(f"alpha|{row['url']}|{row['version_sha256']}|{ordinal}|{body}".encode()).hexdigest()
                self.assertEqual(chunk_id("alpha", row["url"], row["version_sha256"], ordinal, body), old_id)
                verify_chunk(row, expected, ordinal, body, old_id)

    def test_source_mutations_fail_even_if_content_or_snapshot_rehashed(self):
        _, row = fixture(True)
        altered = "Corrupted synthetic passage"
        for changes in ({"body":altered}, {"body":altered,"content_sha256":digest(altered)},
                        {"title":"Changed"}, {"license_declaration":"Changed"}, {"org":"Changed"},
                        {"permission_attested":0}, {"source_date":"2026-01-01"},
                        {"snapshot_json":None}, {"snapshot_json":altered,"snapshot_sha256":digest(altered)},
                        {"snapshot_json":None,"snapshot_sha256":None}, {"version_sha256":"0"*64}):
            with self.subTest(fields=list(changes)), self.assertRaises(ValueError):
                verified_chunks({**row, **changes})

    def test_chunk_identity_rejects_body_ordinal_tenant_and_forged_id(self):
        _, row = fixture()
        expected = verified_chunks(row)
        body = expected[0]
        identifier = chunk_id(row["tenant"],row["url"],row["version_sha256"],0,body)
        for ordinal, content, proposed in ((0,"Altered",identifier),(1,body,identifier),(-1,body,identifier),
                                            (True,body,identifier),(999,body,identifier),(0,body,"0"*64)):
            with self.subTest(ordinal=ordinal), self.assertRaises(ValueError):
                verify_chunk(row,expected,ordinal,content,proposed)
        with self.assertRaises(ValueError):
            verify_chunk({**row,"tenant":"beta"},expected,0,body,identifier)
