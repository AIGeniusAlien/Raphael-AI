"""Pure synthetic tests for immutable local vocabulary payloads."""
import hashlib
import json
import unittest

from pubmed.term_integrity import canonical_in_source, normalized, term_digest, verified_mapping


def fixture():
    values = dict(source_id=7, source_version_sha256="a"*64,
                  canonical="Synthetic \u03bb calibrator", aliases=["a", "violet wand", "ß".casefold()*120],
                  specialty="Nonclinical fixture", kind="test")
    values["aliases"].sort()
    old = hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    row = {**values, "aliases":json.dumps(values["aliases"]), "content_sha256":old}
    return values, row


class TermIntegrityTests(unittest.TestCase):
    def test_legacy_serialization_unicode_casefold_and_single_character_alias(self):
        values, row = fixture()
        self.assertEqual(term_digest(values), row["content_sha256"])
        self.assertEqual(verified_mapping(row), values["aliases"])

    def test_rejects_modified_fields_and_malformed_alias_payload(self):
        _, row = fixture()
        for changes in ({"canonical":"Altered synthetic phrase"}, {"specialty":"Altered"},
                        {"kind":"condition"}, {"source_id":8}, {"source_version_sha256":"b"*64},
                        {"aliases":"not json"}, {"aliases":"{}"}, {"aliases":"[42]"},
                        {"aliases":'["a","a"]'}, {"aliases":'["A"]'}, {"aliases":'[""]'},
                        {"aliases":"["*1200}, {"content_sha256":"0"*64}):
            with self.subTest(fields=list(changes)), self.assertRaises((ValueError, RecursionError)):
                verified_mapping({**row, **changes})

    def test_canonical_phrase_requires_normalized_boundaries(self):
        text = " " + normalized("Synthetic \u03bb CALIBRATOR; amber baseline.") + " "
        self.assertTrue(canonical_in_source("λ calibrator",text))
        self.assertFalse(canonical_in_source("λ calib",text))
        self.assertFalse(canonical_in_source("not present",text))
