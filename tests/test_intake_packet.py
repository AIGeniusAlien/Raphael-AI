"""Offline packet bounds and conservative identity checks; synthetic identifiers."""
import unittest
from pubmed.intake_packet import validate_packet, MAX_PACKET_ITEMS


class IntakePacketTests(unittest.TestCase):
    def test_distinct_record_identities_and_no_search_inference(self):
        rows=[{"url":url} for url in (
            "https://pubmed.ncbi.nlm.nih.gov/123/",
            "https://www.ncbi.nlm.nih.gov/clinvar/variation/123/",
            "https://clinicaltrials.gov/study/NCT00000001",
            "https://clinicaltrials.gov/study/NCT00000002",
            "https://clinicaltrials.gov/search?term=NCT00000001",
            "https://example.org/fixture")]
        self.assertIsNone(validate_packet(rows))

    def test_duplicate_urls_and_recognized_direct_aliases_rejected(self):
        for first,second in (
            ("https://example.org/fixture","https://example.org/fixture"),
            ("https://pubmed.ncbi.nlm.nih.gov/123/","https://www.ncbi.nlm.nih.gov/pubmed/123"),
            ("https://www.ncbi.nlm.nih.gov/clinvar/variation/123/","https://ncbi.nlm.nih.gov/clinvar/variation/VCV000000123.2"),
            ("https://clinicaltrials.gov/study/NCT00000001","https://www.clinicaltrials.gov/ct2/show/NCT00000001")):
            with self.subTest(first=first),self.assertRaises(ValueError):
                validate_packet([{"url":first},{"url":second}])

    def test_count_utf8_and_serialization_bounds(self):
        for rows in ([],[{"url":f"https://example.org/{i}"} for i in range(MAX_PACKET_ITEMS+1)],
                     [{"url":"https://example.org/fixture","content":"λ"*200000},
                      {"url":"https://example.org/second","content":"λ"*110000}],
                     [{"url":"https://example.org/fixture","content":"\ud800"}]):
            with self.subTest(count=len(rows)),self.assertRaises(ValueError):
                validate_packet(rows)
        self.assertIsNone(validate_packet([{"url":"https://example.org/fixture","content":"λ"*200000}]))
