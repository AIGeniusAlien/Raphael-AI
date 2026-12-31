"""Offline, synthetic direct-record URL identity contract."""
import unittest

from pubmed.source_identity import pubmed_record_identity


class PubMedIdentityTests(unittest.TestCase):
    def test_direct_and_legacy_single_citation_aliases(self):
        expected="https://pubmed.ncbi.nlm.nih.gov/123/"
        for url in (
            expected, "https://pubmed.ncbi.nlm.nih.gov/123",
            "https://pubmed.ncbi.nlm.nih.gov/123/?report=abstract#abstract",
            "https://PUBMED.NCBI.NLM.NIH.GOV.:443/123/",
            "https://www.ncbi.nlm.nih.gov/pubmed/123?report=medline&format=text",
            "https://ncbi.nlm.nih.gov/pubmed/123/",
            "https://pubmed.ncbi.nlm.nih.gov/%31%32%33/",
            "https://www.ncbi.nlm.nih.gov/%70ubmed/000123/",
            "https://pubmed.ncbi.nlm.nih.gov/other/../123/",
            "https://pubmed.ncbi.nlm.nih.gov/%2e/123//",
        ):
            with self.subTest(url=url):
                self.assertEqual(pubmed_record_identity(url),expected)

    def test_unrelated_identifiers_hosts_and_search_pages_do_not_collapse(self):
        self.assertEqual(pubmed_record_identity("https://pubmed.ncbi.nlm.nih.gov/1234/"),
                         "https://pubmed.ncbi.nlm.nih.gov/1234/")
        for url in (
            "https://pubmed.ncbi.nlm.nih.gov/?term=123",
            "https://www.ncbi.nlm.nih.gov/pubmed?term=123",
            "https://www.ncbi.nlm.nih.gov/pubmed/123,456",
            "https://pubmed.ncbi.nlm.nih.gov/123/456",
            "https://www.ncbi.nlm.nih.gov/clinvar/variation/123/",
            "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC123/",
            "https://doi.org/10.1000/123",
            "https://example.org/123/",
            "https://pubmed.ncbi.nlm.nih.gov.example.org/123/",
            "https://www.ncbi.nlm.nih.gov/123/",
        ):
            with self.subTest(url=url):
                self.assertIsNone(pubmed_record_identity(url))

    def test_malformed_or_ambiguous_paths_and_authorities_are_not_inferred(self):
        for url in (
            None, 123, "", " https://pubmed.ncbi.nlm.nih.gov/123/",
            "http://pubmed.ncbi.nlm.nih.gov/123/",
            "https://pubmed.ncbi.nlm.nih.gov:444/123/",
            "https://user@pubmed.ncbi.nlm.nih.gov/123/",
            "https://pubmed.ncbi.nlm.nih.gov@evil.example/123/",
            "https://pubmed.ncbi.nlm.nih.gov/１２３/",
            "https://pubmed.ncbi.nlm.nih.gov/0/",
            "https://pubmed.ncbi.nlm.nih.gov/1234567890123/",
            "https://pubmed.ncbi.nlm.nih.gov/123%2F",
            "https://pubmed.ncbi.nlm.nih.gov/%2531%2532%2533/",
            "https://pubmed.ncbi.nlm.nih.gov/123/../",
            "https://pubmed.ncbi.nlm.nih.gov/12\n3/",
            "https://pubmed.ncbi.nlm.nih.gov/123/?x="+"z"*2048,
        ):
            with self.subTest(url=url):
                self.assertIsNone(pubmed_record_identity(url))
