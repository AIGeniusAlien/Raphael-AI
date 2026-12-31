"""Offline ClinVar Variation ID / VCV identity policy using synthetic IDs."""
import unittest
from pubmed.source_identity import clinvar_record_identity


class ClinVarIdentityTests(unittest.TestCase):
    def test_recognized_direct_paths(self):
        canonical = "https://www.ncbi.nlm.nih.gov/clinvar/variation/123/"
        for url in (canonical, canonical.rstrip("/"), canonical+"?foo=bar#details",
                    "https://ncbi.nlm.nih.gov/clinvar/variation/000123",
                    "https://WWW.NCBI.NLM.NIH.GOV.:443/clinvar/variation/VCV000000123/",
                    "https://www.ncbi.nlm.nih.gov/clinvar/variation/VCV000000123.2/",
                    "https://www.ncbi.nlm.nih.gov/clinvar/variation/%31%32%33",
                    "https://www.ncbi.nlm.nih.gov/clinvar/variation/other/../123//"):
            with self.subTest(url=url):
                self.assertEqual(clinvar_record_identity(url), canonical)

    def test_no_search_other_accession_or_host_inference(self):
        self.assertEqual(clinvar_record_identity("https://www.ncbi.nlm.nih.gov/clinvar/variation/VCV000001234/"),
                         "https://www.ncbi.nlm.nih.gov/clinvar/variation/1234/")
        for path in ("/clinvar/?term=VCV000000123", "/clinvar/RCV000000123/",
                     "/clinvar/variation/RCV000000123/", "/clinvar/variation/SCV000000123/",
                     "/clinvar/variation/rs123/", "/clinvar/variation/123/456",
                     "/clinvar/variation/VCV000000123.0/", "/clinvar/variation/VCV123/",
                     "/clinvar/variation/VCV000000000/", "/clinvar/variation/0/",
                     "/clinvar/variation/123%2F", "/clinvar/variation/%2531%2532%2533",
                     "/clinvar/variation/１２３/", "/clinvar/variation/1234567890123"):
            with self.subTest(path=path):
                self.assertIsNone(clinvar_record_identity("https://www.ncbi.nlm.nih.gov"+path))
        for authority in ("www.ncbi.nlm.nih.gov.example.com", "user@www.ncbi.nlm.nih.gov",
                          "www.ncbi.nlm.nih.gov:444", "pubmed.ncbi.nlm.nih.gov"):
            self.assertIsNone(clinvar_record_identity("https://"+authority+"/clinvar/variation/123"))
        self.assertIsNone(clinvar_record_identity("http://www.ncbi.nlm.nih.gov/clinvar/variation/123"))
