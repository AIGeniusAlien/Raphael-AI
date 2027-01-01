"""Offline exact NCT identity policy, not network URL resolution."""
import unittest
from pubmed.source_identity import clinicaltrial_record_identity


class TrialIdentityTests(unittest.TestCase):
    def test_recognized_exact_record_paths(self):
        canonical = "https://clinicaltrials.gov/study/NCT00000001"
        for url in (canonical, canonical+"/", canonical+"?tab=results#details",
                    "https://www.clinicaltrials.gov/ct2/show/NCT00000001?term=test",
                    "https://CLINICALTRIALS.GOV.:443/api/v2/studies/NCT00000001?fields=NCTId",
                    "https://clinicaltrials.gov/study/nct00000001",
                    "https://clinicaltrials.gov/study/%4eCT00000001",
                    "https://clinicaltrials.gov/study/other/../NCT00000001//"):
            with self.subTest(url=url):
                self.assertEqual(clinicaltrial_record_identity(url), canonical)

    def test_unrecognized_paths_never_infer_identity(self):
        self.assertEqual(clinicaltrial_record_identity("https://clinicaltrials.gov/study/NCT00000002"),
                         "https://clinicaltrials.gov/study/NCT00000002")
        for path in ("/search?term=NCT00000001", "/api/v2/studies?query.id=NCT00000001",
                     "/ct2/results?cond=NCT00000001", "/study/NCT00000001/NCT00000002",
                     "/study/00000001", "/study/NCT000001", "/study/NCT000000001",
                     "/study/NCT00000001%2F", "/study/%254eCT00000001", "/study/NCT０００００００１",
                     "/study/NCT00000001;redirect=NCT00000002", "/redirect?url=/study/NCT00000001"):
            with self.subTest(path=path):
                self.assertIsNone(clinicaltrial_record_identity("https://clinicaltrials.gov"+path))
        for authority in ("clinicaltrials.gov.example.com", "user@clinicaltrials.gov",
                          "clinicaltrials.gov:444", "www.ncbi.nlm.nih.gov"):
            self.assertIsNone(clinicaltrial_record_identity("https://"+authority+"/study/NCT00000001"))
        self.assertIsNone(clinicaltrial_record_identity("http://clinicaltrials.gov/study/NCT00000001"))
