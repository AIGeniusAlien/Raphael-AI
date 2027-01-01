"""Synthetic authenticated terminology integrity and consistent-read regressions."""
import sqlite3
import unittest
from unittest.mock import patch
from sqlalchemy import text
from pubmed.term_integrity import term_digest
from tests import test_medical_terms as fixture


class TermIntegrityAPITests(unittest.TestCase):
    setUp = fixture.MedicalTermsTests.setUp
    login = fixture.MedicalTermsTests.login
    new_source = fixture.MedicalTermsTests.new_source
    term = fixture.MedicalTermsTests.term
    review = fixture.MedicalTermsTests.review
    search = fixture.MedicalTermsTests.search

    def mutate(self, sql, **params):
        with self.engine.begin() as c:
            c.execute(text(sql),params)

    def alias_request(self, query="violetwand"):
        return self.client.post("/api/dev/knowledge/search",json={"query":query,"use_terms":True})

    def test_pending_altered_mapping_cannot_be_approved_or_deduplicated(self):
        term=self.term().json()
        self.mutate("UPDATE dev_medical_terms SET aliases=:a WHERE id=:i",a='["fabricated"]',i=term["id"])
        self.assertEqual(self.review(term).status_code,409)
        self.assertEqual(self.term().status_code,409)
        self.assertEqual(self.search()["normalization"]["status"],"no_reviewed_alias_match")
        row=self.client.get("/api/dev/knowledge/terms").json()["terms"][0]
        self.assertEqual(row["integrity_status"],"integrity_review_required")
        self.assertEqual(row["aliases"],[])
        self.assertNotIn("fabricated",str(row))
        self.review(term,"revoke").raise_for_status()

    def test_reviewed_corruption_disables_alias_coverage_and_preserves_withdrawal(self):
        term=self.term().json();self.review(term).raise_for_status()
        self.assertEqual(self.search()["normalization"]["status"],"expanded")
        self.mutate("UPDATE dev_medical_terms SET aliases=:a WHERE id=:i",a="{malformed",i=term["id"])
        response=self.alias_request();self.assertEqual(response.status_code,409,response.text)
        self.assertNotIn("malformed",response.text)
        coverage=self.client.get("/api/dev/knowledge/terms/coverage").json()
        self.assertEqual(coverage["integrity_status"],"integrity_review_required")
        self.assertEqual(coverage["facets"],[])
        listed=self.client.get("/api/dev/knowledge/terms").json()
        self.assertEqual(listed["integrity_status"],"integrity_review_required")
        self.assertFalse(listed["terms"][0]["active_for_search"])
        self.assertTrue(self.search("violet calibrator",use_terms=False)["results"])
        self.login("outsider","b")
        self.assertEqual(self.search()["normalization"]["status"],"no_reviewed_alias_match")
        self.assertEqual(self.review(term,"revoke").status_code,404)
        self.login()
        self.review(term,"revoke").raise_for_status()
        self.assertEqual(self.search()["normalization"]["status"],"no_reviewed_alias_match")
        self.assertEqual(self.client.get("/api/dev/knowledge/terms/coverage").json()["integrity_status"],"verified")

    def test_corrupted_source_cannot_supply_alias_for_another_valid_excerpt(self):
        term=self.term().json();self.review(term).raise_for_status()
        other=self.new_source(url="https://example.org/independent-fixture")
        self.client.post(f"/api/dev/knowledge/sources/{other['id']}/approve",json={}).raise_for_status()
        self.mutate("UPDATE dev_evidence_sources SET license_declaration=:v WHERE id=:i",v="Altered synthetic license",i=self.source["id"])
        self.assertEqual(self.alias_request().status_code,409)
        self.assertEqual(self.term(aliases=["secondwand"]).status_code,409)
        self.assertEqual(self.client.get("/api/dev/knowledge/terms/coverage").json()["facets"],[])
        listed=self.client.get("/api/dev/knowledge/terms").json()
        self.assertEqual(listed["first_blocking_mapping_id"],term["id"])
        self.assertTrue(listed["terms"][0]["bound_source_review_required"])
        self.review(term,"revoke").raise_for_status()
        self.source=other
        replacement=self.term().json();self.review(replacement).raise_for_status()
        # Query only the alias, so the corrupt source cannot influence expansion.
        self.assertEqual(self.search("violetwand",use_terms=False)["results"],[])

    def test_rehashed_mapping_without_source_phrase_cannot_be_reviewed(self):
        term=self.term().json()
        values={key:term[key] for key in ("source_id","source_version_sha256","specialty","kind","aliases")}
        values["canonical"]="Invented synthetic phrase"
        digest=term_digest(values)
        self.mutate("UPDATE dev_medical_terms SET canonical=:c,content_sha256=:h WHERE id=:i",c=values["canonical"],h=digest,i=term["id"])
        response=self.review(term,content_sha256=digest)
        self.assertEqual(response.status_code,409,response.text)

    def test_budget_exhaustion_abstains_without_partial_coverage(self):
        term=self.term().json();self.review(term).raise_for_status()
        with patch("medical_terms.MAX_BOUND_SOURCE_CHARS",1):
            result=self.search()
            self.assertEqual(result["normalization"],{"query":"violetwand","status":"coverage_budget_exceeded","mappings":[]})
            coverage=self.client.get("/api/dev/knowledge/terms/coverage").json()
            self.assertTrue(coverage["truncated"]);self.assertEqual(coverage["facets"],[])

    def test_expansion_and_retrieval_share_write_locked_snapshot(self):
        from medical_terms import expand_query
        term=self.term().json();self.review(term).raise_for_status()
        attempts=[]
        def probe(*args,**kwargs):
            result=expand_query(*args,**kwargs)
            self.assertTrue(kwargs["connection"].in_transaction())
            # A different SQLite connection cannot revoke between expansion and
            # retrieval; the read+audit transaction owns the write reservation.
            with sqlite3.connect(str(self.engine.url.database),timeout=0.02) as rival:
                with self.assertRaisesRegex(sqlite3.OperationalError,"locked"):
                    rival.execute("UPDATE dev_medical_terms SET status='revoked' WHERE id=?",(term["id"],))
            attempts.append(True)
            return result
        with patch("medical_terms.expand_query",side_effect=probe):
            result=self.search()
            self.assertEqual(result["normalization"]["status"],"expanded")
            self.assertTrue(result["results"])
        self.assertEqual(attempts,[True])
        self.review(term,"revoke").raise_for_status()
        self.assertFalse(self.search()["results"])
