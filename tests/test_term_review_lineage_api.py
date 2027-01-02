"""Synthetic SQLite review-audit lineage and fail-closed alias acceptance."""
import json
import unittest
from unittest.mock import patch

from sqlalchemy import text

from dev_knowledge import init_knowledge_schema
from pubmed.term_integrity import term_digest
from tests import test_medical_terms as fixture
from tests import test_topic_inventory_api as registry_fixture


class TermReviewLineageTests(unittest.TestCase):
    setUp = fixture.MedicalTermsTests.setUp
    login = fixture.MedicalTermsTests.login
    new_source = fixture.MedicalTermsTests.new_source
    term = fixture.MedicalTermsTests.term
    review = fixture.MedicalTermsTests.review
    search = fixture.MedicalTermsTests.search

    def sql(self, statement, **params):
        with self.engine.begin() as c:
            c.execute(text(statement), params)

    def row(self, identifier):
        with self.engine.connect() as c:
            return dict(c.execute(text("SELECT * FROM dev_medical_terms WHERE id=:i"), {"i":identifier}).mappings().one())

    def events(self, identifier):
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(text("SELECT * FROM dev_audit WHERE resource_id=:i "
                         "AND event IN ('review_medical_term','revoke_medical_term') ORDER BY id"), {"i":identifier}).mappings()]

    def alias_denied(self):
        response = self.client.post("/api/dev/knowledge/search", json={"query":"violetwand","use_terms":True})
        self.assertEqual(response.status_code, 409, response.text)
        self.assertIn("integrity requires review", response.json()["detail"])
        coverage = self.client.get("/api/dev/knowledge/terms/coverage").json()
        self.assertEqual(coverage["facets"], [])
        self.assertEqual(coverage["integrity_status"], "integrity_review_required")
        self.assertTrue(self.search("violet calibrator", use_terms=False)["results"])

    def listed(self, identifier):
        return next(item for item in self.client.get("/api/dev/knowledge/terms").json()["terms"] if item["id"] == identifier)

    def test_coherent_rehash_cannot_inherit_review_and_safe_withdrawal_retains_it(self):
        term = self.term().json()
        reviewed = self.review(term).json()
        self.assertEqual(reviewed["review_lineage_status"], "exact_review_audit")
        prior = self.events(term["id"])
        self.assertTrue(prior[0]["resource_type"].startswith("medical_term_review:"))
        values = {key:term[key] for key in ("source_id","source_version_sha256","canonical","specialty","kind")}
        values["aliases"] = ["fabricatedwand"]
        digest = term_digest(values)
        self.sql("UPDATE dev_medical_terms SET aliases=:a,content_sha256=:h WHERE id=:i",
                 a=json.dumps(values["aliases"]), h=digest, i=term["id"])
        self.alias_denied()
        listed = self.listed(term["id"])
        self.assertFalse(listed["active_for_search"])
        self.assertEqual(listed["review_lineage_status"],"integrity_review_required")
        self.assertNotIn("fabricatedwand",str(listed))
        self.assertEqual(self.review(term,content_sha256=digest).status_code,409)
        self.review(term,"revoke",content_sha256=digest).raise_for_status()
        self.assertEqual(self.events(term["id"])[0], prior[0])
        self.assertEqual(self.row(term["id"])["reviewed_at"], reviewed["reviewed_at"])
        self.assertEqual(self.search()["normalization"]["status"],"no_reviewed_alias_match")
        corrected = self.term(aliases=["violetgauge"]).json()
        self.review(corrected).raise_for_status()
        self.assertTrue(self.search("violetgauge")["results"])

    def test_pending_status_forgery_without_review_audit_fails_closed(self):
        term = self.term().json()
        self.sql("UPDATE dev_medical_terms SET status='reviewed',reviewed_by=created_by,reviewed_at=created_at WHERE id=:i", i=term["id"])
        self.alias_denied()
        self.assertEqual(self.review(term).status_code,409)
        self.review(term,"revoke").raise_for_status()
        self.assertEqual(self.search()["normalization"]["status"],"no_reviewed_alias_match")

    def test_missing_moved_duplicate_and_changed_review_metadata(self):
        term = self.term().json()
        self.review(term).raise_for_status()
        anchor = self.events(term["id"])[0]
        snapshot = self.row(term["id"])
        for field, changed, original in (
            ("resource_type","medical_term_review:"+"0"*64,anchor["resource_type"]),
            ("actor_id",999,anchor["actor_id"]),
            ("tenant","b","a"),
            ("resource_id",999,term["id"]),
        ):
            with self.subTest(field=field):
                self.sql(f"UPDATE dev_audit SET {field}=:v WHERE id=:i",v=changed,i=anchor["id"])
                self.alias_denied()
                self.sql(f"UPDATE dev_audit SET {field}=:v WHERE id=:i",v=original,i=anchor["id"])
                self.assertTrue(self.search()["results"])
        self.sql("UPDATE dev_medical_terms SET reviewed_at='2000-01-01' WHERE id=:i",i=term["id"])
        self.alias_denied()
        self.sql("UPDATE dev_medical_terms SET reviewed_at=:a WHERE id=:i",a=snapshot["reviewed_at"],i=term["id"])
        self.sql("INSERT INTO dev_audit(tenant,actor_id,event,resource_type,resource_id,created_at) "
                 "SELECT tenant,actor_id,event,resource_type,resource_id,created_at FROM dev_audit WHERE id=:i",i=anchor["id"])
        self.alias_denied()
        self.sql("DELETE FROM dev_audit WHERE event='review_medical_term' AND resource_id=:i",i=term["id"])
        self.alias_denied()
        self.review(term,"revoke").raise_for_status()
        self.assertEqual(self.search()["normalization"]["status"],"no_reviewed_alias_match")

    def test_erased_reviewed_mapping_is_not_hidden_by_healthy_mapping_or_other_tenant(self):
        a = self.term().json()
        b = self.term(aliases=["violetgauge"]).json()
        for term in (a,b):
            self.review(term).raise_for_status()
        self.sql("DELETE FROM dev_medical_terms WHERE id=:i",i=a["id"])
        self.alias_denied()
        self.assertEqual(self.client.post("/api/dev/knowledge/search",json={"query":"violetgauge","use_terms":True}).status_code,409)
        self.assertFalse(self.listed(b["id"])["active_for_search"])
        self.login("outsider","b")
        self.assertEqual(self.search()["normalization"]["status"],"no_reviewed_alias_match")
        self.assertEqual(self.client.get("/api/dev/knowledge/terms").json()["terms"],[])

    def test_legacy_needs_explicit_exact_rereview_and_withdrawal_is_terminal(self):
        term = self.term().json()
        self.review(term).raise_for_status()
        anchor = self.events(term["id"])[0]
        # Simulate a pre-feature reviewed row that has only the old audit shape.
        self.sql("UPDATE dev_audit SET resource_type='medical_term' WHERE id=:i",i=anchor["id"])
        init_knowledge_schema(self.engine)
        self.assertEqual(len(self.events(term["id"])),1)
        self.alias_denied()
        listed = self.listed(term["id"])
        self.assertEqual(listed["review_lineage_status"],"legacy_unpinned")
        self.assertFalse(listed["bound_source_review_required"])
        self.assertEqual(self.review(term,content_reviewed=False).status_code,409)
        self.assertEqual(self.review(term,content_sha256="0"*64).status_code,409)
        self.assertEqual(self.review(term).json()["review_lineage_status"],"exact_review_audit")
        self.assertEqual(len(self.events(term["id"])),2)
        self.assertTrue(self.search()["results"])
        self.assertEqual(self.review(term).status_code,409)
        self.review(term,"revoke").raise_for_status()
        self.review(term,"revoke").raise_for_status()
        self.assertEqual(len(self.events(term["id"])),3)
        self.assertEqual(self.search()["normalization"]["status"],"no_reviewed_alias_match")
        self.sql("UPDATE dev_medical_terms SET status='reviewed' WHERE id=:i",i=term["id"])
        self.alias_denied()
        self.assertEqual(self.review(term).status_code,409)

    def test_history_limits_abstain_and_never_expand_partially(self):
        term = self.term().json()
        self.review(term).raise_for_status()
        with patch("medical_terms.MAX_TERM_HISTORY_EVENTS",0):
            self.assertEqual(self.search()["normalization"]["status"],"coverage_budget_exceeded")
            coverage = self.client.get("/api/dev/knowledge/terms/coverage").json()
            self.assertTrue(coverage["truncated"])
            self.assertEqual(coverage["facets"],[])
        with patch("medical_terms.MAX_TERM_HISTORY",1):
            self.assertEqual(self.term(aliases=["newwand"]).status_code,409)
            self.assertTrue(self.search()["results"])
        with patch("medical_terms.MAX_TERM_HISTORY_EVENTS",0):
            self.review(term,"revoke").raise_for_status()
            self.review(term,"revoke").raise_for_status()
        self.assertEqual(self.search()["normalization"]["status"],"no_reviewed_alias_match")


class RegistryTermLineageTests(unittest.TestCase):
    setUp = registry_fixture.DiscoveryInventoryAPITests.setUp
    login = registry_fixture.DiscoveryInventoryAPITests.login
    candidate = registry_fixture.DiscoveryInventoryAPITests.candidate
    clock = registry_fixture.DiscoveryInventoryAPITests.clock
    intake = registry_fixture.DiscoveryInventoryAPITests.intake
    approve = registry_fixture.DiscoveryInventoryAPITests.approve

    def test_clinvar_and_gene_therapy_term_reviews_stay_separate_from_registry_review(self):
        root = registry_fixture.ROOT
        for provider,topic,identifier,canonical,alias,fields in (
            ("clinvar","hbb","123","violet registry","fixturewand",
             {"accession_reported":"VCV000000123","vcv_accession_version_reported":"VCV000000123.2"}),
            ("clinicaltrials","gene_therapy","NCT00000001","amber registry","fixturegauge",{}),
        ):
            with self.subTest(provider=provider):
                source = self.intake(self.candidate(provider,topic,identifier,**fields),
                                     content=canonical+" nonclinical synthetic calibration fixture.")
                body={"source_id":source["id"],"source_version_sha256":source["version_sha256"],
                      "canonical":canonical,"aliases":[alias],"specialty":"Synthetic registry fixture","kind":"other"}
                self.assertEqual(self.client.post(root+"/terms",json=body).status_code,409)
                self.approve(source).raise_for_status()
                mapping=self.client.post(root+"/terms",json=body)
                mapping.raise_for_status()
                term=mapping.json()
                search=lambda **changes:self.client.post(root+"/search",json={"query":alias,"use_terms":True,**changes})
                self.assertEqual(search().json()["results"],[])
                review={"content_sha256":term["content_sha256"],"source_version_sha256":term["source_version_sha256"],"content_reviewed":True}
                response=self.client.post(f"{root}/terms/{term['id']}/review",json=review)
                response.raise_for_status()
                self.assertEqual(response.json()["review_lineage_status"],"exact_review_audit")
                result=search().json()
                self.assertEqual(result["normalization"]["status"],"expanded")
                self.assertEqual(result["normalization"]["mappings"][0]["source_id"],source["id"])
                self.assertEqual([hit["source_id"] for hit in result["results"]],[source["id"]])
                citation=self.client.get(result["results"][0]["citation_path"])
                citation.raise_for_status()
                self.assertEqual(citation.json()["discovery_provenance"]["provider"],provider)
                self.assertEqual(search(discovery_scope={"provider":provider,"topic":topic}).status_code,422)
                self.client.post(f"{root}/sources/{source['id']}/revoke",json={}).raise_for_status()
                self.assertEqual(search().json()["normalization"]["status"],"no_reviewed_alias_match")
                self.assertEqual(self.client.get(result["results"][0]["citation_path"]).status_code,404)


if __name__ == "__main__":
    unittest.main()
