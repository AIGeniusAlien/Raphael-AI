"""Authenticated SQLite regression for corrupt review/retrieval lineage; synthetic only."""
import unittest
from sqlalchemy import text
from fastapi import HTTPException
from dev_knowledge import search_evidence
from pubmed.excerpt_integrity import digest
from tests import test_dev_knowledge as fixture
from tests import test_public_discovery_api as discovery_fixture


class ExcerptIntegrityAPITests(unittest.TestCase):
    setUp = fixture.KnowledgeTests.setUp
    login = fixture.KnowledgeTests.login
    source = fixture.KnowledgeTests.source
    approve = fixture.KnowledgeTests.approve
    search = fixture.KnowledgeTests.search
    get_candidate = discovery_fixture.DiscoveryAPITests.get_candidate
    intake_payload = discovery_fixture.DiscoveryAPITests.intake_payload

    def corrupt(self, statement, **params):
        with self.engine.begin() as c:
            c.execute(text(statement), params)

    def test_pending_missing_chunk_cannot_replace_valid_approved_source(self):
        original = self.source()
        self.approve(original["id"])
        replacement = self.source(content="Violet new synthetic content, " * 150)
        self.corrupt("DELETE FROM dev_evidence_chunks WHERE source_id=:s AND ordinal=1", s=replacement["id"])
        r = self.client.post(f"/api/dev/knowledge/sources/{replacement['id']}/approve",json={})
        self.assertEqual(r.status_code,409,r.text)
        self.assertEqual({hit["source_id"] for hit in self.search()}, {original["id"]})
        with self.engine.connect() as c:
            self.assertEqual(c.execute(text("SELECT status FROM dev_evidence_sources WHERE id=:s"),{"s":replacement["id"]}).scalar(),"pending")

    def test_altered_chunk_is_rejected_in_search_citation_and_model_context(self):
        source = self.source()
        self.approve(source["id"])
        hit = self.search()[0]
        self.corrupt("UPDATE dev_evidence_chunks SET body=:b WHERE chunk_id=:i", b="Altered synthetic excerpt", i=hit["chunk_id"])
        response = self.client.post("/api/dev/knowledge/search",json={"query":"violet"})
        self.assertEqual(response.status_code,409,response.text)
        self.assertNotIn("Altered synthetic excerpt",response.text)
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,409)
        with self.assertRaises(HTTPException) as caught:
            search_evidence(self.engine,"alpha","violet")
        self.assertEqual(caught.exception.status_code,409)
        self.client.post(f"/api/dev/knowledge/sources/{source['id']}/revoke",json={}).raise_for_status()
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,404)

    def test_fts_drift_blocks_false_match_but_direct_citation_stays_valid(self):
        source = self.source()
        self.approve(source["id"])
        hit = self.search()[0]
        self.corrupt("UPDATE dev_evidence_fts SET body=:b WHERE chunk_id=:i", b="fabricated synthetic token", i=hit["chunk_id"])
        response = self.client.post("/api/dev/knowledge/search",json={"query":"fabricated"})
        self.assertEqual(response.status_code,409,response.text)
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,200)
        self.approve(source["id"])
        self.assertEqual(self.search("fabricated"),[])
        self.assertEqual(self.search()[0]["chunk_id"],hit["chunk_id"])

    def test_linked_snapshot_removal_cannot_downgrade_to_manual_review(self):
        item = self.get_candidate("clinicaltrials","gene_therapy","NCT00000001")
        response = self.client.post("/api/dev/knowledge/sources",json=self.intake_payload(item))
        response.raise_for_status()
        source = response.json()
        self.corrupt("DELETE FROM dev_evidence_discovery WHERE source_id=:s",s=source["id"])
        response = self.client.post(f"/api/dev/knowledge/sources/{source['id']}/approve",json={})
        self.assertEqual(response.status_code,409,response.text)
        self.assertEqual(self.search(),[])

    def test_rehashed_source_body_still_fails_version_and_tenant_isolation(self):
        source = self.source()
        self.approve(source["id"])
        hit = self.search()[0]
        changed = "Synthetic altered content, not medical evidence."
        self.corrupt("UPDATE dev_evidence_sources SET body=:b,content_sha256=:h WHERE id=:s",b=changed,h=digest(changed),s=source["id"])
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,409)
        self.assertEqual(self.client.post("/api/dev/knowledge/search",json={"query":"violet"}).status_code,409)
        self.login("outsider","beta")
        self.assertEqual(self.search(),[])
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,404)
