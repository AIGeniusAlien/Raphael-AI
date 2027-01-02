"""Synthetic exact intake audit, independent of mutable review state."""
import unittest
from unittest.mock import patch

from sqlalchemy import text
from dev_knowledge import init_knowledge_schema
from pubmed import excerpt_integrity, source_intake_audit as lineage
from tests import test_dev_knowledge as fixture
from tests import test_public_discovery_api as discovery_fixture
from tests import test_retrieval_eligibility_api as role_fixture
from tests.test_intake_packet_api import manual

ROOT = "/api/dev/knowledge"


class SourceIntakeAuditTests(unittest.TestCase):
    setUp = fixture.KnowledgeTests.setUp
    login = fixture.KnowledgeTests.login
    source = fixture.KnowledgeTests.source
    approve = fixture.KnowledgeTests.approve
    search = fixture.KnowledgeTests.search
    get_candidate = discovery_fixture.DiscoveryAPITests.get_candidate
    intake_payload = discovery_fixture.DiscoveryAPITests.intake_payload

    def review(self, source, version=None):
        return self.client.post(f"{ROOT}/sources/{source['id']}/approve", json={
            "version_sha256": version or source["version_sha256"], "provenance_reviewed": True})

    def detail(self, source):
        response = self.client.get(f"{ROOT}/sources/{source['id']}")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_exact_pin_dedup_review_and_legacy_explicit_boundary(self):
        source = self.source()
        self.assertEqual(source["intake_audit_status"], lineage.PINNED)
        self.assertEqual(self.source()["intake_audit_status"], lineage.PINNED)
        self.approve(source["id"])
        self.assertEqual(self.detail(source)["intake_audit_status"], lineage.PINNED)
        legacy = self.source(url="https://example.org/legacy")
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_audit SET resource_type='evidence_source' WHERE event=:e AND resource_id=:i"),
                      {"e": lineage.EVENT, "i": legacy["id"]})
        init_knowledge_schema(self.engine)
        self.assertEqual(self.detail(legacy)["intake_audit_status"], lineage.LEGACY)
        self.assertEqual(self.client.post(f"{ROOT}/sources/{legacy['id']}/approve", json={}).status_code, 409)
        self.assertEqual(self.review(legacy, "0"*64).status_code, 409)
        self.assertEqual(self.review(legacy).status_code, 200)
        detail = self.detail(legacy)
        self.assertEqual(detail["intake_audit_status"], lineage.LEGACY)
        self.assertEqual(detail["review_receipt"]["status"], "exact_review_recorded")
        self.assertEqual(len(self.search()), 2)

    def test_coherent_pending_rewrite_blocks_mutation_but_not_valid_prior_version(self):
        prior = self.source()
        self.approve(prior["id"])
        pending = self.source(content="Original pending amber synthetic excerpt.")
        altered = "Adversarially changed synthetic excerpt with coherent hashes."
        with self.engine.begin() as c:
            row = c.execute(text("SELECT * FROM dev_evidence_sources WHERE id=:i"), {"i":pending["id"]}).mappings().one()
            values = {k: row[k] for k in ("title","url","license_declaration","tier","source_type","org",
                      "jurisdiction","source_date","evidence_strength")}
            values.update(content=altered, permission_attested=True)
            version = excerpt_integrity.version_digest(values)
            c.execute(text("UPDATE dev_evidence_sources SET body=:b,content_sha256=:h,version_sha256=:v WHERE id=:i"),
                      {"b":altered,"h":excerpt_integrity.digest(altered),"v":version,"i":pending["id"]})
            c.execute(text("DELETE FROM dev_evidence_chunks WHERE source_id=:i"), {"i":pending["id"]})
            c.execute(text("INSERT INTO dev_evidence_chunks(chunk_id,source_id,ordinal,body) VALUES(:ch,:i,0,:b)"),
                      {"ch":excerpt_integrity.chunk_id(row["tenant"],row["url"],version,0,altered),"i":pending["id"],"b":altered})
        self.assertEqual(self.detail(pending)["intake_audit_status"], lineage.INVALID)
        self.assertEqual(self.review(pending, version).status_code, 409)
        payload = {k: pending[k] for k in ("url","title","org","tier","source_type","jurisdiction","source_date","evidence_strength","license_declaration","permission_attested")}
        self.assertEqual(self.client.post(ROOT+"/sources",json={**payload,"content":altered}).status_code,409)
        self.assertEqual(self.client.get(ROOT+"/discovery/inventory").status_code,409)
        self.assertEqual([hit["source_id"] for hit in self.search()],[prior["id"]])
        self.assertEqual(self.client.post(f"{ROOT}/sources/{pending['id']}/revoke",json={}).status_code,200)
        self.assertEqual(self.detail(pending)["status"],"revoked")

    def test_missing_approved_pin_blocks_matched_citation_and_search(self):
        source = self.source()
        self.approve(source["id"])
        hit = self.search()[0]
        with self.engine.begin() as c:
            c.execute(text("DELETE FROM dev_audit WHERE event=:e AND resource_id=:i"),{"e":lineage.EVENT,"i":source["id"]})
        self.assertEqual(self.detail(source)["intake_audit_status"],lineage.INVALID)
        self.assertEqual(self.client.post(ROOT+"/search",json={"query":"violet"}).status_code,409)
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,409)
        self.assertEqual(self.search("nonmatching"),[])
        self.assertEqual(self.client.post(f"{ROOT}/sources/{source['id']}/revoke",json={}).status_code,200)
        self.assertEqual(self.search(),[])

    def test_orphan_pending_membership_blocks_intake_without_cross_tenant_effect(self):
        pending = self.source()
        with self.engine.begin() as c:
            c.execute(text("DELETE FROM dev_evidence_chunks WHERE source_id=:i"),{"i":pending["id"]})
            c.execute(text("DELETE FROM dev_evidence_sources WHERE id=:i"),{"i":pending["id"]})
        self.assertEqual(self.client.post(ROOT+"/sources",json=manual()).status_code,409)
        self.assertEqual(self.client.get(ROOT+"/discovery/inventory").status_code,409)
        self.login("outsider","beta")
        self.assertEqual(self.source()["intake_audit_status"],lineage.PINNED)

    def test_packet_cap_rolls_back_source_chunks_and_anchor(self):
        with patch.object(lineage,"MAX_HISTORY",1):
            response = self.client.post(ROOT+"/source-packets",json={"sources":[manual(),manual(2)],"confirm_pending_only":True})
        self.assertEqual(response.status_code,409,response.text)
        with self.engine.connect() as c:
            for sql in ("SELECT count(*) FROM dev_evidence_sources","SELECT count(*) FROM dev_evidence_chunks",
                        "SELECT count(*) FROM dev_audit WHERE event='intake_evidence_source'"):
                self.assertEqual(c.execute(text(sql)).scalar(),0)

    def test_pending_clinvar_snapshot_cannot_be_stripped_and_rehashed_as_manual(self):
        candidate = self.get_candidate("clinvar","hbb","123")
        response = self.client.post(ROOT+"/sources",json=self.intake_payload(candidate))
        self.assertEqual(response.status_code,200,response.text)
        source = response.json()
        self.assertEqual(source["intake_audit_status"],lineage.PINNED)
        self.assertEqual(source["discovery_provenance"]["provider"],"clinvar")
        self.assertEqual(self.search(),[])
        with self.engine.begin() as c:
            row = c.execute(text("SELECT * FROM dev_evidence_sources WHERE id=:i"),{"i":source["id"]}).mappings().one()
            values = {k:row[k] for k in ("title","url","license_declaration","tier","source_type","org",
                      "jurisdiction","source_date","evidence_strength")}
            values.update(content=row["body"],permission_attested=True)
            version = excerpt_integrity.version_digest(values)
            c.execute(text("DELETE FROM dev_evidence_discovery WHERE source_id=:i"),{"i":source["id"]})
            c.execute(text("UPDATE dev_evidence_sources SET version_sha256=:v WHERE id=:i"),{"v":version,"i":source["id"]})
            c.execute(text("UPDATE dev_evidence_chunks SET chunk_id=:ch WHERE source_id=:i"),
                      {"ch":excerpt_integrity.chunk_id(row["tenant"],row["url"],version,0,row["body"]),"i":source["id"]})
        self.assertEqual(self.detail(source)["intake_audit_status"],lineage.INVALID)
        self.assertEqual(self.review(source,version).status_code,409)
        self.assertEqual(self.search(),[])

    def test_actor_digest_duplicate_and_missing_membership(self):
        source = self.source()
        with self.engine.connect() as c:
            row = c.execute(text("SELECT * FROM dev_evidence_sources WHERE id=:i"),{"i":source["id"]}).mappings().one()
            header = dict(row, snapshot_sha256=None)
        anchor = dict(resource_id=source["id"],actor_id=header["created_by"],resource_type=lineage.audit_resource(header))
        self.assertEqual(lineage.reconcile([header],[anchor]),({source["id"]:lineage.PINNED},True))
        for anchors in ([],[anchor,anchor],[dict(anchor,actor_id=header["created_by"]+1)],
                        [dict(anchor,resource_type=lineage.PREFIX+"0"*64)],
                        [anchor,dict(anchor,resource_id=source["id"]+1)]):
            with self.subTest(anchors=anchors):
                self.assertFalse(lineage.reconcile([header],anchors)[1])


class SourceIntakeRoleTests(unittest.TestCase):
    setUp = role_fixture.RetrievalRoleIntegrationTests.setUp
    login = role_fixture.RetrievalRoleIntegrationTests.login
    paths = role_fixture.RetrievalRoleIntegrationTests.paths
    ask = role_fixture.RetrievalRoleIntegrationTests.ask

    def test_missing_intake_anchor_blocks_both_roles_before_provider(self):
        with self.engine.begin() as c:
            c.execute(text("DELETE FROM dev_audit WHERE event=:e AND resource_id=:i"),
                      {"e":lineage.EVENT,"i":self.source_id})
        for role_name,path in self.paths():
            self.login(role_name)
            response = self.ask(path)
            self.assertEqual(response.status_code,503,response.text)
            self.assertEqual(self.client.get(path).json()["messages"][-1]["status"],"failed")
        self.assertEqual(self.calls,[])
