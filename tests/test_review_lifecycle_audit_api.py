"""Exact original review and terminal disposition audits; synthetic SQLite only."""
import unittest
from sqlalchemy import text
from dev_knowledge import init_knowledge_schema
from pubmed import review_receipts as lineage
from tests import test_review_receipts_api as receipt_fixture

ROOT = receipt_fixture.ROOT


class ReviewLifecycleAuditAPITests(unittest.TestCase):
    setUp = receipt_fixture.ReviewReceiptAPITests.setUp
    login = receipt_fixture.ReviewReceiptAPITests.login
    candidate = receipt_fixture.ReviewReceiptAPITests.candidate
    clock = receipt_fixture.ReviewReceiptAPITests.clock
    intake = receipt_fixture.ReviewReceiptAPITests.intake
    approve = receipt_fixture.ReviewReceiptAPITests.approve
    search = receipt_fixture.ReviewReceiptAPITests.search
    observe = receipt_fixture.ReviewReceiptAPITests.observe
    linked = receipt_fixture.ReviewReceiptAPITests.linked
    inventory = receipt_fixture.ReviewReceiptAPITests.inventory
    mutate = receipt_fixture.ReviewReceiptAPITests.mutate
    blocked = receipt_fixture.ReviewReceiptAPITests.blocked
    read_receipt = receipt_fixture.ReviewReceiptAPITests.read_receipt

    def events(self, identifier, event):
        with self.engine.connect() as c:
            return [dict(row) for row in c.execute(text("SELECT * FROM dev_audit WHERE resource_id=:i AND event=:e ORDER BY id"),
                                                   {"i":identifier,"e":event}).mappings()]

    def revoke(self, source):
        result = self.client.post(f"{ROOT}/sources/{source['id']}/revoke",json={})
        self.assertEqual(result.status_code,200,result.text)

    def restore_approved(self, source):
        row = self.read_receipt(source["id"])
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_evidence_sources SET status='approved' WHERE id=:i"),{"i":source["id"]})
            c.execute(text("UPDATE dev_evidence_review_receipts SET state='approved',state_sha256=:h WHERE source_id=:i"),
                      {"i":source["id"],"h":lineage.state_digest(row["approval_sha256"],"approved")})
            c.execute(text("INSERT INTO dev_evidence_fts(chunk_id,title,body) SELECT ch.chunk_id,s.title,ch.body "
                           "FROM dev_evidence_chunks ch JOIN dev_evidence_sources s ON s.id=ch.source_id WHERE s.id=:i"),
                      {"i":source["id"]})

    def test_coherent_reviewer_timestamp_rehash_cannot_inherit_original_review(self):
        source = self.linked("pubmed","genomic_medicine","123")
        identifier = source["id"]
        hit = self.search("pubmed","genomic_medicine")[0]
        row = self.read_receipt(identifier)
        payload = lineage.verify(row)
        payload["reviewed_at"] = "2027-01-01T00:13:00+00:00"
        raw,pin = lineage.encode(payload)
        self.mutate("UPDATE dev_evidence_sources SET reviewed_at=:a WHERE id=:i",a=payload["reviewed_at"],i=identifier)
        self.mutate("UPDATE dev_evidence_review_receipts SET approval_json=:j,approval_sha256=:h,state_sha256=:s WHERE source_id=:i",
                    j=raw,h=pin,s=lineage.state_digest(pin,"approved"),i=identifier)
        self.blocked()
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,409)
        self.assertEqual(self.approve(source).status_code,409)
        self.assertEqual(self.client.get(f"{ROOT}/sources/{identifier}").json()["review_receipt"]["status"],"integrity_review_required")
        self.revoke(source)
        self.assertEqual(self.events(identifier,lineage.CLOSE_EVENT),[])
        self.blocked()  # safe withdrawal does not rewrite damaged history

    def test_revoked_exact_source_cannot_be_resurrected_with_coherent_state_and_fts(self):
        source = self.linked("clinicaltrials","gene_therapy","NCT00000001")
        hit = self.search("clinicaltrials","gene_therapy")[0]
        self.revoke(source)
        self.revoke(source)
        closure = self.events(source["id"],lineage.CLOSE_EVENT)
        self.assertEqual(len(closure),1)
        self.assertEqual(self.search(),[])
        self.restore_approved(source)
        self.blocked()
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,409)
        self.assertEqual(self.approve(source).status_code,409)
        self.revoke(source)
        self.assertEqual(self.events(source["id"],lineage.CLOSE_EVENT),closure)
        self.assertEqual(self.read_receipt(source["id"])["state"],"approved")

    def test_exact_supersession_then_revocation_records_ordered_history(self):
        first = self.linked("clinvar","hbb","123")
        second = self.intake(self.candidate("clinvar","hbb","123",at="2026-02-01T00:00:00Z"),
                             content="Violet synthetic revised marker.")
        self.approve(second).raise_for_status()
        self.assertEqual(self.read_receipt(first["id"])["state"],"superseded")
        self.revoke(first)
        self.revoke(first)
        closures = self.events(first["id"],lineage.CLOSE_EVENT)
        self.assertEqual(len(closures),2)
        self.assertIn(":superseded:",closures[0]["resource_type"])
        self.assertIn(":revoked:",closures[1]["resource_type"])
        self.assertEqual(self.inventory()["source_versions_by_status"]["approved"],1)
        self.mutate("UPDATE dev_audit SET actor_id=NULL WHERE id=:i",i=closures[0]["id"])
        self.blocked()

    def test_missing_duplicate_or_orphan_closure_blocks_history_and_other_tenant_isolated(self):
        source = self.linked()
        self.revoke(source)
        closure = self.events(source["id"],lineage.CLOSE_EVENT)[0]
        self.mutate("INSERT INTO dev_audit(tenant,actor_id,event,resource_type,resource_id,created_at) "
                    "SELECT tenant,actor_id,event,resource_type,resource_id,created_at FROM dev_audit WHERE id=:i",i=closure["id"])
        self.blocked()
        self.mutate("DELETE FROM dev_audit WHERE event=:e AND id!=:i",e=lineage.CLOSE_EVENT,i=closure["id"])
        self.mutate("UPDATE dev_audit SET resource_id=999999 WHERE id=:i",i=closure["id"])
        self.blocked()
        self.mutate("DELETE FROM dev_audit WHERE id=:i",i=closure["id"])
        init_knowledge_schema(self.engine)
        self.blocked()
        self.login("outsider","beta")
        self.assertEqual(self.search(),[])

    def test_legacy_closed_receipt_is_not_reconstructed_and_remains_ineligible(self):
        source = self.linked()
        identifier = source["id"]
        self.revoke(source)
        # Represent an older pre-upgrade receipt and generic audit, not a
        # recovery action for real corrupted data.
        self.mutate("UPDATE dev_audit SET resource_type=:r WHERE event=:e AND resource_id=:i",
                    r=lineage.RESOURCE,e=lineage.EVENT,i=identifier)
        self.mutate("DELETE FROM dev_audit WHERE event=:e AND resource_id=:i",e=lineage.CLOSE_EVENT,i=identifier)
        init_knowledge_schema(self.engine)
        self.assertEqual(self.inventory()["source_versions_by_status"]["revoked"],1)
        self.assertEqual(self.search(),[])
        self.assertEqual(self.approve(source).status_code,409)
        self.revoke(source)
        self.assertEqual(self.events(identifier,lineage.CLOSE_EVENT),[])

    def test_registry_quarantine_records_exact_closure_with_observer_actor(self):
        source = self.linked("clinicaltrials","gene_therapy","NCT00000001")
        changed = self.candidate("clinicaltrials","gene_therapy","NCT00000001",at="2026-03-01T00:00:00Z",
                                 overall_status_reported="SYNTHETIC_CHANGED")
        self.observe(source,changed).raise_for_status()
        closure = self.events(source["id"],lineage.CLOSE_EVENT)
        self.assertEqual(len(closure),1)
        self.assertEqual(closure[0]["actor_id"],self.events(source["id"],"metadata_changed_quarantined")[0]["actor_id"])
        row = self.read_receipt(source["id"])
        self.assertEqual(closure[0]["resource_type"],lineage.closure_resource(
            row["approval_sha256"],"revoked",closure[0]["actor_id"],closure[0]["created_at"]))
        self.assertEqual(self.search(),[])
        self.assertEqual(self.inventory()["approved_chunks"],0)

    def test_legacy_generic_approval_stays_unpinned_and_new_closure_is_recorded(self):
        source = self.linked()
        identifier = source["id"]
        self.assertEqual(source["review_receipt"]["audit_status"],lineage.EXACT)
        self.mutate("UPDATE dev_audit SET resource_type=:r WHERE event=:e AND resource_id=:i",
                    r=lineage.RESOURCE,e=lineage.EVENT,i=identifier)
        init_knowledge_schema(self.engine)
        result = self.approve(source)
        result.raise_for_status()
        self.assertEqual(result.json()["review_receipt"]["audit_status"],lineage.LEGACY)
        self.assertEqual(len(self.events(identifier,lineage.EVENT)),1)
        self.assertEqual(len(self.search()),1)
        self.revoke(source)
        self.assertEqual(len(self.events(identifier,lineage.CLOSE_EVENT)),1)
        self.restore_approved(source)
        self.blocked()


class ReviewLifecycleRoleTests(unittest.TestCase):
    setUp = receipt_fixture.ReceiptRoleTests.setUp
    login = receipt_fixture.ReceiptRoleTests.login
    paths = receipt_fixture.ReceiptRoleTests.paths
    ask = receipt_fixture.ReceiptRoleTests.ask

    def test_malformed_original_approval_audit_blocks_both_roles_before_provider(self):
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_audit SET resource_type='malformed' WHERE event=:e AND resource_id=:i"),
                      {"e":lineage.EVENT,"i":self.source_id})
        for role,path in self.paths():
            self.login(role)
            response = self.ask(path)
            self.assertEqual(response.status_code,503,response.text)
            self.assertEqual(self.client.get(path).json()["messages"][-1]["status"],"failed")
        self.assertEqual(self.calls,[])
