"""Synthetic explicit source withdrawals before and after review."""
import unittest
from sqlalchemy import text
from pubmed import source_intake_audit as lineage
from dev_knowledge import init_knowledge_schema
from tests import test_source_intake_audit_api as fixture
from tests import test_retrieval_eligibility_api as role_fixture

ROOT = "/api/dev/knowledge"


class ExplicitWithdrawalTests(unittest.TestCase):
    setUp = fixture.SourceIntakeAuditTests.setUp
    login = fixture.SourceIntakeAuditTests.login
    source = fixture.SourceIntakeAuditTests.source
    approve = fixture.SourceIntakeAuditTests.approve
    review = fixture.SourceIntakeAuditTests.review
    search = fixture.SourceIntakeAuditTests.search
    detail = fixture.SourceIntakeAuditTests.detail
    get_candidate = fixture.SourceIntakeAuditTests.get_candidate
    intake_payload = fixture.SourceIntakeAuditTests.intake_payload

    def mutate(self, sql, **params):
        with self.engine.begin() as c:
            c.execute(text(sql), params)

    def events(self, source):
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(text("SELECT * FROM dev_audit WHERE event=:e AND resource_id=:i ORDER BY id"),
                    {"e":lineage.WITHDRAW_EVENT,"i":source["id"]}).mappings()]

    def revoke(self, source):
        r = self.client.post(f"{ROOT}/sources/{source['id']}/revoke",json={})
        self.assertEqual(r.status_code,200,r.text)

    def test_pending_manual_withdrawal_blocks_rollback_and_preserves_healthy_source(self):
        healthy = self.source()
        self.approve(healthy["id"])
        pending = self.source(url="https://example.org/withdrawn",content="Synthetic amber fixture.")
        self.revoke(pending)
        first = self.events(pending)
        self.assertEqual(len(first),1)
        self.assertTrue(first[0]["resource_type"].startswith(lineage.WITHDRAW_PREFIX))
        self.revoke(pending)
        self.assertEqual(first,self.events(pending))
        self.mutate("UPDATE dev_evidence_sources SET status='pending' WHERE id=:i",i=pending["id"])
        self.assertEqual(self.detail(pending)["intake_audit_status"],lineage.INVALID)
        self.assertEqual(self.review(pending).status_code,409)
        self.assertEqual(self.client.get(ROOT+"/discovery/inventory").status_code,409)
        self.assertEqual([hit["source_id"] for hit in self.search()],[healthy["id"]])
        self.revoke(pending)
        self.assertEqual(self.detail(pending)["status"],"revoked")
        self.assertEqual(first,self.events(pending))

    def test_pending_clinvar_withdrawal_cannot_be_approved_after_status_reversal(self):
        candidate = self.get_candidate("clinvar","hbb","123")
        r = self.client.post(ROOT+"/sources",json=self.intake_payload(candidate))
        self.assertEqual(r.status_code,200,r.text)
        pending = r.json()
        self.revoke(pending)
        self.mutate("UPDATE dev_evidence_sources SET status='pending' WHERE id=:i",i=pending["id"])
        self.assertEqual(self.review(pending).status_code,409)
        self.assertEqual(self.search(),[])

    def test_duplicate_exact_event_and_bounded_history_block_without_repair(self):
        from unittest.mock import patch
        pending = self.source()
        self.revoke(pending)
        with patch.object(lineage,"MAX_WITHDRAWALS",0):
            self.assertEqual(self.client.get(ROOT+"/discovery/inventory").status_code,409)
        self.mutate("INSERT INTO dev_audit(tenant,actor_id,event,resource_type,resource_id,created_at) "
                    "SELECT tenant,actor_id,event,resource_type,resource_id,created_at FROM dev_audit WHERE event=:e AND resource_id=:i",
                    e=lineage.WITHDRAW_EVENT,i=pending["id"])
        self.assertEqual(self.detail(pending)["intake_audit_status"],lineage.INVALID)
        self.revoke(pending)
        self.assertEqual(len(self.events(pending)),2)

    def test_legacy_repeated_explicit_revocations_remain_terminal(self):
        pending = self.source()
        self.revoke(pending)
        self.mutate("UPDATE dev_audit SET resource_type='evidence_source' WHERE event=:e AND resource_id=:i",e=lineage.WITHDRAW_EVENT,i=pending["id"])
        self.mutate("INSERT INTO dev_audit(tenant,actor_id,event,resource_type,resource_id,created_at) "
                    "SELECT tenant,actor_id,event,resource_type,resource_id,created_at FROM dev_audit WHERE event=:e AND resource_id=:i",
                    e=lineage.WITHDRAW_EVENT,i=pending["id"])
        init_knowledge_schema(self.engine)
        self.assertEqual(self.client.get(ROOT+"/discovery/inventory").status_code,200)
        self.mutate("UPDATE dev_evidence_sources SET status='pending' WHERE id=:i",i=pending["id"])
        self.assertEqual(self.review(pending).status_code,409)
        self.revoke(pending)
        self.assertEqual(len(self.events(pending)),2)

    def test_marker_corruption_and_orphan_fail_closed_without_cross_tenant_effect(self):
        pending = self.source()
        self.revoke(pending)
        e = self.events(pending)[0]
        self.mutate("UPDATE dev_audit SET actor_id=actor_id+1 WHERE id=:i",i=e["id"])
        self.assertEqual(self.detail(pending)["intake_audit_status"],lineage.INVALID)
        self.revoke(pending)
        self.assertEqual(self.events(pending)[0]["actor_id"],e["actor_id"]+1)
        self.mutate("UPDATE dev_audit SET resource_id=999999 WHERE id=:i",i=e["id"])
        self.assertEqual(self.client.get(ROOT+"/discovery/inventory").status_code,409)
        self.login("outsider","beta")
        self.assertEqual(self.source()["intake_audit_status"],lineage.PINNED)


class ExplicitWithdrawalRoleTests(unittest.TestCase):
    setUp = role_fixture.RetrievalRoleIntegrationTests.setUp
    login = role_fixture.RetrievalRoleIntegrationTests.login
    paths = role_fixture.RetrievalRoleIntegrationTests.paths
    ask = role_fixture.RetrievalRoleIntegrationTests.ask

    def test_recorded_explicit_withdrawal_blocks_both_roles_even_if_approved_flag_remains(self):
        # A legacy generic terminal event against a still-approved source is
        # inconsistent; its existing valid receipt and FTS must not bypass it.
        with self.engine.begin() as c:
            c.execute(text("INSERT INTO dev_audit(tenant,actor_id,event,resource_type,resource_id,created_at) "
                           "SELECT tenant,created_by,:e,'evidence_source',id,created_at FROM dev_evidence_sources WHERE id=:i"),
                      {"e":lineage.WITHDRAW_EVENT,"i":self.source_id})
        for role,path in self.paths():
            self.login(role)
            result = self.ask(path)
            self.assertEqual(result.status_code,503,result.text)
        self.assertEqual(self.calls,[])
