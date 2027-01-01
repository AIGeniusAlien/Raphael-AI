"""Synthetic actual SQLite API tests; no public-source requests."""
import json
import unittest
from sqlalchemy import text
from dev_knowledge import init_knowledge_schema
from pubmed import monitor_receipts as mr
from pubmed.provenance import canonical_json,sha256
from tests import test_evidence_monitoring_api as fixture
from tests import test_topic_inventory_api as topic
from tests import test_retrieval_eligibility_api as role

ROOT=fixture.ROOT


class MonitorReceiptAPITests(unittest.TestCase):
    setUp=fixture.MonitoringAPITests.setUp
    login=fixture.MonitoringAPITests.login
    candidate=fixture.MonitoringAPITests.candidate
    intake=fixture.MonitoringAPITests.intake
    approve=fixture.MonitoringAPITests.approve
    observe=fixture.MonitoringAPITests.observe
    history=fixture.MonitoringAPITests.history
    hits=fixture.MonitoringAPITests.hits
    source=fixture.MonitoringAPITests.source
    initial=fixture.MonitoringAPITests.initial

    def mutate(self,sql,**params):
        with self.engine.begin() as c:
            c.execute(text(sql),params)

    def reviewed_history(self):
        source,_=self.initial()
        observations=[]
        for at in ("2026-02-01T00:00:00Z","2026-03-01T00:00:00Z"):
            result=self.observe(source,self.candidate(at));result.raise_for_status()
            observations.append(result.json()["observation"])
        return source,observations

    def pins(self,source):
        with self.engine.connect() as c:
            return [mr.verify(row) for row in c.execute(text("SELECT * FROM dev_evidence_monitor_receipts "
                "WHERE source_id=:i ORDER BY observation_id"),{"i":source["id"]}).mappings()]

    def blocked(self,source,hit):
        self.assertEqual(self.history(source).status_code,409)
        self.assertEqual(self.client.get(f"{ROOT}/sources/{source['id']}").status_code,409)
        self.assertEqual(self.client.post(ROOT+"/search",json={"query":"violet"}).status_code,409)
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,409)
        self.assertEqual(self.client.get(ROOT+"/discovery/inventory").status_code,409)

    def test_deleted_older_history_fails_closed_even_with_valid_latest_and_safe_withdrawal(self):
        source,observations=self.reviewed_history()
        hit=self.hits()[0]
        self.assertEqual(len(self.pins(source)),2)
        self.mutate("DELETE FROM dev_evidence_observations WHERE id=:i",i=observations[0]["id"])
        self.blocked(source,hit)
        self.assertEqual(self.observe(source,self.candidate("2026-04-01T00:00:00Z")).status_code,409)
        self.assertEqual(self.client.post(f"{ROOT}/sources/{source['id']}/revoke",json={}).status_code,200)
        self.assertEqual(self.hits(),[])  # closed damaged routine history does not disable other retrieval
        self.login("outsider","beta")
        self.assertEqual(self.hits(),[])
        self.assertEqual(self.history(source).status_code,404)

    def test_coherently_rehashed_old_timestamp_is_rejected(self):
        source,observations=self.reviewed_history()
        hit=self.hits()[0]
        older=observations[0]
        candidate=older["snapshot"]
        candidate["retrieved_at"]="2026-02-02T00:00:00+00:00"
        raw=canonical_json(candidate)
        self.mutate("UPDATE dev_evidence_observations SET snapshot_json=:j,snapshot_sha256=:h,observed_at=:at WHERE id=:i",
                    j=raw,h=sha256(raw),at=candidate["retrieved_at"],i=older["id"])
        self.blocked(source,hit)

    def test_observation_and_receipt_deletion_does_not_hide_original_audits(self):
        source,observations=self.reviewed_history()
        hit=self.hits()[0]
        self.mutate("DELETE FROM dev_evidence_observations WHERE source_id=:i",i=source["id"])
        self.mutate("DELETE FROM dev_evidence_monitor_receipts WHERE source_id=:i",i=source["id"])
        self.blocked(source,hit)
        self.assertEqual(self.approve(source).status_code,409)

    def test_legacy_reconciliation_is_distinct_and_idempotent(self):
        source,observations=self.reviewed_history()
        self.mutate("DROP TABLE dev_evidence_monitor_receipts")
        self.mutate("DELETE FROM dev_audit WHERE event=:e",e=mr.NEW)
        init_knowledge_schema(self.engine)
        pins=self.pins(source)
        self.assertEqual([p["basis"] for p in pins],["legacy_audit_reconciled"]*2)
        init_knowledge_schema(self.engine)
        self.assertEqual(self.pins(source),pins)
        next_record=self.candidate("2026-04-01T00:00:00Z")
        self.observe(source,next_record).raise_for_status()
        self.assertTrue(self.observe(source,next_record).json()["deduplicated"])
        self.assertEqual([p["basis"] for p in self.pins(source)],["legacy_audit_reconciled"]*2+["confirmed_observation"])
        self.assertEqual(self.history(source).json()["count"],3)

    def test_lost_receipt_table_not_backfilled_and_withdrawal_remains_available(self):
        source,observations=self.reviewed_history()
        hit=self.hits()[0]
        self.mutate("DROP TABLE dev_evidence_monitor_receipts")
        init_knowledge_schema(self.engine)
        self.assertEqual(self.pins(source),[])
        self.blocked(source,hit)
        self.assertEqual(self.client.post(f"{ROOT}/sources/{source['id']}/revoke",json={}).status_code,200)
        self.assertEqual(self.hits(),[])

    def test_damaged_legacy_history_does_not_create_attestation_or_block_safe_startup(self):
        source,observations=self.reviewed_history()
        hit=self.hits()[0]
        self.mutate("DROP TABLE dev_evidence_monitor_receipts")
        self.mutate("DELETE FROM dev_audit WHERE event=:e",e=mr.NEW)
        self.mutate("UPDATE dev_evidence_observations SET snapshot_json='{}' WHERE id=:i",i=observations[0]["id"])
        init_knowledge_schema(self.engine)
        self.assertEqual(self.pins(source),[])
        self.blocked(source,hit)
        self.assertEqual(self.client.post(f"{ROOT}/sources/{source['id']}/revoke",json={}).status_code,200)
        self.assertEqual(self.hits(),[])


class RegistryRoutineReceiptTests(unittest.TestCase):
    setUp=topic.DiscoveryInventoryAPITests.setUp
    login=topic.DiscoveryInventoryAPITests.login
    candidate=topic.DiscoveryInventoryAPITests.candidate
    clock=topic.DiscoveryInventoryAPITests.clock
    intake=topic.DiscoveryInventoryAPITests.intake
    approve=topic.DiscoveryInventoryAPITests.approve
    observe=topic.DiscoveryInventoryAPITests.observe
    search=topic.DiscoveryInventoryAPITests.search

    def test_genomic_pubmed_and_versioned_clinvar_observations_are_exactly_pinned(self):
        for provider,topic_id,identifier,fields in (
            ("pubmed","genomic_medicine","123",{}),
            ("clinvar","hbb","456",{"accession_reported":"VCV000000456","vcv_accession_version_reported":"VCV000000456.2"})):
            source=self.intake(self.candidate(provider,topic_id,identifier,**fields))
            self.approve(source).raise_for_status()
            candidate=self.candidate(provider,topic_id,identifier,at="2026-02-01T00:00:00Z",**fields)
            result=self.observe(source,candidate);result.raise_for_status()
            self.assertEqual(result.json()["observation"]["outcome"],mr.EVENT)
            hit=self.search(provider,topic_id)[0]
            with self.engine.begin() as c:
                stored=c.execute(text("SELECT * FROM dev_evidence_monitor_receipts WHERE source_id=:i"),
                    {"i":source["id"]}).mappings().one()
                self.assertEqual(mr.verify(stored)["snapshot_sha256"],result.json()["observation"]["snapshot_sha256"])
            self.assertEqual(self.client.get(hit["citation_path"]).status_code,200)


class RoutineRoleTests(unittest.TestCase):
    setUp=role.RetrievalRoleIntegrationTests.setUp
    login=role.RetrievalRoleIntegrationTests.login
    paths=role.RetrievalRoleIntegrationTests.paths
    ask=role.RetrievalRoleIntegrationTests.ask
    candidate=fixture.MonitoringAPITests.candidate
    intake=fixture.MonitoringAPITests.intake
    approve=fixture.MonitoringAPITests.approve
    observe=fixture.MonitoringAPITests.observe

    def test_lost_routine_receipt_blocks_both_provider_roles_before_dispatch(self):
        self.login()
        source=self.intake(self.candidate("2026-01-01T00:00:00Z"))
        self.approve(source).raise_for_status()
        self.observe(source,self.candidate("2026-02-01T00:00:00Z")).raise_for_status()
        with self.engine.begin() as c:
            c.execute(text("DELETE FROM dev_evidence_monitor_receipts WHERE source_id=:i"),{"i":source["id"]})
        for role_name,path in self.paths():
            self.login(role_name)
            response=self.ask(path)
            self.assertEqual(response.status_code,503,response.text)
            self.assertEqual(self.client.get(path).json()["messages"][-1]["status"],"failed")
        self.assertEqual(self.calls,[])
