"""Real SQLite synthetic API regressions; mocked public metadata, no network."""
import json
import unittest
from fastapi import HTTPException
from sqlalchemy import text
from dev_knowledge import init_knowledge_schema
from pubmed import quarantine_receipts as qr
from pubmed.provenance import canonical_json, sha256
from tests import test_review_receipts_api as review
from tests import test_pubmed_identity_hold_api as pm

ROOT=review.ROOT


class QuarantineReceiptAPITests(unittest.TestCase):
    setUp=review.ReviewReceiptAPITests.setUp
    login=review.ReviewReceiptAPITests.login
    candidate=review.ReviewReceiptAPITests.candidate
    clock=review.ReviewReceiptAPITests.clock
    intake=review.ReviewReceiptAPITests.intake
    approve=review.ReviewReceiptAPITests.approve
    inventory=review.ReviewReceiptAPITests.inventory
    search=review.ReviewReceiptAPITests.search
    observe=review.ReviewReceiptAPITests.observe
    linked=review.ReviewReceiptAPITests.linked
    mutate=review.ReviewReceiptAPITests.mutate
    blocked=review.ReviewReceiptAPITests.blocked

    def changed_trial(self):
        source=self.linked()
        candidate=self.candidate("clinicaltrials","gene_therapy","NCT00000001",
            at="2026-02-01T00:00:00Z",overall_status_reported="SYNTHETIC_CHANGED")
        result=self.observe(source,candidate);result.raise_for_status()
        return source

    def receipt(self,source):
        with self.engine.connect() as c:
            return qr.verify(c.execute(text("SELECT * FROM dev_evidence_quarantine_receipts WHERE source_id=:i"),
                {"i":source["id"]}).mappings().one())

    def test_deleted_trial_history_blocks_alias_and_healthy_citation_but_not_other_tenant(self):
        source=self.changed_trial()
        self.assertEqual(self.receipt(source)["basis"],"confirmed_observation")
        pending=self.intake({"url":"https://www.clinicaltrials.gov/ct2/show/NCT00000001"},linked=False)
        healthy=self.linked("pubmed","genomic_medicine","789")
        hit=self.search("pubmed","genomic_medicine")[0]
        self.mutate("DELETE FROM dev_evidence_observations WHERE source_id=:i",i=source["id"])
        self.assertEqual(self.approve(pending).status_code,409)
        self.blocked()
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,409)
        self.mutate("DELETE FROM dev_evidence_quarantine_receipts WHERE source_id=:i",i=source["id"])
        self.blocked()
        self.assertEqual(self.client.post(f"{ROOT}/sources/{healthy['id']}/revoke",json={}).status_code,200)
        self.login("outsider","beta")
        self.assertEqual(self.search(),[])
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,404)

    def test_coherent_rehash_of_trial_observation_cannot_replace_recorded_quarantine(self):
        source=self.changed_trial()
        with self.engine.begin() as c:
            raw=c.execute(text("SELECT snapshot_json FROM dev_evidence_observations WHERE source_id=:i"),
                          {"i":source["id"]}).scalar()
            snapshot=json.loads(raw)
            record=snapshot["record"]
            record["overall_status_reported"]="SYNTHETIC_REWRITTEN"
            record["metadata_sha256"]=sha256(canonical_json({k:v for k,v in record.items() if k!="metadata_sha256"}))
            raw=canonical_json(snapshot)
            c.execute(text("UPDATE dev_evidence_observations SET snapshot_json=:j,snapshot_sha256=:h WHERE source_id=:i"),
                      {"i":source["id"],"j":raw,"h":sha256(raw)})
        self.blocked()
        self.assertEqual(self.client.get(f"{ROOT}/sources/{source['id']}/observations").status_code,409)

    def test_clinvar_version_floor_receipt_loss_fails_closed(self):
        first=self.linked("clinvar","hbb","123",accession_reported="VCV000000123",
                          vcv_accession_version_reported="VCV000000123.2")
        changed=self.candidate("clinvar","hbb","123",at="2026-02-01T00:00:00Z",
                               accession_reported="VCV000000123",vcv_accession_version_reported="VCV000000123.3")
        self.observe(first,changed).raise_for_status()
        pending=self.intake(changed,content="Violet synthetic replacement.")
        self.mutate("DELETE FROM dev_evidence_quarantine_receipts WHERE source_id=:i",i=first["id"])
        self.assertEqual(self.approve(pending).status_code,409)
        self.blocked(discovery_scope={"provider":"clinvar","topic":"hbb"})

    def test_legacy_migration_distinguished_and_idempotent(self):
        source=self.changed_trial()
        self.mutate("DROP TABLE dev_evidence_quarantine_receipts")
        self.mutate("DELETE FROM dev_audit WHERE event=:e",e=qr.RECEIPT_EVENT)
        init_knowledge_schema(self.engine)
        legacy=self.receipt(source)
        self.assertEqual(legacy["basis"],"legacy_audit_reconciled")
        init_knowledge_schema(self.engine)
        self.assertEqual(self.receipt(source),legacy)
        with self.engine.connect() as c:
            self.assertEqual(c.execute(text("SELECT actor_id FROM dev_audit WHERE event=:e"),
                             {"e":qr.LEGACY_EVENT}).all(),[(None,)])
        self.assertEqual(self.search(),[])

    def test_missing_receipt_table_with_new_marker_cannot_migrate(self):
        self.changed_trial()
        self.mutate("DROP TABLE dev_evidence_quarantine_receipts")
        with self.assertRaises(HTTPException) as caught:
            init_knowledge_schema(self.engine)
        self.assertEqual(caught.exception.status_code,409)


class PubMedQuarantineReceiptAPITests(unittest.TestCase):
    setUp=pm.PubMedIdentityHoldAPITests.setUp
    login=pm.PubMedIdentityHoldAPITests.login
    intake=pm.PubMedIdentityHoldAPITests.intake
    approve=pm.PubMedIdentityHoldAPITests.approve
    observe=pm.PubMedIdentityHoldAPITests.observe
    history=pm.PubMedIdentityHoldAPITests.history
    hits=pm.PubMedIdentityHoldAPITests.hits
    source=pm.PubMedIdentityHoldAPITests.source
    clock=pm.PubMedIdentityHoldAPITests.clock
    discovery=pm.PubMedIdentityHoldAPITests.discovery
    initial=pm.PubMedIdentityHoldAPITests.initial
    check=pm.PubMedIdentityHoldAPITests.check
    lookup=pm.PubMedIdentityHoldAPITests.lookup
    manual=pm.PubMedIdentityHoldAPITests.manual
    concern=pm.PubMedIdentityHoldAPITests.concern

    def test_deleted_positive_observation_does_not_clear_pubmed_alias_hold(self):
        primary=self.initial()
        pending=self.manual(pm.LEGACY,approved=False)
        self.observe(primary,self.concern(primary)).raise_for_status()
        self.assertEqual(self.approve(pending).status_code,409)
        with self.engine.begin() as c:
            c.execute(text("DELETE FROM dev_evidence_observations WHERE source_id=:i"),{"i":primary["id"]})
        self.assertEqual(self.approve(pending).status_code,409)
        self.assertEqual(self.client.post(ROOT+"/search",json={"query":"violet"}).status_code,409)
