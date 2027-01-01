"""Synthetic ClinVar historical review identity, no public-source network."""
import json
import unittest
from unittest.mock import patch
from sqlalchemy import text
from fastapi import HTTPException
from dev_knowledge import init_knowledge_schema
from pubmed import review_receipts
from pubmed.provenance import canonical_json, sha256
from pubmed.excerpt_integrity import version_digest, chunk_id
from tests import test_clinvar_identity_api as fixture

ROOT=fixture.ROOT
CANONICAL=fixture.CANONICAL
ALIAS=fixture.ALIAS


class ClinVarHistoricalReviewTests(unittest.TestCase):
    setUp=fixture.ClinVarIdentityAPITests.setUp
    login=fixture.ClinVarIdentityAPITests.login
    intake=fixture.ClinVarIdentityAPITests.intake
    approve=fixture.ClinVarIdentityAPITests.approve
    source=fixture.ClinVarIdentityAPITests.source
    hits=fixture.ClinVarIdentityAPITests.hits
    clock=fixture.ClinVarIdentityAPITests.clock
    summary=fixture.ClinVarIdentityAPITests.summary
    enrich=fixture.ClinVarIdentityAPITests.enrich
    enriched=fixture.ClinVarIdentityAPITests.enriched
    manual=fixture.ClinVarIdentityAPITests.manual

    def mutate(self,sql,**params):
        with self.engine.begin() as c:
            c.execute(text(sql),params)

    def reviewed(self):
        source=self.intake(self.enriched())
        self.approve(source).raise_for_status()
        return self.source(source)

    def revoke(self,source):
        self.client.post(f"{ROOT}/sources/{source['id']}/revoke",json={}).raise_for_status()

    def blocked(self,source):
        self.assertEqual(self.approve(source).status_code,409)
        self.assertEqual(self.client.get(f"{ROOT}/sources/{source['id']}").status_code,409)

    def test_missing_closed_snapshot_cannot_relax_alias_floor_or_cross_tenants(self):
        original=self.reviewed()
        self.revoke(original)
        pending=self.manual(ALIAS,approved=False)
        self.assertEqual(self.approve(pending).status_code,409)
        self.mutate("DELETE FROM dev_evidence_discovery WHERE source_id=:i",i=original["id"])
        self.blocked(pending)
        self.login("outsider","beta")
        other=self.manual(ALIAS)
        self.assertEqual(other["status"],"approved")

    def test_existing_alias_retrieval_citation_and_startup_fail_closed_after_snapshot_loss(self):
        alias=self.manual(ALIAS)
        hit=self.hits()[0]
        with patch("dev_knowledge._withdraw_clinvar_aliases",return_value=0):
            original=self.reviewed()
        self.revoke(original)
        self.mutate("DELETE FROM dev_evidence_discovery WHERE source_id=:i",i=original["id"])
        self.assertEqual(self.client.post(ROOT+"/search",json={"query":"violet"}).status_code,409)
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,409)
        with self.assertRaises(HTTPException) as caught:
            init_knowledge_schema(self.engine)
        self.assertEqual(caught.exception.status_code,409)
        with self.engine.begin() as c:
            self.assertEqual(c.execute(text("SELECT status FROM dev_evidence_sources WHERE id=:i"),
                                       {"i":alias["id"]}).scalar(),"approved")
        self.revoke(alias) # safe withdrawal still available

    def test_rehashed_historical_version_cannot_replace_original_reviewed_snapshot(self):
        original=self.reviewed()
        self.revoke(original)
        pending=self.manual(ALIAS,approved=False)
        with self.engine.begin() as c:
            row=c.execute(text("SELECT s.*,d.snapshot_json FROM dev_evidence_sources s "
                "JOIN dev_evidence_discovery d ON d.source_id=s.id WHERE s.id=:i"),{"i":original["id"]}).mappings().one()
            snapshot=json.loads(row["snapshot_json"])
            record=snapshot["record"]
            record.pop("vcv_accession_version_reported")
            record["metadata_sha256"]=sha256(canonical_json({k:v for k,v in record.items() if k!="metadata_sha256"}))
            raw=canonical_json(snapshot); pin=sha256(raw)
            values={k:row[k] for k in ("title","url","license_declaration","tier","source_type","org",
                                      "jurisdiction","source_date","evidence_strength")}
            values.update(content=row["body"],permission_attested=True)
            version=version_digest(values,pin)
            for ch in c.execute(text("SELECT * FROM dev_evidence_chunks WHERE source_id=:i"),{"i":row["id"]}).mappings():
                c.execute(text("UPDATE dev_evidence_chunks SET chunk_id=:new WHERE chunk_id=:old"),
                    {"old":ch["chunk_id"],"new":chunk_id(row["tenant"],row["url"],version,ch["ordinal"],ch["body"])})
            c.execute(text("UPDATE dev_evidence_sources SET version_sha256=:h WHERE id=:i"),{"h":version,"i":row["id"]})
            c.execute(text("UPDATE dev_evidence_discovery SET snapshot_json=:j,snapshot_sha256=:h WHERE source_id=:i"),
                {"j":raw,"h":pin,"i":row["id"]})
        self.blocked(pending)

    def test_receipt_identifies_moved_canonical_history_even_if_query_no_longer_finds_it(self):
        original=self.reviewed();self.revoke(original)
        pending=self.manual(ALIAS,approved=False)
        self.mutate("UPDATE dev_evidence_sources SET url=:u WHERE id=:i",
            u="https://example.org/moved-synthetic",i=original["id"])
        self.blocked(pending)

    def test_erased_source_and_receipt_still_have_recorded_audit_anchor(self):
        original=self.reviewed();self.revoke(original)
        pending=self.manual(ALIAS,approved=False)
        for table in ("dev_evidence_chunks","dev_evidence_discovery","dev_evidence_review_receipts"):
            self.mutate(f"DELETE FROM {table} WHERE source_id=:i",i=original["id"])
        self.mutate("DELETE FROM dev_evidence_sources WHERE id=:i",i=original["id"])
        self.blocked(pending)

    def test_manual_legacy_review_preserves_no_floor_but_requires_exact_rereview(self):
        source=self.manual(CANONICAL)
        self.mutate("DELETE FROM dev_evidence_review_receipts WHERE source_id=:i",i=source["id"])
        self.mutate("DELETE FROM dev_audit WHERE resource_id=:i AND event=:e",i=source["id"],e=review_receipts.EVENT)
        self.assertFalse(self.source(source)["clinvar_version_requirement"]["requires_version_provenance"])
        self.assertEqual(self.approve(source).status_code,409)
        result=self.client.post(f"{ROOT}/sources/{source['id']}/approve",
            json={"version_sha256":source["version_sha256"],"provenance_reviewed":True})
        result.raise_for_status()
        self.assertEqual(self.manual(ALIAS)["status"],"approved")

    def test_legacy_linked_snapshot_loss_is_not_reinterpreted_as_manual_history(self):
        source=self.reviewed();self.revoke(source)
        pending=self.manual(ALIAS,approved=False)
        self.mutate("DELETE FROM dev_evidence_review_receipts WHERE source_id=:i",i=source["id"])
        self.mutate("DELETE FROM dev_audit WHERE resource_id=:i AND event=:e",i=source["id"],e=review_receipts.EVENT)
        self.mutate("DELETE FROM dev_evidence_discovery WHERE source_id=:i",i=source["id"])
        self.blocked(pending)
