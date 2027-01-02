"""Synthetic real SQLite/FTS and mocked discovery receipts, no source network."""
import json
import unittest
from sqlalchemy import text
from dev_knowledge import init_knowledge_schema
from pubmed.excerpt_integrity import version_digest, chunk_id
from pubmed.provenance import canonical_json, sha256
from pubmed import review_receipts
from tests import test_topic_inventory_api as topic
from tests import test_retrieval_eligibility_api as role

ROOT = topic.ROOT


class ReviewReceiptAPITests(unittest.TestCase):
    setUp = topic.DiscoveryInventoryAPITests.setUp
    login = topic.DiscoveryInventoryAPITests.login
    candidate = topic.DiscoveryInventoryAPITests.candidate
    clock = topic.DiscoveryInventoryAPITests.clock
    intake = topic.DiscoveryInventoryAPITests.intake
    approve = topic.DiscoveryInventoryAPITests.approve
    inventory = topic.DiscoveryInventoryAPITests.inventory
    search = topic.DiscoveryInventoryAPITests.search
    observe = topic.DiscoveryInventoryAPITests.observe

    def read_receipt(self, identifier):
        with self.engine.connect() as c:
            return dict(c.execute(text("SELECT * FROM dev_evidence_review_receipts WHERE source_id=:i"),
                                  {"i": identifier}).mappings().one())

    def mutate(self, sql, **params):
        with self.engine.begin() as c:
            c.execute(text(sql), params)

    def linked(self, provider="clinicaltrials", topic="gene_therapy", identifier="NCT00000001", **fields):
        staged = self.intake(self.candidate(provider, topic, identifier, **fields))
        self.assertEqual(self.client.get(f"{ROOT}/sources/{staged['id']}").json()["review_receipt"]["status"],
                         "not_currently_approved")
        result = self.approve(staged)
        result.raise_for_status()
        self.assertEqual(result.json()["review_receipt"]["status"], "exact_review_recorded")
        return result.json()

    def blocked(self, **options):
        self.assertEqual(self.client.get(ROOT+"/discovery/inventory").status_code, 409)
        result = self.client.post(ROOT+"/search", json={"query": "violet", **options})
        self.assertEqual(result.status_code, 409, result.text)
        self.assertNotIn("results", result.json())

    def delete_source(self, identifier):
        with self.engine.begin() as c:
            for sql in (
                "DELETE FROM dev_evidence_fts WHERE chunk_id IN (SELECT chunk_id FROM dev_evidence_chunks WHERE source_id=:i)",
                "DELETE FROM dev_evidence_chunks WHERE source_id=:i",
                "DELETE FROM dev_evidence_discovery WHERE source_id=:i",
                "DELETE FROM dev_evidence_sources WHERE id=:i",
            ):
                c.execute(text(sql), {"i": identifier})

    def test_genomic_registry_and_trial_review_receipts_preserve_exact_scope_and_rights(self):
        for provider, topic_id, identifier, fields in (
            ("pubmed", "genomic_medicine", "123", {}),
            ("pubmed", "gene_therapy_research", "456", {}),
            ("clinvar", "hbb", "789", {"accession_reported": "VCV000000789",
                                       "vcv_accession_version_reported": "VCV000000789.2"}),
            ("clinicaltrials", "base_editing", "NCT00000001", {}),
        ):
            source = self.linked(provider, topic_id, identifier, **fields)
            row = self.read_receipt(source["id"])
            payload = review_receipts.verify(row)
            self.assertEqual(payload["snapshot_sha256"], source["discovery_provenance"]["snapshot_sha256"])
            self.assertEqual(payload["version_sha256"], source["version_sha256"])
            self.assertEqual(row["approval_sha256"], source["review_receipt"]["approval_sha256"])
            self.assertEqual([h["source_id"] for h in self.search(provider, topic_id)], [source["id"]])
        self.assertEqual(self.inventory()["source_versions_by_status"]["approved"], 4)

    def test_entire_approved_document_deleted_even_with_other_healthy_source(self):
        missing = self.linked("clinvar", "hbb", "123")
        healthy = self.linked("clinicaltrials", "gene_therapy", "NCT00000001")
        hit = self.search("clinicaltrials", "gene_therapy")[0]
        self.delete_source(missing["id"])
        self.blocked(discovery_scope={"provider":"clinicaltrials","topic":"gene_therapy"})
        self.assertEqual(self.client.get(hit["citation_path"]).status_code, 409)
        self.mutate("DELETE FROM dev_evidence_review_receipts WHERE source_id=:i", i=missing["id"])
        # A separately recorded audit anchor still prevents silent loss.
        self.blocked()
        self.login("outsider", "beta")
        self.assertEqual(self.search(), [])
        self.assertEqual(self.client.get(hit["citation_path"]).status_code, 404)

    def test_review_scope_requires_current_exact_receipt_and_audit(self):
        source = self.linked("pubmed", "genomic_medicine", "123")
        path = f"{ROOT}/sources/{source['id']}"
        self.assertEqual(source["review_scope"], {
            "content": "clinician_attested", "provenance": "exact_discovery_snapshot_reviewed"})
        self.mutate("DELETE FROM dev_evidence_review_receipts WHERE source_id=:i", i=source["id"])
        detail = self.client.get(path)
        detail.raise_for_status()
        self.assertEqual(detail.json()["review_scope"], {
            "content": "integrity_review_required", "provenance": "integrity_review_required"})
        listed = self.client.get(ROOT+"/sources").json()
        self.assertEqual(next(s for s in listed if s["id"] == source["id"])["review_scope"],
                         detail.json()["review_scope"])
        self.blocked()

    def test_review_scope_does_not_label_revoked_or_legacy_approval_as_reviewed(self):
        source = self.linked("clinicaltrials", "gene_therapy", "NCT00000001")
        path = f"{ROOT}/sources/{source['id']}"
        self.mutate("UPDATE dev_audit SET resource_type=:r WHERE event=:e AND resource_id=:i",
                    r=review_receipts.RESOURCE, e=review_receipts.EVENT, i=source["id"])
        detail = self.client.get(path)
        detail.raise_for_status()
        self.assertEqual(detail.json()["review_scope"]["provenance"], "explicit_review_required")
        self.client.post(path+"/revoke", json={}).raise_for_status()
        self.assertEqual(self.client.get(path).json()["review_scope"], {
            "content": "revoked", "provenance": "revoked"})

    def test_rehashed_discovery_topic_and_chunk_cannot_reuse_prior_review(self):
        source = self.linked("pubmed", "genomic_medicine", "123")
        with self.engine.begin() as c:
            stored = c.execute(text("SELECT s.*,d.snapshot_json,d.snapshot_sha256 FROM dev_evidence_sources s "
                                    "JOIN dev_evidence_discovery d ON d.source_id=s.id WHERE s.id=:i"),
                               {"i": source["id"]}).mappings().one()
            snapshot = json.loads(stored["snapshot_json"])
            snapshot["topic"] = "gene_therapy_research"
            raw = canonical_json(snapshot)
            pin = sha256(raw)
            values = {key: stored[key] for key in ("title","url","license_declaration","tier","source_type",
                                                   "org","jurisdiction","source_date","evidence_strength")}
            values.update(content=stored["body"], permission_attested=True)
            version = version_digest(values, pin)
            chunks = c.execute(text("SELECT * FROM dev_evidence_chunks WHERE source_id=:i"),
                               {"i": source["id"]}).mappings().all()
            for ch in chunks:
                new = chunk_id(stored["tenant"],stored["url"],version,ch["ordinal"],ch["body"])
                c.execute(text("UPDATE dev_evidence_fts SET chunk_id=:n WHERE chunk_id=:old"),
                          {"n":new,"old":ch["chunk_id"]})
                c.execute(text("UPDATE dev_evidence_chunks SET chunk_id=:n WHERE chunk_id=:old"),
                          {"n":new,"old":ch["chunk_id"]})
            c.execute(text("UPDATE dev_evidence_sources SET version_sha256=:v WHERE id=:i"),{"v":version,"i":source["id"]})
            c.execute(text("UPDATE dev_evidence_discovery SET snapshot_json=:j,snapshot_sha256=:h WHERE source_id=:i"),
                      {"j":raw,"h":pin,"i":source["id"]})
        self.blocked(discovery_scope={"provider":"pubmed","topic":"gene_therapy_research"})
        self.assertEqual(self.client.get(f"{ROOT}/sources/{source['id']}").json()["review_receipt"]["status"],
                         "integrity_review_required")
        self.assertEqual(self.client.post(f"{ROOT}/sources/{source['id']}/approve",
                          json={"version_sha256":version,"provenance_reviewed":True}).status_code,409)

    def test_missing_receipt_with_audit_anchor_is_not_silently_recreated(self):
        source = self.linked()
        self.mutate("DELETE FROM dev_evidence_review_receipts WHERE source_id=:i", i=source["id"])
        self.blocked()
        self.assertEqual(self.approve(source).status_code, 409)
        self.assertEqual(self.client.post(f"{ROOT}/sources/{source['id']}/revoke",json={}).status_code,200)
        self.blocked()  # Missing historical anchor remains an integrity incident.

    def test_legacy_approval_needs_explicit_review_not_startup_backfill(self):
        source = self.intake({"url":"https://example.org/legacy"},linked=False)
        self.approve(source).raise_for_status()
        self.mutate("DELETE FROM dev_evidence_review_receipts WHERE source_id=:i", i=source["id"])
        self.mutate("DELETE FROM dev_audit WHERE resource_id=:i AND event=:e", i=source["id"], e=review_receipts.EVENT)
        init_knowledge_schema(self.engine)
        self.blocked()
        self.assertEqual(self.client.get(f"{ROOT}/sources/{source['id']}").json()["review_receipt"]["status"],"explicit_review_required")
        self.assertEqual(self.approve(source).status_code,409)
        response = self.client.post(f"{ROOT}/sources/{source['id']}/approve",
                           json={"version_sha256":source["version_sha256"],"provenance_reviewed":True})
        response.raise_for_status()
        self.assertEqual(self.inventory()["source_versions_by_status"]["approved"],1)

    def test_review_is_idempotent_supersession_and_quarantine_close_only_state(self):
        first = self.linked()
        receipt = self.read_receipt(first["id"])
        self.approve(first).raise_for_status()
        self.assertEqual(self.read_receipt(first["id"]),receipt)
        next_record = self.candidate("clinicaltrials","gene_therapy","NCT00000001",at="2026-02-01T00:00:00Z")
        second = self.intake(next_record,content="Violet synthetic revised marker.")
        self.approve(second).raise_for_status()
        closed = self.read_receipt(first["id"])
        self.assertEqual(closed["approval_json"],receipt["approval_json"])
        self.assertEqual(closed["state"],"superseded")
        changed = self.candidate("clinicaltrials","gene_therapy","NCT00000001",at="2026-03-01T00:00:00Z",
                                 overall_status_reported="SYNTHETIC_CHANGED")
        self.observe(second,changed).raise_for_status()
        self.assertEqual(self.read_receipt(second["id"])["state"],"revoked")
        self.assertEqual(self.inventory()["approved_chunks"],0)
        self.assertEqual(self.search(),[])


class ReceiptRoleTests(unittest.TestCase):
    setUp = role.RetrievalRoleIntegrationTests.setUp
    login = role.RetrievalRoleIntegrationTests.login
    paths = role.RetrievalRoleIntegrationTests.paths
    ask = role.RetrievalRoleIntegrationTests.ask

    def test_missing_review_receipt_blocks_both_roles_before_provider(self):
        with self.engine.begin() as c:
            c.execute(text("DELETE FROM dev_evidence_review_receipts WHERE source_id=:i"), {"i":self.source_id})
        for role_name,path in self.paths():
            self.login(role_name)
            response = self.ask(path)
            self.assertEqual(response.status_code,503,response.text)
            self.assertEqual(self.client.get(path).json()["messages"][-1]["status"],"failed")
        self.assertEqual(self.calls,[])
