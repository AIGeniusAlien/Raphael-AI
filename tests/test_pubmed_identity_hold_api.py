"""Authenticated synthetic integration of recognized-PMID safety holds."""
import os
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from sqlalchemy import text
from dev_knowledge import init_knowledge_schema
from tests import test_pubmed_linked_notices_api as fixtures
from tests.test_pubmed_linked_notices import citation, group, relation
from tests.test_pubmed_exact_check import summary

ROOT=fixtures.ROOT
CANONICAL="https://pubmed.ncbi.nlm.nih.gov/123/"
LEGACY="https://www.ncbi.nlm.nih.gov/pubmed/123?report=abstract"
VARIANT="https://pubmed.ncbi.nlm.nih.gov/%31%32%33#abstract"


class PubMedIdentityHoldAPITests(unittest.TestCase):
    setUp=fixtures.PubMedLinkedNoticeAPITests.setUp
    login=fixtures.PubMedLinkedNoticeAPITests.login
    intake=fixtures.PubMedLinkedNoticeAPITests.intake
    approve=fixtures.PubMedLinkedNoticeAPITests.approve
    observe=fixtures.PubMedLinkedNoticeAPITests.observe
    history=fixtures.PubMedLinkedNoticeAPITests.history
    hits=fixtures.PubMedLinkedNoticeAPITests.hits
    source=fixtures.PubMedLinkedNoticeAPITests.source
    clock=fixtures.PubMedLinkedNoticeAPITests.clock
    discovery=fixtures.PubMedLinkedNoticeAPITests.discovery
    initial=fixtures.PubMedLinkedNoticeAPITests.initial
    check=fixtures.PubMedLinkedNoticeAPITests.check
    lookup=fixtures.PubMedLinkedNoticeAPITests.lookup

    def manual(self,url,approved=True,content="Violet calibrator synthetic source fixture."):
        source=self.intake({"url":url},linked=False,content=content)
        if approved:
            self.approve(source).raise_for_status()
        return self.source(source)

    def concern(self,source):
        return self.lookup(source,citation(group(relation("RetractionIn","456"))))

    def term(self,source):
        r=self.client.post(ROOT+"/terms",json={"source_id":source["id"],
            "source_version_sha256":source["version_sha256"],"canonical":"violet calibrator",
            "aliases":["violetwand"],"specialty":"Synthetic calibration","kind":"test"})
        r.raise_for_status();term=r.json()
        self.client.post(f"{ROOT}/terms/{term['id']}/review",json={
            "content_sha256":term["content_sha256"],"source_version_sha256":term["source_version_sha256"],
            "content_reviewed":True}).raise_for_status()

    def test_confirmed_hold_atomically_revokes_approved_aliases_and_blocks_pending(self):
        primary=self.initial()
        alias=self.manual(LEGACY);other_alias=self.manual(VARIANT)
        unrelated=self.manual("https://pubmed.ncbi.nlm.nih.gov/1234/")
        pending=self.manual("https://pubmed.ncbi.nlm.nih.gov/000123",approved=False)
        self.term(alias)
        hits={item["source_id"]:item for item in self.hits()}
        self.assertIn(alias["id"],hits);self.assertIn(other_alias["id"],hits)
        self.login("outsider","beta")
        separate=self.manual(LEGACY)
        self.login()
        record=self.concern(primary)
        self.assertEqual(self.observe(primary,record,confirm_quarantine_if_changed=False).status_code,422)
        self.assertEqual(self.source(alias)["status"],"approved")
        self.assertEqual(self.source(other_alias)["status"],"approved")
        result=self.observe(primary,record);result.raise_for_status()
        self.assertEqual(result.json()["identity_alias_withdrawals"],2)
        observation=result.json()["observation"]
        for original in (primary,alias,other_alias):
            after=self.source(original)
            self.assertEqual(after["status"],"revoked")
            for field in ("url","version","version_sha256","content_sha256","reviewed_at"):
                self.assertEqual(after[field],original[field])
            hold=after["safety_hold"]
            self.assertTrue(hold["hold_active"]);self.assertEqual(hold["canonical_pubmed_url"],CANONICAL)
            self.assertEqual(hold["concerns"][0]["observation_id"],observation["id"])
            self.assertEqual(self.client.get(hits[original["id"]]["citation_path"]).status_code,404)
        self.assertEqual(self.history(alias).json()["count"],0)
        self.assertEqual(self.source(pending)["status"],"pending")
        self.assertTrue(self.source(pending)["safety_hold"]["hold_active"])
        self.assertEqual(self.approve(pending).status_code,409)
        new=self.manual("https://ncbi.nlm.nih.gov/pubmed/123/",approved=False)
        self.assertEqual(self.approve(new).status_code,409)
        self.assertEqual({item["source_id"] for item in self.hits()},{unrelated["id"]})
        self.assertFalse(self.client.get(ROOT+"/terms/coverage").json()["facets"])
        self.assertTrue(self.observe(primary,record).json()["deduplicated"])
        with self.engine.begin() as c:
            self.assertEqual(c.execute(text("SELECT count(*) FROM dev_audit WHERE event='pubmed_identity_hold_withdrawal'")).scalar(),2)
        self.login("outsider","beta")
        self.assertEqual(self.source(separate)["status"],"approved")
        self.assertFalse(self.source(separate)["safety_hold"]["hold_active"])

    def test_upgrade_reconciles_already_recorded_hold_without_rehash_or_forged_actor(self):
        primary=self.initial()
        alias=self.manual(LEGACY);hit=next(item for item in self.hits() if item["source_id"]==alias["id"])
        # Simulate the previous version's exact-URL-only observation mutation.
        with patch("dev_knowledge._withdraw_pubmed_aliases",return_value=0):
            self.observe(primary,self.concern(primary)).raise_for_status()
        self.assertEqual(self.source(alias)["status"],"approved")
        self.assertTrue(self.source(alias)["safety_hold"]["hold_active"])
        # Even a stale approved flag and intact FTS row cannot reach a model or
        # resolve a current citation after a recorded recognized-identity hold.
        self.assertEqual(self.client.post(ROOT+"/search", json={"query":"violet"}).status_code,409)
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,409)
        init_knowledge_schema(self.engine)
        init_knowledge_schema(self.engine)
        after=self.source(alias)
        self.assertEqual(after["status"],"revoked")
        for field in ("url","version","version_sha256","content_sha256","reviewed_at"):
            self.assertEqual(after[field],alias[field])
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,404)
        self.assertEqual(self.history(primary).json()["count"],1)
        self.assertEqual(self.history(alias).json()["count"],0)
        with self.engine.begin() as c:
            log=c.execute(text("SELECT actor_id,resource_id FROM dev_audit WHERE event='pubmed_identity_hold_reconciled'")).all()
            self.assertEqual(log,[(None,alias["id"])])

    def test_nonpositive_change_does_not_withdraw_other_url_versions(self):
        primary=self.initial()
        alias=self.manual(LEGACY)
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch(
                "pubmed.discovery.esummary_pubmed",new=AsyncMock(return_value={"result":{"123":summary(title="Changed synthetic title")}})):
            checked=self.check(primary,route="pubmed-check");checked.raise_for_status()
        result=self.observe(primary,checked.json()["records"][0]);result.raise_for_status()
        self.assertEqual(result.json()["identity_alias_withdrawals"],0)
        init_knowledge_schema(self.engine)
        self.assertEqual(self.source(alias)["status"],"approved")
        self.assertFalse(self.source(alias)["safety_hold"]["hold_active"])
        self.assertEqual(self.source(primary)["status"],"revoked")

    def test_alias_identity_does_not_relax_exact_discovery_receipt(self):
        record=self.discovery()
        body={"title":"Synthetic alias","url":LEGACY,"content":"Violet synthetic excerpt.",
              "org":"Synthetic fixture","permission_attested":True,"license_declaration":"Test-only fixture.",
              "discovery_receipt":record["discovery_receipt"]}
        self.assertEqual(self.client.post(ROOT+"/sources",json=body).status_code,409)
        source=self.intake(record)
        self.approve(source).raise_for_status()
        self.assertEqual(source["url"],CANONICAL)

    def test_corrupt_relevant_hold_aborts_startup_reconciliation(self):
        primary=self.initial();alias=self.manual(LEGACY)
        with patch("dev_knowledge._withdraw_pubmed_aliases",return_value=0):
            self.observe(primary,self.concern(primary)).raise_for_status()
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_evidence_observations SET snapshot_json='{}' WHERE source_id=:s"),{"s":primary["id"]})
        with self.assertRaises(HTTPException):
            init_knowledge_schema(self.engine)
        # No partial startup mutation or fabricated observation/actor.
        with self.engine.begin() as c:
            self.assertEqual(c.execute(text("SELECT status FROM dev_evidence_sources WHERE id=:s"),{"s":alias["id"]}).scalar(),"approved")
            self.assertEqual(c.execute(text("SELECT count(*) FROM dev_audit WHERE event='pubmed_identity_hold_reconciled'")).scalar(),0)
