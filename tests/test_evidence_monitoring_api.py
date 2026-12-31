"""Authenticated synthetic SQLite acceptance for explicit metadata comparisons."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from sqlalchemy import text
from tests import test_dev_knowledge as fixture
from tests.test_discovery_provenance import discovery

ROOT = "/api/dev/knowledge"


class MonitoringAPITests(unittest.TestCase):
    setUp = fixture.KnowledgeTests.setUp
    login = fixture.KnowledgeTests.login

    def candidate(self, at, identifier="NCT00000001", **updates):
        # Patch only this module's cooldown clock; never alter asyncio's clock.
        self.tick = getattr(self, "tick", 0) + 10
        result = discovery(identifier=identifier, **updates)
        result["retrieved_at"] = at
        with patch.dict(os.environ, {"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}), patch(
                "dev_knowledge.time", SimpleNamespace(monotonic=lambda:self.tick)), patch(
                "pubmed.research_registries.discover_trials", new=AsyncMock(return_value=result)):
            r = self.client.post(ROOT+"/discovery/clinicaltrials",json={"specialty":"gene_therapy"})
            self.assertEqual(r.status_code,200,r.text)
            return r.json()["records"][0]

    def intake(self, record, *, linked=True, content="Violet synthetic calibrator, not medical evidence."):
        body={"title":"Synthetic excerpt","url":record["url"],"content":content,"org":"Synthetic fixture",
              "permission_attested":True,"license_declaration":"Test-owned synthetic fixture."}
        if linked:body["discovery_receipt"]=record["discovery_receipt"]
        r=self.client.post(ROOT+"/sources",json=body)
        self.assertEqual(r.status_code,200,r.text)
        return r.json()

    def approve(self, source):
        body=({"version_sha256":source["version_sha256"],"provenance_reviewed":True}
              if source["discovery_provenance"] else {})
        return self.client.post(f"{ROOT}/sources/{source['id']}/approve",json=body)

    def observe(self, source, record, **updates):
        return self.client.post(f"{ROOT}/sources/{source['id']}/observations",json={
            "version_sha256":source["version_sha256"],"discovery_receipt":record["discovery_receipt"],
            "confirm_quarantine_if_changed":True,**updates})

    def history(self, source):
        return self.client.get(f"{ROOT}/sources/{source['id']}/observations")

    def hits(self):
        r=self.client.post(ROOT+"/search",json={"query":"violet"})
        r.raise_for_status()
        return r.json()["results"]

    def source(self, source):
        r=self.client.get(f"{ROOT}/sources/{source['id']}")
        r.raise_for_status()
        return r.json()

    def initial(self, *, older_manual=False):
        record=self.candidate("2026-01-01T00:00:00Z")
        older=self.intake(record,linked=False) if older_manual else None
        source=self.intake(record)
        self.approve(source).raise_for_status()
        return self.source(source),older

    def test_unchanged_observation_persists_history_without_reapproval_or_indexing(self):
        original,_=self.initial()
        self.assertEqual(original["metadata_monitor"]["last_outcome"],"initial_snapshot_only")
        next_record=self.candidate("2026-02-01T00:00:00Z")
        self.assertEqual(self.history(original).json()["count"],0)
        self.assertEqual(self.observe(original,next_record,confirm_quarantine_if_changed=False).status_code,422)
        self.assertEqual(self.observe(original,next_record,version_sha256="0"*64).status_code,409)
        r=self.observe(original,next_record);r.raise_for_status()
        observation=r.json()["observation"]
        self.assertEqual(observation["outcome"],"metadata_unchanged")
        self.assertNotIn(next_record["discovery_receipt"],r.text)
        self.assertTrue(self.observe(original,next_record).json()["deduplicated"])
        self.assertEqual(self.history(original).json()["count"],1)
        current=self.source(original)
        self.assertEqual(current["reviewed_at"],original["reviewed_at"])
        self.assertEqual(current["version_sha256"],original["version_sha256"])
        self.assertEqual(current["discovery_provenance"],original["discovery_provenance"])
        self.assertEqual(current["metadata_monitor"]["last_metadata_observed_at"],"2026-02-01T00:00:00+00:00")
        self.assertFalse(current["metadata_monitor"]["clinical_currency_verified"])
        hit=self.hits()[0]
        self.assertEqual(hit["metadata_monitor"],current["metadata_monitor"])
        self.assertEqual(self.client.get(hit["citation_path"]).json()["metadata_monitor"],current["metadata_monitor"])
        from dev_knowledge import search_evidence
        self.assertNotIn("metadata_monitor",search_evidence(self.engine,"alpha","violet")[0])

    def test_changed_snapshot_atomically_revokes_and_requires_new_review(self):
        original,older=self.initial(older_manual=True)
        hit=self.hits()[0]
        changed=self.candidate("2026-03-01T00:00:00Z",overall_status_reported="SYNTHETIC_CHANGE")
        r=self.observe(original,changed);r.raise_for_status()
        self.assertEqual(r.json()["status"],"revoked")
        self.assertEqual(r.json()["observation"]["outcome"],"metadata_changed_quarantined")
        self.assertEqual(self.hits(),[])
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,404)
        from dev_knowledge import search_evidence
        self.assertEqual(search_evidence(self.engine,"alpha","violet"),[])
        self.assertEqual(self.source(original)["status"],"revoked")
        self.assertEqual(self.approve(original).status_code,409)
        self.assertEqual(self.approve(older).status_code,409)
        self.assertTrue(self.observe(original,changed).json()["deduplicated"])
        self.assertEqual(self.history(original).json()["count"],1)
        stale=self.intake(self.candidate("2026-01-01T00:00:00Z"),content="Violet stale metadata test excerpt.")
        self.assertEqual(self.approve(stale).status_code,409)
        manual=self.intake(changed,linked=False,content="Violet manual bypass test excerpt.")
        self.assertEqual(self.approve(manual).status_code,409)
        updated=self.intake(changed)
        self.assertEqual(updated["status"],"pending")
        self.assertEqual(self.hits(),[])
        self.approve(updated).raise_for_status()
        self.assertEqual(self.hits()[0]["source_id"],updated["id"])
        self.assertEqual(self.source(original)["status"],"revoked")
        self.assertEqual(self.history(original).json()["observations"][0]["snapshot"]["record"]["metadata_sha256"],
                         changed["metadata_sha256"])

    def test_wrong_identity_stale_receipt_and_scope_never_mutate(self):
        source,_=self.initial()
        for record in (self.candidate("2026-02-01T00:00:00Z",identifier="NCT00000002"),
                       self.candidate("2026-01-01T00:00:00Z")):
            self.assertEqual(self.observe(source,record).status_code,409)
        candidate=self.candidate("2026-04-01T00:00:00Z")
        self.login("outsider","beta")
        self.assertEqual(self.history(source).status_code,404)
        self.assertEqual(self.observe(source,candidate).status_code,404)
        self.login()
        self.assertEqual(self.observe(source,candidate).status_code,409)
        self.assertEqual(self.history(source).json()["count"],0)
        self.assertEqual(self.source(source)["status"],"approved")
        self.login("patient")
        self.assertEqual(self.history(source).status_code,403)

    def test_routine_history_bound_does_not_prevent_safety_quarantine(self):
        source,_=self.initial()
        with patch("dev_knowledge.MAX_UNCHANGED_OBSERVATIONS",1):
            self.observe(source,self.candidate("2026-02-01T00:00:00Z")).raise_for_status()
            self.assertEqual(self.observe(source,self.candidate("2026-03-01T00:00:00Z")).status_code,409)
            changed=self.candidate("2026-04-01T00:00:00Z",overall_status_reported="SYNTHETIC_CHANGE")
            self.observe(source,changed).raise_for_status()
        history=self.history(source).json()
        self.assertEqual(history["count"],2)
        self.assertEqual(history["observations"][0]["outcome"],"metadata_changed_quarantined")
        with self.engine.connect() as c:
            self.assertEqual(c.execute(text("SELECT COUNT(*) FROM dev_evidence_fts")).scalar(),0)

    def test_manual_source_does_not_gain_unverified_monitoring(self):
        record=self.candidate("2026-01-01T00:00:00Z")
        source=self.intake(record,linked=False)
        self.approve(source).raise_for_status()
        self.assertIsNone(self.source(source)["metadata_monitor"])
        self.assertEqual(self.observe(source,record).status_code,409)
        self.assertEqual(self.history(source).json()["count"],0)

    def test_corrupted_observation_fails_closed_but_manual_withdrawal_still_works(self):
        source,_=self.initial()
        self.observe(source,self.candidate("2026-02-01T00:00:00Z")).raise_for_status()
        hit=self.hits()[0]
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_evidence_observations SET snapshot_json='{}' WHERE source_id=:s"),{"s":source["id"]})
        self.assertEqual(self.history(source).status_code,409)
        self.assertEqual(self.client.get(f"{ROOT}/sources/{source['id']}").status_code,409)
        self.assertEqual(self.client.post(ROOT+"/search",json={"query":"violet"}).status_code,409)
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,409)
        r=self.client.post(f"{ROOT}/sources/{source['id']}/revoke",json={})
        self.assertEqual(r.status_code,200,r.text)
        self.assertEqual(r.json()["status"],"revoked")
        self.assertEqual(self.hits(),[])
