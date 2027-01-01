"""Synthetic packet history integration, no network or clinical data."""
import unittest
from unittest.mock import patch
from sqlalchemy import text
from tests import test_dev_knowledge as fixture
from tests import test_public_discovery_api as discovery_fixture
from tests.test_intake_packet_api import manual
from dev_knowledge import init_knowledge_schema
from pubmed.packet_history import encode_manifest, PINNED, LEGACY, LEGACY_RESOURCE, INTAKE_EVENT

ROOT = "/api/dev/knowledge/source-packets"


class PacketHistoryTests(unittest.TestCase):
    setUp = fixture.KnowledgeTests.setUp
    login = fixture.KnowledgeTests.login
    approve = fixture.KnowledgeTests.approve
    search = fixture.KnowledgeTests.search
    get_candidate = discovery_fixture.DiscoveryAPITests.get_candidate
    intake_payload = discovery_fixture.DiscoveryAPITests.intake_payload

    def submit(self, items):
        r = self.client.post(ROOT, json={"sources": items, "confirm_pending_only": True})
        r.raise_for_status()
        return r.json()

    def detail(self, identifier):
        r = self.client.get(f"{ROOT}/{identifier}")
        r.raise_for_status()
        return r.json()

    def history(self, before=None):
        r = self.client.get(ROOT, params={} if before is None else {"before": before})
        r.raise_for_status()
        return r.json()

    def test_durable_membership_and_historical_vs_current_status(self):
        packet = self.submit([manual(), manual(2)])
        identifier = packet["packet_id"]
        ids = [r["id"] for r in packet["results"]]
        data = self.detail(identifier)
        self.assertEqual(data["manifest_sha256"], packet["manifest_sha256"])
        self.assertEqual([item["source_id"] for item in data["items"]], ids)
        self.assertEqual(self.search(), [])
        self.approve(ids[0])
        init_knowledge_schema(self.engine)
        self.login()
        again = self.detail(identifier)
        self.assertEqual(again["manifest_sha256"], data["manifest_sha256"])
        self.assertEqual([(x["status_at_intake"],x["current_status"]) for x in again["items"]],
                         [("pending","approved"),("pending","pending")])
        self.assertEqual({x["source_id"] for x in self.search()}, {ids[0]})
        repeat = self.submit([manual(), manual(2)])
        self.assertNotEqual(repeat["packet_id"], identifier)
        self.assertEqual(repeat["deduplicated"], 2)
        self.assertEqual(self.detail(repeat["packet_id"])["items"][0]["status_at_intake"], "approved")
        self.assertEqual([x["packet_id"] for x in self.history()["packets"]], [repeat["packet_id"],identifier])
        with self.engine.connect() as c:
            audits = c.execute(text("SELECT resource_id FROM dev_audit WHERE event='intake_evidence_source_packet' ORDER BY id")).scalars().all()
            raw = c.execute(text("SELECT manifest_json FROM dev_evidence_source_packets WHERE id=:i"), {"i":identifier}).scalar()
        self.assertEqual(audits, [identifier,repeat["packet_id"]])
        self.assertNotIn(manual()["content"], raw)
        self.assertNotIn(manual()["license_declaration"], raw)
        self.assertNotIn("discovery_receipt", raw)

    def test_discovery_snapshot_binding_without_receipt_or_content(self):
        candidate = self.get_candidate("clinvar","hbb","456")
        packet = self.submit([self.intake_payload(candidate)])
        identifier=packet["packet_id"]
        source_id=packet["results"][0]["id"]
        data=self.detail(identifier)
        original=self.client.get(f"/api/dev/knowledge/sources/{source_id}").json()
        self.assertEqual(data["items"][0]["snapshot_sha256"], original["discovery_provenance"]["snapshot_sha256"])
        self.assertNotIn(candidate["discovery_receipt"],str(data))
        self.assertNotIn(original["content"],str(data))
        with self.engine.begin() as c:
            c.execute(text("DELETE FROM dev_evidence_discovery WHERE source_id=:s"),{"s":source_id})
        self.assertEqual(self.client.get(f"{ROOT}/{identifier}").status_code,409)

    def test_role_tenant_and_session_denial(self):
        packet = self.submit([manual()])
        identifier = packet["packet_id"]
        for user in ("patient","admin"):
            self.login(user)
            self.assertEqual(self.client.get(ROOT).status_code,403)
            self.assertEqual(self.client.get(f"{ROOT}/{identifier}").status_code,403)
        self.login("outsider","beta")
        self.assertEqual(self.history()["packets"],[])
        self.assertEqual(self.client.get(f"{ROOT}/{identifier}").status_code,404)
        other = self.submit([manual(3)])
        self.login()
        self.assertEqual(self.client.get(f"{ROOT}/{other['packet_id']}").status_code,404)
        with patch("dev_account.session_active", side_effect=[True,False]):
            self.assertEqual(self.client.get(f"{ROOT}/{identifier}").status_code,401)

    def test_manifest_and_source_corruption_fail_closed(self):
        packet = self.submit([manual(),manual(2)])
        identifier = packet["packet_id"]
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_evidence_source_packets SET manifest_sha256=:h WHERE id=:i"),{"h":"0"*64,"i":identifier})
        self.assertEqual(self.client.get(ROOT).status_code,409)
        self.assertEqual(self.client.get(f"{ROOT}/{identifier}").status_code,409)
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_evidence_source_packets SET manifest_sha256=:h WHERE id=:i"),{"h":packet["manifest_sha256"],"i":identifier})
            c.execute(text("UPDATE dev_evidence_chunks SET body='Corrupt synthetic chunk' WHERE source_id=:s"),{"s":packet["results"][1]["id"]})
        r = self.client.get(f"{ROOT}/{identifier}")
        self.assertEqual(r.status_code,409)
        self.assertIn("item 2",r.text)
        self.assertNotIn("Corrupt synthetic chunk",r.text)
        self.assertNotIn("items",r.json())

    def test_rehashed_manifest_wrong_tenant_member_cannot_expose_source(self):
        first = self.submit([manual()])
        self.login("outsider","beta")
        other = self.submit([manual(2)])
        self.login()
        with self.engine.begin() as c:
            p = c.execute(text("SELECT * FROM dev_evidence_source_packets WHERE id=:i"),{"i":first["packet_id"]}).mappings().one()
            row = other["results"][0]
            manifest,digest = encode_manifest(p["id"],p["tenant"],p["actor_id"],p["created_at"],[
                {"source_id":row["id"],"version":row["version"],"version_sha256":row["version_sha256"],
                 "snapshot_sha256":None,"status_at_intake":"pending","deduplicated":False}])
            c.execute(text("UPDATE dev_evidence_source_packets SET manifest_json=:m,manifest_sha256=:h WHERE id=:i"),
                      {"m":manifest,"h":digest,"i":p["id"]})
        r=self.client.get(f"{ROOT}/{first['packet_id']}")
        self.assertEqual(r.status_code,409)
        self.assertNotIn(manual(2)["title"],r.text)

    def test_bounded_pagination_no_duplicates_and_atomic_rollback(self):
        ids=[self.submit([manual()])["packet_id"] for _ in range(21)]
        first=self.history()
        self.assertEqual([p["packet_id"] for p in first["packets"]],ids[:0:-1])
        self.assertEqual(first["next_before"],ids[1])
        second=self.history(first["next_before"])
        self.assertEqual([p["packet_id"] for p in second["packets"]],[ids[0]])
        self.assertIsNone(second["next_before"])
        with patch("dev_account.session_active",side_effect=[True,False]):
            r=self.client.post(ROOT,json={"sources":[manual(2)],"confirm_pending_only":True})
        self.assertEqual(r.status_code,401)
        with self.engine.connect() as c:
            self.assertEqual(c.execute(text("SELECT count(*) FROM dev_evidence_source_packets")).scalar(),21)
            self.assertEqual(c.execute(text("SELECT count(*) FROM dev_evidence_sources")).scalar(),1)
        self.assertEqual(self.client.get(ROOT,params={"before":0}).status_code,422)

    def test_rehashed_same_tenant_membership_and_removed_packet_fail_closed(self):
        first = self.submit([manual(), manual(2)])
        second = self.submit([manual(3)])
        self.assertEqual(first["intake_audit_status"], PINNED)
        self.assertEqual(self.detail(first["packet_id"])["intake_audit_status"], PINNED)
        with self.engine.begin() as c:
            p = c.execute(text("SELECT * FROM dev_evidence_source_packets WHERE id=:i"),
                          {"i": first["packet_id"]}).mappings().one()
            original = dict(p)
            import json
            items = json.loads(p["manifest_json"])["items"]
            manifest, digest = encode_manifest(p["id"],p["tenant"],p["actor_id"],p["created_at"],items[::-1])
            c.execute(text("UPDATE dev_evidence_source_packets SET manifest_json=:m,manifest_sha256=:h WHERE id=:i"),
                      {"m":manifest,"h":digest,"i":p["id"]})
        self.assertEqual(self.client.get(ROOT).status_code, 409)
        self.assertEqual(self.client.get(f"{ROOT}/{first['packet_id']}").status_code, 409)
        self.assertEqual(self.client.post(ROOT,json={"sources":[manual(4)],"confirm_pending_only":True}).status_code,409)
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_evidence_source_packets SET manifest_json=:m,manifest_sha256=:h WHERE id=:i"),
                      {"m":original["manifest_json"],"h":original["manifest_sha256"],"i":original["id"]})
            c.execute(text("DELETE FROM dev_evidence_source_packets WHERE id=:i"),{"i":first["packet_id"]})
        # The disappeared packet must not turn into an apparently complete page
        # or an ordinary not-found response; even the newer page is affected.
        self.assertEqual(self.client.get(ROOT,params={"before":second["packet_id"]}).status_code,409)
        self.assertEqual(self.client.get(f"{ROOT}/{first['packet_id']}").status_code,409)
        self.login("outsider","beta")
        self.assertEqual(self.history()["packets"],[])
        self.submit([manual(4)])

    def test_legacy_audit_is_explicit_and_not_re_pinned_on_restart(self):
        packet = self.submit([manual()])
        identifier = packet["packet_id"]
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_audit SET resource_type=:r WHERE event=:e AND resource_id=:i"),
                      {"r":LEGACY_RESOURCE,"e":INTAKE_EVENT,"i":identifier})
        init_knowledge_schema(self.engine)
        self.assertEqual(self.detail(identifier)["intake_audit_status"],LEGACY)
        self.assertEqual(self.history()["packets"][0]["intake_audit_status"],LEGACY)
        newer = self.submit([manual(2)])
        self.assertEqual([p["intake_audit_status"] for p in self.history()["packets"]],[PINNED,LEGACY])
        with self.engine.begin() as c:
            c.execute(text("DELETE FROM dev_audit WHERE event=:e AND resource_id=:i"),
                      {"e":INTAKE_EVENT,"i":newer["packet_id"]})
        self.assertEqual(self.client.get(ROOT).status_code,409)
        self.assertEqual(self.client.get(f"{ROOT}/{newer['packet_id']}").status_code,409)

    def test_packet_limit_preserves_read_and_individual_source_review(self):
        packet = self.submit([manual()])
        with patch("dev_knowledge.MAX_PACKET_HISTORY",1):
            self.assertEqual(self.detail(packet["packet_id"])["intake_audit_status"],PINNED)
            self.assertEqual(self.client.post(ROOT,json={"sources":[manual(2)],"confirm_pending_only":True}).status_code,409)
        with self.engine.connect() as c:
            self.assertEqual(c.execute(text("SELECT count(*) FROM dev_evidence_sources")).scalar(),1)
            self.assertEqual(c.execute(text("SELECT count(*) FROM dev_evidence_source_packets")).scalar(),1)
        self.approve(packet["results"][0]["id"])
        self.assertEqual({hit["source_id"] for hit in self.search()},{packet["results"][0]["id"]})
