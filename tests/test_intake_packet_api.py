"""Authenticated synthetic packet staging; no live source or patient material."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from sqlalchemy import text
from tests import test_dev_knowledge as fixture
from tests import test_public_discovery_api as discovery_fixture

ROOT="/api/dev/knowledge"


def manual(index=1, **changes):
    return {"title":f"Synthetic packet {index}","url":f"https://example.org/packet-{index}",
            "content":f"Synthetic violet calibrator packet {index}. Nonclinical test fixture.",
            "license_declaration":"Test-owned synthetic text; reuse permitted for this fixture only.",
            "permission_attested":True,"org":"Synthetic fixture",**changes}


class IntakePacketAPITests(unittest.TestCase):
    setUp=fixture.KnowledgeTests.setUp
    login=fixture.KnowledgeTests.login
    search=fixture.KnowledgeTests.search
    source=fixture.KnowledgeTests.source
    approve=fixture.KnowledgeTests.approve
    get_candidate=discovery_fixture.DiscoveryAPITests.get_candidate
    intake_payload=discovery_fixture.DiscoveryAPITests.intake_payload

    def packet(self, items, **changes):
        return self.client.post(ROOT+"/source-packets",json={"sources":items,"confirm_pending_only":True,**changes})

    def counts(self):
        with self.engine.connect() as c:
            return tuple(c.execute(text(q)).scalar() for q in (
                "SELECT count(*) FROM dev_evidence_sources",
                "SELECT count(*) FROM dev_evidence_chunks",
                "SELECT count(*) FROM dev_evidence_discovery",
                "SELECT count(*) FROM dev_evidence_fts",
                "SELECT count(*) FROM dev_audit WHERE event IN ('intake_evidence_source','intake_evidence_source_packet')"))

    def test_pending_only_exact_retry_and_individual_approval(self):
        items=[manual(),manual(2)]
        r=self.packet(items);r.raise_for_status();result=r.json()
        self.assertEqual(result["created_pending"],2)
        self.assertEqual(result["deduplicated"],0)
        self.assertFalse(result["auto_approved"]);self.assertFalse(result["indexed"])
        self.assertEqual([x["status"] for x in result["results"]],["pending","pending"])
        self.assertNotIn(items[0]["content"],r.text);self.assertNotIn(items[0]["license_declaration"],r.text)
        self.assertEqual(self.counts(),(2,2,0,0,3))
        self.assertEqual(self.search(),[])
        ids=[x["id"] for x in result["results"]]
        self.approve(ids[0])
        retry=self.packet(items);retry.raise_for_status();retried=retry.json()
        self.assertEqual([x["id"] for x in retried["results"]],ids)
        self.assertEqual([x["status"] for x in retried["results"]],["approved","pending"])
        self.assertEqual(retried["created_pending"],0);self.assertEqual(retried["deduplicated"],2)
        self.assertEqual({h["source_id"] for h in self.search()},{ids[0]})
        self.assertEqual(self.counts()[:4],(2,2,0,1))
        self.assertEqual(self.client.post(ROOT+"/sources",json=items[1]).json()["id"],ids[1])

    def test_mixed_registry_receipts_preserve_original_scope_and_review_gates(self):
        items=[];tick=0
        for provider,topic,identifier in (("pubmed","genomic_medicine","123"),("clinvar","hbb","456"),("clinicaltrials","gene_therapy","NCT00000001")):
            tick+=10
            with patch("dev_knowledge.time",SimpleNamespace(monotonic=lambda:tick)):
                item=self.get_candidate(provider,topic,identifier)
            items.append(self.intake_payload(item,title="Synthetic "+provider))
        r=self.packet(items);r.raise_for_status();result=r.json()
        self.assertEqual(result["created_pending"],3);self.assertEqual(self.counts()[:4],(3,3,3,0))
        for record,item,(provider,topic) in zip(result["results"],items,(("pubmed","genomic_medicine"),("clinvar","hbb"),("clinicaltrials","gene_therapy"))):
            self.assertTrue(record["discovery_linked"]);self.assertNotIn(item["discovery_receipt"],r.text)
            source=self.client.get(ROOT+"/sources/"+str(record["id"])).json()
            self.assertEqual(source["intake_audit_status"],"exact_intake_audit_recorded")
            self.assertEqual(source["discovery_provenance"]["provider"],provider)
            self.assertEqual(source["discovery_provenance"]["topic"],topic)
            path=ROOT+"/sources/"+str(record["id"])+"/approve"
            self.assertEqual(self.client.post(path,json={}).status_code,409)
            self.client.post(path,json={"version_sha256":record["version_sha256"],"provenance_reviewed":True}).raise_for_status()
            hits=self.client.post(ROOT+"/search",json={"query":"violet","discovery_scope":{"provider":provider,"topic":topic}}).json()["results"]
            self.assertEqual({h["source_id"] for h in hits},{record["id"]})
        self.assertEqual(self.counts()[:4],(3,3,3,3))

    def test_bad_later_receipt_rolls_back_earlier_source_chunks_and_audit(self):
        item=self.get_candidate()
        r=self.packet([manual(),self.intake_payload(item,url="https://example.org/wrong-registry-record")])
        self.assertEqual(r.status_code,409,r.text);self.assertIn("item 2",r.text)
        self.assertNotIn(item["discovery_receipt"],r.text)
        self.assertEqual(self.counts(),(0,0,0,0,0))
        # The valid receipt still works after an aborted packet.
        self.packet([manual(),self.intake_payload(item)]).raise_for_status()
        self.assertEqual(self.counts()[:4],(2,2,1,0))

    def test_duplicate_and_permission_count_and_aggregate_boundaries(self):
        for items,flags in (([manual()],{"confirm_pending_only":False}),
                            ([manual(permission_attested=False)],{}),
                            ([manual(),manual()],{}),
                            ([manual(url="https://clinicaltrials.gov/study/NCT00000001"),manual(2,url="https://www.clinicaltrials.gov/ct2/show/NCT00000001")],{}),
                            ([manual(i) for i in range(13)],{}),
                            ([manual(1,content="λ"*200000),manual(2,content="λ"*110000)],{}),
                            ([manual(status="approved")],{})):
            with self.subTest(count=len(items)):
                self.assertEqual(self.packet(items,**flags).status_code,422)
                self.assertEqual(self.counts(),(0,0,0,0,0))

    def test_wire_budget_and_generic_malformed_payload_error(self):
        response=self.client.post(ROOT+"/source-packets",content=" "*1_200_001,headers={"Content-Type":"application/json"})
        self.assertEqual(response.status_code,413,response.text)
        response=self.client.post(ROOT+"/source-packets",content='{"secret":"SYNTHETIC_SECRET_ECHO"}',headers={"Content-Type":"application/json"})
        self.assertEqual(response.status_code,422,response.text)
        self.assertNotIn("SYNTHETIC_SECRET_ECHO",response.text)
        self.assertEqual(self.counts(),(0,0,0,0,0))

    def test_session_and_tenant_binding_and_role_denial(self):
        item=self.get_candidate()
        for user in ("patient","admin"):
            self.login(user)
            self.assertEqual(self.packet([manual()]).status_code,403)
        self.login("outsider","beta")
        self.assertEqual(self.packet([manual(),self.intake_payload(item)]).status_code,409)
        self.assertEqual(self.counts(),(0,0,0,0,0))
        self.packet([manual()]).raise_for_status()
        self.login()
        self.assertEqual(self.client.get(ROOT+"/sources").json(),[])
        self.assertEqual(self.packet([manual(),self.intake_payload(item)]).status_code,409) # original session replaced
        self.packet([manual()]).raise_for_status()
        self.assertEqual(self.counts()[:4],(2,2,0,0))

    def test_late_session_expiry_rolls_back_all_pending_writes(self):
        with patch("dev_account.session_active",side_effect=[True,False]):
            r=self.packet([manual(),manual(2)])
        self.assertEqual(r.status_code,401,r.text)
        self.assertEqual(self.counts(),(0,0,0,0,0))

    def test_corrupted_existing_version_is_not_reported_as_successful_packet_retry(self):
        existing=self.client.post(ROOT+"/sources",json=manual()).json()
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_evidence_chunks SET body='Corrupt synthetic chunk' WHERE source_id=:s"),{"s":existing["id"]})
        before=self.counts()
        r=self.packet([manual(2),manual()])
        self.assertEqual(r.status_code,409,r.text);self.assertEqual(self.counts(),before)
        self.assertEqual(self.client.post(ROOT+"/sources",json=manual()).status_code,409)
