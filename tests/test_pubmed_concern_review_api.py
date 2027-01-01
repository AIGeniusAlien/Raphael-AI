"""Synthetic authenticated review of recorded PubMed safety holds."""
import os
from datetime import datetime, timedelta
import unittest
from unittest.mock import AsyncMock, patch

from sqlalchemy import text
from dev_portal import create_dev_user
from dev_knowledge import init_knowledge_schema
from tests import test_pubmed_linked_notices_api as fixtures
from tests.test_pubmed_linked_notices import citation, group, relation
from tests.test_pubmed_exact_check import summary

ROOT=fixtures.ROOT


class ConcernReviewAPITests(unittest.TestCase):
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

    def second(self,name="independent"):
        create_dev_user(self.engine,"alpha",name,self.password,"clinician")
        self.login(name)

    def hold(self):
        source=self.initial()
        hit=self.hits()[0]
        record=self.lookup(source,citation(group(relation("RetractionIn","456"))))
        observed=self.observe(source,record);observed.raise_for_status()
        observation=observed.json()["observation"]
        self.assertEqual(self.source(source)["status"],"revoked")
        return source,observation,hit

    def review(self,source,observation,**changes):
        data={"version_sha256":source["version_sha256"],
              "snapshot_sha256":observation["snapshot_sha256"],
              "disposition":"further_authorized_review_needed",
              "confirm_review_without_clearance":True}
        data.update(changes)
        return self.client.post(f"{ROOT}/sources/{source['id']}/concerns/{observation['id']}/reviews",json=data)

    def test_separate_review_persists_and_never_clears_hold_or_retrieval(self):
        source,observation,hit=self.hold()
        at=(datetime.fromisoformat(observation["observed_at"])+timedelta(minutes=1)).isoformat()
        replacement=self.intake(self.discovery(at),content="Violet synthetic replacement after observation.")
        manual=self.intake({"url":source["url"]},linked=False,content="Violet manual replacement after observation.")
        for version in (source,replacement,manual):
            hold=self.source(version)["safety_hold"]
            self.assertTrue(hold["hold_active"]);self.assertFalse(hold["clearance_available"])
            self.assertEqual(hold["concerns"][0]["source_id"],source["id"])
            self.assertFalse(hold["concerns"][0]["can_review"])
        self.assertEqual(self.review(source,observation).status_code,403)
        self.second()
        self.assertTrue(self.source(replacement)["safety_hold"]["concerns"][0]["can_review"])
        self.assertEqual(self.review(replacement,observation).status_code,404)
        result=self.review(source,observation);result.raise_for_status()
        review=result.json()["review"]
        self.assertEqual(review["reviewed_by_username"],"independent")
        self.assertTrue(result.json()["hold_active"]);self.assertFalse(result.json()["clearance_available"])
        self.assertFalse(result.json()["deduplicated"])
        repeated=self.review(source,observation);repeated.raise_for_status()
        self.assertTrue(repeated.json()["deduplicated"]);self.assertEqual(repeated.json()["review"],review)
        self.assertEqual(self.review(source,observation,disposition="hold_supported").status_code,409)
        init_knowledge_schema(self.engine)  # restart-safe additive schema initialization
        after=self.source(manual)["safety_hold"]["concerns"][0]
        self.assertTrue(after["reviewed_by_current_account"]);self.assertFalse(after["can_review"])
        self.assertEqual(after["reviews"],[review])
        self.assertEqual(self.approve(replacement).status_code,409)
        self.assertEqual(self.approve(manual).status_code,409)
        self.assertEqual(self.hits(),[])
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,404)
        self.assertEqual(self.source(source)["status"],"revoked")
        with self.engine.begin() as c:
            self.assertEqual(c.execute(text("SELECT count(*) FROM dev_evidence_concern_reviews")).scalar(),1)
            self.assertEqual(c.execute(text("SELECT count(*) FROM dev_audit WHERE event='record_evidence_concern_review'")).scalar(),1)

    def test_scope_validation_and_no_clearance_fields(self):
        source,observation,_=self.hold();self.second()
        for changes,status in (
                ({"version_sha256":"0"*64},409),({"snapshot_sha256":"0"*64},409),
                ({"confirm_review_without_clearance":False},422),({"confirm_review_without_clearance":"true"},422),
                ({"disposition":"clear_hold"},422),({"clearance":True},422),
                ({"note":"synthetic arbitrary input"},422)):
            with self.subTest(changes=changes):
                self.assertEqual(self.review(source,observation,**changes).status_code,status)
        self.assertEqual(self.review(source,{**observation,"id":999999}).status_code,404)
        with patch("dev_account.session_active",return_value=False):
            self.assertEqual(self.review(source,observation).status_code,401)
        self.login("outsider","beta")
        self.assertEqual(self.review(source,observation).status_code,404)
        self.assertEqual(self.client.get(f"{ROOT}/sources/{source['id']}").status_code,404)
        independent_tenant=self.intake(self.discovery("2026-12-31T23:00:00Z"),content="Violet independent tenant fixture.")
        self.assertFalse(self.source(independent_tenant)["safety_hold"]["hold_active"])
        self.approve(independent_tenant).raise_for_status()
        for username in ("admin","patient"):
            self.login(username)
            self.assertEqual(self.review(source,observation).status_code,403)
        with self.engine.begin() as c:
            self.assertEqual(c.execute(text("SELECT count(*) FROM dev_evidence_concern_reviews")).scalar(),0)

    def test_creator_approver_and_recorder_each_excluded(self):
        record=self.discovery("2026-01-01T00:00:00Z")
        pending=self.intake(record)
        self.second("approver")
        self.approve(pending).raise_for_status()
        self.second("later-approver")
        self.approve(pending).raise_for_status()
        self.second("recorder")
        source=self.source(pending)
        observed=self.observe(source,self.lookup(source,citation(group(relation("RetractionIn","456")))))
        observed.raise_for_status();observation=observed.json()["observation"]
        for participant in ("clinician","approver","later-approver","recorder"):
            self.login(participant)
            self.assertEqual(self.review(source,observation).status_code,403)
            self.assertFalse(self.source(source)["safety_hold"]["concerns"][0]["can_review"])
        self.second()
        self.review(source,observation,disposition="hold_supported").raise_for_status()

    def test_ordinary_metadata_change_is_not_a_concern(self):
        source=self.initial()
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch(
                "pubmed.discovery.esummary_pubmed",new=AsyncMock(return_value={"result":{"123":summary(title="Synthetic changed title")}})):
            checked=self.check(source,route="pubmed-check");checked.raise_for_status()
        result=self.observe(source,checked.json()["records"][0]);result.raise_for_status()
        self.assertEqual(result.json()["status"],"revoked")
        self.second()
        self.assertFalse(self.source(source)["safety_hold"]["hold_active"])
        self.assertEqual(self.review(source,result.json()["observation"]).status_code,404)

    def test_history_limit_and_corrupt_snapshot_fail_closed(self):
        source,observation,_=self.hold();self.second()
        with patch("dev_knowledge.MAX_REVIEWS_PER_CONCERN",1):
            self.review(source,observation,disposition="insufficient_information_keep_hold").raise_for_status()
            self.second("another")
            self.assertFalse(self.source(source)["safety_hold"]["concerns"][0]["can_review"])
            self.assertEqual(self.review(source,observation).status_code,409)
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_evidence_observations SET snapshot_json='{}' WHERE id=:o"),{"o":observation["id"]})
        self.assertEqual(self.review(source,observation).status_code,409)
        self.assertEqual(self.client.get(f"{ROOT}/sources/{source['id']}").status_code,409)
        # A confirmed hold with damaged history is an integrity incident,
        # not an empty successful search.
        self.assertEqual(self.client.post(ROOT+"/search",json={"query":"violet"}).status_code,409)
