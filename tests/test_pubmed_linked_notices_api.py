"""Synthetic authenticated observed relation and reapproval-hold contracts."""
import os
from datetime import datetime, timedelta
import unittest
from unittest.mock import AsyncMock, patch

from sqlalchemy import text
from tests import test_pubmed_exact_check_api as shared
from tests.test_pubmed_exact_check import summary
from tests.test_pubmed_linked_notices import citation, group, relation

ROOT=shared.ROOT


class PubMedLinkedNoticeAPITests(unittest.TestCase):
    setUp=shared.ExactPubMedAPITests.setUp
    login=shared.ExactPubMedAPITests.login
    intake=shared.ExactPubMedAPITests.intake
    approve=shared.ExactPubMedAPITests.approve
    observe=shared.ExactPubMedAPITests.observe
    history=shared.ExactPubMedAPITests.history
    hits=shared.ExactPubMedAPITests.hits
    source=shared.ExactPubMedAPITests.source
    clock=shared.ExactPubMedAPITests.clock
    discovery=shared.ExactPubMedAPITests.discovery
    initial=shared.ExactPubMedAPITests.initial

    def check(self,source,route="pubmed-notices-check",**changes):
        return self.client.post(f"{ROOT}/sources/{source['id']}/{route}",json={
            "version_sha256":source["version_sha256"],**changes})

    def lookup(self,source,xml):
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch(
                "pubmed.discovery.esummary_pubmed",new=AsyncMock(return_value={"result":{"123":summary()}})) as first,patch(
                "pubmed.discovery.efetch_pubmed_xml",new=AsyncMock(return_value=xml)) as second:
            r=self.check(source)
            first.assert_awaited_once_with(["123"]);second.assert_awaited_once_with("123")
            self.assertEqual(r.status_code,200,r.text);self.assertTrue(r.json()["observation_only"])
            return r.json()["records"][0]

    def test_positive_link_observation_is_explicit_and_holds_even_newer_ordinary_discovery(self):
        source=self.initial();hit=self.hits()[0]
        rec=self.lookup(source,citation(group(relation("RetractionIn","456"))))
        self.assertEqual(rec["linked_publication_notices_reported"][0]["pmid"],"456")
        self.assertEqual(self.source(source)["status"],"approved")
        self.assertEqual(self.history(source).json()["count"],0)
        body={"title":"Synthetic","url":rec["url"],"content":"Synthetic excerpt only.","org":"Synthetic",
              "permission_attested":True,"license_declaration":"Test-owned fixture.","discovery_receipt":rec["discovery_receipt"]}
        self.assertEqual(self.client.post(ROOT+"/sources",json=body).status_code,409)
        self.assertEqual(self.observe(source,rec,confirm_quarantine_if_changed=False).status_code,422)
        result=self.observe(source,rec);result.raise_for_status()
        self.assertEqual(self.source(source)["status"],"revoked");self.assertEqual(self.hits(),[])
        self.assertEqual(self.client.get(hit["citation_path"]).status_code,404)
        at=(datetime.fromisoformat(result.json()["observation"]["observed_at"])+timedelta(minutes=1)).isoformat()
        replacement=self.intake(self.discovery(at),content="Violet synthetic replacement.")
        blocked=self.approve(replacement)
        self.assertEqual(blocked.status_code,409,blocked.text)
        self.assertIn("safety concern requires independent resolution",blocked.text)
        manual=self.intake(rec,linked=False,content="Violet manual bypass attempt.")
        self.assertEqual(self.approve(manual).status_code,409)
        self.assertEqual(self.hits(),[])
        self.assertEqual(self.history(source).json()["count"],1)

    def test_no_relation_unchanged_with_no_automatic_review_or_clearance(self):
        source=self.initial()
        rec=self.lookup(source,citation())
        self.assertNotIn("linked_publication_notices_reported",rec)
        self.assertEqual(rec["metadata_sha256"],source["discovery_provenance"]["record"]["metadata_sha256"])
        r=self.observe(source,rec);r.raise_for_status()
        self.assertEqual(r.json()["observation"]["outcome"],"metadata_unchanged")
        self.assertEqual(self.source(source)["reviewed_at"],source["reviewed_at"])
        self.assertFalse(self.source(source)["metadata_monitor"]["clinical_currency_verified"])

    def test_prior_summary_concern_also_blocks_newer_ordinary_reapproval(self):
        source=self.initial()
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch(
                "pubmed.discovery.esummary_pubmed",new=AsyncMock(return_value={"result":{"123":summary(types=["Review","Retraction Notice"])}})):
            checked=self.check(source,route="pubmed-check");checked.raise_for_status()
        outcome=self.observe(source,checked.json()["records"][0]);outcome.raise_for_status()
        at=(datetime.fromisoformat(outcome.json()["observation"]["observed_at"])+timedelta(minutes=1)).isoformat()
        replacement=self.intake(self.discovery(at),content="Violet ordinary candidate after concern.")
        self.assertEqual(self.approve(replacement).status_code,409)
        # Exact same canonical URL in a separate authorized synthetic tenant is
        # not exposed to the first tenant's private review history.
        self.login("outsider","beta")
        other=self.intake(self.discovery(at),content="Violet separate tenant fixture.")
        self.approve(other).raise_for_status()
        self.assertEqual(len(self.hits()),1)

    def test_disabled_wrong_role_version_and_free_input_never_fetch(self):
        source=self.initial()
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"0"}),patch(
                "pubmed.discovery.efetch_pubmed_xml",new_callable=AsyncMock) as efetch:
            self.assertEqual(self.check(source).status_code,503);efetch.assert_not_awaited()
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch(
                "pubmed.discovery.esummary_pubmed",new_callable=AsyncMock) as first,patch(
                "pubmed.discovery.efetch_pubmed_xml",new_callable=AsyncMock) as second:
            self.assertEqual(self.check(source,pmid="456").status_code,422)
            self.assertEqual(self.check(source,version_sha256="0"*64).status_code,409)
            self.login("outsider","beta");self.assertEqual(self.check(source).status_code,404)
            self.login("patient");self.assertEqual(self.check(source).status_code,403)
            first.assert_not_awaited();second.assert_not_awaited()

    def test_malformed_xml_failure_does_not_mutate_and_shares_cooldown(self):
        source=self.initial()
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch(
                "pubmed.discovery.esummary_pubmed",new=AsyncMock(return_value={"result":{"123":summary()}})),patch(
                "pubmed.discovery.efetch_pubmed_xml",new=AsyncMock(return_value=citation(identifier="456"))) as second:
            self.assertEqual(self.check(source).status_code,503)
            self.assertEqual(self.check(source,route="pubmed-check").status_code,429)
            second.assert_awaited_once_with("123")
        self.assertEqual(self.source(source)["status"],"approved");self.assertEqual(self.history(source).json()["count"],0)

    def test_session_revocation_during_relation_fetch_discards_receipt(self):
        source=self.initial()
        async def revoked(*args):
            with self.engine.begin() as c:c.execute(text("DELETE FROM dev_sessions"))
            return citation(group(relation("RetractionIn","456")))
        with self.clock(),patch.dict(os.environ,{"RAPHAEL_ENABLE_PUBLIC_DISCOVERY":"1"}),patch(
                "pubmed.discovery.esummary_pubmed",new=AsyncMock(return_value={"result":{"123":summary()}})),patch(
                "pubmed.discovery.efetch_pubmed_xml",new=AsyncMock(side_effect=revoked)):
            r=self.check(source);self.assertEqual(r.status_code,401,r.text)
            self.assertNotIn("discovery_receipt",r.text)
        self.login();self.assertEqual(self.source(source)["status"],"approved")
        self.assertEqual(self.history(source).json()["count"],0)
