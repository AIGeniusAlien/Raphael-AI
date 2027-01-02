"""Synthetic SQLite exact-session expiry tests for evidence and terminology.

The real session query runs twice; only its clock is controlled. No network,
provider, clinical data or real medical assertions are used.
"""
import hashlib
import unittest
from unittest.mock import patch

from sqlalchemy import text
from dev_account import exact_session_transaction, now
from dev_portal import COOKIE_NAME
from tests import test_dev_knowledge as knowledge
from tests import test_evidence_monitoring_api as monitoring
from tests import test_pubmed_concern_review_api as concern
from tests import test_medical_terms as terminology
from tests.test_intake_packet_api import manual

ROOT = "/api/dev/knowledge"
FUTURE = "9999-12-31T23:59:59+00:00"
TABLES = ("dev_evidence_sources", "dev_evidence_discovery", "dev_evidence_chunks",
          "dev_evidence_fts", "dev_evidence_review_receipts", "dev_evidence_withdrawal_receipts",
          "dev_evidence_observations", "dev_evidence_monitor_receipts",
          "dev_evidence_quarantine_receipts", "dev_evidence_concern_reviews",
          "dev_medical_terms", "dev_audit")


class FenceAssertions:
    def stored_state(self):
        with self.engine.connect() as c:
            return {table: c.execute(text(f"SELECT * FROM {table} ORDER BY rowid")).all()
                    for table in TABLES}

    def denied(self, operation, *, late=True):
        before = self.stored_state()
        timestamps = [now(), FUTURE] if late else [FUTURE]
        with patch("dev_account.now", side_effect=timestamps) as clock:
            response = operation()
        self.assertEqual(response.status_code, 401, response.text)
        self.assertEqual(response.json(), {"detail": "Session revoked."})
        self.assertEqual(clock.call_count, len(timestamps))
        self.assertEqual(self.stored_state(), before)


class SourceFenceTests(FenceAssertions, unittest.TestCase):
    setUp = knowledge.KnowledgeTests.setUp
    login = knowledge.KnowledgeTests.login
    source = knowledge.KnowledgeTests.source
    approve = knowledge.KnowledgeTests.approve
    search = knowledge.KnowledgeTests.search

    def test_list_detail_and_observation_history_withhold_results_and_audit(self):
        source = self.source()
        paths = ("/sources", f"/sources/{source['id']}", f"/sources/{source['id']}/observations")
        for path in paths:
            for late in (False, True):
                with self.subTest(path=path, late=late):
                    self.denied(lambda: self.client.get(ROOT + path), late=late)
            self.client.get(ROOT + path).raise_for_status()
        with self.engine.connect() as c:
            events = c.execute(text("SELECT event FROM dev_audit")).scalars().all()
        self.assertIn("read_evidence_observations", events)

    def test_deleted_exact_token_between_auth_and_transaction_cannot_use_sibling(self):
        source = self.source()
        self.login()  # another valid session for the same clinician
        token = self.client.cookies.get(COOKIE_NAME)
        digest = hashlib.sha256(token.encode()).hexdigest()
        before = self.stored_state()

        def lose_token(engine, request, user):
            # Dependency has accepted the request. Model an independent committed
            # revocation before the actual evidence transaction obtains its lock.
            with engine.begin() as c:
                result = c.execute(text("DELETE FROM dev_sessions WHERE token_hash=:h"), {"h": digest})
                self.assertEqual(result.rowcount, 1)
                self.assertGreater(c.execute(text("SELECT count(*) FROM dev_sessions WHERE user_id=:u"),
                                             {"u": user["id"]}).scalar(), 0)
            return exact_session_transaction(engine, request, user)

        with patch("dev_account.exact_session_transaction", side_effect=lose_token):
            response = self.client.post(f"{ROOT}/sources/{source['id']}/approve", json={})
        self.assertEqual(response.status_code, 401)
        self.assertEqual(self.stored_state(), before)
        self.login()
        self.assertEqual(self.search(), [])
        self.approve(source["id"])
        self.assertTrue(self.search())

    def test_committed_account_scope_changes_deny_stale_clinician_context(self):
        source = self.source()
        path = f"{ROOT}/sources/{source['id']}/approve"
        original = {"active": 1, "role": "clinician", "tenant": "alpha"}
        changes = (("active", 0), ("role", "patient"), ("tenant", "gamma"))
        for field, replacement in changes:
            with self.subTest(field=field):
                before = self.stored_state()

                def change_account(engine, request, user):
                    # Commit a real account update after dependency acceptance,
                    # keeping the original token so the scope fence is tested.
                    with engine.begin() as c:
                        result = c.execute(text(f"UPDATE dev_users SET {field}=:value WHERE id=:u"),
                                           {"value": replacement, "u": user["id"]})
                        self.assertEqual(result.rowcount, 1)
                        token = request.cookies[COOKIE_NAME]
                        self.assertEqual(c.execute(text("SELECT count(*) FROM dev_sessions WHERE token_hash=:h"),
                                                   {"h": hashlib.sha256(token.encode()).hexdigest()}).scalar(), 1)
                    return exact_session_transaction(engine, request, user)

                try:
                    with patch("dev_account.exact_session_transaction", side_effect=change_account):
                        response = self.client.post(path, json={})
                    self.assertEqual(response.status_code, 401, response.text)
                    self.assertEqual(response.json(), {"detail": "Session revoked."})
                    self.assertEqual(self.stored_state(), before)
                finally:
                    with self.engine.begin() as c:
                        c.execute(text(f"UPDATE dev_users SET {field}=:value WHERE username='clinician'"),
                                  {"value": original[field]})
                self.assertEqual(self.search(), [])
        self.approve(source["id"])
        self.assertTrue(self.search())

    def test_single_intake_and_deduplicated_retry_rollback(self):
        submit = lambda: self.client.post(ROOT+"/sources", json=manual())
        self.denied(submit, late=False)
        self.denied(submit)
        first = submit()
        first.raise_for_status()
        self.assertEqual(first.json()["status"], "pending")
        self.denied(submit)
        self.assertTrue(submit().json()["deduplicated"])
        self.assertEqual(self.search(), [])

    def test_exact_approval_supersession_and_safe_withdrawal_rollback(self):
        original = self.source()
        self.approve(original["id"])
        newer = self.source(content="Violet calibrator revised synthetic fixture.")
        path = f"{ROOT}/sources/{newer['id']}"
        approve = lambda: self.client.post(path+"/approve", json={})
        self.denied(approve, late=False)
        self.denied(approve)
        self.assertEqual({h["source_id"] for h in self.search()}, {original["id"]})
        approve().raise_for_status()
        self.assertEqual({h["source_id"] for h in self.search()}, {newer["id"]})
        self.denied(approve)  # idempotent approval response still requires session
        revoke = lambda: self.client.post(path+"/revoke", json={})
        self.denied(revoke)
        self.assertEqual({h["source_id"] for h in self.search()}, {newer["id"]})
        revoke().raise_for_status()
        self.assertEqual(self.search(), [])


class ObservationFenceTests(FenceAssertions, unittest.TestCase):
    setUp = monitoring.MonitoringAPITests.setUp
    login = monitoring.MonitoringAPITests.login
    candidate = monitoring.MonitoringAPITests.candidate
    intake = monitoring.MonitoringAPITests.intake
    approve = monitoring.MonitoringAPITests.approve
    observe = monitoring.MonitoringAPITests.observe
    history = monitoring.MonitoringAPITests.history
    hits = monitoring.MonitoringAPITests.hits
    source = monitoring.MonitoringAPITests.source
    initial = monitoring.MonitoringAPITests.initial

    def test_routine_observation_and_changed_quarantine_are_atomic_on_expiry(self):
        source, _ = self.initial()
        unchanged = self.candidate("2026-02-01T00:00:00Z")
        self.denied(lambda: self.observe(source, unchanged))
        self.assertEqual(self.history(source).json()["count"], 0)
        self.observe(source, unchanged).raise_for_status()
        self.denied(lambda: self.observe(source, unchanged))  # existing observation
        changed = self.candidate("2026-03-01T00:00:00Z", overall_status_reported="SYNTHETIC_CHANGE")
        self.denied(lambda: self.observe(source, changed))
        self.assertTrue(self.hits())
        self.assertEqual(self.history(source).json()["count"], 1)
        self.observe(source, changed).raise_for_status()
        self.assertEqual(self.source(source)["status"], "revoked")
        self.assertFalse(self.hits())
        self.assertEqual(self.history(source).json()["count"], 2)


class ConcernFenceTests(FenceAssertions, unittest.TestCase):
    setUp = concern.ConcernReviewAPITests.setUp
    login = concern.ConcernReviewAPITests.login
    intake = concern.ConcernReviewAPITests.intake
    approve = concern.ConcernReviewAPITests.approve
    observe = concern.ConcernReviewAPITests.observe
    history = concern.ConcernReviewAPITests.history
    hits = concern.ConcernReviewAPITests.hits
    source = concern.ConcernReviewAPITests.source
    clock = concern.ConcernReviewAPITests.clock
    discovery = concern.ConcernReviewAPITests.discovery
    initial = concern.ConcernReviewAPITests.initial
    check = concern.ConcernReviewAPITests.check
    lookup = concern.ConcernReviewAPITests.lookup
    second = concern.ConcernReviewAPITests.second
    hold = concern.ConcernReviewAPITests.hold
    review = concern.ConcernReviewAPITests.review

    def test_independent_concern_review_and_retry_are_fenced(self):
        source, observation, _ = self.hold()
        self.second()
        self.denied(lambda: self.review(source, observation))
        self.assertTrue(self.source(source)["safety_hold"]["hold_active"])
        self.review(source, observation).raise_for_status()
        self.denied(lambda: self.review(source, observation))
        self.assertTrue(self.review(source, observation).json()["deduplicated"])
        self.assertFalse(self.hits())


class TerminologyFenceTests(FenceAssertions, unittest.TestCase):
    setUp = terminology.MedicalTermsTests.setUp
    login = terminology.MedicalTermsTests.login
    new_source = terminology.MedicalTermsTests.new_source
    term = terminology.MedicalTermsTests.term
    review = terminology.MedicalTermsTests.review
    search = terminology.MedicalTermsTests.search

    def test_create_review_revoke_and_idempotent_reads_require_current_session(self):
        self.denied(self.term, late=False)
        self.denied(self.term)
        record = self.term()
        record.raise_for_status()
        term = record.json()
        self.denied(self.term)
        for path in ("/terms", "/terms/coverage"):
            self.denied(lambda: self.client.get(ROOT+path), late=False)
            self.denied(lambda: self.client.get(ROOT+path))
            self.client.get(ROOT+path).raise_for_status()
        self.denied(lambda: self.review(term))
        self.assertFalse(self.search()["results"])
        self.review(term).raise_for_status()
        self.assertTrue(self.search()["results"])
        self.denied(lambda: self.review(term, "revoke"))
        self.assertTrue(self.search()["results"])
        self.review(term, "revoke").raise_for_status()
        self.assertFalse(self.search()["results"])
        self.denied(lambda: self.review(term, "revoke"))  # idempotent withdrawal
