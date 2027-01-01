"""Real reviewed SQLite retrieval and role routes, synthetic provider only."""
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from dev_chart import init_chart_schema, install_chart
from dev_care import init_care_schema
from dev_intelligence import init_intelligence_schema, install_intelligence
from dev_knowledge import init_knowledge_schema, install_knowledge, search_evidence, _withdraw_source
from dev_portal import create_dev_user, init_portal_schema, install_dev_portal
from tests import test_dev_knowledge as fixture
from test_recovery import main


class AssessmentDispatchTests(unittest.TestCase):
    login = fixture.KnowledgeTests.login
    source = fixture.KnowledgeTests.source
    approve = fixture.KnowledgeTests.approve
    search = fixture.KnowledgeTests.search

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="raphael-assessment-")
        self.addCleanup(directory.cleanup)
        self.engine = create_engine("sqlite:///" + directory.name + "/synthetic.db")
        self.addCleanup(self.engine.dispose)
        flags = patch.dict(os.environ, {"RAPHAEL_DEV_SYNTHETIC_ONLY": "1",
                                       "RAPHAEL_EVIDENCE_BACKEND": "sqlite",
                                       "RAPHAEL_STREAM_EVIDENCE_BACKEND": "sqlite"})
        flags.start(); self.addCleanup(flags.stop)
        config = patch.multiple(main, engine=self.engine, LLM_BASE_URL="https://llm.invalid/v1",
                                LLM_API_KEY="synthetic-only", MIN_SOURCES=3, MIN_AVG_SIM=0.25,
                                TOP_K=12, MAX_CONTEXT_CHARS=26000)
        config.start(); self.addCleanup(config.stop)
        for init in (init_portal_schema, init_chart_schema, init_care_schema,
                     init_knowledge_schema, init_intelligence_schema):
            init(self.engine)
        self.password = "Synthetic-only-assessment-password"
        for username, role in (("clinician", "clinician"), ("patient", "patient")):
            create_dev_user(self.engine, "alpha", username, self.password, role)
        self.after_generation = lambda result: None
        self.after_call = lambda number: None
        self.calls = []

        def generator(**kwargs):
            result = main.development_assessment(**kwargs)
            self.after_generation(result)
            return result

        app = FastAPI()
        ctx = install_dev_portal(app, self.engine, assessment_generator=generator)
        install_chart(app, ctx)
        install_knowledge(app, ctx)
        install_intelligence(app, ctx, assessment_generator=generator)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.login()
        self.patient = self.client.post("/api/dev/patients", json={"name": "Synthetic",
                                        "patient_username": "patient"}).json()["id"]
        self.conversation = self.client.post(f"/api/dev/patients/{self.patient}/conversations",
                                             json={"title": "Synthetic"}).json()["id"]
        self.thread = self.client.post("/api/dev/intelligence/threads", json={"title": "Synthetic",
                                        "patient_id": self.patient}).json()["id"]
        self.thread_path = f"/api/dev/intelligence/threads/{self.thread}"
        self.portal_path = f"/api/dev/patients/{self.patient}/assessment"
        self.ids = []
        for i in range(3):
            src = self.source(url=f"https://example.org/assessment-{i}",
                              content=f"Violet calibrator synthetic nonclinical fixture number {i}.")
            self.ids.append(src["id"])
            self.approve(src["id"])
        self.evidence = self.search("violet calibrator")
        self.assertEqual(len(self.evidence), 3)
        self.draft = {"problem_representation": "Synthetic", "ranked_differential": [{
            "diagnosis": "Synthetic label", "likelihood": "Low", "supports": [],
            "argues_against": [], "citations": [self.evidence[0]["chunk_id"]]}],
            "working_diagnosis": None, "rule_in_out_plan": [], "cant_miss": [],
            "red_flags_escalation": [], "missing_data": [], "confidence": "Low",
            "evidence_used": [], "safety_notes": []}
        provider = patch.object(main, "call_llm_json", side_effect=self.provider)
        provider.start(); self.addCleanup(provider.stop)

    def provider(self, system, prompt):
        self.calls.append((system, prompt))
        number = len(self.calls)
        self.after_call(number)
        if system == main.CRITIC_SYSTEM:
            return {"ok": number % 4 == 0, "required_fixes": ["Synthetic fix"]}
        return dict(self.draft)

    def ask(self, portal=False):
        if portal:
            return self.client.post(self.portal_path, json={"conversation_id": self.conversation,
                                    "question": "violet calibrator"})
        return self.client.post(self.thread_path+"/assessment", json={"content": "violet calibrator"})

    def revoke(self):
        with self.engine.begin() as c:
            _withdraw_source(c, self.ids[0])

    def assert_no_provisional(self):
        with self.engine.connect() as c:
            self.assertEqual(c.execute(text("SELECT count(*) FROM dev_ai_messages WHERE status='provisional_assessment'")).scalar(), 0)

    def test_both_role_routes_bind_exact_reviewed_context(self):
        for portal in (False, True):
            response = self.ask(portal)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual({h["chunk_id"] for h in response.json()["evidence_used"]},
                             {h["chunk_id"] for h in self.evidence})
        self.assertEqual(len(self.calls), 8)
        for _, prompt in self.calls:
            for hit in self.evidence:
                self.assertIn(hit["chunk_id"], prompt)
        messages = self.client.get(self.thread_path).json()["messages"]
        self.assertEqual([m["status"] for m in messages], ["provisional_assessment"])
        self.assertEqual(self.client.get(f"/api/dev/conversations/{self.conversation}/messages").json(), [])
        self.assertEqual(self.client.get(f"/api/dev/patients/{self.patient}/notes").json(), [])

    def test_revocation_after_retrieval_blocks_first_draft(self):
        def retrieve(*args, **kwargs):
            with self.engine.begin() as connection:
                connection.exec_driver_sql("BEGIN")
                result = search_evidence(*args, **kwargs, connection=connection)
            self.revoke()
            return result
        with patch("dev_knowledge.search_evidence", side_effect=retrieve):
            response = self.ask()
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(self.calls, [])
        self.assert_no_provisional()

    def check_revocation(self, number, portal=False):
        self.after_call = lambda n: self.revoke() if n == number else None
        response = self.ask(portal)
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(len(self.calls), number)
        self.assert_no_provisional()

    def test_revocation_after_draft_blocks_critic(self):
        self.check_revocation(1)

    def test_revocation_after_critic_blocks_revised_draft(self):
        self.check_revocation(2, portal=True)

    def test_revocation_after_revised_draft_blocks_second_critic(self):
        self.check_revocation(3)

    def test_revocation_after_second_critic_blocks_result(self):
        self.check_revocation(4)

    def test_revocation_after_generator_blocks_persistence(self):
        self.after_generation = lambda _: self.revoke()
        response = self.ask()
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(len(self.calls), 4)
        self.assert_no_provisional()

    def test_revocation_after_generator_blocks_portal_return(self):
        self.after_generation = lambda _: self.revoke()
        response = self.ask(portal=True)
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(len(self.calls), 4)
        self.assert_no_provisional()

    def test_session_revocation_after_draft_blocks_critic(self):
        def logout(number):
            if number == 1:
                with self.engine.begin() as c:
                    c.execute(text("DELETE FROM dev_sessions"))
        self.after_call = logout
        response = self.ask()
        self.assertEqual(response.status_code, 401, response.text)
        self.assertEqual(len(self.calls), 1)
        self.assert_no_provisional()

    def test_substituted_evidence_blocks_persistence(self):
        self.after_generation = lambda result: result["evidence_used"][0].update(text="Forged synthetic excerpt")
        response = self.ask()
        self.assertEqual(response.status_code, 409, response.text)
        self.assert_no_provisional()

    def test_history_only_source_revocation_blocks_critic(self):
        src = self.source(url="https://example.org/assessment-history",
                          title="Amber history", content="Amber prior synthetic fixture.")
        self.approve(src["id"])
        historical = self.search("amber history")
        self.assertEqual(len(historical), 1)
        # A previously completed synthetic turn with independently stored
        # reviewed evidence, deliberately absent from the new retrieval query.
        with self.engine.begin() as c:
            c.execute(text("INSERT INTO dev_ai_messages(thread_id,role,content,status,generation_id,created_at) "
                           "VALUES (:thread,'assistant',:content,'complete','history-fixture','2024-01-01')"),
                      {"thread": self.thread, "content": f"Synthetic [{historical[0]['chunk_id']}]"})
            c.execute(text("INSERT INTO dev_ai_generation_evidence(generation_id,evidence) "
                           "VALUES ('history-fixture',:evidence)"), {"evidence": json.dumps(historical)})

        def revoke_prior(number):
            if number == 1:
                with self.engine.begin() as c:
                    _withdraw_source(c, src["id"])
        self.after_call = revoke_prior
        response = self.ask()
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(len(self.calls), 1)
        self.assert_no_provisional()
