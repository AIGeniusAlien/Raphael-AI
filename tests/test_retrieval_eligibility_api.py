"""Synthetic SQLite retrieval/citation eligibility and real role entrypoints."""
import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from dev_knowledge import init_knowledge_schema, install_knowledge, search_evidence
from dev_portal import create_dev_user, init_portal_schema, install_dev_portal
from tests import test_dev_knowledge as fixture

ROOT = "/api/dev/knowledge"


class RetrievalEligibilityTests(unittest.TestCase):
    setUp = fixture.KnowledgeTests.setUp
    login = fixture.KnowledgeTests.login
    source = fixture.KnowledgeTests.source
    approve = fixture.KnowledgeTests.approve
    search = fixture.KnowledgeTests.search

    def mutate(self, sql, **params):
        with self.engine.begin() as c:
            c.execute(text(sql), params)

    def assert_blocked(self, query="violet", **options):
        response = self.client.post(ROOT+"/search", json={"query": query, **options})
        self.assertEqual(response.status_code, 409, response.text)
        self.assertNotIn("results", response.json())

    def test_missing_and_duplicate_index_rows_block_search_even_if_no_match(self):
        first = self.source()
        self.approve(first["id"])
        hit = self.search()[0]
        self.mutate("DELETE FROM dev_evidence_fts WHERE chunk_id=:id", id=hit["chunk_id"])
        self.assert_blocked()
        self.assert_blocked("nonmatching")
        with self.assertRaises(HTTPException) as caught:
            search_evidence(self.engine, "alpha", "violet")
        self.assertEqual(caught.exception.status_code, 409)
        # Direct resolution is independent of lexical index membership.
        self.assertEqual(self.client.get(hit["citation_path"]).status_code, 200)
        self.approve(first["id"])
        self.mutate("INSERT INTO dev_evidence_fts(chunk_id,title,body) SELECT chunk_id,title,body FROM dev_evidence_fts WHERE chunk_id=:id", id=hit["chunk_id"])
        self.assert_blocked(top_k=1)
        self.login("outsider", "beta")
        self.assertEqual(self.search(), [])
        self.assertEqual(self.client.get(hit["citation_path"]).status_code, 404)
        self.login()
        self.approve(first["id"])
        self.assertEqual(self.search()[0]["chunk_id"], hit["chunk_id"])

    def test_ineligible_index_row_and_missing_approved_chunks_fail_closed(self):
        first = self.source()
        self.approve(first["id"])
        pending = self.source(url="https://example.org/pending")
        self.mutate("INSERT INTO dev_evidence_fts(chunk_id,title,body) SELECT ch.chunk_id,s.title,ch.body FROM dev_evidence_chunks ch JOIN dev_evidence_sources s ON s.id=ch.source_id WHERE s.id=:id", id=pending["id"])
        self.assert_blocked("nonmatching")
        self.mutate("DELETE FROM dev_evidence_fts WHERE chunk_id IN (SELECT chunk_id FROM dev_evidence_chunks WHERE source_id=:id)", id=pending["id"])
        self.assertTrue(self.search())
        self.mutate("DELETE FROM dev_evidence_chunks WHERE source_id=:id", id=first["id"])
        self.assert_blocked()

    def test_all_matched_sources_checked_before_top_k_and_nonmatching_is_not_a_candidate(self):
        healthy = self.source(title="Violet violet violet", content="Violet synthetic marker.")
        damaged = self.source(url="https://example.org/damaged", title="Other synthetic title",
                              content="Violet orange synthetic marker.")
        self.approve(healthy["id"]);self.approve(damaged["id"])
        hit = next(h for h in self.search() if h["source_id"] == damaged["id"])
        self.mutate("UPDATE dev_evidence_sources SET reviewed_by=(SELECT id FROM dev_users WHERE tenant='beta' AND username='outsider') WHERE id=:id", id=damaged["id"])
        self.assert_blocked("violet", top_k=1)
        self.assertEqual(self.client.get(hit["citation_path"]).status_code, 409)
        self.assertEqual(self.search("nonmatching"), [])
        self.assertEqual(self.client.post(ROOT+f"/sources/{damaged['id']}/revoke", json={}).status_code, 200)
        self.assertEqual({h["source_id"] for h in self.search()}, {healthy["id"]})

    def test_duplicate_active_exact_url_cannot_resolve_or_retrieve(self):
        first = self.source()
        self.approve(first["id"])
        old = self.search()[0]
        second = self.source(content="Violet replacement synthetic excerpt.")
        self.approve(second["id"])
        self.mutate("UPDATE dev_evidence_sources SET status='approved' WHERE id=:id", id=first["id"])
        self.mutate("INSERT INTO dev_evidence_fts(chunk_id,title,body) SELECT ch.chunk_id,s.title,ch.body FROM dev_evidence_chunks ch JOIN dev_evidence_sources s ON s.id=ch.source_id WHERE s.id=:id", id=first["id"])
        self.assert_blocked(top_k=1)
        self.assertEqual(self.client.get(old["citation_path"]).status_code,409)

    def test_search_and_citations_recheck_session_and_budget_before_reporting(self):
        source = self.source()
        self.approve(source["id"])
        hit = self.search()[0]
        with self.engine.connect() as c:
            before = c.execute(text("SELECT count(*) FROM dev_audit WHERE event IN ('search_evidence','resolve_evidence_citation')")).scalar()
        for method, endpoint, options in (("post", ROOT+"/search", {"json": {"query": "violet"}}),
                                          ("get", hit["citation_path"], {})):
            with patch("dev_account.session_active", side_effect=[True, False]) as active:
                response = getattr(self.client, method)(endpoint, **options)
            self.assertEqual(response.status_code, 401, response.text)
            self.assertEqual(active.call_count, 2)
            self.assertNotIn("results", response.json())
            self.assertNotIn("body", response.json())
        with patch("dev_knowledge.MAX_INVENTORY_CHUNKS", 0):
            self.assert_blocked()
            self.assertEqual(self.client.get(hit["citation_path"]).status_code, 409)
        with self.engine.connect() as c:
            after = c.execute(text("SELECT count(*) FROM dev_audit WHERE event IN ('search_evidence','resolve_evidence_citation')")).scalar()
        self.assertEqual(before, after)

    def test_direct_retrieval_uses_one_read_snapshot_across_concurrent_revocation(self):
        from dev_knowledge import _check_retrieval_index, _withdraw_source
        source = self.source()
        self.approve(source["id"])
        with self.engine.connect() as c:
            self.assertEqual(c.exec_driver_sql("PRAGMA journal_mode=WAL").scalar(), "wal")

        def revoke_after_preflight(connection, tenant):
            _check_retrieval_index(connection, tenant)
            with self.engine.begin() as writer:
                _withdraw_source(writer, source["id"])

        with patch("dev_knowledge._check_retrieval_index", side_effect=revoke_after_preflight):
            snapshot = search_evidence(self.engine, "alpha", "violet")
        self.assertEqual([h["source_id"] for h in snapshot], [source["id"]])
        self.assertEqual(search_evidence(self.engine, "alpha", "violet"), [])
        self.assertEqual(self.client.get(snapshot[0]["citation_path"]).status_code, 404)


class RetrievalRoleIntegrationTests(unittest.TestCase):
    def setUp(self):
        from dev_chart import init_chart_schema, install_chart
        from dev_care import init_care_schema
        from dev_intelligence import init_intelligence_schema, install_intelligence
        from dev_patient_ai import init_patient_ai_schema, install_patient_ai
        directory = tempfile.TemporaryDirectory(prefix="raphael-retrieval-roles-")
        self.addCleanup(directory.cleanup)
        self.engine = create_engine("sqlite:///"+directory.name+"/synthetic.db")
        self.addCleanup(self.engine.dispose)
        flags = patch.dict(os.environ, {"RAPHAEL_DEV_SYNTHETIC_ONLY": "1",
                                      "RAPHAEL_STREAM_EVIDENCE_BACKEND": "sqlite",
                                      "RAPHAEL_VERIFY_CLAIMS": "0"})
        flags.start();self.addCleanup(flags.stop)
        for init in (init_portal_schema, init_chart_schema, init_care_schema, init_knowledge_schema,
                     init_intelligence_schema, init_patient_ai_schema):
            init(self.engine)
        self.password = "Synthetic-only-retrieval-roles-password"
        for username, role in (("clinician","clinician"),("patient","patient")):
            create_dev_user(self.engine, "alpha", username, self.password, role)
        app = FastAPI()
        ctx = install_dev_portal(app, self.engine)
        install_chart(app,ctx);install_knowledge(app, ctx)
        self.calls = []
        self.chunk_id = None
        self.after_provider = lambda: None

        def clinician_tokens(messages, model):
            self.calls.append(("clinician", messages))
            yield "Synthetic clinician draft ["+self.chunk_id+"]"
            self.after_provider()

        def patient_tokens(messages, model):
            self.calls.append(("patient", messages))
            yield "Synthetic educational explanation [E1]"
            self.after_provider()

        install_intelligence(app, ctx, token_provider=clinician_tokens)
        install_patient_ai(app, ctx, token_provider=patient_tokens)
        self.client = TestClient(app);self.addCleanup(self.client.close)
        self.login()
        self.patient = self.client.post("/api/dev/patients", json={"name":"Synthetic fixture", "patient_username":"patient"}).json()["id"]
        self.source_id = fixture.KnowledgeTests.source(self)["id"]
        fixture.KnowledgeTests.approve(self, self.source_id)
        self.chunk_id = fixture.KnowledgeTests.search(self)[0]["chunk_id"]
        self.clinician = self.client.post("/api/dev/intelligence/threads", json={"title":"Synthetic clinician", "patient_id":self.patient}).json()["id"]
        self.login("patient")
        response = self.client.post("/api/dev/patient-ai/threads", json={"title":"Synthetic education", "patient_id":self.patient, "consent_ai":True, "include_approved_context":False})
        response.raise_for_status();self.education = response.json()["id"]

    login = fixture.KnowledgeTests.login

    def test_real_local_retrieval_failure_blocks_both_role_providers_and_recovers(self):
        with self.engine.begin() as c:
            c.execute(text("DELETE FROM dev_evidence_fts WHERE chunk_id=:id"), {"id":self.chunk_id})
        for role, path in (("clinician", f"/api/dev/intelligence/threads/{self.clinician}"),
                           ("patient", f"/api/dev/patient-ai/threads/{self.education}")):
            self.login(role)
            response = self.client.post(path+"/stream", json={"content":"Violet synthetic educational fixture"})
            self.assertEqual(response.status_code, 503, response.text)
            self.assertIn("No ", response.text)
            self.assertEqual(self.client.get(path).json()["messages"][-1]["status"], "failed")
            self.assertEqual(self.calls, [])
        self.login()
        fixture.KnowledgeTests.approve(self, self.source_id)
        for role, path in (("clinician", f"/api/dev/intelligence/threads/{self.clinician}"),
                           ("patient", f"/api/dev/patient-ai/threads/{self.education}")):
            self.login(role)
            response = self.client.post(path+"/stream", json={"content":"Violet synthetic educational fixture"})
            self.assertIn("event: complete", response.text)
            self.assertEqual(self.client.get(path).json()["messages"][-1]["status"], "complete")
        self.assertEqual([role for role,_ in self.calls], ["clinician","patient"])
        self.assertIn(self.chunk_id, str(self.calls[0][1]))
        self.assertIn("Violet calibration marker".lower(), str(self.calls[1][1]).lower())
        self.assertNotIn(self.chunk_id, str(self.calls[1][1]))

    def paths(self):
        return (("clinician", f"/api/dev/intelligence/threads/{self.clinician}"),
                ("patient", f"/api/dev/patient-ai/threads/{self.education}"))

    def ask(self, path):
        return self.client.post(path+"/stream", json={"content":"Violet synthetic educational fixture"})

    def make_current_source(self,role):
        self.login("clinician")
        source=fixture.KnowledgeTests.source(self,content=f"Violet synthetic fixture for {role} boundary test.")
        self.source_id=source["id"]
        fixture.KnowledgeTests.approve(self,self.source_id)
        self.chunk_id=fixture.KnowledgeTests.search(self)[0]["chunk_id"]

    def revoke_source(self):
        from dev_knowledge import _withdraw_source
        with self.engine.begin() as c:
            _withdraw_source(c,self.source_id)

    def assert_eligibility_failure(self,response,path):
        self.assertIn("event: error",response.text)
        self.assertIn("evidence_eligibility:EvidenceContextUnavailable",response.text)
        self.assertNotIn("event: complete",response.text)
        self.assertEqual(self.client.get(path).json()["messages"][-1]["status"],"failed")

    def test_revoked_between_retrieval_and_dispatch_never_calls_either_model(self):
        retrieved=[]
        def retrieve_and_revoke(*args,**kwargs):
            # Supplying the original retrieval function's connection avoids
            # its recursive entry through the patched module-level name.
            with self.engine.begin() as c:
                c.exec_driver_sql("BEGIN")
                evidence=search_evidence(*args,**kwargs,connection=c)
            self.assertTrue(evidence)
            retrieved.append(evidence[0]["source_id"])
            self.revoke_source()
            return evidence
        for role,path in self.paths():
            self.make_current_source(role)
            self.login(role)
            with patch("dev_knowledge.search_evidence",side_effect=retrieve_and_revoke) as retrieval:
                self.assert_eligibility_failure(self.ask(path),path)
                retrieval.assert_called_once()
            self.assertEqual(retrieved[-1],self.source_id)
        self.assertEqual(len(retrieved),2)
        self.assertEqual(self.calls,[])

    def test_withdrawn_prior_version_blocks_followups_and_assessment_preserves_history(self):
        saved={}
        for role,path in self.paths():
            self.login(role)
            self.assertIn("event: complete",self.ask(path).text)
            self.assertIn("event: complete",self.ask(path).text)
            saved[role]=self.client.get(path).json()["messages"]
        self.login("clinician")
        replacement=fixture.KnowledgeTests.source(self,content="Violet replacement calibration marker, synthetic fixture only.")
        fixture.KnowledgeTests.approve(self,replacement["id"])
        self.chunk_id=fixture.KnowledgeTests.search(self)[0]["chunk_id"]
        for role,path in self.paths():
            self.login(role)
            self.assert_eligibility_failure(self.ask(path),path)
            self.assertEqual(self.client.get(path).json()["messages"][:len(saved[role])],saved[role])
        self.assertEqual(len(self.calls),4)
        self.login("clinician")
        response=self.client.post(self.paths()[0][1]+"/assessment",json={"content":"Synthetic question"})
        self.assertEqual(response.status_code,409,response.text)
        self.login("patient")
        notice=self.client.post(self.paths()[1][1]+"/stream",json={"content":"Synthetic phrase test: diagnose me"})
        self.assertIn("event: safety_notice",notice.text)
        self.assertEqual(len(self.calls),4)

    def test_revocation_while_streaming_blocks_checker_and_completion(self):
        self.after_provider=self.revoke_source
        for role,path in self.paths():
            self.make_current_source(role)
            self.login(role)
            with patch.dict(os.environ,{"RAPHAEL_VERIFY_CLAIMS":"1"}),patch("rag.claim_support.screen_claims") as checker:
                self.assert_eligibility_failure(self.ask(path),path)
                checker.assert_not_called()
        self.assertEqual(len(self.calls),2)

    def test_removal_after_claim_check_allows_no_completion(self):
        def checker(*args,**kwargs):
            self.revoke_source()
            return {"status":"passed"}
        for role,path in self.paths():
            self.make_current_source(role)
            self.login(role)
            with patch.dict(os.environ,{"RAPHAEL_VERIFY_CLAIMS":"1"}),patch("rag.claim_support.screen_claims",side_effect=checker) as screen:
                self.assert_eligibility_failure(self.ask(path),path)
                screen.assert_called_once()
        self.assertEqual(len(self.calls),2)

    def test_tampered_historical_excerpt_cannot_be_reused_even_if_citation_still_approved(self):
        import json
        for role,path in self.paths():
            self.login(role)
            self.assertIn("event: complete",self.ask(path).text)
            with self.engine.begin() as c:
                if role=="clinician":
                    query="SELECT generation_id,evidence FROM dev_ai_generation_evidence"
                    update="UPDATE dev_ai_generation_evidence SET evidence=:e WHERE generation_id=:g"
                else:
                    query="SELECT generation_id,evidence FROM dev_patient_ai_messages WHERE role='assistant'"
                    update="UPDATE dev_patient_ai_messages SET evidence=:e WHERE generation_id=:g"
                snapshot=c.execute(text(query)).mappings().one()
                items=json.loads(snapshot["evidence"])
                items[0]["text"]="Tampered synthetic historical excerpt"
                c.execute(text(update),{"e":json.dumps(items),"g":snapshot["generation_id"]})
            self.assert_eligibility_failure(self.ask(path),path)
        self.assertEqual(len(self.calls),2)
