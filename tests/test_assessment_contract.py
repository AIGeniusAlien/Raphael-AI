"""Synthetic assessment schema and citation-membership regressions."""
import json
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from test_recovery import main


class AssessmentContractTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [{"chunk_id": f"fixture-{i}", "doc_id": f"source-{i}",
                        "title": "Synthetic", "tier": "A", "source_type": "test",
                        "text": "Nonclinical fixture", "score": 1.0} for i in range(3)]
        self.draft = {"problem_representation": "Synthetic", "ranked_differential": [{
            "diagnosis": "Synthetic label", "likelihood": "Low", "supports": [],
            "argues_against": [], "citations": ["fixture-0"]}], "working_diagnosis": None,
            "rule_in_out_plan": [], "cant_miss": [], "red_flags_escalation": [],
            "missing_data": [], "confidence": "Low", "evidence_used": [], "safety_notes": []}

    def generate(self, responses):
        with patch.object(main, "retrieve_evidence", return_value=self.chunks), \
             patch.object(main, "call_llm_json", side_effect=responses):
            return main.raphael_generate("Synthetic context", "Synthetic question")

    def test_unknown_citations_are_rejected(self):
        self.draft["ranked_differential"][0]["citations"] = ["fabricated-id"]
        with self.assertRaises(HTTPException) as raised:
            self.generate([self.draft, {"ok": True}])
        self.assertEqual(raised.exception.status_code, 502)
        self.assertIn("not in retrieved evidence", raised.exception.detail)

    def test_malformed_structure_is_rejected(self):
        for key, value in [("ranked_differential", "not a list"), ("confidence", None),
                           ("safety_notes", [12]), ("unknown", "extra field")]:
            draft = dict(self.draft, **{key: value})
            with self.subTest(key=key), self.assertRaises(HTTPException) as raised:
                self.generate([draft, {"ok": True}])
            self.assertEqual(raised.exception.status_code, 502)

    def test_critic_must_use_boolean_approval(self):
        with self.assertRaises(HTTPException) as raised:
            self.generate([self.draft, {"ok": "false"}])
        self.assertEqual(raised.exception.status_code, 502)

    def test_revised_assessment_requires_critic_approval(self):
        with self.assertRaises(HTTPException) as raised:
            self.generate([self.draft, {"ok": False, "required_fixes": ["Synthetic fix"]},
                           self.draft, {"ok": False}])
        self.assertEqual(raised.exception.status_code, 502)
        out = self.generate([self.draft, {"ok": False}, self.draft, {"ok": True}])
        self.assertEqual(out["evidence_used"], self.chunks)

    def test_duplicate_chunks_do_not_satisfy_distinct_source_gate(self):
        for chunk in self.chunks:
            chunk["doc_id"] = "one-source"
        out = self.generate([])
        self.assertIsNone(out["working_diagnosis"])
        self.assertEqual(out["ranked_differential"], [])
        self.assertIn("distinct sources", out["safety_notes"][0])

    def test_omitted_excerpt_cannot_be_cited(self):
        self.chunks.append(dict(self.chunks[0], chunk_id="fixture-3", doc_id="source-3"))
        self.draft["ranked_differential"][0]["citations"] = ["fixture-3"]
        limit = len(main.format_evidence(self.chunks[:3], 999999))
        with patch.object(main, "MAX_CONTEXT_CHARS", limit), \
             patch.object(main, "retrieve_evidence", return_value=self.chunks), \
             patch.object(main, "call_llm_json", side_effect=[self.draft, {"ok": True}]) as provider:
            with self.assertRaises(HTTPException) as raised:
                main.raphael_generate("Synthetic context", "Synthetic question")
        self.assertEqual(raised.exception.status_code, 502)
        self.assertIn("chunk_id=fixture-2", provider.call_args_list[0].args[1])
        self.assertNotIn("chunk_id=fixture-3", provider.call_args_list[0].args[1])

    def test_budget_omission_does_not_satisfy_source_gate(self):
        limit = len(main.format_evidence(self.chunks[:2], 999999))
        with patch.object(main, "MAX_CONTEXT_CHARS", limit), \
             patch.object(main, "MIN_SOURCES", 3), \
             patch.object(main, "retrieve_evidence", return_value=self.chunks), \
             patch.object(main, "call_llm_json") as provider:
            result = main.raphael_generate("Synthetic context", "Synthetic question")
        provider.assert_not_called()
        self.assertEqual(result["evidence_used"], self.chunks[:2])
        self.assertIn("distinct sources", result["safety_notes"][0])

    def test_sdk_does_not_retry_assessment_request_between_gates(self):
        import httpx
        from openai import OpenAI, InternalServerError
        requests = []
        def respond(request):
            requests.append(request.url.path)
            return httpx.Response(500, json={"error": {"message": "Synthetic failure"}})

        def factory(**kwargs):
            self.assertEqual(kwargs["max_retries"], 0)
            self.assertEqual(kwargs["timeout"], 30)
            return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        with patch.object(main, "LLM_BASE_URL", "https://llm.invalid/v1"), \
             patch.object(main, "LLM_API_KEY", "synthetic-only"), \
             patch.object(main, "OpenAI", side_effect=factory):
            with self.assertRaises(InternalServerError):
                main.call_llm_json("Synthetic system", "Synthetic prompt")
        self.assertEqual(requests, ["/v1/chat/completions"])
