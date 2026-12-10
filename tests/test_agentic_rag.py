"""Kiểm tra nhánh graph bằng dữ liệu giả lập, chạy bằng unittest không gọi API."""
import os
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import ValidationError

from scripts.generation import agentic_controller as controller
from scripts.retrieval import agentic_rag_graph as agentic


def make_chunks(prefix, count=20):
    return [
        {
            "chunk_id": f"{prefix}_{index}",
            "doc_id": f"{prefix}.txt",
            "text": f"Evidence {index}",
            "score": 1 / (61 + index),
        }
        for index in range(count)
    ]


def fake_rerank(question, candidates, reranker, top_k):
    # Mô phỏng hợp đồng trả về của hàm rerank_chunks hiện có.
    return [
        {**chunk, "rrf_rank": index + 1, "rrf_score": chunk["score"], "score": 2.0}
        for index, chunk in enumerate(candidates[:top_k])
    ]


class AgenticGraphTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.mocks = {}
        for name in (
            "SentenceTransformer", "CrossEncoder", "load_bm25", "retrieve_hybrid",
            "rerank_chunks", "grade_evidence", "rewrite_query", "generate_answer",
        ):
            self.mocks[name] = stack.enter_context(patch.object(agentic, name))
        self.mocks["retrieve_hybrid"].return_value = make_chunks("first")
        self.mocks["rerank_chunks"].side_effect = fake_rerank
        self.mocks["generate_answer"].return_value = "Supported answer [S1]"
        self.mocks["rewrite_query"].return_value = "Rewritten technical query"
        self.graph = agentic.build_graph()

    def test_answer_without_retry(self):
        self.mocks["grade_evidence"].return_value = controller.EvidenceAssessment(
            sufficient=True, reason="Đủ bằng chứng."
        )
        result = self.graph.invoke({"question": "Original question"})
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["retry_count"], 0)
        self.assertEqual(len(result["contexts"]), 5)
        self.mocks["rewrite_query"].assert_not_called()
        self.assertEqual(self.mocks["retrieve_hybrid"].call_count, 1)
        self.assertEqual(
            [event["node"] for event in result["trace"]],
            ["retrieve", "grade_evidence", "generate"],
        )

    def test_retry_merges_candidates_and_uses_original_question(self):
        first = make_chunks("first")
        second = [first[0], *make_chunks("second", 19)]
        self.mocks["retrieve_hybrid"].side_effect = [first, second]
        self.mocks["grade_evidence"].side_effect = [
            controller.EvidenceAssessment(sufficient=False, reason="Thiếu phiên bản."),
            controller.EvidenceAssessment(sufficient=True, reason="Đủ bằng chứng."),
        ]
        result = self.graph.invoke({"question": "Original question"})
        self.assertEqual(result["retry_count"], 1)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(len(result["candidates"]), 39)
        self.assertEqual(len({c["chunk_id"] for c in result["candidates"]}), 39)
        self.assertEqual(result["candidates"][0]["retrieval_round"], 1)
        self.assertEqual(result["candidates"][-1]["retrieval_round"], 2)
        self.assertEqual(
            [c.args[0] for c in self.mocks["retrieve_hybrid"].call_args_list],
            ["Original question", "Rewritten technical query"],
        )
        for name in ("grade_evidence", "rerank_chunks", "generate_answer"):
            self.assertTrue(all(
                c.args[0] == "Original question"
                for c in self.mocks[name].call_args_list
            ))
        self.assertEqual(len(result["contexts"]), 5)
        self.assertNotIn("rrf_rank", result["contexts"][0])
        self.assertEqual(result["contexts"][0]["retrieval_rank"], 1)

    def test_insufficient_evidence_stops_after_one_retry(self):
        self.mocks["grade_evidence"].return_value = controller.EvidenceAssessment(
            sufficient=False, reason="Vẫn thiếu bằng chứng."
        )
        result = self.graph.invoke({"question": "Unknown question"})
        self.assertEqual(result["answer"], agentic.ABSTAIN_MESSAGE)
        self.assertEqual(result["status"], "abstained")
        self.assertEqual(result["retry_count"], 1)
        self.assertEqual(self.mocks["retrieve_hybrid"].call_count, 2)
        self.assertEqual(self.mocks["grade_evidence"].call_count, 2)
        self.mocks["rewrite_query"].assert_called_once()
        self.mocks["generate_answer"].assert_not_called()

    def test_generator_abstention_is_reported(self):
        self.mocks["grade_evidence"].return_value = controller.EvidenceAssessment(
            sufficient=True, reason="Đủ bằng chứng."
        )
        self.mocks["generate_answer"].return_value = agentic.ABSTAIN_MESSAGE
        result = self.graph.invoke({"question": "Question"})
        self.assertEqual(result["status"], "abstained")

    def test_graph_can_be_reused_without_state_leak(self):
        self.mocks["grade_evidence"].return_value = controller.EvidenceAssessment(
            sufficient=False, reason="Thiếu bằng chứng."
        )
        self.graph.invoke({"question": "First question"})
        self.mocks["grade_evidence"].return_value = controller.EvidenceAssessment(
            sufficient=True, reason="Đủ bằng chứng."
        )
        result = self.graph.invoke({"question": "Second question"})
        self.assertEqual(result["retry_count"], 0)
        self.assertEqual(len(result["trace"]), 3)
        self.assertEqual(result["search_query"], "Second question")

    def test_api_failure_propagates_instead_of_abstaining(self):
        self.mocks["grade_evidence"].side_effect = RuntimeError("API unavailable")
        with self.assertRaisesRegex(RuntimeError, "API unavailable"):
            self.graph.invoke({"question": "Question"})
        self.mocks["generate_answer"].assert_not_called()
        self.mocks["rewrite_query"].assert_not_called()

    def test_temporary_server_error_retries_grader_without_retrieving_again(self):
        from google.genai.errors import ServerError

        self.mocks["grade_evidence"].side_effect = [
            ServerError(503, {"error": {"code": 503, "message": "Busy"}}),
            controller.EvidenceAssessment(sufficient=True, reason="Đủ bằng chứng."),
        ]
        result = self.graph.invoke({"question": "Question"})
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["retry_count"], 0)
        self.assertEqual(self.mocks["grade_evidence"].call_count, 2)
        self.mocks["retrieve_hybrid"].assert_called_once()

    def test_custom_limits_are_used_by_agentic(self):
        self.mocks["grade_evidence"].return_value = controller.EvidenceAssessment(
            sufficient=True, reason="Đủ bằng chứng."
        )
        graph = agentic.build_graph(top_k=2, candidate_k=10)
        result = graph.invoke({"question": "Question"})
        self.assertEqual(len(result["contexts"]), 2)
        self.assertEqual(self.mocks["retrieve_hybrid"].call_args.kwargs["candidate_k"], 10)
        self.assertEqual(self.mocks["retrieve_hybrid"].call_args.kwargs["top_k"], 10)

    def test_blank_question_is_rejected(self):
        with self.assertRaises(ValueError):
            self.graph.invoke({"question": "  "})
        self.mocks["retrieve_hybrid"].assert_not_called()


class ControllerTests(unittest.TestCase):
    def test_empty_contexts_skip_gemini(self):
        with patch.object(controller, "request_structured") as request:
            result = controller.grade_evidence("Question", [])
        self.assertFalse(result.sufficient)
        request.assert_not_called()

    def test_schema_rejects_string_boolean_and_blank_query(self):
        with self.assertRaises(ValidationError):
            controller.EvidenceAssessment.model_validate_json(
                '{"sufficient": "false", "reason": "Missing evidence"}'
            )
        with self.assertRaises(ValidationError):
            controller.RewrittenQuery.model_validate_json('{"query": "  "}')

    def test_structured_response_and_invalid_json(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with patch("scripts.generation.gemini_generator.genai.Client") as factory:
                generate = factory.return_value.__enter__.return_value.models.generate_content
                generate.return_value = SimpleNamespace(
                    text='{"sufficient": false, "reason": "Thiếu phiên bản."}'
                )
                result = controller.grade_evidence("Question", make_chunks("doc", 1))
                self.assertFalse(result.sufficient)
                generate.return_value = SimpleNamespace(text="invalid JSON")
                with self.assertRaises(ValidationError):
                    controller.grade_evidence("Question", make_chunks("doc", 1))
                generate.return_value = SimpleNamespace(text=None)
                with self.assertRaises(RuntimeError):
                    controller.grade_evidence("Question", make_chunks("doc", 1))


if __name__ == "__main__":
    unittest.main()
