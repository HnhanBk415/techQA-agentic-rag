# Kiểm thử bằng kết quả giả lập: không gọi API, GPU hoặc PostgreSQL.
import contextlib
import csv
import io
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from unittest.mock import Mock

from evaluation.files import CONFIGURATIONS, load_questions, make_review_file, read_jsonl, select_sample, write_csv, write_jsonl
from evaluation.metrics import read_reviews, retrieval_score, summarize
from evaluation.runner import run_batch, validate_records
from scripts.evaluation import summarize as summary_command


def fake_answer(configuration, question):
    return {"answer": "Có thông tin hỗ trợ [S1]", "status": "answered", "retry_count": 0,
            "contexts": [{"doc_id": "gold.txt", "chunk_id": "gold.txt_0", "text": "Supporting evidence"}], "trace": []}


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.sample = self.folder / "sample.jsonl"
        self.questions = [{"id": f"Q{i}", "question": f"Original question {i}", "is_impossible": bool(i % 2),
                           "answer": "-" if i % 2 else "Reference", "gold_filename": None if i % 2 else "gold.txt"} for i in range(4)]
        self.sample.write_text("".join(json.dumps(q) + "\n" for q in self.questions[:2]), encoding="utf-8")
        self.silence = contextlib.redirect_stdout(io.StringIO())
        self.silence.__enter__()
        self.addCleanup(self.silence.__exit__, None, None, None)

    def run_fake(self, folder, **kwargs):
        return run_batch(self.sample, folder, runner_factory=lambda device: fake_answer, interval=0, **kwargs)

    def test_sample_is_balanced_repeatable_and_keeps_original_text(self):
        a = select_sample(self.questions, 2, 42)
        self.assertEqual(a, select_sample(self.questions, 2, 42))
        self.assertEqual(sum(q["is_impossible"] for q in a), 1)
        self.assertTrue(all(q in self.questions for q in a))
        with self.assertRaises(ValueError):
            select_sample(self.questions, 3)

    def test_missing_gold_and_duplicate_ids_are_rejected(self):
        q = dict(self.questions[0], gold_filename=None)
        self.sample.write_text(json.dumps(q), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_questions(self.sample)
        self.sample.write_text(json.dumps(self.questions[0]) + "\n" + json.dumps(self.questions[0]), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_questions(self.sample)

    def test_hit_and_mrr_use_chunk_rank_and_only_top_five(self):
        chunks = [{"doc_id": "other.txt"}] * 2 + [{"doc_id": "gold.txt"}]
        self.assertEqual(retrieval_score(chunks, "gold.txt"), (1, 1 / 3))
        self.assertEqual(retrieval_score(chunks, "gold.txt", 2), (0, 0.0))
        self.assertEqual(retrieval_score([], "gold.txt"), (0, 0.0))

    def test_dry_run_does_not_create_results_or_load_resources(self):
        factory = Mock(side_effect=AssertionError("Must not load resources"))
        target = self.folder / "not_created"
        metadata = run_batch(self.sample, target, dry_run=True, runner_factory=factory)
        self.assertEqual(metadata["planned_records"], 8)
        factory.assert_not_called()
        self.assertFalse(target.exists())

    def test_run_has_four_paired_configurations_and_ungraded_quality_is_empty(self):
        target = self.folder / "complete"
        result = self.run_fake(target)
        records = [json.loads(s) for s in (target / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(records), 8)
        for question in self.questions[:2]:
            self.assertEqual({r["configuration"] for r in records if r["id"] == question["id"]}, set(CONFIGURATIONS))
        scores = summarize(records, read_reviews(target / "manual_review.csv", records))
        self.assertTrue(all(r["answer_accuracy"] is None and r["grounded_claim_rate"] is None for r in scores))
        with self.assertRaises(FileExistsError):
            self.run_fake(target)

    def test_resume_appends_only_missing_pairs_and_keeps_completed_bytes(self):
        target = self.folder / "resume"
        failure = Mock(side_effect=[fake_answer(None, None)] * 3 + [RuntimeError("service down")])
        with self.assertRaises(RuntimeError):
            run_batch(self.sample, target, interval=0, runner_factory=lambda device: failure)
        previous = (target / "responses.jsonl").read_bytes()
        self.assertEqual(len(previous.splitlines()), 3)
        self.assertFalse((target / "summary.csv").exists())
        remaining = Mock(side_effect=fake_answer)
        metadata = run_batch(self.sample, target, interval=0, resume=True, runner_factory=lambda device: remaining)
        self.assertEqual(remaining.call_count, 5)
        self.assertEqual(metadata["completed_records"], 8)
        self.assertTrue((target / "responses.jsonl").read_bytes().startswith(previous))
        self.assertTrue((target / "errors.jsonl").exists())

    def test_interrupted_checkpoint_keeps_last_complete_file(self):
        checkpoint = self.folder / "responses.jsonl"
        previous = [{"answer": "First line\u2028second line"}]
        write_jsonl(checkpoint, previous)
        previous_bytes = checkpoint.read_bytes()

        def interrupted_rows():
            yield from previous
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            write_jsonl(checkpoint, interrupted_rows())
        self.assertEqual(checkpoint.read_bytes(), previous_bytes)
        self.assertEqual(read_jsonl(checkpoint), previous)

    def test_interrupted_review_write_preserves_existing_scores(self):
        review = self.folder / "manual_review.csv"
        write_csv(review, [{"answer_correct": 1}])
        previous = review.read_bytes()
        with self.assertRaises(ValueError):
            write_csv(review, [{"answer_correct": 0}, {"unexpected_field": 0}])
        self.assertEqual(review.read_bytes(), previous)

    def test_changed_index_blocks_resume_before_loading_models(self):
        target = self.folder / "changed_index"
        first_index = {"pgvector_rows_md5": "a", "bm25_files_sha256": {"corpus.jsonl": "b"}}
        rebuilt_index = {**first_index, "pgvector_rows_md5": "c"}
        with patch("evaluation.runner.index_fingerprints", return_value=first_index), \
             patch("evaluation.runner.build_runner", side_effect=RuntimeError("service down")):
            with self.assertRaises(RuntimeError):
                run_batch(self.sample, target, interval=0)
        self.assertEqual(json.loads((target / "run.json").read_text(encoding="utf-8"))["index_fingerprints"], first_index)
        with patch("evaluation.runner.index_fingerprints", return_value=rebuilt_index), \
             patch("evaluation.runner.build_runner") as factory:
            with self.assertRaisesRegex(ValueError, "index đã đổi"):
                run_batch(self.sample, target, interval=0, resume=True)
            factory.assert_not_called()
        with patch("evaluation.runner.index_fingerprints", return_value=first_index), \
             patch("evaluation.runner.build_runner", return_value=fake_answer):
            metadata = run_batch(self.sample, target, interval=0, resume=True)
        self.assertEqual(metadata["completed_records"], 8)

    def test_changed_source_or_sample_blocks_resume_before_loading_models(self):
        target = self.folder / "changed"
        failure = Mock(side_effect=RuntimeError("stop"))
        with self.assertRaises(RuntimeError):
            run_batch(self.sample, target, interval=0, runner_factory=lambda device: failure)
        run_file = target / "run.json"
        meta = json.loads(run_file.read_text(encoding="utf-8"))
        meta["config"]["code_sha256"] = "changed"
        run_file.write_text(json.dumps(meta), encoding="utf-8")
        factory = Mock()
        with self.assertRaises(ValueError):
            run_batch(self.sample, target, interval=0, resume=True, runner_factory=factory)
        factory.assert_not_called()

    def test_review_counts_identity_and_abstention_denominators(self):
        target = self.folder / "review"
        self.run_fake(target)
        records = [json.loads(s) for s in (target / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
        for r in records:
            if r["is_impossible"]:
                r.update(answer="INSUFFICIENT_EVIDENCE", status="abstained")
        review_path = self.folder / "rated.csv"
        make_review_file(records, review_path)
        with review_path.open(encoding="utf-8-sig", newline="") as f:
            ratings = list(csv.DictReader(f))
        for rating in ratings:
            if rating["status"] == "answered":
                rating.update(answer_correct=1, total_claims=2, grounded_claims=2, correctly_cited_claims=1,
                              reviewer="test_reviewer", notes="One cited claim and one uncited supported claim.")
        write_csv(review_path, ratings)
        summary = summarize(records, read_reviews(review_path, records))
        self.assertTrue(all(r["answer_accuracy"] == 1 and r["grounded_claim_rate"] == 1 and r["correctly_cited_claim_rate"] == .5 for r in summary))
        self.assertTrue(all(r["label_based_correct_abstention_rate"] == 1 and r["label_based_false_abstention_rate"] == 0 for r in summary))
        ratings[0]["correctly_cited_claims"] = 3
        write_csv(review_path, ratings)
        with self.assertRaises(ValueError):
            read_reviews(review_path, records)
        ratings[0].update(correctly_cited_claims=1, answer="Modified answer")
        write_csv(review_path, ratings)
        with self.assertRaises(ValueError):
            read_reviews(review_path, records)

    def test_budget_violation_is_not_saved_as_success(self):
        target = self.folder / "budget"
        bad = fake_answer(None, None)
        bad["retry_count"] = 2
        with self.assertRaises(ValueError):
            run_batch(self.sample, target, interval=0, runner_factory=lambda device: lambda configuration, question: bad)
        self.assertEqual((target / "responses.jsonl").read_text(encoding="utf-8"), "")

    def test_answer_evidence_is_reviewed_even_after_abstention(self):
        target = self.folder / "evidence_reviews"
        self.run_fake(target)
        records = [json.loads(line) for line in (target / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
        for row in records:
            row.update(answer="INSUFFICIENT_EVIDENCE", status="abstained")
        review_file = self.folder / "evidence_review.csv"
        make_review_file(records, review_file)
        with review_file.open(encoding="utf-8-sig", newline="") as file:
            reviews = list(csv.DictReader(file))
        self.assertIsNone(summarize(records, read_reviews(review_file, records))[0]["answer_evidence_rate"])
        for row in reviews:
            if row["is_impossible"] == "False":
                row.update(answer_evidence_present=1, reviewer="test_reviewer", notes="Context contains the solution.")
        write_csv(review_file, reviews)
        for summary in summarize(records, read_reviews(review_file, records)):
            self.assertEqual(summary["answer_evidence_rate"], 1)
            self.assertEqual(summary["answer_accuracy"], 0)
            self.assertEqual(summary["pending_evidence_reviews"], 0)

    def test_summary_command_uses_saved_contexts_and_rejects_modified_raw_file(self):
        target = self.folder / "summary_command"
        self.run_fake(target)
        with patch("sys.argv", ["summarize", str(target)]):
            summary_command.main()
        with (target / "summary.csv").open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(float(r["hit_at_5"]) == 1 and r["answer_accuracy"] == "" for r in rows))
        with (target / "responses.jsonl").open("a", encoding="utf-8") as file:
            file.write("\n")
        with patch("sys.argv", ["summarize", str(target)]), self.assertRaises(SystemExit):
            summary_command.main()


if __name__ == "__main__":
    unittest.main()
