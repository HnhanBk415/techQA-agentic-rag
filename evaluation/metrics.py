# Chấm từ kết quả đã lưu; không gọi LLM và không truy xuất lại tài liệu.
import csv
from pathlib import Path

import numpy as np

from evaluation.files import CONFIGURATIONS


def retrieval_score(contexts, gold_filename, k=5):
    if not gold_filename or k < 1:
        raise ValueError("Cần tài liệu chuẩn và k >= 1.")
    for rank, chunk in enumerate(contexts[:k], 1):
        if chunk["doc_id"] == gold_filename:
            return 1, 1 / rank
    return 0, 0.0


def read_reviews(path, records):
    expected = {(r["id"], r["configuration"]): r for r in records}
    result = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            key = (row["id"], row["configuration"])
            if key not in expected or key in result:
                raise ValueError("Bảng chấm có lượt trùng hoặc ngoài kết quả.")
            score = {}
            for field in ("answer_correct", "answer_evidence_present", "total_claims", "grounded_claims", "correctly_cited_claims"):
                value = row.get(field, "").strip()
                score[field] = int(value) if value else None
                if score[field] is not None and score[field] < 0:
                    raise ValueError("Điểm không được âm.")
            if score["answer_correct"] not in (None, 0, 1):
                raise ValueError("answer_correct chỉ nhận 0/1 hoặc để trống.")
            if score["answer_evidence_present"] not in (None, 0, 1):
                raise ValueError("answer_evidence_present chỉ nhận 0/1 hoặc để trống.")
            record = expected[key]
            for field in ("question", "reference_answer", "answer", "status"):
                if row.get(field) != record.get(field):
                    raise ValueError("Nội dung bảng chấm không khớp kết quả gốc.")
            if row.get("is_impossible") != str(record["is_impossible"]):
                raise ValueError("Nhãn trong bảng chấm đã bị đổi.")
            if record["is_impossible"] and any(score[f] is not None for f in ("answer_correct", "answer_evidence_present")):
                raise ValueError("Nhãn impossible để trống accuracy và answer_evidence_present.")
            counts = [score[f] for f in ("total_claims", "grounded_claims", "correctly_cited_claims")]
            if any(v is not None for v in counts) and not all(v is not None for v in counts):
                raise ValueError("Điền đủ ba số đếm phát biểu hoặc để trống cả ba.")
            if all(v is not None for v in counts) and not 0 <= counts[2] <= counts[1] <= counts[0]:
                raise ValueError("Cần cited <= grounded <= total.")
            if record["status"] == "abstained":
                if any(v not in (None, 0) for v in counts) or score["answer_correct"] not in (None, 0):
                    raise ValueError("Câu từ chối không có phát biểu và không đúng trên nhãn positive.")
            if score["answer_evidence_present"] is not None or (
                record["status"] == "answered" and any(v is not None for v in score.values())
            ):
                if not row.get("reviewer", "").strip() or not row.get("notes", "").strip():
                    raise ValueError("Điểm nội dung cần người chấm và nhận xét.")
            result[key] = score
    if set(result) != set(expected):
        raise ValueError("Bảng chấm thiếu lượt.")
    return result


def summarize(records, reviews=None):
    reviews = reviews or {}
    summaries = []
    for configuration in CONFIGURATIONS:
        rows = [r for r in records if r["configuration"] == configuration]
        if not rows:
            continue
        positive = [r for r in rows if not r["is_impossible"]]
        negative = [r for r in rows if r["is_impossible"]]
        answered = [r for r in rows if r["status"] == "answered"]
        retrieval = [retrieval_score(r["contexts"], r["gold_filename"]) for r in positive]
        evidence_reviews = [reviews.get((r["id"], configuration), {}).get("answer_evidence_present") for r in positive]
        pending_evidence = evidence_reviews.count(None)
        correct = []
        for row in positive:
            value = 0 if row["status"] == "abstained" else reviews.get((row["id"], configuration), {}).get("answer_correct")
            if value is not None:
                correct.append(value)
        claims = [reviews.get((r["id"], configuration), {}) for r in answered]
        graded_claims = [r for r in claims if all(r.get(f) is not None for f in ("total_claims", "grounded_claims", "correctly_cited_claims"))]
        total = sum(r["total_claims"] for r in graded_claims)
        complete_claims = len(graded_claims) == len(answered) and total > 0
        # None được ghi thành ô trống trong CSV, không giả vờ điểm chưa chấm là 0.
        summary = {
            "configuration": configuration, "questions": len(rows),
            "positive_questions": len(positive), "impossible_questions": len(negative),
            "hit_at_5": sum(v[0] for v in retrieval) / len(positive) if positive else None,
            "mrr_at_5": sum(v[1] for v in retrieval) / len(positive) if positive else None,
            "answer_evidence_rate": sum(evidence_reviews) / len(positive) if positive and pending_evidence == 0 else None,
            "pending_evidence_reviews": pending_evidence,
            "answered": len(answered), "abstained": len(rows) - len(answered),
            "label_based_correct_abstention_rate": sum(r["status"] == "abstained" for r in negative) / len(negative) if negative else None,
            "label_based_false_abstention_rate": sum(r["status"] == "abstained" for r in positive) / len(positive) if positive else None,
            "answer_accuracy": sum(correct) / len(positive) if positive and len(correct) == len(positive) else None,
            "pending_answer_reviews": len(positive) - len(correct),
            "grounded_claim_rate": sum(r["grounded_claims"] for r in graded_claims) / total if complete_claims else None,
            "correctly_cited_claim_rate": sum(r["correctly_cited_claims"] for r in graded_claims) / total if complete_claims else None,
            "pending_claim_reviews": len(answered) - len(graded_claims),
            "client_calls_in_completed_records": sum(r["client_calls"] for r in rows),
        }
        for field in ("wall_seconds", "elapsed_excluding_quota_wait_seconds"):
            summary[field + "_p50"] = float(np.percentile([r[field] for r in rows], 50))
            summary[field + "_p95"] = float(np.percentile([r[field] for r in rows], 95))
        summaries.append(summary)
    return summaries
