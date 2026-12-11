# Bước 3: đọc kết quả + điểm đã chấm, không dùng GPU hay API.
import argparse
import json
from pathlib import Path

from evaluation.files import CONFIGURATIONS, file_hash, read_jsonl, write_csv
from evaluation.metrics import read_reviews, summarize


def main():
    parser = argparse.ArgumentParser(description="Tổng hợp retrieval, QA và độ trễ từ file đã lưu.")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    metadata = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))
    records = read_jsonl(args.run_dir / "responses.jsonl")
    expected = {(qid, c) for qid in metadata["selected_ids"] for c in CONFIGURATIONS}
    actual = {(r["id"], r["configuration"]) for r in records}
    if metadata["status"] != "completed" or len(records) != len(expected) or actual != expected:
        parser.error("Chỉ tổng hợp sau khi đủ mọi câu và bốn cấu hình, không có lượt trùng.")
    if file_hash(args.run_dir / "responses.jsonl") != metadata.get("responses_sha256"):
        parser.error("File phản hồi gốc đã thay đổi sau khi chạy; không tổng hợp điểm.")
    summary = summarize(records, read_reviews(args.run_dir / "manual_review.csv", records))
    write_csv(args.run_dir / "summary.csv", summary)
    for row in summary:
        accuracy = "chưa chấm đủ" if row["answer_accuracy"] is None else f"{row['answer_accuracy']:.3f}"
        hit = "không có câu positive" if row["hit_at_5"] is None else f"{row['hit_at_5']:.3f}"
        mrr = "không có câu positive" if row["mrr_at_5"] is None else f"{row['mrr_at_5']:.3f}"
        evidence = row["answer_evidence_rate"]
        coverage = f"{evidence:.3f}" if evidence is not None else f"chờ chấm {row['pending_evidence_reviews']} câu"
        print(f"{row['configuration']}: Hit@5={hit} | MRR@5={mrr} | accuracy={accuracy} | "
              f"có lời giải trong context={coverage} | còn {row['pending_claim_reviews']} đầu ra chờ chấm phát biểu")
    print("Đã lưu đầy đủ chỉ số tại:", args.run_dir / "summary.csv")


if __name__ == "__main__":
    main()
