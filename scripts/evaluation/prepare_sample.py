# Bước 1: chọn mẫu phân tầng từ DEV, không gọi Gemini.
import argparse
import json
from pathlib import Path

from evaluation.files import file_hash, load_questions, select_sample, write_json


def main():
    parser = argparse.ArgumentParser(description="Chọn mẫu câu hỏi cho cả bốn cấu hình.")
    parser.add_argument("--size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input", type=Path, default=Path("data/processed/dev_eval.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("evaluation/sample.jsonl"))
    args = parser.parse_args()
    if args.size > 50:
        parser.error("Đợt đánh giá gọn chỉ chọn tối đa 50 câu.")
    manifest = args.output.with_suffix(".manifest.json")
    if args.output.exists() or manifest.exists():
        parser.error("Mẫu đã tồn tại; dùng tên mới nếu muốn chọn mẫu khác.")
    selected = select_sample(load_questions(args.input), args.size, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected), encoding="utf-8")
    write_json(manifest, {"seed": args.seed, "questions": len(selected), "selected_ids": [r["id"] for r in selected],
                         "positive": sum(not r["is_impossible"] for r in selected), "impossible": sum(r["is_impossible"] for r in selected),
                         "source_sha256": file_hash(args.input), "sample_sha256": file_hash(args.output),
                         "method": "Random stratified sample by original labels; no filtering by model output.",
                         "limitation": "DEV has been examined in earlier experiments; this is a development evaluation, not an unseen external test."})
    print(f"Đã chọn {len(selected)} câu tại {args.output}; chưa chạy RAG.")


if __name__ == "__main__":
    main()
