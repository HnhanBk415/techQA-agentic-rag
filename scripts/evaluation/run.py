# Bước 2: chạy mẫu qua bốn cấu hình, lưu từng lượt và resume tại cùng thư mục.
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from evaluation.runner import run_batch


def main():
    parser = argparse.ArgumentParser(description="Chạy hỏi đáp thật; --dry-run chỉ kiểm tra kế hoạch.")
    parser.add_argument("--sample", type=Path, default=Path("evaluation/sample.jsonl"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path, help="Thư mục đợt lỗi; chỉ chạy các cặp còn thiếu tại đó.")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.resume and args.output:
        parser.error("Dùng --output cho đợt mới hoặc --resume cho đợt cũ.")
    folder = args.resume or args.output or Path("results/evaluation") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    try:
        metadata = run_batch(args.sample, folder, resume=bool(args.resume), dry_run=args.dry_run, device=args.device, interval=args.interval)
    except Exception as error:
        raise SystemExit(f"Dừng do {type(error).__name__}: {error}\nThư mục kết quả: {folder}\nNếu đã có run.json, dùng --resume để tiếp tục.") from None
    visible = {name: metadata[name] for name in ("status", "planned_records", "completed_records", "remaining_records", "original_positive_questions", "original_impossible_questions")}
    visible.update(device=metadata["config"]["device"], gemini_model=metadata["config"]["gemini_model"])
    print(json.dumps(visible, ensure_ascii=False, indent=2))
    if not args.dry_run:
        print("Đã lưu tại:", folder)


if __name__ == "__main__":
    main()
