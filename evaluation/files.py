# Các hàm đọc/ghi dùng chung. File này không nạp model và không gọi Gemini.
import csv
import hashlib
import json
import random
from contextlib import contextmanager
from pathlib import Path

CONFIGURATIONS = ("dense", "hybrid", "hybrid_rerank", "agentic")
REVIEW_FIELDS = ("id", "configuration", "is_impossible", "question", "reference_answer",
                 "answer", "status", "answer_correct", "answer_evidence_present", "total_claims", "grounded_claims",
                 "correctly_cited_claims", "reviewer", "notes")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


@contextmanager
def atomic_output(path, *, encoding="utf-8", newline=None):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding=encoding, newline=newline) as file:
            yield file
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_output(path) as file:
        json.dump(value, file, ensure_ascii=False, indent=2)


def write_jsonl(path, rows):
    with atomic_output(path, newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path, rows):
    if rows:
        with atomic_output(path, encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_questions(path):
    # Reference/gold chỉ phục vụ chấm; runner chỉ gửi question vào RAG.
    rows = read_jsonl(path)
    seen = set()
    for row in rows:
        if not isinstance(row.get("id"), str) or not row["id"].strip() or row["id"] in seen:
            raise ValueError("Mã câu hỏi rỗng hoặc trùng.")
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError("Câu hỏi phải có nội dung.")
        if type(row.get("is_impossible")) is not bool:
            raise ValueError("is_impossible phải là boolean.")
        if not row["is_impossible"] and (not row.get("gold_filename") or not str(row.get("answer") or "").strip()):
            raise ValueError("Câu có đáp án cần reference và gold_filename.")
        seen.add(row["id"])
    if not rows:
        raise ValueError("Tập câu hỏi rỗng.")
    return rows


def select_sample(rows, size=30, seed=42):
    if type(size) is not int or size < 2 or size % 2:
        raise ValueError("Số câu phải là số chẵn, ít nhất 2.")
    rng = random.Random(seed)
    selected = []
    for label in (False, True):
        group = [row for row in rows if row["is_impossible"] == label]
        if len(group) < size // 2:
            raise ValueError("Không đủ câu cho hai nhóm nhãn.")
        selected.extend(rng.sample(group, size // 2))
    rng.shuffle(selected)
    return selected


def make_review_file(records, path):
    # Chỉ tạo bảng chấm sau khi chạy đủ. Không ghi đè điểm người chấm đã nhập.
    if Path(path).exists():
        raise FileExistsError(path)
    rows = []
    for record in records:
        row = {name: record.get(name, "") for name in REVIEW_FIELDS}
        if record["status"] == "abstained":
            row.update(answer_correct="" if record["is_impossible"] else 0,
                       total_claims=0, grounded_claims=0, correctly_cited_claims=0,
                       reviewer="automatic_abstention")
        rows.append(row)
    write_csv(path, rows)
