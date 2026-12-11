# Chạy đúng cùng một tập câu hỏi qua 4 cấu hình. Không chứa thuật toán RAG mới.
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from google.genai.errors import ServerError

from evaluation.files import CONFIGURATIONS, file_hash, load_questions, make_review_file, read_jsonl, write_csv, write_json, write_jsonl
from evaluation.metrics import read_reviews, summarize
from scripts.generation.agentic_controller import AGENTIC_POLICY_VERSION
from scripts.generation.gemini_generator import ABSTAIN_MESSAGE, MODEL_NAME as GEMINI_MODEL
from scripts.generation.gemini_generator import generate_answer, track_gemini_requests
from scripts.retrieval.evidence_context import CONTEXT_TOKEN_BUDGET, NEIGHBOR_RADIUS, RESOLUTION_SCAN_RADIUS, SUPPLEMENTS_PER_DOCUMENT


def build_runner(device):
    # Import/nạp model chỉ khi chạy thật; dry-run và chấm offline không cần GPU.
    from sentence_transformers import CrossEncoder, SentenceTransformer
    from scripts.db import connect_db
    from scripts.retrieval.agentic_rag_graph import build_graph
    from scripts.retrieval.bm25_search import load_bm25
    from scripts.retrieval.dense_search_pgvector import MODEL_NAME, retrieve_pgvector
    from scripts.retrieval.evidence_context import expand_contexts
    from scripts.retrieval.hybrid_retriever import retrieve_hybrid
    from scripts.retrieval.reranker import RERANKER_MODEL, rerank_chunks

    encoder = SentenceTransformer(MODEL_NAME, device=device)
    bm25 = load_bm25()
    reranker = CrossEncoder(RERANKER_MODEL, device=device)
    with connect_db() as connection:
        count = connection.execute("SELECT COUNT(*) FROM techqa_chunks").fetchone()[0]
    if not count or count != len(bm25.corpus):
        raise ValueError("PostgreSQL và BM25 cần cùng số chunk lớn hơn 0.")
    agentic = build_graph(device=device, top_k=5, candidate_k=20, retrieval_resources=(encoder, bm25, reranker))
    warmup_query = "IBM technical support"
    encoder.encode(warmup_query, normalize_embeddings=True)
    reranker.rank(warmup_query, ["Product troubleshooting documentation."], top_k=1)

    def run_question(configuration, question):
        if configuration == "agentic":
            return agentic.invoke({"question": question})
        if configuration == "dense":
            contexts = retrieve_pgvector(question, encoder, top_k=5)
        else:
            candidates = retrieve_hybrid(question, encoder, bm25, candidate_k=20, top_k=20)
            contexts = candidates[:5]
            if configuration == "hybrid_rerank":
                contexts = rerank_chunks(question, candidates, reranker, top_k=5)
        contexts = expand_contexts(contexts, encoder.tokenizer)
        # Chỉ retry lỗi dịch vụ 5xx; lỗi quota ngày sẽ được báo và lưu checkpoint.
        for attempt in range(3):
            try:
                answer = generate_answer(question, contexts)
                break
            except ServerError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        return {"answer": answer, "contexts": contexts, "retry_count": 0, "trace": [],
                "status": "abstained" if answer.strip() == ABSTAIN_MESSAGE else "answered"}

    return run_question


def index_fingerprints():
    from scripts.db import connect_db
    from scripts.retrieval.bm25_search import INDEX_DIR

    with connect_db() as connection:
        database_digest = connection.execute('''
            SELECT md5(string_agg(md5(ROW(chunk_id, doc_id, content, embedding)::text),
                                  '' ORDER BY chunk_id COLLATE "C"))
            FROM techqa_chunks
        ''').fetchone()[0]
    if database_digest is None:
        raise ValueError("PostgreSQL chưa có chunk để đánh giá.")
    bm25_files = {path.relative_to(INDEX_DIR).as_posix(): file_hash(path)
                  for path in sorted(INDEX_DIR.rglob("*")) if path.is_file()}
    if not bm25_files:
        raise ValueError("Chưa có BM25 index. Hãy chạy build_bm25_index trước.")
    return {"pgvector_rows_md5": database_digest, "bm25_files_sha256": bm25_files}


def experiment_config(sample_file, device, interval):
    repo = Path(__file__).resolve().parents[1]
    files = list((repo / "evaluation").glob("*.py"))
    files += list((repo / "scripts/evaluation").glob("*.py"))
    files += list((repo / "scripts/retrieval").glob("*.py"))
    files += list((repo / "scripts/generation").glob("*.py"))
    files += [repo / "scripts/db.py", repo / "requirements.txt"]
    # Không đọc .env vào manifest. Chỉ lưu tên model đã được cấu hình.
    hashes = {p.relative_to(repo).as_posix(): file_hash(p) for p in sorted(files)}
    code_hash = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return {"sample_sha256": file_hash(sample_file), "code_sha256": code_hash,
            "configurations": list(CONFIGURATIONS), "gemini_model": GEMINI_MODEL,
            "agentic_policy": AGENTIC_POLICY_VERSION, "device": device,
            "top_k": 5, "candidate_k": 20, "max_corrective_retrievals": 1,
            "context_token_budget": CONTEXT_TOKEN_BUDGET, "neighbor_radius": NEIGHBOR_RADIUS,
            "resolution_scan_radius": RESOLUTION_SCAN_RADIUS,
            "supplements_per_document": SUPPLEMENTS_PER_DOCUMENT,
            "request_interval_seconds": interval,
            "packages": {name: version(name) for name in ("torch", "sentence-transformers", "bm25s", "google-genai", "langgraph")}}


def validate_records(records, questions):
    by_id = {q["id"]: q for q in questions}
    seen = set()
    for row in records:
        key = (row["id"], row["configuration"])
        if key in seen or row["id"] not in by_id or row["configuration"] not in CONFIGURATIONS:
            raise ValueError("Kết quả có lượt trùng hoặc ngoài tập câu hỏi.")
        question = by_id[row["id"]]
        if any(row.get(field) != question.get(field) for field in ("question", "is_impossible", "gold_filename")):
            raise ValueError("Kết quả không khớp câu hỏi/nhãn/tài liệu chuẩn.")
        if row["reference_answer"] != (question.get("answer") or ""):
            raise ValueError("Reference trong kết quả không khớp.")
        if row["status"] not in ("answered", "abstained") or not isinstance(row["answer"], str) or not row["answer"].strip():
            raise ValueError("Kết quả thiếu câu trả lời hoặc trạng thái hợp lệ.")
        if (row["answer"].strip() == ABSTAIN_MESSAGE) != (row["status"] == "abstained"):
            raise ValueError("Trạng thái từ chối không khớp câu trả lời.")
        if len(row["contexts"]) > 5 or type(row["retry_count"]) is not int or row["retry_count"] not in (0, 1):
            raise ValueError("Vượt ngân sách context hoặc retry.")
        if any(not all(isinstance(c.get(f), str) and c[f] for f in ("doc_id", "chunk_id", "text")) for c in row["contexts"]):
            raise ValueError("Context phải có mã tài liệu, mã chunk và nội dung.")
        if row["configuration"] != "agentic" and row["retry_count"] != 0:
            raise ValueError("Ba baseline không được retry truy xuất.")
        times = [row[f] for f in ("wall_seconds", "quota_wait_seconds", "elapsed_excluding_quota_wait_seconds")]
        if any(not math.isfinite(v) or v < 0 for v in times) or abs(times[0] - times[1] - times[2]) > 1e-6:
            raise ValueError("Thời gian xử lý không hợp lệ.")
        if type(row["client_calls"]) is not int or row["client_calls"] < 0:
            raise ValueError("Số lần gọi API không hợp lệ.")
        seen.add(key)
    return seen


def run_batch(sample_file, output_dir, *, resume=False, dry_run=False, device="cuda", interval=5.0, runner_factory=None):
    if device not in ("cuda", "cpu") or not math.isfinite(interval) or interval < 0:
        raise ValueError("Device hoặc khoảng nghỉ API không hợp lệ.")
    questions = load_questions(sample_file)
    if len(questions) > 50:
        raise ValueError("Bộ chạy gọn giới hạn 50 câu; chọn mẫu trước khi chạy.")
    config = experiment_config(sample_file, device, interval)
    folder = Path(output_dir)
    records = []
    if resume:
        old = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        if old["config"] != config:
            raise ValueError("Code/model/cấu hình hoặc tập câu hỏi đã đổi; không được resume lẫn phiên bản.")
        if old["status"] == "completed":
            raise ValueError("Đợt này đã hoàn thành; không cần chạy lại.")
        records = read_jsonl(folder / "responses.jsonl")
    seen = validate_records(records, questions)
    # Luân phiên thứ tự cấu hình theo câu để giảm ảnh hưởng vị trí chạy.
    plan = []
    for index, question in enumerate(questions):
        shift = index % 4
        for configuration in CONFIGURATIONS[shift:] + CONFIGURATIONS[:shift]:
            if (question["id"], configuration) not in seen:
                plan.append((question, configuration))
    metadata = {"status": "dry_run" if dry_run else "running", "config": config,
                "selected_ids": [q["id"] for q in questions], "planned_records": len(questions) * 4,
                "completed_records": len(records), "remaining_records": len(plan),
                "original_positive_questions": sum(not q["is_impossible"] for q in questions),
                "original_impossible_questions": sum(q["is_impossible"] for q in questions),
                "started_at_utc": datetime.now(timezone.utc).isoformat()}
    if dry_run:
        return metadata
    if runner_factory is None:
        fingerprints = index_fingerprints()
        if resume and old.get("index_fingerprints") != fingerprints:
            raise ValueError("PostgreSQL hoặc BM25 index đã đổi. Hãy bắt đầu đợt đánh giá mới.")
        metadata["index_fingerprints"] = fingerprints
    if not resume:
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "responses.jsonl").touch()
    write_json(folder / "run.json", metadata)
    previous_interval = os.environ.get("GEMINI_REQUEST_INTERVAL")
    active = None
    usage = None
    started = None
    try:
        os.environ["GEMINI_REQUEST_INTERVAL"] = str(interval)
        runner = (runner_factory or build_runner)(device) if plan else None
        for question, configuration in plan:
            active = {"id": question["id"], "configuration": configuration}
            started = time.perf_counter()
            with track_gemini_requests() as usage:
                result = runner(configuration, question["question"])
            wall = time.perf_counter() - started
            row = {**active, "question": question["question"], "is_impossible": question["is_impossible"],
                   "gold_filename": question.get("gold_filename"), "reference_answer": question.get("answer") or "",
                   "answer": result["answer"], "status": result["status"], "contexts": result["contexts"],
                   "retry_count": result["retry_count"], "trace": result.get("trace", []),
                   "wall_seconds": wall, **usage,
                   "elapsed_excluding_quota_wait_seconds": max(0.0, wall - usage["quota_wait_seconds"])}
            validate_records([row], [question])
            records.append(row)
            write_jsonl(folder / "responses.jsonl", records)
            metadata.update(completed_records=len(records), remaining_records=len(questions) * 4 - len(records))
            write_json(folder / "run.json", metadata)
            print(f"{len(records)}/{metadata['planned_records']} | {question['id']} | {configuration} | {row['status']}", flush=True)
        active = usage = started = None
        review_path = folder / "manual_review.csv"
        if not review_path.exists():
            make_review_file(records, review_path)
        write_csv(folder / "summary.csv", summarize(records, read_reviews(review_path, records)))
        metadata["status"] = "completed"
        metadata["responses_sha256"] = file_hash(folder / "responses.jsonl")
        return metadata
    except (Exception, KeyboardInterrupt) as error:
        metadata.update(status="failed", error_type=type(error).__name__, error_code=getattr(error, "code", None), failed_pair=active)
        error_record = {"at_utc": datetime.now(timezone.utc).isoformat(), "pair": active,
                        "error_type": type(error).__name__, "error_code": getattr(error, "code", None),
                        "client_calls": usage["client_calls"] if usage else 0,
                        "quota_wait_seconds": usage["quota_wait_seconds"] if usage else 0,
                        "failed_wall_seconds": time.perf_counter() - started if started is not None else 0}
        with (folder / "errors.jsonl").open("a", encoding="utf-8") as errors:
            errors.write(json.dumps(error_record, ensure_ascii=False) + "\n")
        # Lỗi API không được biến thành câu trả lời sai hoặc abstention.
        raise
    finally:
        metadata["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(folder / "run.json", metadata)
        if previous_interval is None:
            os.environ.pop("GEMINI_REQUEST_INTERVAL", None)
        else:
            os.environ["GEMINI_REQUEST_INTERVAL"] = previous_interval
