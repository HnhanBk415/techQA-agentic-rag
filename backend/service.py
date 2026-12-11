"""Real-time RAG demo service wrapping the 4 TechQA retrieval & generation pipelines."""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator

from google.genai.errors import ServerError

from scripts.generation.gemini_generator import (
    ABSTAIN_MESSAGE,
    MODEL_NAME as GEMINI_MODEL,
    generate_answer,
    track_gemini_requests,
)


VALID_MODES = ("dense", "hybrid", "hybrid_rerank", "agentic")
MODE_ALIASES = {
    "dense": "dense",
    "hybrid": "hybrid",
    "hybrid_rerank": "hybrid_rerank",
    "rerank": "hybrid_rerank",
    "agentic": "agentic",
}
SCORE_LABELS = {
    "dense": "Cosine",
    "hybrid": "RRF",
    "hybrid_rerank": "Rerank",
    "agentic": "Rerank",
}
CITATION_GROUP_RE = re.compile(r"\[S(\d+(?:\s*,\s*S?\d+)*)\]")


def normalize_mode(mode: str) -> str:
    key = (mode or "").strip().lower()
    if key not in MODE_ALIASES:
        raise ValueError(f"Chế độ không hợp lệ: {mode!r}. Chọn một trong: {', '.join(VALID_MODES)}.")
    return MODE_ALIASES[key]


def extract_cited_indices(answer: str, max_sources: int) -> set[int]:
    cited: set[int] = set()
    for match in CITATION_GROUP_RE.finditer(answer or ""):
        for token in re.findall(r"\d+", match.group(1)):
            idx = int(token)
            if 1 <= idx <= max_sources:
                cited.add(idx)
    return cited


def format_contexts(
    contexts: list[dict[str, Any]],
    *,
    supporting_sources: list[int] | tuple[int, ...] = (),
    answer: str = "",
) -> list[dict[str, Any]]:
    cited = extract_cited_indices(answer, len(contexts))
    highlighted = set(supporting_sources) | cited
    items: list[dict[str, Any]] = []
    for index, chunk in enumerate(contexts, start=1):
        chunk_id = str(chunk.get("chunk_id", f"chunk_{index}"))
        raw_ids = chunk.get("chunk_ids") or [chunk_id]
        chunk_ids = [str(cid) for cid in raw_ids]
        score = chunk.get("score")
        items.append(
            {
                "index": index,
                "label": f"S{index}",
                "doc_id": str(chunk.get("doc_id", "unknown_document")),
                "chunk_id": chunk_id,
                "chunk_ids": chunk_ids,
                "expanded_count": max(0, len(chunk_ids) - 1),
                "score": float(score) if score is not None else None,
                "text": str(chunk.get("text", "")),
                "supporting": index in highlighted,
            }
        )
    return items


@dataclass
class LoadedResources:
    device: str
    encoder: Any
    bm25: Any
    reranker: Any
    agentic_graph: Any
    retrieve_dense: Callable[[str, Any, int], list[dict[str, Any]]]
    retrieve_hybrid: Callable[..., list[dict[str, Any]]]
    rerank_chunks: Callable[..., list[dict[str, Any]]]
    expand_contexts: Callable[[list[dict[str, Any]], Any], list[dict[str, Any]]]
    generate_answer: Callable[[str, list[dict[str, Any]]], str]
    check_db: Callable[[], int]


def _resolve_device(requested: str) -> str:
    choice = (requested or "auto").strip().lower()
    if choice in ("cuda", "cpu"):
        return choice
    if choice != "auto":
        raise ValueError(f"Device không hợp lệ: {requested!r}. Chọn auto, cuda hoặc cpu.")
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _default_check_db() -> int:
    from scripts.db import connect_db

    with connect_db() as connection:
        row = connection.execute("SELECT COUNT(*) FROM techqa_chunks").fetchone()
    count = int(row[0]) if row else 0
    if count <= 0:
        raise RuntimeError("Bảng techqa_chunks trong PostgreSQL đang trống.")
    return count


def _default_load_resources(
    device: str,
    on_stage: Callable[[str], None] | None = None,
) -> LoadedResources:
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from scripts.retrieval.agentic_rag_graph import build_graph
    from scripts.retrieval.bm25_search import load_bm25
    from scripts.retrieval.dense_search_pgvector import MODEL_NAME, retrieve_pgvector
    from scripts.retrieval.evidence_context import expand_contexts
    from scripts.retrieval.hybrid_retriever import retrieve_hybrid
    from scripts.retrieval.reranker import RERANKER_MODEL, rerank_chunks

    def report(stage: str) -> None:
        if on_stage is not None:
            on_stage(stage)

    resolved = _resolve_device(device)
    report(f"Loading MiniLM encoder ({resolved.upper()})...")
    encoder = SentenceTransformer(MODEL_NAME, device=resolved)
    report("Loading BM25 index...")
    bm25 = load_bm25()
    report(f"Loading CrossEncoder reranker ({resolved.upper()})...")
    reranker = CrossEncoder(RERANKER_MODEL, device=resolved)
    agentic_graph = build_graph(
        device=resolved,
        top_k=5,
        candidate_k=20,
        retrieval_resources=(encoder, bm25, reranker),
    )

    report("Warming up models...")
    warmup_query = "IBM technical support"
    encoder.encode(warmup_query, normalize_embeddings=True)
    reranker.rank(warmup_query, ["Product troubleshooting documentation."], top_k=1)

    return LoadedResources(
        device=resolved,
        encoder=encoder,
        bm25=bm25,
        reranker=reranker,
        agentic_graph=agentic_graph,
        retrieve_dense=lambda q, enc, top_k: retrieve_pgvector(question=q, model=enc, top_k=top_k),
        retrieve_hybrid=retrieve_hybrid,
        rerank_chunks=rerank_chunks,
        expand_contexts=expand_contexts,
        generate_answer=generate_answer,
        check_db=_default_check_db,
    )


def _generate_with_retry(
    gen_fn: Callable[[str, list[dict[str, Any]]], str],
    question: str,
    contexts: list[dict[str, Any]],
) -> str:
    for attempt in range(3):
        try:
            return gen_fn(question, contexts)
        except ServerError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("Không thể sinh câu trả lời sau 3 lần thử.")


class RAGDemoService:
    """Manages shared RAG models and runs live queries with step-level timing."""

    def __init__(
        self,
        device: str = "auto",
        *,
        resources_loader: Callable[[str], LoadedResources] | None = None,
    ) -> None:
        self._requested_device = device
        self._custom_loader = resources_loader
        self._resources: LoadedResources | None = None
        self._loading = False
        self._loading_stage = ""
        self._load_error: str | None = None
        self._load_done = threading.Event()
        self._db_ok = False
        self._db_chunks: int | None = None
        self._db_error: str | None = None
        self._state_lock = threading.Lock()
        self._query_lock = threading.Lock()

    def _set_stage(self, stage: str) -> None:
        with self._state_lock:
            self._loading_stage = stage

    def load(self) -> None:
        with self._state_lock:
            if self._resources is not None or self._loading:
                return
            self._loading = True
            self._loading_stage = "Initializing..."
            self._load_error = None
            self._load_done.clear()
        try:
            if self._custom_loader is not None:
                resources = self._custom_loader(self._requested_device)
            else:
                resources = _default_load_resources(self._requested_device, on_stage=self._set_stage)
            with self._state_lock:
                self._resources = resources
                self._load_error = None
                self._loading_stage = ""
        except Exception as exc:
            with self._state_lock:
                self._load_error = f"{type(exc).__name__}: {exc}"
                self._loading_stage = ""
        finally:
            with self._state_lock:
                self._loading = False
            self._load_done.set()
        self.refresh_db_status()

    def start_background_load(self) -> threading.Thread:
        thread = threading.Thread(target=self.load, name="rag-model-loader", daemon=True)
        thread.start()
        return thread

    def refresh_db_status(self) -> None:
        resources = self._resources
        check_fn = resources.check_db if resources is not None else _default_check_db
        try:
            count = check_fn()
            with self._state_lock:
                self._db_ok = True
                self._db_chunks = count
                self._db_error = None
        except Exception as exc:
            with self._state_lock:
                self._db_ok = False
                self._db_chunks = None
                self._db_error = f"{type(exc).__name__}: {exc}"

    def health(self, *, recheck_db: bool = True) -> dict[str, Any]:
        if recheck_db and self._resources is not None and not self._db_ok:
            self.refresh_db_status()
        with self._state_lock:
            models_ready = self._resources is not None
            device = self._resources.device if self._resources is not None else self._requested_device
            return {
                "ready": models_ready and self._db_ok,
                "models_ready": models_ready,
                "loading": self._loading,
                "loading_stage": self._loading_stage,
                "error": self._load_error,
                "device": device,
                "db_ok": self._db_ok,
                "db_chunks": self._db_chunks,
                "db_error": self._db_error,
                "gemini_model": GEMINI_MODEL,
                "has_api_key": bool(os.getenv("GEMINI_API_KEY")),
            }

    def _require_resources(self) -> LoadedResources:
        if self._loading:
            self._load_done.wait()
        if self._load_error:
            raise RuntimeError(f"Không thể nạp tài nguyên RAG: {self._load_error}")
        if self._resources is None:
            self.load()
        if self._resources is None:
            raise RuntimeError(self._load_error or "Tài nguyên RAG chưa sẵn sàng.")
        return self._resources

    def stream_query(self, mode: str, question: str) -> Iterator[dict[str, Any]]:
        normalized_mode = normalize_mode(mode)
        clean_question = (question or "").strip()
        if not clean_question:
            raise ValueError("Câu hỏi không được để trống.")

        if self._loading and self._resources is None:
            yield {
                "type": "status",
                "message": self._loading_stage or "Đang nạp model embedding & reranker...",
            }
        resources = self._require_resources()

        with self._query_lock:
            started_total = time.perf_counter()
            steps: list[dict[str, Any]] = []

            with track_gemini_requests() as req_metrics:
                if normalized_mode == "agentic":
                    yield from self._stream_agentic(
                        resources, clean_question, steps, started_total, req_metrics
                    )
                else:
                    yield from self._stream_standard(
                        resources, normalized_mode, clean_question, steps, started_total, req_metrics
                    )

    def _stream_standard(
        self,
        resources: LoadedResources,
        mode: str,
        question: str,
        steps: list[dict[str, Any]],
        started_total: float,
        req_metrics: dict[str, Any],
    ) -> Iterator[dict[str, Any]]:
        def emit_started(node: str, title: str) -> dict[str, Any]:
            return {
                "type": "step_started",
                "index": len(steps) + 1,
                "node": node,
                "title": title,
            }

        def finish_step(
            node: str,
            title: str,
            started_at: float,
            *,
            tone: str = "cobalt",
            badge: str | None = None,
        ) -> dict[str, Any]:
            payload = {
                "index": len(steps) + 1,
                "node": node,
                "title": title,
                "duration_s": round(time.perf_counter() - started_at, 2),
                "tone": tone,
                "badge": badge,
                "rewritten_query": None,
            }
            steps.append(payload)
            return {"type": "step_done", **payload}

        # Step 1: Initial retrieval
        if mode == "dense":
            yield emit_started("retrieve_dense", "Dense Search (pgvector)")
            t0 = time.perf_counter()
            raw_contexts = resources.retrieve_dense(question, resources.encoder, 5)
            yield finish_step("retrieve_dense", "Dense Search (pgvector)", t0)
        else:
            yield emit_started("retrieve_hybrid", "Hybrid Search (Dense + BM25)")
            t0 = time.perf_counter()
            candidates = resources.retrieve_hybrid(
                question,
                resources.encoder,
                resources.bm25,
                candidate_k=20,
                top_k=20,
            )
            yield finish_step("retrieve_hybrid", "Hybrid Search (Dense + BM25)", t0)

            if mode == "hybrid_rerank":
                yield emit_started("rerank", "CrossEncoder Rerank")
                t_rerank = time.perf_counter()
                raw_contexts = resources.rerank_chunks(
                    question, candidates, resources.reranker, top_k=5
                )
                yield finish_step("rerank", "CrossEncoder Rerank", t_rerank)
            else:
                raw_contexts = candidates[:5]

        # Next step: Context expansion
        yield emit_started("expand_context", "Expand Context")
        t_exp = time.perf_counter()
        contexts = resources.expand_contexts(raw_contexts, resources.encoder.tokenizer)
        yield finish_step("expand_context", "Expand Context", t_exp)

        # Final step: Generation / Abstention
        yield emit_started("generate", "Generate Answer")
        t_gen = time.perf_counter()
        answer = _generate_with_retry(resources.generate_answer, question, contexts)
        abstained = answer.strip() == ABSTAIN_MESSAGE
        yield finish_step(
            "abstain" if abstained else "generate",
            "Abstain" if abstained else "Generate Answer",
            t_gen,
            tone="warn" if abstained else "ok",
            badge="Insufficient Evidence" if abstained else None,
        )

        total_seconds = round(time.perf_counter() - started_total, 2)
        formatted = format_contexts(contexts, answer=answer)
        yield {
            "type": "complete",
            "mode": mode,
            "question": question,
            "answer": answer,
            "status": "abstained" if abstained else "answered",
            "evidence_reason": "",
            "supporting_sources": [c["index"] for c in formatted if c["supporting"]],
            "retry_count": 0,
            "total_seconds": total_seconds,
            "client_calls": int(req_metrics["client_calls"]),
            "quota_wait_seconds": round(float(req_metrics["quota_wait_seconds"]), 2),
            "score_label": SCORE_LABELS[mode],
            "steps": steps,
            "contexts": formatted,
        }

    def _stream_agentic(
        self,
        resources: LoadedResources,
        question: str,
        steps: list[dict[str, Any]],
        started_total: float,
        req_metrics: dict[str, Any],
    ) -> Iterator[dict[str, Any]]:
        retrieve_count = 0
        retry_count = 0
        contexts: list[dict[str, Any]] = []
        answer = ""
        status = "abstained"
        evidence_reason = ""
        supporting_sources: list[int] = []

        yield {
            "type": "step_started",
            "index": 1,
            "node": "retrieve",
            "title": "Hybrid + Rerank (#1)",
        }
        step_started_at = time.perf_counter()

        for chunk in resources.agentic_graph.stream({"question": question}, stream_mode="updates"):
            if not isinstance(chunk, dict):
                continue
            for node_name, update in chunk.items():
                if not isinstance(update, dict):
                    continue
                if node_name == "initialize":
                    step_started_at = time.perf_counter()
                    continue

                duration_s = round(time.perf_counter() - step_started_at, 2)
                step_index = len(steps) + 1
                next_preview: tuple[str, str] | None = None

                if node_name == "retrieve":
                    retrieve_count += 1
                    contexts = list(update.get("contexts", contexts))
                    retrieve_title = (
                        "Hybrid + Rerank (#1)"
                        if retrieve_count == 1
                        else f"Corrective Hybrid + Rerank (#{retrieve_count})"
                    )
                    step_payload = {
                        "index": step_index,
                        "node": "retrieve",
                        "title": retrieve_title,
                        "duration_s": duration_s,
                        "tone": "cobalt",
                        "badge": None,
                        "sources": [],
                        "rewritten_query": None,
                    }
                    next_preview = (
                        "grade_evidence",
                        "Grade Evidence" if retrieve_count == 1 else "Re-grade Evidence",
                    )

                elif node_name == "grade_evidence":
                    sufficient = bool(update.get("evidence_sufficient", False))
                    evidence_reason = str(update.get("evidence_reason", ""))
                    supporting_sources = [int(i) for i in update.get("supporting_sources", [])]
                    source_labels = [f"S{i}" for i in supporting_sources]
                    if sufficient:
                        badge = "Sufficient"
                        tone = "ok"
                        next_preview = ("generate", "Generate Answer")
                    else:
                        badge = "Insufficient"
                        tone = "warn"
                        if retry_count < 1:
                            next_preview = ("rewrite_query", "Rewrite Query")
                        else:
                            next_preview = ("abstain", "Abstain")
                    step_payload = {
                        "index": step_index,
                        "node": "grade_evidence",
                        "title": "Grade Evidence" if retrieve_count <= 1 else "Re-grade Evidence",
                        "duration_s": duration_s,
                        "tone": tone,
                        "badge": badge,
                        "sources": source_labels if sufficient else [],
                        "rewritten_query": None,
                    }

                elif node_name == "rewrite_query":
                    retry_count = int(update.get("retry_count", retry_count + 1))
                    rewritten = str(update.get("search_query", "")).strip()
                    step_payload = {
                        "index": step_index,
                        "node": "rewrite_query",
                        "title": "Rewrite Query",
                        "duration_s": duration_s,
                        "tone": "cobalt",
                        "badge": None,
                        "sources": [],
                        "rewritten_query": rewritten,
                    }
                    next_preview = (
                        "retrieve",
                        f"Corrective Hybrid + Rerank (#{retrieve_count + 1})",
                    )

                elif node_name == "generate":
                    answer = str(update.get("answer", ""))
                    status = str(update.get("status", "abstained" if answer.strip() == ABSTAIN_MESSAGE else "answered"))
                    if "evidence_reason" in update:
                        evidence_reason = str(update["evidence_reason"])
                    abstained = status == "abstained"
                    step_payload = {
                        "index": step_index,
                        "node": "generate",
                        "title": "Generate Answer",
                        "duration_s": duration_s,
                        "tone": "warn" if abstained else "ok",
                        "badge": "Abstained" if abstained else None,
                        "rewritten_query": None,
                    }
                    if abstained and retry_count < 1:
                        next_preview = ("rewrite_query", "Rewrite Query")

                elif node_name == "abstain":
                    answer = str(update.get("answer", ABSTAIN_MESSAGE))
                    status = "abstained"
                    step_payload = {
                        "index": step_index,
                        "node": "abstain",
                        "title": "Abstain",
                        "duration_s": duration_s,
                        "tone": "warn",
                        "badge": "Insufficient Evidence",
                        "rewritten_query": None,
                    }

                else:
                    step_payload = {
                        "index": step_index,
                        "node": node_name,
                        "title": node_name.replace("_", " ").title(),
                        "duration_s": duration_s,
                        "tone": "cobalt",
                        "badge": None,
                        "rewritten_query": None,
                    }

                steps.append(step_payload)
                yield {"type": "step_done", **step_payload}

                if next_preview is not None:
                    next_node, next_title = next_preview
                    yield {
                        "type": "step_started",
                        "index": len(steps) + 1,
                        "node": next_node,
                        "title": next_title,
                    }
                step_started_at = time.perf_counter()

        total_seconds = round(time.perf_counter() - started_total, 2)
        formatted = format_contexts(
            contexts,
            supporting_sources=supporting_sources if status == "answered" else (),
            answer=answer if status == "answered" else "",
        )
        yield {
            "type": "complete",
            "mode": "agentic",
            "question": question,
            "answer": answer or ABSTAIN_MESSAGE,
            "status": status,
            "evidence_reason": evidence_reason,
            "supporting_sources": supporting_sources,
            "retry_count": retry_count,
            "total_seconds": total_seconds,
            "client_calls": int(req_metrics["client_calls"]),
            "quota_wait_seconds": round(float(req_metrics["quota_wait_seconds"]), 2),
            "score_label": SCORE_LABELS["agentic"],
            "steps": steps,
            "contexts": formatted,
        }

    def run_query(self, mode: str, question: str) -> dict[str, Any]:
        final_payload: dict[str, Any] | None = None
        for event in self.stream_query(mode, question):
            if event.get("type") == "complete":
                final_payload = event
        if final_payload is None:
            raise RuntimeError("Luồng truy vấn không trả về kết quả cuối cùng.")
        return final_payload
