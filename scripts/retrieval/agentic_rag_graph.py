# Mục đích: Hybrid + Reranker có kiểm tra bằng chứng bằng LangGraph.
# Mỗi câu hỏi được truy xuất một lượt đầu và tối đa một lượt bổ sung.
import argparse
from typing import TypedDict

from google.genai.errors import ServerError
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy
from sentence_transformers import CrossEncoder, SentenceTransformer

from scripts.generation.agentic_controller import grade_evidence, rewrite_query
from scripts.generation.gemini_generator import ABSTAIN_MESSAGE, generate_answer
from scripts.retrieval.bm25_search import load_bm25
from scripts.retrieval.dense_search_pgvector import MODEL_NAME
from scripts.retrieval.evidence_context import expand_contexts
from scripts.retrieval.hybrid_retriever import retrieve_hybrid
from scripts.retrieval.reranker import RERANKER_MODEL, rerank_chunks


CANDIDATE_K = 20
TOP_K = 5
MAX_RETRIES = 1


class AgenticRAGState(TypedDict, total=False):
    question: str
    search_query: str
    candidates: list[dict]
    contexts: list[dict]
    retry_count: int
    evidence_sufficient: bool
    evidence_reason: str
    supporting_sources: list[int]
    answer: str
    status: str
    trace: list[dict]


def build_graph(device="cuda", *, top_k=TOP_K, candidate_k=CANDIDATE_K, retrieval_resources=None):
    """Nạp tài nguyên một lần và tạo graph dùng lại được cho nhiều câu hỏi."""
    if top_k <= 0 or candidate_k < top_k:
        raise ValueError("Cần candidate_k >= top_k > 0.")
    if retrieval_resources is None:
        retrieval_resources = (
            SentenceTransformer(MODEL_NAME, device=device),
            load_bm25(),
            CrossEncoder(RERANKER_MODEL, device=device),
        )
    dense_model, bm25_index, reranker = retrieval_resources

    def initialize_node(state):
        # Mỗi lần invoke bắt đầu một câu hỏi độc lập, bộ đếm trở về 0.
        question = state["question"].strip()
        if not question:
            raise ValueError("Câu hỏi không được để trống.")
        return {
            "question": question,
            "search_query": question,
            "candidates": [],
            "contexts": [],
            "retry_count": 0,
            "evidence_sufficient": False,
            "evidence_reason": "",
            "supporting_sources": [],
            "answer": "",
            "status": "running",
            "trace": [],
        }

    def retrieve_node(state):
        # Lấy tối đa 20 mỗi nhánh, sau đó giữ 20 ứng viên theo RRF.
        new_candidates = retrieve_hybrid(
            state["search_query"], dense_model, bm25_index,
            candidate_k=candidate_k, top_k=candidate_k,
        )

        # Giữ ứng viên lượt trước. Cùng chunk_id chỉ có một bản trong pool.
        # Pool có tối đa 40 đoạn sau hai lượt tìm.
        pool = {chunk["chunk_id"]: chunk for chunk in state["candidates"]}
        for rank, chunk in enumerate(new_candidates, start=1):
            pool.setdefault(chunk["chunk_id"], {
                **chunk,
                "retrieval_round": state["retry_count"] + 1,
                "retrieval_rank": rank,
                "retrieval_query": state["search_query"],
            })
        candidates = list(pool.values())

        # Lượt đầu chấm theo câu hỏi gốc; lượt bổ sung kết hợp điểm cao nhất giữa câu hỏi gốc và truy vấn viết lại.
        if state["retry_count"] == 0 or state["search_query"] == state["question"]:
            contexts = rerank_chunks(state["question"], candidates, reranker, top_k=top_k)
        else:
            orig_ranked = rerank_chunks(state["question"], candidates, reranker, top_k=len(candidates))
            rewrite_ranked = rerank_chunks(state["search_query"], candidates, reranker, top_k=len(candidates))
            rewrite_scores = {chunk["chunk_id"]: chunk["score"] for chunk in rewrite_ranked}
            merged = []
            for chunk in orig_ranked:
                rewrite_score = rewrite_scores.get(chunk["chunk_id"], chunk["score"])
                merged.append({
                    **chunk,
                    "original_rerank_score": chunk["score"],
                    "rewrite_rerank_score": rewrite_score,
                    "score": max(chunk["score"], rewrite_score),
                })
            merged.sort(key=lambda chunk: (-chunk["score"], chunk["rrf_rank"]))
            contexts = merged[:top_k]
        for chunk in contexts:
            # Sau khi gộp hai lượt, vị trí trong pool không phải thứ hạng RRF.
            # retrieval_rank ở trên giữ thứ hạng RRF của lượt tìm ra đoạn đó.
            chunk["candidate_position"] = chunk.pop("rrf_rank")
        contexts = expand_contexts(contexts, dense_model.tokenizer)

        event = {
            "node": "retrieve",
            "query": state["search_query"],
            "retry_count": state["retry_count"],
            "new_candidate_ids": [c["chunk_id"] for c in new_candidates],
            "candidate_ids": [c["chunk_id"] for c in candidates],
            "context_ids": [c["chunk_id"] for c in contexts],
            "evidence_chunk_ids": [chunk_id for c in contexts for chunk_id in c["chunk_ids"]],
        }
        return {
            "candidates": candidates,
            "contexts": contexts,
            "trace": state["trace"] + [event],
        }

    def grade_node(state):
        assessment = grade_evidence(state["question"], state["contexts"])
        event = {
            "node": "grade_evidence",
            "retry_count": state["retry_count"],
            "sufficient": assessment.sufficient,
            "reason": assessment.reason,
            "supporting_sources": assessment.supporting_sources,
        }
        return {
            "evidence_sufficient": assessment.sufficient,
            "evidence_reason": assessment.reason,
            "supporting_sources": assessment.supporting_sources,
            "trace": state["trace"] + [event],
        }

    def route_after_grade(state):
        # Cạnh điều kiện quyết định trả lời, tìm bổ sung hoặc từ chối.
        if state["evidence_sufficient"]:
            return "generate"
        if state["retry_count"] < MAX_RETRIES:
            return "rewrite_query"
        return "abstain"

    def rewrite_node(state):
        query = rewrite_query(
            state["question"], state["search_query"], state["evidence_reason"]
        )
        # Tăng bộ đếm trước khi quay lại retrieve để không tìm bổ sung lần hai.
        retry_count = state["retry_count"] + 1
        event = {"node": "rewrite_query", "query": query, "retry_count": retry_count}
        return {
            "search_query": query,
            "retry_count": retry_count,
            "trace": state["trace"] + [event],
        }

    def generate_node(state):
        answer = generate_answer(state["question"], state["contexts"])
        # Generator vẫn có thể từ chối dù grader cho rằng đã đủ bằng chứng.
        status = "abstained" if answer.strip() == ABSTAIN_MESSAGE else "answered"
        return {
            "answer": answer,
            "status": status,
            "evidence_reason": (
                "Bước sinh trả lời chưa xác nhận đủ nguồn. Tìm đoạn giải thích hoặc cách xử lý đúng sản phẩm, phiên bản và lỗi."
                if status == "abstained" else state["evidence_reason"]
            ),
            "trace": state["trace"] + [{"node": "generate", "status": status}],
        }

    def route_after_generate(state):
        if state["status"] == "abstained" and state["retry_count"] < MAX_RETRIES:
            return "rewrite_query"
        return "finish"

    def abstain_node(state):
        return {
            "answer": ABSTAIN_MESSAGE,
            "status": "abstained",
            "trace": state["trace"] + [{
                "node": "abstain", "reason": state["evidence_reason"],
            }],
        }

    builder = StateGraph(AgenticRAGState)
    # Retry lỗi dịch vụ Gemini tại đúng node, không tăng số lượt truy xuất bổ sung.
    api_retry = RetryPolicy(
        max_attempts=3, initial_interval=1, max_interval=5, retry_on=(ServerError,),
    )
    builder.add_node("initialize", initialize_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade_evidence", grade_node, retry_policy=api_retry)
    builder.add_node("rewrite_query", rewrite_node, retry_policy=api_retry)
    builder.add_node("generate", generate_node, retry_policy=api_retry)
    builder.add_node("abstain", abstain_node)
    builder.add_edge(START, "initialize")
    builder.add_edge("initialize", "retrieve")
    builder.add_edge("retrieve", "grade_evidence")
    builder.add_conditional_edges("grade_evidence", route_after_grade, {
        "generate": "generate", "rewrite_query": "rewrite_query", "abstain": "abstain",
    })
    builder.add_edge("rewrite_query", "retrieve")
    builder.add_conditional_edges("generate", route_after_generate, {"rewrite_query": "rewrite_query", "finish": END})
    builder.add_edge("abstain", END)
    return builder.compile()


def main():
    parser = argparse.ArgumentParser(description="Agentic RAG với tối đa một lượt tìm bổ sung.")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--question", help="Câu hỏi, hoặc nhập trực tiếp nếu bỏ trống.")
    args = parser.parse_args()
    question = args.question
    if question is None:
        question = input("Nhập câu hỏi: ")
    if not question.strip():
        parser.error("Câu hỏi không được để trống.")

    graph = build_graph(device=args.device)
    result = None
    # stream_mode='values' trả state sau từng node, thuận tiện quan sát luồng.
    for state in graph.stream({"question": question}, stream_mode="values"):
        result = state
        trace = state.get("trace", [])
        if not trace:
            continue
        event = trace[-1]
        print(f"\n[Graph] {event['node']}", flush=True)
        if event["node"] == "retrieve":
            print("Truy vấn:", event["query"])
            print("Số lượt tìm bổ sung:", event["retry_count"])
            print("Số ứng viên đã gộp:", len(event["candidate_ids"]))
        elif event["node"] == "grade_evidence":
            print("Đủ bằng chứng:", event["sufficient"])
            print("Lý do:", event["reason"])
        elif event["node"] == "rewrite_query":
            print("Truy vấn viết lại:", event["query"])

    print("\nCâu trả lời:")
    print(result["answer"])
    print("\nTrạng thái:", result["status"])
    print("Số lượt tìm bổ sung:", result["retry_count"])
    print("\nCác đoạn bằng chứng cuối cùng:")
    for rank, chunk in enumerate(result["contexts"], start=1):
        print(
            f"[S{rank}] {chunk['doc_id']} | {chunk['chunk_id']} | "
            f"Reranker: {chunk['score']:.5f}"
        )


if __name__ == "__main__":
    main()
