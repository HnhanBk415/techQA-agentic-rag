# TechQA Agentic RAG

Dự án xây dựng và khảo sát các phương pháp Retrieval-Augmented Generation (RAG) trên bộ dữ liệu **NVIDIA TechQA-RAG-Eval**. Mục tiêu là so sánh khả năng tìm tài liệu, tạo câu trả lời có căn cứ và xử lý câu hỏi không có đủ evidence.

## Mục tiêu

Dự án hướng tới so sánh các cấu hình:

1. **Dense RAG** — truy xuất bằng embedding và cosine similarity.
2. **Hybrid RAG** — Kết hợp kết quả Dense và BM25 bằng Reciprocal Rank Fusion (RRF).
3. **Hybrid RAG + Reranker** — Dùng CrossEncoder xếp lại tối đa 20 ứng viên sau RRF, rồi chọn tối đa 5 đoạn
4. **Agentic RAG** — dùng LangGraph để đánh giá evidence và cho phép tối đa một lần truy xuất hiệu chỉnh.

Các hệ thống sẽ được đánh giá trên cùng tập câu hỏi, cùng model tạo câu trả lời và cùng ngân sách context. Các tiêu chí dự kiến gồm tìm đúng tài liệu, câu trả lời có căn cứ, citation, abstention và độ trễ.

## Tổng quan dự án

![Sơ đồ tổng quan TechQA Agentic RAG](./overview_pipeline.drawio.svg)

## Cài đặt

Các lệnh sau chạy từ thư mục gốc của repository, trong CMD trên Windows:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Cấu hình môi trường

Nếu chưa có .env, tạo từ file mẫu.

```cmd
copy .env.example .env
```

Cấu hình mẫu trong `.env` có dạng sau.

```dotenv
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
PGPASSWORD=your_password
DATABASE_URL=postgresql://techqa:your_password@127.0.0.1:5433/techqa_rag
```

## Chuẩn bị dữ liệu và tạo chỉ mục

Tải `corpus.zip` vào `data/raw/`. Script đọc trực tiếp file ZIP.

```cmd
if not exist data\raw mkdir data\raw
curl.exe -fL "https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval/resolve/0b5bbc84b7f07d6d09d063130e90b716d8d4a32a/corpus.zip" -o data\raw\corpus.zip
```

Chạy theo thứ tự sau. prepare_eval.py tạo tập DEV để prepare_corpus.py kiểm tra kho tài liệu có chứa các tài liệu tham chiếu cần thiết. Dense và BM25 cùng sử dụng các đoạn văn từ chunks.jsonl.

```cmd
python scripts\data\prepare_eval.py
python scripts\data\prepare_corpus.py
python scripts\data\prepare_chunks.py
python -m scripts.indexing.build_dense_index
python -m scripts.indexing.build_bm25_index
```

Kho truy xuất có **28.481 tài liệu**, được chia thành **186.474 đoạn**. Tập **291 câu hỏi DEV** được giữ riêng để đánh giá.

## Khởi động PostgreSQL và nạp embedding

```cmd
docker compose up -d
docker compose exec -T postgres pg_isready -U techqa -d techqa_rag
```

Khi PostgreSQL báo `accepting connections`, tạo bảng và nạp embedding.

```cmd
docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U techqa -d techqa_rag < sql\init.sql
python -m scripts.indexing.sync_pgvector
```

Docker volume giữ lại dữ liệu PostgreSQL khi container dừng. Nếu đã tạo các chỉ mục và nạp embedding, lần sau chỉ cần khởi động PostgreSQL nếu container đang dừng rồi chạy lệnh hỏi đáp.

## Chạy hỏi đáp

Chọn một trong bốn lệnh sau.

```cmd
:: Dense RAG
python -m scripts.retrieval.dense_rag_graph

:: Hybrid RAG
python -m scripts.retrieval.hybrid_rag_graph

:: Hybrid RAG + Reranker
python -m scripts.retrieval.hybrid_rag_graph --rerank

:: Agentic RAG
python -m scripts.retrieval.agentic_rag_graph
```

Khi chương trình hiện `Nhập câu hỏi:`, thử câu sau.

```text
In Netcool/Impact IPL, what happens when Exit() is called inside a User Defined Function?
```

## Agentic RAG bằng LangGraph

Luồng Agentic dùng Hybrid + Reranker để chọn tối đa 5 nguồn bằng chứng. Gemini kiểm tra liệu các nguồn có đủ để trả lời câu hỏi gốc hay chưa. Nếu grader hoặc generator từ chối, Agentic có thể viết lại truy vấn và tìm bổ sung một lần.

```text
START → initialize → retrieve → grade_evidence
                                 ├─ đủ → generate → END hoặc rewrite_query nếu từ chối ở lượt đầu
                                 ├─ thiếu, chưa tìm bổ sung → rewrite_query → retrieve
                                 └─ thiếu, đã tìm bổ sung → abstain → END
```

- Mỗi lượt tìm lấy tối đa 20 ứng viên sau RRF từ hai nhánh Dense và BM25.
- Lượt bổ sung gộp ứng viên hai lượt theo `chunk_id`, tối đa 40 đoạn, rồi rerank theo câu hỏi gốc để chọn tối đa 5 đoạn gốc.
- Cả bốn luồng có thể bổ sung tối đa hai đoạn cho mỗi tài liệu từ vùng lân cận cách đoạn gốc tối đa 3 chunk, đồng thời quét mở rộng tới 12 chunk để tìm mục Answer, Resolution hoặc Workaround rồi đến đoạn có bước thực hiện. Ngân sách chung là 1.800 token văn bản bằng tokenizer MiniLM. Mỗi nhãn trích dẫn lưu các `chunk_ids` đi kèm.
- Câu hỏi gốc luôn dùng để kiểm tra bằng chứng và sinh câu trả lời. Truy vấn viết lại phục vụ tìm kiếm.
- Grader và query rewriter dùng `GEMINI_API_KEY` và `GEMINI_MODEL` trong `.env`. Phản hồi JSON được kiểm tra bằng Pydantic. Lỗi mạng, lỗi API hoặc JSON không hợp lệ được báo thành lỗi chạy.
- Grader và generator dùng chung tiêu chí về mục đích câu hỏi và phạm vi sản phẩm, phiên bản, mã lỗi. Khi grader xác nhận đủ, nó đưa danh sách nhãn nguồn để generator kiểm tra trước. Khi hệ thống kết thúc ở trạng thái `abstained`, `answer` là `INSUFFICIENT_EVIDENCE`.
- `trace` trong state ghi truy vấn, các mã đoạn, kết quả grader và đường đi của graph để phục vụ đánh giá.

Cài các thư viện và chạy từ thư mục gốc repo sau khi PostgreSQL và BM25 index đã sẵn sàng.

```cmd
python -m pip install -r requirements.txt
python -m scripts.retrieval.agentic_rag_graph
```

Mặc định embedding và reranker chạy CUDA. Có thể chỉ định câu hỏi bằng tham số và chọn CPU khi cần.

```cmd
python -m scripts.retrieval.agentic_rag_graph --question "In Netcool/Impact IPL, what happens when Exit() is called inside a User Defined Function?"
python -m scripts.retrieval.agentic_rag_graph --device cpu
```

Khi đánh giá nhiều câu hỏi, tạo graph một lần và gọi `graph.invoke({"question": question})` cho từng câu. Mỗi lần gọi khởi tạo lại bộ đếm và trace.

Kiểm tra các nhánh graph bằng dữ liệu giả lập, gồm giới hạn tìm bổ sung, gộp ứng viên và xử lý lỗi API.

```cmd
python -m unittest discover -s tests -p test_agentic_rag.py -v
```

## Evaluation

Bộ đánh giá chạy cùng một mẫu câu hỏi qua bốn cấu hình, rồi tổng hợp chỉ số truy xuất và điểm chất lượng câu trả lời.

### 1. Chọn tập câu hỏi

Repo đã có sẵn mẫu mặc định `evaluation/sample.jsonl` (30 câu) và bộ mẫu đánh giá cuối cùng `evaluation/sample100.jsonl` (100 câu gồm 50 `original-positive` và 50 `original-impossible`). Chạy lệnh bên dưới nếu cần tạo mẫu mới khi file chưa tồn tại.

```cmd
python -m scripts.evaluation.prepare_sample --size 30 --seed 42
```

Tạo `evaluation/sample.jsonl` và `evaluation/sample.manifest.json`, gồm 15 câu original-positive và 15 câu original-impossible từ DEV. Câu hỏi, đáp án và nhãn gốc giữ nguyên; chọn ngẫu nhiên theo seed, không lọc theo kết quả mô hình. Mẫu đã tạo không bị ghi đè. Có thể chọn 50 câu bằng `--size 50 --output evaluation/sample50.jsonl`.

Đây là đánh giá phát triển trên DEV đã được khảo sát trước đây, không phải test ngoài hoàn toàn chưa thấy. Với 30 câu, các metric retrieval/accuracy theo nhãn positive chỉ có mẫu số 15.

### 2. Chạy bốn cấu hình

Kiểm tra kế hoạch trước, không nạp model hoặc gọi Gemini:

```cmd
python -m scripts.evaluation.run --dry-run
```

Khi đã sẵn sàng quota, PostgreSQL và BM25 index, chạy thật (mẫu 100 câu cuối cùng hoặc mẫu 30 câu mặc định):

```cmd
:: Chạy đầy đủ bộ mẫu 100 câu (400 lượt)
python -m scripts.evaluation.run --sample evaluation/sample100.jsonl --output results/evaluation/qa100_context_v4

:: Hoặc chạy nhanh với mẫu mặc định 30 câu (120 lượt)
python -m scripts.evaluation.run
```

Mặc định CUDA, Top 5, 20 ứng viên mỗi nhánh và khoảng cách gọi Gemini tối thiểu 5 giây. Bộ 100 câu × 4 cấu hình tạo 400 lượt hỏi đáp (mẫu mặc định 30 câu tạo 120 lượt); số request API có thể lớn hơn vì Agentic có grader, rewrite và generator. Chỉ câu hỏi được truyền vào RAG; reference và gold_filename chỉ dùng để chấm.

Mỗi đợt tạo một thư mục riêng trong `results/evaluation/`. Khi bỏ `--output`, runner dùng tên theo thời gian.

- `run.json`: cấu hình, hash code/tập câu hỏi, fingerprint pgvector và BM25, cùng tiến độ.
- `responses.jsonl`: câu trả lời, context thực sự được cấp, trace và thời gian từng lượt.
- `manual_review.csv`: bảng chấm tạo sau khi chạy đủ.
- `summary.csv`: bảng so sánh bốn cấu hình.
- `errors.jsonl`: chỉ xuất hiện nếu có lượt lỗi.

Nếu lỗi mạng/API hoặc hết quota, các lượt thành công vẫn được giữ. Tiếp tục tại chính thư mục đó, chỉ chạy những cặp ID/cấu hình còn thiếu:

```cmd
python -m scripts.evaluation.run --resume results/evaluation/THU_MUC_BI_LOI
```

Chạy một tiến trình cho mỗi thư mục kết quả và giữ nguyên các index trong suốt đợt. Runner ghi checkpoint và bảng chấm vào file tạm rồi thay file đích. Khi resume, code, model, cấu hình, tập câu hỏi và fingerprint của hai index phải khớp đợt gốc. Đợt đã hoàn thành không được ghi đè. Lỗi dịch vụ không được tính thành đáp án sai hoặc abstention.

### 3. Chấm nội dung rồi tổng hợp

Trong `manual_review.csv`, đọc câu hỏi/reference/câu trả lời và đối chiếu các context tương ứng trong `responses.jsonl`:

- `answer_correct`: 0/1 trên câu original-positive. Từ chối câu positive tự nhận 0.
- `answer_evidence_present`: 0/1 trên câu original-positive. Điền 1 nếu các đoạn thực sự cấp cho model hỗ trợ đủ ý chính của lời giải, kể cả khi model từ chối. Khi chưa chấm đủ, `summary.csv` ghi số câu đang chờ và để trống `answer_evidence_rate`.
- `total_claims`: số phát biểu thực tế; không đếm lời dẫn và nhãn nguồn.
- `grounded_claims`: phát biểu có ít nhất một context đã cấp hỗ trợ.
- `correctly_cited_claims`: phát biểu trích ít nhất một nguồn thực sự hỗ trợ.
- `reviewer`, `notes`: ghi người chấm và lý do. Nếu do trợ lý chấm, ghi rõ assistant_review và xem là sơ bộ, không phải thẩm định người chấm độc lập.

Giữ nguyên các cột câu hỏi, câu trả lời và nhãn. Chỉ nhập điểm và nhận xét. Cần 0 <= cited <= grounded <= total. Với câu impossible, chấm grounding và citation nếu hệ thống trả lời. Để trống `answer_correct` và `answer_evidence_present`. Đánh dấu trường hợp nhãn hoặc tham chiếu có vấn đề trong `notes`.

```cmd
python -m scripts.evaluation.summarize results/evaluation/THU_MUC_DA_XONG
```

Hit@5 và MRR@5 được tính tự động từ tên tài liệu chuẩn trong các context đã lưu. Thứ hạng tính theo đoạn gốc của từng context. Với một gold_filename, Recall@5 theo nhãn đó trùng Hit@5. `answer_evidence_rate` đo tỷ lệ câu positive có đủ bằng chứng cho lời giải trong context đã cấp.

Accuracy có mẫu số là số câu positive; từ chối nhận 0. Grounding/citation cộng số phát biểu trên các đầu ra có trả lời. Khi chưa chấm đủ, các điểm nội dung để trống và ghi số pending, không coi là 0. Các tỷ lệ abstention chỉ so với nhãn gốc; impossible không tự chứng minh không có đáp án trong corpus đầy đủ.

Độ trễ ghi cả thời gian thực và thời gian đã trừ nghỉ chủ động do quota. Cả hai gồm mạng, inference và retry dịch vụ. Bốn luồng dùng chung tài nguyên truy xuất và model được warm-up trước khi bắt đầu đo. Số `client_calls` trong summary chỉ thuộc các lượt hoàn thành. Lượt lỗi được ghi riêng trong `errors.jsonl`. SDK có thể tự retry thêm bên trong.

Code hiện có ba phần nhỏ trong `evaluation/`: `files.py` (dữ liệu và I/O), `runner.py` (chạy bốn cấu hình), `metrics.py` (chấm từ file). Các lệnh ở `scripts/evaluation/` chỉ đọc tham số rồi gọi các phần này.

### 4. Kết quả đánh giá cuối cùng (100 câu / 400 lượt)

Báo cáo tổng hợp và bảng số liệu chính thức của đợt đánh giá 100 câu (`qa100_context_v4`) trên cả bốn cấu hình được lưu trong thư mục `reports/`:

- Báo cáo chi tiết: [reports/evaluation_summary.md](./reports/evaluation_summary.md)
- Bảng số liệu CSV: [reports/qa100_v4_summary.csv](./reports/qa100_v4_summary.csv)
- Thống kê kiểm tra dữ liệu & câu trùng: [reports/dataset_audit.md](./reports/dataset_audit.md), [reports/duplicate_questions.csv](./reports/duplicate_questions.csv)

## Kiểm thử offline

```cmd
python -m unittest discover -s tests -v
```

Các kiểm thử dùng dữ liệu giả lập, không gọi API, không cần GPU hoặc PostgreSQL. Chúng kiểm tra lấy mẫu, metric, lưu tiến độ/resume và ngân sách; không chứng minh LLM grader đánh giá đúng trên dữ liệu thật.
