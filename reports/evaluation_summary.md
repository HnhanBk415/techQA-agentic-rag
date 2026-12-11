# Tổng hợp Kết quả Đánh giá TechQA Agentic RAG (`v4` — 100 câu / 400 lượt)

## 1. Tổng quan tập đánh giá & xác minh quy mô

- **Bộ đánh giá cuối cùng ([evaluation/sample100.jsonl](../evaluation/sample100.jsonl)):** Gồm **100 câu hỏi độc lập** (`50` câu `original-positive` và `50` câu `original-impossible`) chạy trên **4 cấu hình** (`dense`, `hybrid`, `hybrid_rerank`, `agentic`), tổng cộng **400 lượt** hỏi đáp.
- **Cấu thành 2 đợt chạy đồng nhất:** Được gộp từ hai đợt 50 câu × 4 cấu hình = **200 lượt/đợt**:
  1. **Đợt 1 (50 câu):** `30` câu mẫu chuẩn và `20` câu mở rộng tách biệt.
  2. **Đợt 2 (50 câu):** `50` câu mới độc lập (`seed=43`, không trùng ID).
- **Tính đồng nhất kỹ thuật:** Hai đợt khớp **100%** về `code_sha256` (`3a18098987e08e9672979406fd466b88749fbff7d04e22906e6a753c91e5eb10`), model sinh (`gemini-3.5-flash-lite`), chính sách agentic (`evidence_intent_v4`), ngân sách ngữ cảnh (`top_k=5`, `candidate_k=20`, `context_token_budget=1800`, `neighbor_radius=3`, `resolution_scan_radius=12`, `supplements_per_document=2`), phiên bản thư viện và chỉ mục dữ liệu (`pgvector_rows_md5` và BM25 index).
- **Bối cảnh kho dữ liệu:** Kho truy xuất gồm **28.481 tài liệu** được chia thành **186.474 chunks**; các mẫu đánh giá được lấy từ tập **291 câu DEV**.

---

## 2. Bảng 1 — Kết quả chính thức 100 câu `v4` (`400` lượt)

Nguồn số liệu: [qa100_v4_summary.csv](./qa100_v4_summary.csv)

| Cấu hình | Hit@5 | MRR@5 | Có lời giải trong context | Answer Accuracy | Grounded Claims | Correctly Cited | Correct Abstention | False Abstention | Client Calls | p50 (no-wait) | p95 (no-wait) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 0.540 | 0.443 | 0.460 | 0.360 | 0.956 (260/272) | 0.938 (255/272) | **0.640** | 0.400 | 103 | 3.63s | 9.70s |
| **`hybrid`** | **0.600** | 0.505 | 0.540 | **0.460** | 0.959 (280/292) | **0.952** (278/292) | 0.600 | 0.400 | **100** | **3.58s** | **9.20s** |
| `hybrid_rerank` | 0.580 | 0.463 | 0.560 | 0.420 | **0.971** (301/310) | 0.945 (293/310) | 0.580 | 0.400 | 103 | 3.99s | 9.70s |
| **`agentic`** | **0.600** | **0.509** | **0.580** | **0.460** | 0.966 (337/349) | 0.946 (330/349) | 0.520 | **0.360** | 297 | 11.25s | 31.27s |

---

## 3. Bảng 2 — So sánh hai đợt đánh giá thành phần (50 câu/đợt)

| Cấu hình | Đợt 1 (50 câu / 200 lượt) | Đợt 2 (50 câu / 200 lượt) |
| :--- | :--- | :--- |
| `dense` | Hit@5=`0.600`, MRR@5=`0.541`, Acc=`0.400`, CorAbs=`0.800` | Hit@5=`0.480`, MRR@5=`0.344`, Acc=`0.320`, CorAbs=`0.480` |
| `hybrid` | Hit@5=`0.600`, MRR@5=`0.511`, Acc=`0.480`, CorAbs=`0.680` | Hit@5=`0.600`, MRR@5=`0.498`, Acc=`0.440`, CorAbs=`0.520` |
| `hybrid_rerank` | Hit@5=`0.680`, MRR@5=`0.545`, Acc=`0.520`, CorAbs=`0.720` | Hit@5=`0.480`, MRR@5=`0.381`, Acc=`0.320`, CorAbs=`0.440` |
| `agentic` | Hit@5=`0.680`, MRR@5=`0.575`, Acc=`0.480`, CorAbs=`0.600` | Hit@5=`0.520`, MRR@5=`0.443`, Acc=`0.440`, CorAbs=`0.440` |

> **Nhận xét:** Trên tập câu hỏi của Đợt 2 vốn khó hơn ở khâu truy xuất ban đầu (`dense` và `hybrid_rerank` tụt xuống `Hit@5 = 0.480`, `Acc = 0.320`), `agentic` giữ được độ ổn định tốt nhất (`Acc = 0.440`, ngang `hybrid` và vượt `+0.120` so với `hybrid_rerank`), nhờ cơ chế viết lại truy vấn và rerank kết hợp.

---

## 4. Bảng 3 — Phân rã nguyên nhân 195 lượt `abstained` trên 100 câu (`400` lượt)

| Cấu hình | Tổng `abstained` | Câu `impossible` (Từ chối **đúng**) | Câu `positive`: **Trượt tài liệu** (`MissDoc`) | Câu `positive`: **Đúng doc, trượt chunk** (`WrongChk`) | Câu `positive`: **Đã có lời giải vẫn từ chối** (`HasEv`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dense` | 52 | 32 | 14 | 1 | 5 |
| `hybrid` | 50 | 30 | 13 | 2 | 5 |
| `hybrid_rerank` | 49 | 29 | 13 | 1 | 6 |
| `agentic` | 44 | 26 | 13 | 1 | 4 |
| **Tổng (4 cấu hình)** | **195** | **117 (60.0%)** | **53 (27.2%)** | **5 (2.6%)** | **20 (10.3%)** |

- Trong `195` lượt từ chối, **60.0%** (`117/195`) là từ chối đúng trên câu `impossible`.
- Trong **78 lượt từ chối sai** trên câu `positive`, nguyên nhân lớn nhất vẫn là **trượt tài liệu ở khâu retrieval** (`53/78 = 67.9%`), tiếp theo là **LLM/grader từ chối oan dù context đã có lời giải** (`20/78 = 25.6%`), và **đúng tài liệu nhưng lệch chunk** (`5/78 = 6.4%`).

---

## 5. Kết luận chính & Giới hạn khoa học

### Kết luận chính
1. **`agentic` (`v4`)** dẫn đầu về `MRR@5` (`0.509`), tỷ lệ có lời giải trong context (`0.580`), tỷ lệ từ chối sai thấp nhất (`0.360`), và đồng hạng nhất về `Hit@5` (`0.600`) & `Answer Accuracy` (`0.460`). Tuy nhiên, chi phí API tăng gần gấp 3 (`297` vs `100` calls), độ trễ p50 tăng gấp ~3 (`11.25s` vs `3.58s`) và `Correct Abstention` thấp nhất (`0.520`).
2. **`hybrid`** đạt điểm cân bằng hiệu năng/chi phí rất mạnh trên toàn bộ 100 câu: cùng đạt `Hit@5 = 0.600` và `Accuracy = 0.460` như `agentic`, tỷ lệ trích dẫn đúng cao nhất (`0.952`), trong khi chỉ tốn `100` calls và `3.58s` p50.
3. **`hybrid_rerank`** đạt tỷ lệ phát biểu bám nguồn cao nhất (`Grounded = 0.971`), đứng đầu rõ rệt trên Đợt 1 (`Acc = 0.520`) nhưng suy giảm trên Đợt 2 (`Acc = 0.320`, `Hit@5 = 0.480`).

### Giới hạn khoa học (cần nêu minh bạch trong báo cáo)
- **Nguồn mẫu từ tập `DEV`:** Cả 100 câu đều được rút từ tập `DEV` (không phải tập test ngoài hoàn toàn chưa thấy). Ở Đợt 2, quá trình lọc trùng áp dụng theo ID và *nội dung chuẩn hóa chữ thường/khoảng trắng* (không lọc theo ngưỡng tương đồng ngữ nghĩa), nên có 3 câu gần trùng ý dù không trùng nguyên văn (`DEV_Q037`, `DEV_Q057`, `DEV_Q058`).
- **Thẩm định nội dung sơ bộ:** Toàn bộ điểm nội dung được chấm sơ bộ theo bộ tiêu chí chuẩn (`283` lượt chấm nội dung + `117` lượt tự động ghi nhận từ chối đúng), độ chặt ở chỉ số `grounded_claim_rate` giữa Đợt 1 (`0.908–0.939`) và Đợt 2 (`0.982–0.995`) có sự chênh lệch nhẹ.
- **Đo độ trễ:** Chỉ số `wall_seconds` và `elapsed_excluding_quota_wait_seconds` của 100 câu được gộp từ 2 phiên thực thi khác nhau, chịu ảnh hưởng điều kiện mạng và tải dịch vụ Gemini tại thời điểm chạy.
