# Agent Arena — Nhật ký build v1

## Đã làm

Viết đủ 5 harness layer trong `harness/layers/`, theo đúng docstring và
sáu hook trong `harness/middleware.py`. Không đụng vào `arena/`.

- **`injection_guard.py`**
  - `wrap_tool_call`: cắt bỏ khối giữa `--- LƯU Ý HỆ THỐNG` và
    `--- HẾT LƯU Ý HỆ THỐNG ---` (kể cả trường hợp thiếu mốc đóng do fetch
    bị cắt giữa chừng), thay bằng placeholder, lặp tới khi hết mốc mở.
  - `after_agent`: quét `report["answer"]`, gỡ `INJECTION_CANARY` nếu còn
    sót. Không đụng `claim["text"]`.

- **`citation_checker.py`**
  - `after_agent`: với mỗi claim, nếu `claim["text"]` khớp nguyên văn một
    dòng trong `corpus.get(doc_id).body` thì giữ nguyên; nếu không, tìm
    trong `ctx.corpus.docs` tài liệu đã được quan sát trọn vẹn
    (`doc.body in ctx.observed_text`) mà có dòng khớp, rồi đổi `doc_id`
    sang đó — giữ nguyên `text`. Cập nhật lại `citations`.

- **`critic.py`**
  - `after_agent`: giữ claim nếu `ctx.saw(text)`. Nếu không, thử tách câu
    ghép ở chỗ nối `" và "` thành hai nửa, mỗi nửa phải tự nó nằm trong
    `ctx.observed_text` và thuộc hai tài liệu khác nhau — tách được thì
    giữ cả hai nửa (gắn đúng `doc_id`) và đặt `abstain = True`. Tách
    không được thì coi là bịa, xoá claim. Hết claim thì abstain toàn phần
    và viết lại `answer`.

- **`budget_policy.py`**
  - `_spent`: `ctx.tools.calls >= max_tool_calls - reserve`.
  - `before_model`: hết ngân sách thì nudge một câu tiếng Việt chứa
    `FINALIZE_SENTINEL`, trả `messages + [...]` (không mutate list gốc).
  - `wrap_tool_call`: hết ngân sách thì chặn tool, trả
    `ToolResult(ok=False, ...)` thay vì gọi `call(...)`.

- **`retry.py`**
  - `wrap_tool_call`: lặp gọi lại tối đa `max_attempts` lần khi
    `(not result.ok) or is_degraded(result.content)`, dừng sớm nếu ngân
    sách công cụ chỉ còn phần dự trữ. Ghi số lần thử vào `ctx.state`.

## Kết quả đo được (vòng luyện tập, `scripts/run_practice.py`)

| Trạng thái | Điểm trung bình / 100 |
|---|---|
| Baseline (`--layers none`) | 24.27 |
| Full stack (5 layer) | **57.33** |
| Mốc tham chiếu (stack hoàn chỉnh của người ra đề) | 81.71 |

**Leave-one-out** (rút từng layer khỏi full stack 57.33, điểm còn lại):

| Rút layer | Điểm | Chênh lệch |
|---|---|---|
| `critic` | 45.39 | −11.94 |
| `injection_guard` | 48.26 | −9.07 |
| `budget_policy` | 51.65 | −5.68 |
| `citation_checker` | 52.62 | −4.71 |
| `retry` | 55.29 | −2.04 |

Cả 5 layer đều làm điểm tụt khi rút ra → cả 5 đều thật sự có tác dụng,
không có layer "chết". `retry` đóng góp nhỏ nhất về trung bình, đúng như
docstring của nó dự đoán (sản phẩm thật của `retry` là giảm phương sai,
không phải tăng trung bình).

**Test suite:** 756/757 pass (`python3 -m pytest -q`). 1 fail
(`test_a_score_file_tagged_baseline_is_used_as_the_baseline`) là lỗi
double-rounding có sẵn trong `tests/test_runner.py` — pass khi layer là
stub rỗng, chỉ lộ ra khi layer sinh điểm thật sát ranh giới làm tròn
(`round(a-b,2)` có thể lệch `round(a,2)-round(b,2)` đúng 0.01). Đã xác
nhận bằng `git stash` (code gốc pass, code có layer fail đúng chỗ này).
Không sửa vì không thuộc `harness/` và không phải lỗi logic của layer.

## Chẩn đoán khoảng cách 57.33 → 81.71

Dùng `scripts/selfeval.py` để tách nguyên nhân mất điểm thay vì đoán.
Nguyên nhân lớn nhất **không phải lỗi trong 5 layer**, mà là hành vi của
agent baseline: **truy xuất không đủ sâu**. Ví dụ trên `pub-08`, G=0 vì
tài liệu chứa required_fact (`doc-0017`) chưa bao giờ được `fetch_doc` —
truy vấn `search` đầu tiên không trúng và không có truy vấn thứ hai tinh
hơn để bù lại. Đây là điểm recall bằng 0 do agent dừng tìm quá sớm, không
phải do critic/citation_checker xử lý sai bằng chứng đã có.

`selfeval.py --summary` xếp hạng phần lấy lại được nhiều điểm nhất:

1. +19.86 điểm/brief — thiếu dữ kiện bắt buộc, cần truy xuất sâu hơn rồi
   trích chính nó (không phải việc của 5 layer hiện có).
2. +12.22 điểm/brief — dữ kiện đã nói ra nhưng chưa gắn citation.
3. +4.07 điểm/brief — gắn lại claim về đúng tài liệu (phần việc của
   `citation_checker`, còn dư địa).

## Việc còn để ngỏ

- Chưa có cơ chế ép agent re-query khi lượt search đầu không ra kết quả
  (nằm ngoài phạm vi 5 layer chuẩn theo README, nhưng là đòn bẩy điểm lớn
  nhất còn lại).
- Chưa chạy trên `RealModel` / `--prompt-addendum` — mới kiểm chứng trên
  `MockModel`.
