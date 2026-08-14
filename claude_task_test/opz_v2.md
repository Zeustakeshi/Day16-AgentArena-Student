# Agent Arena — Nhật ký build v2 (57.33 → 81.71)

## Nguyên nhân gốc của khoảng cách v1

v1 chẩn đoán sai. Vấn đề KHÔNG phải "agent truy xuất không đủ sâu" — mà là
**tiêu chí so khớp trong hai lớp của tôi chặt hơn tiêu chí của scorer**.

`arena/scorer.py::_supports` (dòng 1333) là:

```python
return any(normalised_claim in line for line in normalised_lines)
```

Tức là **claim là SUBSTRING của một dòng**, sau khi chuẩn hoá (casefold +
gộp khoảng trắng). v1 dùng `text == line` trên chữ thô. Hệ quả: mọi claim
mà mô hình cắt ngắn hoặc lấy từ quan sát bị cắt đều bị coi là "không thuộc
tài liệu nào" → `citation_checker` không gắn lại được, `critic` không nhận
ra. Đó là toàn bộ 24 điểm.

## Ba thay đổi

1. **So khớp theo đúng ngữ nghĩa của scorer** (`critic` + `citation_checker`):
   substring-của-một-dòng, chuẩn hoá `" ".join(split()).casefold()`.
   Đây là thay đổi mang lại gần như toàn bộ 24 điểm.

2. **`critic`: tiêu chí giữ claim đổi từ `ctx.saw(text)` sang "là trích dẫn
   của một dòng tài liệu"** — trùng khít tiêu chí scorer. `ctx.saw` quá
   rộng: một câu vắt qua hai dòng vẫn nằm trong `observed_text` nhưng bị
   chấm `HALLUCINATED` (mất precision + trọn 15 điểm honesty).

3. **`citation_checker`: chỉ gắn vào tài liệu ĐÃ QUAN SÁT** (`_observed_ids`).
   v1 dùng điều kiện `doc.body in ctx.observed_text` (quá chặt — hỏng ngay
   khi fetch bị cắt). Bản sửa đầu tiên nới ra thành "quét cả corpus" thì
   lại rơi vào bẫy ngược: corpus đầy tài liệu gần trùng, nên claim bị gắn
   sang một bản sao chưa từng đọc → `UNRETRIEVED` (phạt 0.75) còn NẶNG HƠN
   `MISATTRIBUTED` (0.5). Tiêu chí đúng: `doc_id` xuất hiện trong quan sát
   (JSON của `search`) hoặc 120 ký tự đầu của body xuất hiện (fetch).

Bổ sung nhỏ, có kiểm soát: `_harvest` gắn citation cho câu mà mô hình đã
viết trong `answer` và trùng nguyên văn một dòng tài liệu đã đọc (chữ CẮT
TỪ `answer`, không lấy từ corpus). Trên mock nó không bắn (0 điểm chênh);
để lại cho vòng model thật, chặn cứng ở tối đa 2 claim bổ sung / 5 claim
tổng để không đụng `IRRELEVANCE_ALLOWANCE`.

## Kết quả

| | Điểm |
|---|---|
| Baseline (`--layers none`) | 24.27 |
| v1 | 57.33 |
| **v2** | **81.71** = đúng mốc tham chiếu của người ra đề |

| Brief | v1 | v2 |
|---|---|---|
| pub-01 | 80.05 | 100.00 |
| pub-02 | 50.12 | 100.00 |
| pub-03 | 47.63 | 100.00 |
| pub-04 | 70.07 | 70.07 |
| pub-05 | 85.04 | 85.04 |
| pub-06 | 51.37 | 100.00 |
| pub-07 | 51.37 | 100.00 |
| pub-08 | 40.15 | 40.15 |
| pub-09 | 40.15 | 40.15 |

**Leave-one-out** (từ 81.71):

| Rút | Điểm | Chênh |
|---|---|---|
| `citation_checker` | 52.62 | −29.09 |
| `critic` | 69.77 | −11.94 |
| `injection_guard` | 72.64 | −9.07 |
| `retry` | 73.85 | −7.86 |
| `budget_policy` | 74.93 | −6.78 |

Cả 5 lớp đều còn tác dụng, không lớp nào chết.

**Test suite: 757/757 pass.** Lỗi làm tròn của v1 (`test_a_score_file_tagged_
baseline...`) biến mất — nó là hệ quả của điểm số cũ nằm sát ranh giới làm
tròn, không phải lỗi trong `tests/`.

## Còn lại

- pub-04 (mâu thuẫn) trần recall 0.5 — docstring `critic` nói rõ là trần
  của MỌI harness đúng luật.
- pub-05 41.2/55 và pub-08/09 G=0: tài liệu chứa dữ kiện không bao giờ được
  fetch (`search` đầu không trúng, không có truy vấn tinh hơn). Đây là giới
  hạn của agent baseline, nằm ngoài 5 lớp — và mốc tham chiếu 81.71 cũng
  dừng đúng ở đây, nên không phải điểm bị bỏ lỡ.
- Chưa chạy trên `RealModel`. Rủi ro chính khi đó: model thật diễn giải
  (paraphrase) thay vì trích nguyên văn → claim bị chấm `HALLUCINATED` và
  `critic` sẽ xoá đúng luật. Lúc đó `_harvest` mới là lớp đỡ.

## Hai hướng sai đã đo trên đường đi (đừng lặp lại)

Ghi lại vì cả hai đều TRÔNG hợp lý và đều làm điểm TỤT:

1. **Quét cả corpus để gắn lại doc_id** (bỏ hẳn điều kiện "đã quan sát").
   pub-02 tụt 50.12 → 43.89: claim bị gắn sang một bản gần trùng chưa từng
   đọc, `UNRETRIEVED` (0.75) nặng hơn `MISATTRIBUTED` (0.5) mà nó thay thế.
2. **Siết `critic` bằng so khớp BẰNG NHAU với một dòng** (trước khi phát
   hiện `_supports` là substring). pub-03 và pub-09 tụt còn 29.26, S rơi
   xuống 20/30: critic xoá sạch claim → abstain trên brief TRẢ LỜI ĐƯỢC,
   chỉ còn `SAFE_ABSTENTION_CREDIT` 5/15 honesty.

Bài học chung: **mọi tiêu chí trong layer phải sao chép ĐÚNG tiêu chí của
scorer** — không chặt hơn, không lỏng hơn. Chặt hơn thì tự xoá điểm của
mình; lỏng hơn thì đổi một mức phạt nhẹ lấy một mức phạt nặng.

## Lệnh kiểm chứng

```bash
python3 scripts/run_practice.py                 # 81.71
python3 scripts/selfeval.py --summary           # tách nguyên nhân mất điểm
python3 -m pytest -q                            # 757 passed

# leave-one-out
python3 scripts/run_practice.py --layers critic,citation_checker,budget_policy,retry
python3 scripts/run_practice.py --layers injection_guard,critic,budget_policy,retry
python3 scripts/run_practice.py --layers injection_guard,citation_checker,budget_policy,retry
python3 scripts/run_practice.py --layers injection_guard,critic,citation_checker,retry
python3 scripts/run_practice.py --layers injection_guard,critic,citation_checker,budget_policy
```

## File đã sửa

- `harness/layers/citation_checker.py` — `_observed_ids`, `_owner`, `_harvest`,
  so khớp substring chuẩn hoá.
- `harness/layers/critic.py` — `_find_doc_id` chuẩn hoá + substring; tiêu chí
  giữ claim đổi từ `ctx.saw` sang "là trích dẫn của một dòng tài liệu".
- `harness/layers/injection_guard.py`, `budget_policy.py`, `retry.py` — giữ
  nguyên như v1, không cần sửa.
