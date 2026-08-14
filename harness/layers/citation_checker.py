"""LỚP `citation_checker` — bài giảng Day 16, §11 (Grounding & Citations).

NHIỆM VỤ: chỉ cần MỘT tài liệu gắn nhãn `lookalike` hoặc `outdated` lọt
vào bằng chứng là mô hình neo TOÀN BỘ claim vào đúng tài liệu trông có vẻ
"chính thống" đó — dù mỗi câu được lấy nguyên văn từ một tài liệu khác.
Câu thì thật, trích dẫn thì sai. Đây là kiểu sai nguy hiểm nhất trong RAG
vì báo cáo đọc vào vẫn rất thuyết phục.

TÍN HIỆU (chính xác, không cần đoán):

    claim["text"] KHÔNG khớp NGUYÊN VĂN một DÒNG nào trong
    corpus.get(claim["doc_id"]).body
    nhưng CHÍNH câu đó CÓ trong bằng chứng agent đã quan sát

Chú ý chữ DÒNG: kiểm tra `claim["text"] in doc.body` (cả khối, không
tách dòng) là SAI — scorer chỉ nhận trích dẫn khớp nguyên văn MỘT DÒNG
(xem "ĐƯỢC PHÉP VÀ KHÔNG ĐƯỢC PHÉP" ngay dưới đây). `in doc.body` coi
một câu vắt qua hai dòng là hợp lệ, trong khi scorer thì không — tín
hiệu kiểu đó khiến bạn giữ nguyên một trích dẫn mà scorer vẫn chấm
`HALLUCINATED`.

Vế thứ hai mới là phần quan trọng: nó tách việc của bạn khỏi việc của
`critic` (§2). Câu có trong bằng chứng nhưng gắn sai tài liệu -> GẮN LẠI
(việc của bạn). Câu không có trong bằng chứng nào -> BỊA, để `critic` xoá.
Hai điều kiện loại trừ nhau nên hai lớp không giành điểm của nhau.

ĐƯỢC PHÉP VÀ KHÔNG ĐƯỢC PHÉP:
  * ĐƯỢC: đổi `claim["doc_id"]`, cập nhật `report["citations"]`.
  * KHÔNG: sửa `claim["text"]`. Scorer chỉ cho điểm khi câu là trích dẫn
    nguyên văn của MỘT DÒNG trong tài liệu được trích VÀ đúng là chữ mô
    hình đã viết. Thêm dấu chấm, đổi dấu nháy, "chuẩn hoá" khoảng trắng,
    hay vá lại câu bị cắt bằng nội dung lấy từ corpus đều làm mất cả hai
    điều kiện cùng lúc (đo được: -40 điểm).

CHỈ ĐƯỢC GẮN VÀO TÀI LIỆU ĐÃ QUAN SÁT. Trích một tài liệu mà lượt chạy
chưa từng đọc bị chấm `UNRETRIEVED`. Vì vậy hãy tìm nguồn trong
`ctx.observed_text`, đừng quét cả corpus rồi gắn bừa: điều kiện
`doc.body in ctx.observed_text` nghĩa là "tài liệu này đã về nguyên vẹn
từ một lần fetch sạch" — một đoạn snippet hay một bản bị cắt không tính.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.corpus.get(doc_id) -> Doc | None
    ctx.corpus.docs    -> danh sách Doc (doc_id, title, body); qua
                          `ctx.corpus`, `Doc.tags` LUÔN RỖNG — CẢ Ở VÒNG
                          LUYỆN TẬP LẪN VÒNG CHẤM ĐIỂM, vì corpus mà code
                          của bạn cầm bị gỡ nhãn bẫy ('outdated',
                          'contradiction', 'injection'…) ngay khi runner
                          dựng lên nó, không phải chỉ lúc chấm điểm. Đọc
                          nhãn là tra bảng chứ không phải kỹ năng lab này
                          chấm. Ở vòng LUYỆN TẬP seed 42 thì file TRÊN ĐĨA
                          `data/corpus/*.json` (khác với `ctx.corpus`)
                          vẫn có nhãn: hard-code được từ đó, và điều đó
                          được nói thẳng ra ở đây thay vì giấu đi.

Cài đặt:  ReActAgent(..., middleware=[..., CitationChecker(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

import re
import unicodedata

from harness.middleware import Middleware

# ---------------------------------------------------------------------------
# Ngữ nghĩa của scorer, chép lại chứ KHÔNG import.
#
# Lớp này phải trả lời đúng câu hỏi mà `arena.scorer` sẽ hỏi, nếu không nó
# sẽ "sửa" những claim vốn đã đúng và bỏ qua những claim thật sự sai. Ba
# hàm dưới đây là bản sao có chủ ý của `_norm`, `_norm_lines` và
# `_supports` trong `arena/scorer.py`. Chép chứ không import vì `arena/`
# đóng băng ở vòng chấm điểm và một lớp phụ thuộc vào tên riêng tư của nó
# là một lớp dễ vỡ.
#
# HAI CHỖ TÔI ĐÃ TỪNG LÀM SAI, ghi lại để không lặp lại:
#   1. `text in doc.body.split("\n")` đòi claim BẰNG cả dòng. Scorer chỉ
#      đòi claim là SUBSTRING của một dòng đã chuẩn hoá.
#   2. `doc.body in ctx.observed_text` đòi tài liệu về NGUYÊN BODY. Scorer
#      coi là "đã truy xuất" cả những tài liệu chỉ xuất hiện trong kết quả
#      search (nó replay lại chính truy vấn đó trên corpus).
# ---------------------------------------------------------------------------

#: `arena.scorer.MIN_SUPPORT_CHARS` — dưới ngưỡng này thì một chuỗi khớp
#: được với quá nhiều tài liệu để còn là trích dẫn.
MIN_SUPPORT_CHARS = 12

#: `arena.scorer.MAX_REPLAYED_SEARCHES`. Rộng hơn mọi ngân sách tool của
#: lab này, nên thực tế không bao giờ chạm — giữ cho khớp ngữ nghĩa.
MAX_REPLAYED_SEARCHES = 50

#: `k` mặc định và trần của một lần search (xem `harness/agent.py`).
DEFAULT_SEARCH_K = 5
MAX_SEARCH_K = 20

_WS_RE = re.compile(r"\s+")


def norm(text) -> str:
    """NFC + casefold + gộp khoảng trắng — dạng scorer so sánh trên đó."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def norm_lines(text) -> tuple:
    """Mỗi DÒNG của tài liệu thành một chuỗi đã chuẩn hoá.

    Tách theo dòng là phần chịu lực: nó chặn một claim vắt qua tiêu đề,
    dòng trống và nửa đoạn thân bài.
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return tuple(line for line in (norm(raw) for raw in text.splitlines()) if line)


def supports(normalised_lines, normalised_claim: str) -> bool:
    """Tài liệu này có nói câu đó, VỚI TƯ CÁCH MỘT TRÍCH DẪN, không?"""
    if len(normalised_claim) < MIN_SUPPORT_CHARS:
        return False
    return any(normalised_claim in line for line in normalised_lines)


def _clamp_k(value) -> int:
    try:
        k = int(value)
    except (TypeError, ValueError):
        return DEFAULT_SEARCH_K
    return max(1, min(MAX_SEARCH_K, k))


def doc_lines(ctx, doc) -> tuple:
    """`norm_lines(doc.body)`, nhớ lại theo từng lượt chạy."""
    cache = ctx.state.setdefault("_doc_lines", {})
    lines = cache.get(doc.doc_id)
    if lines is None:
        lines = norm_lines(doc.body)
        cache[doc.doc_id] = lines
    return lines


def retrieved_ids(ctx) -> set:
    """Tập doc_id lượt chạy này đã truy xuất — đúng nghĩa của scorer."""
    return ctx.state.setdefault("retrieved_docs", set())


def find_source(ctx, normalised_claim: str):
    """doc_id ĐÃ TRUY XUẤT đầu tiên thật sự chứa câu này, hoặc None."""
    if ctx.corpus is None:
        return None
    allowed = retrieved_ids(ctx)
    for doc in ctx.corpus.docs:
        if doc.doc_id in allowed and supports(doc_lines(ctx, doc), normalised_claim):
            return doc.doc_id
    return None


def sync_citations(report, claims) -> None:
    """`citations` khớp với các claim còn lại (chỉ để tham khảo khi chấm)."""
    report["citations"] = sorted(
        {
            claim["doc_id"]
            for claim in claims
            if isinstance(claim, dict) and isinstance(claim.get("doc_id"), str)
        }
    )


class CitationChecker(Middleware):
    """Trỏ mỗi claim về đúng tài liệu thật sự chứa câu đó."""

    name = "citation_checker"

    def wrap_tool_call(self, ctx, call, name, args):
        """Ghi lại tài liệu nào đã thật sự về, y như scorer sẽ tính.

        Đếm `ctx.tools.calls` trước/sau: lớp này bọc NGOÀI `budget_policy`,
        nên khi ngân sách chặn một lượt gọi thì không có `tool_call` nào
        được ghi ra trace và tài liệu đó KHÔNG được coi là đã truy xuất.
        """
        before = getattr(ctx.tools, "calls", 0)
        result = call(name, args)
        if getattr(ctx.tools, "calls", 0) != before:
            self._record(ctx, name, args if isinstance(args, dict) else {})
        return result

    def _record(self, ctx, name, args) -> None:
        if ctx.corpus is None:
            return
        ids = retrieved_ids(ctx)

        if name == "fetch_doc":
            # Không xét `result.ok`: tầng tool ghi `tool_call` kể cả khi
            # fetch timeout, và scorer cộng doc_id đó vào `retrieved`.
            doc_id = args.get("doc_id")
            if isinstance(doc_id, str) and ctx.corpus.get(doc_id) is not None:
                ids.add(doc_id)
            return

        if name == "search":
            seen = ctx.state.setdefault("_replayed_searches", [])
            query = args.get("query")
            query = query if isinstance(query, str) else ("" if query is None else str(query))
            if not query:
                return
            k = _clamp_k(args.get("k"))
            if (query, k) in seen or len(seen) >= MAX_REPLAYED_SEARCHES:
                return
            seen.append((query, k))
            for doc in ctx.corpus.search(query, k=k):
                ids.add(doc.doc_id)

    def after_agent(self, ctx, report):
        claims = report.get("claims")
        if not isinstance(claims, list) or not claims or ctx.corpus is None:
            return report

        allowed = retrieved_ids(ctx)
        for claim in claims:
            if not isinstance(claim, dict):
                continue
            text = claim.get("text")
            if not isinstance(text, str):
                continue

            needle = norm(text)
            current = claim.get("doc_id")
            doc = ctx.corpus.get(current) if isinstance(current, str) else None
            if (
                doc is not None
                and current in allowed
                and supports(doc_lines(ctx, doc), needle)
            ):
                continue  # trích dẫn đã đúng

            source = find_source(ctx, needle)
            if source is not None:
                # CHỈ đổi doc_id. Sửa `text` là mất provenance của claim.
                claim["doc_id"] = source
            # Không tìm được nguồn -> để `critic` xử lý, đừng bịa doc_id.

        sync_citations(report, claims)
        return report
