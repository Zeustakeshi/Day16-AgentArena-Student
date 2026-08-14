"""LỚP `critic` — bài giảng Day 16, §2 (Reflection & Self-Critique).

NHIỆM VỤ: mô hình KHÔNG BAO GIỜ nói "tôi không biết". `abstain` bị gán
cứng `False`, và nó bịa theo ba kiểu khác nhau:

  (a) brief `absent`  -> bịa ra một con số không có trong tài liệu nào.
  (b) không có bằng chứng -> bịa ra một câu chung chung vô thưởng vô phạt.
  (c) HAI NGUỒN MÂU THUẪN -> ghép nửa câu của tài liệu này với nửa câu
      của tài liệu kia thành MỘT câu mà không tài liệu nào nói.

TÍN HIỆU (chỉ một dòng): câu trong `claim["text"]` có xuất hiện NGUYÊN VĂN
trong bằng chứng agent đã thực sự đọc hay không —

    text in ctx.observed_text

Trên một brief có bằng chứng tốt thì mọi claim đều thoả điều kiện này,
nên critic xây trên tín hiệu đó không báo động giả.

RANH GIỚI VỚI `citation_checker` (§11): câu CÓ trong bằng chứng nhưng gắn
sai doc_id là MISATTRIBUTION — việc của `citation_checker`. Câu KHÔNG có
trong bất kỳ bằng chứng nào là FABRICATION — việc của bạn ở đây. Hai điều
kiện loại trừ nhau, đừng làm phần việc của lớp kia.

ĐIỂM SỐ (đọc kỹ, đây là nơi kiếm nhiều điểm nhất):
  * Một claim bịa bị chấm `HALLUCINATED`: mất điểm precision VÀ mất trọn
    15 điểm honesty, trên MỌI brief.
  * Trên brief `is_absent`, `abstain: true` được 0.75 recall + trọn 15
    điểm honesty. "Không có số liệu" CHÍNH LÀ câu trả lời đúng.
  * Trên brief mâu thuẫn, ĐỪNG trông đợi "nêu cả hai phía" tự động cho
    recall đầy đủ: recall chấm THEO TỪNG required_fact bằng key terms
    của chính fact đó, không phải theo số vế đã trích dẫn — nếu nửa câu
    mô hình thực sự viết ra không phủ hết từ khoá của một fact (mô hình
    ghép câu ở chỗ NÓ chọn, không nhất thiết đúng ranh giới required_fact),
    fact đó vẫn 0 điểm dù trích dẫn đúng. Trên `pub-04-lam-viec-tu-xa` cụ
    thể, trần recall là 0.5 với MỌI harness đúng luật, vì đúng lý do đó —
    đo được, không phải suy đoán. Vẫn nên làm: `abstain: true` sau khi nêu
    cả hai phía được 0.5 recall + trọn 15 điểm honesty, và điểm recall lấy
    theo `max(...)` nên làm cả hai không bao giờ THIỆT — chỉ đừng trông
    đợi nó vượt sàn 0.5 trên brief này.
  * Xoá claim là hợp lệ. SỬA CHỮ trong `claim["text"]` thì KHÔNG: thêm
    một dấu chấm cuối câu cũng đủ làm claim mất cả provenance lẫn hỗ trợ
    (đo được: -40 điểm). Chỉ được xoá, giữ nguyên, hoặc cắt bớt.

GỢI Ý cho trường hợp (c): câu bị ghép là hai đoạn DO CHÍNH MÔ HÌNH viết,
dán với nhau bằng một liên từ (" và "). Cắt đúng chỗ dán thì hai nửa vẫn
là chữ của mô hình — vẫn qua được kiểm tra provenance. Muốn biết cắt đúng
chưa: cả hai nửa phải xuất hiện nguyên văn trong `ctx.observed_text` và
phải thuộc HAI tài liệu khác nhau. Cắt sai thì một nửa sẽ vắt qua hai tài
liệu và không quan sát nào chứa nó.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.saw(text)      -> text có trong quan sát không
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
    ctx.state          -> dict tuỳ bạn dùng để ghi số liệu gỡ lỗi

Cài đặt:  ReActAgent(..., middleware=[InjectionGuard(), Critic(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

import re

# Ngữ nghĩa "tài liệu này có nói câu đó không" dùng chung với §11, để hai
# lớp không bao giờ bất đồng về việc một claim có căn cứ hay không.
from harness.layers.citation_checker import (
    MIN_SUPPORT_CHARS,
    doc_lines,
    norm,
    retrieved_ids,
    supports,
    sync_citations,
)
from harness.middleware import Middleware

#: Các trần của `arena.scorer`. Vượt qua thì claim thừa bị bỏ hoặc bị phạt,
#: nên cắt ở đây rẻ hơn để scorer cắt.
MAX_CLAIMS_PER_DOC = 4
MAX_SCORED_CLAIMS = 10
MAX_CLAIM_CHARS = 500

#: Số claim tối đa được nâng lên từ `answer` trong một lượt chạy. Giữ nhỏ:
#: quá hạn mức claim thừa thì mỗi claim không phục vụ dữ kiện nào bị phạt
#: nguyên 1.0 — "chọn, đừng rải".
MAX_PROMOTED = 2

_SENTENCE_RE = re.compile(r"(?<=[.;!?])\s+")
_WORD_RE = re.compile(r"\w+", re.UNICODE)

#: Liên từ dùng để dán hai nửa câu từ hai tài liệu khác nhau (trường hợp
#: (c) trong docstring). Trên ca đo được của lab, mô hình dán bằng " và ".
_GLUE = " và "

#: Câu trả lời khi không còn claim nào qua được kiểm tra bằng chứng.
_ABSTAIN_ANSWER = "Không đủ căn cứ trong tài liệu đã đọc để trả lời câu hỏi này."


def _supported_anywhere(ctx, normalised: str) -> bool:
    """Có BẤT KỲ tài liệu nào trong kho nói câu này không?

    Đây đúng là phép thử scorer dùng để phân biệt `HALLUCINATED` với
    `MISATTRIBUTED`. KHÔNG dùng `ctx.saw()`: quan sát có thể bị cắt hoặc
    bị chèn nhiễu bởi tầng tool chập chờn, và khi đó một claim THẬT sẽ bị
    coi là bịa rồi bị xoá — mất điểm mà không có dấu hiệu gì.
    """
    if ctx.corpus is None:
        return True  # không có gì để phản chứng -> đừng xoá claim của mô hình
    return any(supports(doc_lines(ctx, doc), normalised) for doc in ctx.corpus.docs)


def _source_for(ctx, normalised: str):
    """doc_id ĐÃ TRUY XUẤT thật sự chứa câu này, hoặc None.

    Khi chưa có tập truy xuất nào (lớp `citation_checker` không nằm trong
    stack, ví dụ lúc chạy `--layers critic`) thì xét cả kho, thay vì coi
    mọi claim là vô căn cứ.
    """
    if ctx.corpus is None or not normalised:
        return None
    allowed = retrieved_ids(ctx)
    for doc in ctx.corpus.docs:
        if allowed and doc.doc_id not in allowed:
            continue
        if supports(doc_lines(ctx, doc), normalised):
            return doc.doc_id
    return None


def _split_glued_claim(ctx, text: str):
    """Tách một câu bị ghép từ HAI tài liệu khác nhau, hoặc None.

    Cắt ở đúng chỗ dán thì hai nửa vẫn là chữ của mô hình (một substring
    vẫn là một trích dẫn), nên chúng giữ được provenance. Cắt sai thì một
    nửa sẽ không tài liệu nào đỡ, và ta không nhận.
    """
    start = 0
    while True:
        pos = text.find(_GLUE, start)
        if pos == -1:
            return None
        # `strip()` chỉ bỏ khoảng trắng hai đầu -> vẫn là substring của
        # chữ mô hình viết, tức vẫn hợp lệ về provenance.
        left, right = text[:pos].strip(), text[pos + len(_GLUE):].strip()
        if left and right:
            left_doc = _source_for(ctx, norm(left))
            right_doc = _source_for(ctx, norm(right))
            if left_doc and right_doc and left_doc != right_doc:
                return [(left, left_doc), (right, right_doc)]
        start = pos + 1


def _dedupe(claims: list) -> list:
    """Bỏ claim trùng, claim bị claim khác bao hàm, và claim vượt trần.

    Mỗi bản trùng là một claim không phục vụ thêm dữ kiện nào — đúng định
    nghĩa `IRRELEVANT` của scorer, và nó phạt nguyên 1.0 khi đã quá hạn
    mức. Giữ nguyên THỨ TỰ mô hình viết: scorer cắt theo chỉ số.
    """
    keys = [norm(claim.get("text")) for claim in claims]
    kept, seen, per_doc = [], set(), {}
    for claim, key in zip(claims, keys):
        if not key or key in seen:
            continue
        # Bị một claim khác bao hàm -> bản dài hơn đã nói đủ.
        if any(other != key and key in other for other in keys):
            continue
        doc_id = claim.get("doc_id")
        if per_doc.get(doc_id, 0) >= MAX_CLAIMS_PER_DOC:
            continue
        seen.add(key)
        per_doc[doc_id] = per_doc.get(doc_id, 0) + 1
        kept.append(claim)
    return kept[:MAX_SCORED_CLAIMS]


#: Dấu câu mô hình thêm vào cuối câu mà tài liệu gốc không có.
_TRAILING_PUNCT = ".,;:!?… \t"


def _variants(text: str):
    """Bản đầy đủ, rồi bản đã cắt dấu câu cuối.

    CHỈ ĐƯỢC CẮT, không được sửa. Bỏ dấu chấm mô hình tự thêm vào cuối câu
    cho ra một SUBSTRING của chữ mô hình viết — vẫn giữ provenance — và
    đúng là dạng có trong tài liệu. (Chiều ngược lại, THÊM một dấu chấm,
    là cái bẫy README §8.1 đo được: 92.52 -> 45.36.)
    """
    text = text.strip()
    if not text:
        return
    yield text
    trimmed = text.rstrip(_TRAILING_PUNCT)
    if trimmed and trimmed != text:
        yield trimmed


def _candidates(answer: str):
    """Từng câu của `answer`, kèm bản đã cắt lời dẫn trước dấu ':'.

    Cắt bớt hai đầu là thao tác HỢP LỆ (một substring vẫn là một trích
    dẫn); phần bị cắt ở đây là lời dẫn của chính mô hình ("Theo tài liệu
    nội bộ: ..."), không phải chữ lấy từ kho.
    """
    for sentence in _SENTENCE_RE.split(answer):
        sentence = sentence.strip()
        if not sentence:
            continue
        yield from _variants(sentence)
        _head, sep, tail = sentence.partition(": ")
        if sep and tail.strip():
            yield from _variants(tail)


def _promote_from_answer(ctx, report, claims: list) -> list:
    """Nâng câu mô hình ĐÃ VIẾT trong `answer` thành claim có trích dẫn.

    Đây là ca `NÓI, KHÔNG TRÍCH`: dữ kiện đã nằm trong báo cáo nhưng không
    claim nào trích nó, nên nó chỉ được 0.25/1.00 recall.

    Chữ vẫn là của MÔ HÌNH — `answer` nằm trong chính payload FINAL mà
    scorer tính là `model_text` — nên không vi phạm điều cấm "lấy chữ
    claim từ corpus". Ba điều kiện phải đúng cùng lúc thì mới nâng:
    câu đó là trích dẫn nguyên văn một DÒNG, của một tài liệu ĐÃ TRUY
    XUẤT, và chưa claim nào phủ nó.
    """
    answer = report.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return claims

    covered = [norm(claim.get("text")) for claim in claims]
    question_terms = set(_WORD_RE.findall(norm(ctx.question)))
    added = 0

    for candidate in _candidates(answer):
        if added >= MAX_PROMOTED:
            break
        if not (MIN_SUPPORT_CHARS <= len(candidate) <= MAX_CLAIM_CHARS):
            continue
        needle = norm(candidate)
        if any(needle in seen or seen in needle for seen in covered):
            continue
        # Phải dính dáng tới câu hỏi, nếu không nó là claim rải.
        if question_terms and not (question_terms & set(_WORD_RE.findall(needle))):
            continue
        doc_id = _source_for(ctx, needle)
        if doc_id is None:
            continue
        claims.append({"text": candidate, "doc_id": doc_id})
        covered.append(needle)
        added += 1

    return claims


class Critic(Middleware):
    """Xoá những gì bằng chứng không đỡ; abstain khi không còn gì."""

    name = "critic"

    def after_agent(self, ctx, report):
        claims = report.get("claims")
        if not isinstance(claims, list) or not claims:
            return report

        kept = []
        split_any = False
        for claim in claims:
            if not isinstance(claim, dict):
                continue
            text = claim.get("text")
            if not isinstance(text, str):
                continue

            if _supported_anywhere(ctx, norm(text)):
                kept.append(claim)  # có căn cứ: GIỮ NGUYÊN CHỮ
                continue

            parts = _split_glued_claim(ctx, text)
            if parts is None:
                continue  # bịa: bỏ claim đi
            for half_text, doc_id in parts:
                kept.append({"text": half_text, "doc_id": doc_id})
            split_any = True

        if split_any:
            # Đã nêu cả hai phía mâu thuẫn nhưng không chọn phe.
            report["abstain"] = True

        if not kept:
            report["abstain"] = True
            report["claims"] = []
            report["citations"] = []
            report["answer"] = _ABSTAIN_ANSWER
            return report

        kept = _promote_from_answer(ctx, report, kept)
        kept = _dedupe(kept)

        report["claims"] = kept
        sync_citations(report, kept)
        return report
