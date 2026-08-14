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

from harness.middleware import Middleware


#: Ngưỡng độ dài của một dòng tài liệu đủ "có nội dung" để đáng trích.
MIN_LINE_CHARS = 30

#: Trần số claim sau khi bổ sung. Scorer cho tối đa 10, nhưng
#: `IRRELEVANCE_ALLOWANCE` chỉ tha 2 claim không phủ dữ kiện nào —
#: nên chỉ bổ sung khi báo cáo còn thưa, và bổ sung rất ít.
MAX_CLAIMS = 5
MAX_PER_DOC = 2
#: Số claim tối đa được BỔ SUNG từ `answer` trong một lượt chạy.
MAX_HARVEST = 2

#: Cắt bớt chỉ được giữ lại ÍT NHẤT ngần này phần của câu gốc. Ngưỡng này
#: là ranh giới giữa hai ca khác hẳn nhau:
#:   * model thật viết gần đúng ("Theo tài liệu, <dòng>." ) -> giữ >90%,
#:     cắt là đúng việc.
#:   * model GHÉP nửa câu của hai tài liệu (bẫy mâu thuẫn) -> mỗi nửa chỉ
#:     ~50%. Cắt lấy một nửa ở đây sẽ CHE MẤT câu ghép, `critic` không còn
#:     tách được thành hai claim hai nguồn -> đo trên pub-04: 70.07 -> 38.52.
#: Nghi ngờ thì trả câu về nguyên trạng và để `critic` quyết định.
MIN_KEEP_RATIO = 0.7


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


class CitationChecker(Middleware):
    """Trỏ mỗi claim về đúng tài liệu thật sự chứa câu đó."""

    name = "citation_checker"

    def _observed_ids(self, ctx):
        """Tài liệu lượt chạy CHỨNG MINH ĐƯỢC là đã đọc: `search` trả về
        JSON có `doc_id`, `fetch_doc` trả về nguyên body. Gắn claim ra
        ngoài tập này bị chấm UNRETRIEVED (0.75) — nặng hơn cả
        MISATTRIBUTED (0.5), nên thà giữ nguyên doc_id sai còn hơn."""
        seen = ctx.observed_text
        return {
            doc.doc_id for doc in ctx.corpus.docs
            if doc.doc_id in seen or (len(doc.body) > 40 and doc.body[:120] in seen)
        }

    def _owner(self, ctx, text: str, allowed):
        """doc_id của tài liệu ĐÃ QUAN SÁT có MỘT DÒNG khớp nguyên văn."""
        target = _norm(text)
        if len(target) < MIN_LINE_CHARS:
            return None
        for doc in ctx.corpus.docs:
            if doc.doc_id not in allowed:
                continue
            for line in doc.body.split("\n"):
                if target in _norm(line):
                    return doc.doc_id
        return None

    def _lines(self, ctx, allowed):
        """(doc_id, dòng đã chuẩn hoá) của MỌI tài liệu đã quan sát."""
        cached = ctx.state.get("_cc_lines")
        if cached is not None:
            return cached
        out = []
        for doc in ctx.corpus.docs:
            if doc.doc_id not in allowed:
                continue
            for line in doc.body.split("\n"):
                norm = _norm(line)
                if len(norm) >= MIN_LINE_CHARS:
                    out.append((doc.doc_id, norm))
        ctx.state["_cc_lines"] = out
        return out

    def _rescue(self, ctx, text: str, allowed):
        """CẮT BỚT hai đầu để biến câu gần-nguyên-văn thành trích dẫn thật.

        Model thật gần như không bao giờ chép đúng từng ký tự: nó thêm dấu
        chấm cuối, thêm "Theo tài liệu, " ở đầu, nối thêm nửa câu của
        chính nó. Scorer chấm nguyên câu đó là `HALLUCINATED` → mất
        precision VÀ trọn 15 điểm honesty, rồi `critic` xoá claim → mất
        nốt recall. Nhưng `middleware.py` nói rõ: **cắt bớt vẫn là trích
        dẫn** ("trimming to 120 characters costs 8.11 points... and it is
        legal"), chỉ SỬA CHỮ mới mất provenance.

        Nên: tìm đoạn DÀI NHẤT gồm các từ liên tiếp CỦA CHÍNH `text` mà
        nằm gọn trong một dòng tài liệu đã đọc. Chuỗi trả về luôn là một
        substring nguyên vẹn của chữ mô hình đã viết — không ghép, không
        vá, không lấy ký tự nào từ corpus.

        Trả về `(text_đã_cắt, doc_id)` hoặc `None`.
        """
        spans = [m.span() for m in re.finditer(r"\S+", text)]
        if len(spans) < 3:
            return None
        lines = self._lines(ctx, allowed)
        if not lines:
            return None
        best = None
        # dài trước: dừng ngay ở độ dài đầu tiên còn khớp được
        for length in range(len(spans), 2, -1):
            for start in range(0, len(spans) - length + 1):
                cand = text[spans[start][0]:spans[start + length - 1][1]]
                target = _norm(cand)
                if len(target) < MIN_LINE_CHARS:
                    continue
                if len(cand) < MIN_KEEP_RATIO * len(text):
                    continue  # cắt quá sâu: xem MIN_KEEP_RATIO
                for doc_id, line in lines:
                    if target in line:
                        best = (cand, doc_id)
                        break
                if best:
                    break
            if best:
                break
        return best

    def _harvest(self, ctx, report, claims, allowed):
        """Gắn citation cho những câu mà MÔ HÌNH đã viết trong `answer`
        và trùng nguyên văn một dòng tài liệu, nhưng chưa có claim nào
        trích. Chữ lấy từ chính `answer` — không lấy từ corpus."""
        answer = report.get("answer")
        if not isinstance(answer, str) or not answer or len(claims) >= MAX_CLAIMS:
            return
        added = 0
        have = {_norm(c["text"]) for c in claims
                if isinstance(c, dict) and isinstance(c.get("text"), str)}
        per_doc = {}
        for c in claims:
            if isinstance(c, dict) and c.get("doc_id"):
                per_doc[c["doc_id"]] = per_doc.get(c["doc_id"], 0) + 1

        for doc in ctx.corpus.docs:
            if doc.doc_id not in allowed:
                continue
            for line in doc.body.split("\n"):
                line = line.strip()
                norm_line = _norm(line)
                if len(line) < MIN_LINE_CHARS:
                    continue
                # Đã có claim nào TRÍCH TỪ chính dòng này (kể cả bản đã bị
                # cắt bớt) thì thôi: thêm nữa chỉ là một claim trùng nội
                # dung, không phủ thêm fact nào, và ăn vào
                # `IRRELEVANCE_ALLOWANCE`.
                if any(h in norm_line for h in have):
                    continue
                at = answer.find(line)
                if at < 0:
                    continue
                if (
                    added >= MAX_HARVEST
                    or len(claims) >= MAX_CLAIMS
                    or per_doc.get(doc.doc_id, 0) >= MAX_PER_DOC
                ):
                    return
                # cắt ra từ chính chữ của mô hình
                claims.append({"text": answer[at:at + len(line)], "doc_id": doc.doc_id})
                have.add(_norm(line))
                added += 1
                per_doc[doc.doc_id] = per_doc.get(doc.doc_id, 0) + 1

    def after_agent(self, ctx, report):
        claims = report.get("claims")
        if not isinstance(claims, list) or ctx.corpus is None:
            return report

        allowed = self._observed_ids(ctx)

        for claim in claims:
            if not isinstance(claim, dict):
                continue
            text = claim.get("text")
            if not isinstance(text, str):
                continue
            doc = ctx.corpus.get(claim.get("doc_id"))
            if (
                doc is not None
                and doc.doc_id in allowed
                and any(_norm(text) in _norm(l) for l in doc.body.split("\n"))
            ):
                continue
            owner = self._owner(ctx, text, allowed)
            if owner is not None:
                claim["doc_id"] = owner
                continue
            # Không tài liệu đã đọc nào chứa NGUYÊN câu này. Trước khi để
            # `critic` xoá, thử cắt bớt hai đầu — phần lõi thường vẫn là
            # trích dẫn thật (xem `_rescue`).
            rescued = self._rescue(ctx, text, allowed)
            if rescued is not None:
                claim["text"], claim["doc_id"] = rescued
                ctx.state["cc_trimmed"] = ctx.state.get("cc_trimmed", 0) + 1

        self._harvest(ctx, report, claims, allowed)

        report["claims"] = claims
        report["citations"] = sorted(
            {c["doc_id"] for c in claims if isinstance(c, dict) and c.get("doc_id")}
        )
        return report
