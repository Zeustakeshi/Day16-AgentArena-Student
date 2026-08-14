"""LỚP `retry` — bài giảng Day 16, §7 (Failure Handling & Retries).

NHIỆM VỤ: tầng công cụ hỏng có chủ ý (~15% lượt gọi), và mô hình xử lý sai
theo hai nửa — nửa sau mới là nửa đắt:

  (a) Với NOISE — kiểu hỏng ồn ào nhất — mô hình gọi lại y hệt lượt cũ tối
      đa hai lần, mỗi lần tốn trọn một vòng gọi model, rồi bỏ cuộc mà
      KHÔNG có nội dung.
  (b) Với mọi kiểu hỏng còn lại — bị cắt, timeout, không tìm thấy tài
      liệu, biểu thức sai — mô hình KHÔNG NHẬN RA GÌ CẢ. Nó đi tiếp và
      lặng lẽ trả lời bằng một tài liệu nó chưa từng đọc.

Thử lại ở BÊN DƯỚI mô hình, trong `wrap_tool_call`, sửa cả hai: nửa (a)
không còn tốn vòng gọi model nào, nửa (b) biến mất.

TÍN HIỆU — dùng `arena.model.is_degraded`, tức là TOÀN BỘ tập
`DEGRADED_MARKERS`, chứ không phải mỗi cái marker mà bản thân mô hình phản
ứng. Đúng chỗ khác nhau đó chính là giá trị của lớp này:

    (not result.ok) or is_degraded(result.content)

`ok=True` KHÔNG có nghĩa là ổn: bản bị cắt và bản nhiễu đều về với
`ok=True`. Đó là cái bẫy.

Thử lại có tác dụng vì tầng công cụ khoá xác suất hỏng theo
`(seed, số thứ tự lượt gọi)`, nên lượt gọi lại rơi vào một chỉ số MỚI và
được tung lại độc lập.

ĐỌC KỸ — VÌ SAO LỚP NÀY TRÔNG NHƯ KHÔNG CHẠY:

**Cắm riêng nó lên baseline, `retry` đo được -0.35 (5 seed gốc; +0.19 ở
20 seed) và chỉ thắng baseline ở 20/120 lượt chạy.** Đó không phải lỗi
cài đặt của bạn. Không có `citation_checker` thì bằng chứng mà `retry`
cứu về vẫn bị lỗi trích dẫn sai của mô hình vứt đi, nên nó chẳng mua được
gì mà vẫn tốn một lượt công cụ. Tiêu chí nghiệm thu vì thế là
LEAVE-ONE-OUT: rút `retry` ra khỏi full stack thì điểm TỤT XUỐNG.

**Sản phẩm thật của lớp này là PHƯƠNG SAI, không phải trung bình.** Trên
30 lượt chạy (6 brief x 5 seed gốc), nó kéo độ lệch chuẩn của tổng điểm
từ 24.21 xuống 11.43, và số quan sát hỏng lọt tới mô hình từ 30 xuống 2.
Trong một cuộc thi chấm trên vài brief, giảm một nửa độ dao động đáng giá
hơn một điểm trung bình: đó là khác biệt giữa một bài chắc chắn và một
bài may mắn.

ĐỪNG THỬ LẠI VÔ HẠN, VÀ ĐỪNG THỬ LẠI BẰNG LƯỢT DÀNH CHO `submit`: mỗi lần
gọi lại tốn một lượt trong ngân sách công cụ. `budget_policy` KHÔNG cứu
được bạn ở đây — hook `wrap_tool_call` của nó nằm NGOÀI vòng lặp thử lại
của bạn, nên nó chỉ thấy lượt gọi đầu tiên. Một lớp `retry` không tự kiểm
tra ngân sách làm cả stack tiêu lố: đo được 34/120 lượt chạy kết thúc ở 9+
lượt gọi trong khi brief cho 8, và efficiency tụt từ 14.24 xuống 12.06.

CÔNG CỤ CÓ SẴN:
    from arena.model import is_degraded
    ctx.state           -> dict tuỳ bạn dùng để đếm số lần thử lại
    ctx.tools.calls     -> số lượt gọi công cụ đã dùng (kể cả submit)
    ctx.max_tool_calls  -> ngân sách của brief, hoặc None

Cài đặt:  ReActAgent(..., middleware=[..., Retry()])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

import re
import time

from arena.model import is_degraded  # noqa: F401  (dùng trong phần TODO)
from arena.tools import ToolResult

from harness.middleware import Middleware

#: Tổng số lần thử, tính cả lần đầu.
DEFAULT_MAX_ATTEMPTS = 3

#: Số lượt để dành cho `submit` mà agent vẫn còn phải gọi.
DEFAULT_RESERVE = 1

#: Số lần thử một LƯỢT GỌI MODEL hỏng (kể cả lần đầu). Endpoint thật trả
#: 503/429/timeout theo từng lúc: một lần 503 làm `RealModel.complete`
#: raise, và vì hook không được bọc try/except nào ở ngoài, CẢ BRIEF chết
#: và chấm 0.00 — mất trọn 100 điểm cho một lỗi hạ tầng thoáng qua.
#: Lượt gọi model KHÔNG tiêu ngân sách công cụ, nên thử lại ở đây rẻ hơn
#: nhiều so với `wrap_tool_call`; chỉ tốn thời gian trong hạn wall-clock.
DEFAULT_MODEL_ATTEMPTS = 4

#: Nghỉ giữa hai lần gọi model (giây), nhân đôi sau mỗi lần.
DEFAULT_MODEL_BACKOFF = 1.5

#: Dấu hiệu lỗi THOÁNG QUA trong thông điệp lỗi của endpoint. Lỗi cấu hình
#: (401/403/404, thiếu khoá) thì thử lại vô ích — để nó raise ngay.
TRANSIENT_MARKERS = (
    "500", "502", "503", "504", "429",
    "timeout", "timed out", "temporarily", "unavailable", "overload",
    "rate limit", "connection", "reset", "refused", "eof",
)

# ---------------------------------------------------------------------------
# THỬ LẠI Ở MỨC *NỘI DUNG*: câu trích bị cắt cụt (quote repair)
# ---------------------------------------------------------------------------
#
# Đo trên endpoint thật (`gpt-oss:120b-cloud`, 9 brief công khai): 5/9 brief
# có precision 1.0 mà recall 0.0. Nguyên nhân giống hệt nhau ở cả 5 —
# **model chép ĐÚNG NGUYÊN VĂN nhưng chỉ chép CÂU ĐẦU của dòng**, trong khi
# `required_facts[i]["claim"]` là TRỌN DÒNG. `scorer._covers` đòi đủ mọi
# token số và >= 60% token chữ của fact, nên một câu trích thiếu vế sau
# ("… Tỷ lệ ngoại lệ tối đa là 10% …") được chấm SUPPORTED mà vẫn phủ 0 fact
# -> grounding = 55 * recall * precision = 0.
#
# Không lớp `after_agent` nào chữa được: nối thêm phần thiếu LẤY TỪ CORPUS là
# sửa chữ claim -> mất provenance (`NOT_FROM_MODEL`, phạt 1.5). Chỉ có một
# cách hợp lệ: **bắt chính model viết lại trọn dòng**. `wrap_model_call` được
# phép gọi `call(...)` nhiều lần ("call it more than once to implement a
# model-level retry" — `harness/middleware.py`), và runner chỉ đóng dấu
# `model_call` cho response TRẢ VỀ, nên lượt hỏi lại không tính vào ngân sách
# token/công cụ; nó chỉ tốn thời gian trong hạn wall-clock.
#
# Hai khiếm khuyết được bắt, cùng một lượt hỏi lại:
#   (1) TRUNCATED — câu trích là substring của một dòng dài hơn đã đọc.
#   (2) PARAPHRASE — câu trích không nằm trong dòng nào; tìm dòng đã đọc
#       giống nó nhất (trùng token) và bảo model chép lại nguyên văn.

#: Số lượt hỏi lại nội dung cho MỘT lượt chạy. Nhỏ và cứng: mỗi lượt là một
#: vòng gọi endpoint thật, và quá hai lượt thì brief bắt đầu chạm trần thời
#: gian (`budget.max_seconds`, thường 60s).
DEFAULT_REPAIR_ROUNDS = 2

#: Dòng ngắn hơn thế này không đáng trích (tiêu đề, dòng trống, số hiệu).
MIN_LINE_CHARS = 40

#: Trần `scorer.MAX_CLAIM_CHARS` là 500; chừa biên an toàn.
MAX_LINE_CHARS = 480

#: Câu trích phải NGẮN HƠN dòng gốc ít nhất ngần này ký tự thì mới coi là
#: "bị cắt cụt". Dưới ngưỡng đó thường chỉ là thiếu một dấu chấm.
MIN_MISSING_CHARS = 12

#: Tỷ lệ token trùng tối thiểu để coi một dòng là bản gốc của câu paraphrase.
PARAPHRASE_RATIO = 0.6

#: Một claim ngắn hơn thế này là dòng vụn (tiêu đề, mã ticket, trạng thái)
#: chứ không phải dữ kiện — xem `_thin`.
SUBSTANTIVE_CLAIM_CHARS = 60

#: Số lần được ép model đi tìm thêm thay vì chốt non, trong một lượt chạy.
DEFAULT_DEEPEN_ROUNDS = 1

#: Phải còn ngần này lượt công cụ (một search + một submit) thì mới ép tìm.
DEEPEN_RESERVE = 2

#: Sàn cho `k` của `search`. Trần của tầng công cụ là `agent.MAX_SEARCH_K`
#: (20); model luôn xin 5 và tài liệu đích hay nằm ở hạng 6-10.
SEARCH_K_FLOOR = 10

#: Phải còn ngần này lượt công cụ thì mới tiêu một lượt cho `_fanout`
#: (lượt fetch_doc tiếp theo + lượt submit).
FANOUT_RESERVE = 3

_WORD_RE = re.compile(r"\w+", re.UNICODE)

_TOPIC_RE = re.compile(r"(?:Chủ đề|Tiêu đề|Nội dung yêu cầu)\s*:\s*([^\n|]+)")


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


class Retry(Middleware):
    """Gọi lại một lượt công cụ trả về kết quả hỏng hoặc suy giảm."""

    name = "retry"

    def __init__(
        self,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        reserve: int = DEFAULT_RESERVE,
        model_attempts: int = DEFAULT_MODEL_ATTEMPTS,
        model_backoff: float = DEFAULT_MODEL_BACKOFF,
        repair_rounds: int = DEFAULT_REPAIR_ROUNDS,
        deepen_rounds: int = DEFAULT_DEEPEN_ROUNDS,
    ) -> None:
        self.max_attempts = max(1, int(max_attempts))
        self.reserve = max(0, int(reserve))
        self.model_attempts = max(1, int(model_attempts))
        self.model_backoff = max(0.0, float(model_backoff))
        self.repair_rounds = max(0, int(repair_rounds))
        self.deepen_rounds = max(0, int(deepen_rounds))

    # -- lượt gọi MODEL ------------------------------------------------

    def _transient(self, exc: BaseException) -> bool:
        text = f"{type(exc).__name__}: {exc}".casefold()
        return any(marker in text for marker in TRANSIENT_MARKERS)

    # -- SỬA CÂU TRÍCH BỊ CẮT CỤT --------------------------------------

    def _observed_lines(self, ctx):
        """(dòng gốc, dòng đã chuẩn hoá, doc_id) của MỌI tài liệu lượt chạy
        chứng minh được là đã đọc. Cùng tiêu chí `_observed_ids` của
        `citation_checker`: trích một tài liệu chưa đọc bị chấm
        UNRETRIEVED (0.75), nặng hơn cả MISATTRIBUTED."""
        seen = ctx.observed_text
        cached = ctx.state.get("_rp_lines")
        if cached is not None and cached[0] == len(seen):
            return cached[1]
        out = []
        for doc in (ctx.corpus.docs if ctx.corpus is not None else []):
            if not (doc.doc_id in seen or (len(doc.body) > 40 and doc.body[:120] in seen)):
                continue
            for line in doc.body.split("\n"):
                line = line.strip()
                if MIN_LINE_CHARS <= len(line) <= MAX_LINE_CHARS:
                    out.append((line, _norm(line), doc.doc_id))
        ctx.state["_rp_lines"] = (len(seen), out)
        return out

    def _defects(self, claims, lines):
        """[(câu model viết, dòng đầy đủ, doc_id, kiểu)] cần viết lại."""
        found = []
        for claim in claims:
            if not isinstance(claim, dict):
                continue
            text = claim.get("text")
            if not isinstance(text, str) or len(text.strip()) < 12:
                continue
            target = _norm(text)
            # (1) BỊ CẮT CỤT: nằm gọn trong một dòng dài hơn hẳn.
            best = None
            for line, norm_line, doc_id in lines:
                if target in norm_line and len(norm_line) - len(target) >= MIN_MISSING_CHARS:
                    if best is None or len(norm_line) < len(best[1]):
                        best = (line, norm_line, doc_id)
            if best is not None:
                found.append((text, best[0], best[2], "truncated"))
                continue
            if any(target in norm_line for _, norm_line, _ in lines):
                continue  # đã là trích dẫn trọn vẹn của một dòng
            # (2) PARAPHRASE: không dòng nào chứa câu này.
            tokens = set(_WORD_RE.findall(target))
            if not tokens:
                continue
            pick, score = None, 0.0
            for line, norm_line, doc_id in lines:
                line_tokens = set(_WORD_RE.findall(norm_line))
                if not line_tokens:
                    continue
                ratio = len(tokens & line_tokens) / len(tokens)
                if ratio > score:
                    pick, score = (line, doc_id), ratio
            if pick is not None and score >= PARAPHRASE_RATIO:
                found.append((text, pick[0], pick[1], "paraphrase"))
        return found

    def _repair_prompt(self, defects) -> str:
        blocks = []
        for index, (written, line, doc_id, kind) in enumerate(defects, 1):
            why = (
                "câu này mới là MỘT PHẦN của dòng tài liệu"
                if kind == "truncated"
                else "câu này KHÔNG khớp nguyên văn dòng nào trong tài liệu đã đọc"
            )
            blocks.append(
                f"{index}. Bạn đã viết: «{written}»\n"
                f"   Vấn đề: {why}. Dòng ĐẦY ĐỦ trong {doc_id} là:\n"
                f"   «{line}»"
            )
        return (
            "KIỂM TRA LẠI TRƯỚC KHI CHỐT — chưa được nộp.\n"
            "Câu trích chỉ được tính điểm khi trùng NGUYÊN VĂN và TRỌN VẸN một "
            "dòng của tài liệu, từ chữ đầu tiên tới chữ cuối cùng của dòng. "
            "Các câu trích sau đây chưa đạt:\n\n"
            + "\n".join(blocks)
            + "\n\nHãy viết lại DÒNG KẾT LUẬN (FINAL:) một lần nữa, giữ nguyên "
            "mọi thứ khác, nhưng mỗi phần tử claims dùng ĐÚNG dòng đầy đủ ở "
            "trên (chép trọn cả dòng, đủ mọi câu, đủ mọi con số, không thêm "
            "không bớt một ký tự nào) và doc_id đúng của dòng đó. Trường answer "
            "phải nhắc lại đầy đủ mọi con số vừa trích. Chỉ in đúng một dòng "
            "bắt đầu bằng FINAL: và JSON trên cùng dòng đó, không viết gì thêm."
        )

    def _payload(self, text):
        """Payload báo cáo của một FINAL trong `text`, hoặc None."""
        try:
            from harness.agent import _canonicalise, _is_report_payload
            from arena.model import parse_output
        except Exception:  # pragma: no cover - harness luôn có sẵn
            return None
        try:
            parsed = parse_output(_canonicalise(text))
        except Exception:  # pragma: no cover - phòng thủ
            return None
        if parsed.kind != "final" or not isinstance(parsed.final, dict):
            return None
        return parsed.final if _is_report_payload(parsed.final) else None

    # -- CHỐT QUÁ SỚM: bằng chứng còn mỏng thì chưa cho kết luận --------

    def _thin(self, payload) -> bool:
        """FINAL này kết luận trên bằng chứng MỎNG hay không?

        Hai hình dạng, đo được trên endpoint thật:
          * `claims` rỗng (model bỏ cuộc: pub-08, pub-09 — abstain ngay sau
            một lượt search trượt, dù tài liệu chứa câu trả lời có thật);
          * chỉ trích được những dòng vụn (pub-03 trích đúng nguyên văn
            "Mã ticket: 48213 | Trạng thái: Đã đóng" — 38 ký tự, không
            chứa dữ kiện nào).
        Cả hai đều là "tìm một lần, trượt, chốt luôn" — đúng thứ mà bộ
        brief riêng chấm, nên đáng tiêu thêm một lượt công cụ.
        """
        claims = payload.get("claims")
        if not isinstance(claims, list) or not claims:
            return True
        for claim in claims:
            if isinstance(claim, dict) and isinstance(claim.get("text"), str):
                if len(claim["text"].strip()) >= SUBSTANTIVE_CLAIM_CHARS:
                    return False
        return True

    def _topics(self, ctx):
        """Chủ đề/tiêu đề nội bộ đọc được trong quan sát — nguyên liệu cho
        một truy vấn khác hẳn truy vấn cũ."""
        found = []
        for match in _TOPIC_RE.finditer(ctx.observed_text):
            topic = " ".join(match.group(1).split())[:80]
            if topic and topic not in found:
                found.append(topic)
        return found[:5]

    def _deepen(self, ctx, call, messages, response):
        """Bắt model tìm lại bằng thuật ngữ khác thay vì chốt non.

        Lượt hỏi lại này KHÔNG tiêu ngân sách công cụ (nó chỉ là một vòng
        gọi model); lượt `search` mà model gọi sau đó thì có, nên chỉ chạy
        khi ngân sách còn chỗ cho cả search lẫn `submit`.
        """
        if self.deepen_rounds <= 0:
            return response
        if ctx.state.get("deepen_used", 0) >= self.deepen_rounds:
            return response
        limit = ctx.max_tool_calls
        if limit is not None and ctx.tools.calls > limit - DEEPEN_RESERVE:
            return response
        payload = self._payload(response.text)
        if payload is None or not self._thin(payload):
            return response

        used = ctx.state.get("queries", [])
        topics = self._topics(ctx)
        nudge = (
            "CHƯA ĐƯỢC KẾT LUẬN — bằng chứng bạn đang có quá mỏng: chưa trích "
            "được dòng tài liệu nào tự nó trả lời câu hỏi.\n"
            "Câu hỏi hầu như không bao giờ dùng cùng từ ngữ với tài liệu chứa "
            "câu trả lời, và tài liệu đó thường KHÔNG nằm trong kết quả tìm "
            "kiếm đầu tiên. Kho tài liệu có nhiều LOẠI văn bản khác nhau cho "
            "cùng một chủ đề: 'Tài liệu chính sách nội bộ', 'Báo cáo nội bộ', "
            "'Câu hỏi thường gặp', 'Ghi chú vận hành'.\n"
            + (f"Truy vấn đã dùng (đừng lặp lại): {'; '.join(used[-6:])}\n" if used else "")
            + (f"Chủ đề đọc được trong tài liệu đã xem: {'; '.join(topics)}\n" if topics else "")
            + "Lượt này hãy trả lời bằng MỘT dòng ACTION gọi search với truy vấn "
            "MỚI, đặt theo thuật ngữ nội bộ (tên chủ đề, tên phòng ban, tên loại "
            "văn bản) chứ không phải theo chữ trong câu hỏi. Sau đó fetch_doc "
            "tài liệu hứa hẹn nhất rồi mới kết luận. Không viết FINAL ở lượt này."
        )
        try:
            candidate = call(list(messages) + [
                {"role": "assistant", "content": response.text},
                {"role": "user", "content": nudge},
            ])
        except BaseException as exc:  # noqa: BLE001
            if type(exc).__name__ == "RunAborted" or isinstance(
                exc, (KeyboardInterrupt, SystemExit)
            ):
                raise
            return response
        ctx.state["deepen_used"] = ctx.state.get("deepen_used", 0) + 1
        if not isinstance(getattr(candidate, "text", None), str) or not candidate.text.strip():
            return response
        # Nhận bản mới khi nó là một ACTION (đi tìm tiếp) hoặc một FINAL dày
        # hơn hẳn. Một FINAL vẫn mỏng thì giữ bản cũ: bằng nhau thì bản cũ
        # đã được `_repair` soi rồi.
        new_payload = self._payload(candidate.text)
        if new_payload is None:
            return candidate  # ACTION — vòng lặp agent đi tìm tiếp
        if self._thin(new_payload):
            return response
        return candidate

    def _repair(self, ctx, call, messages, response):
        """Bắt model chép lại trọn dòng. Trả về response tốt hơn, hoặc
        chính `response` nếu không có gì để sửa / lượt sửa không khá hơn."""
        if self.repair_rounds <= 0 or ctx.corpus is None:
            return response
        lines = self._observed_lines(ctx)
        if not lines:
            return response
        history = list(messages)
        current = response
        for _ in range(self.repair_rounds):
            payload = self._payload(current.text)
            if payload is None:
                return current
            claims = payload.get("claims")
            if not isinstance(claims, list) or not claims:
                return current
            defects = self._defects(claims, lines)
            if not defects:
                return current
            history = history + [
                {"role": "assistant", "content": current.text},
                {"role": "user", "content": self._repair_prompt(defects)},
            ]
            try:
                candidate = call(history)
            except BaseException as exc:  # noqa: BLE001
                if type(exc).__name__ == "RunAborted" or isinstance(
                    exc, (KeyboardInterrupt, SystemExit)
                ):
                    raise
                return current
            ctx.state["quote_repairs"] = ctx.state.get("quote_repairs", 0) + 1
            new_payload = self._payload(candidate.text)
            if new_payload is None:
                # Lượt sửa không cho ra FINAL dùng được -> giữ bản cũ.
                return current
            new_claims = new_payload.get("claims")
            if not isinstance(new_claims, list) or not new_claims:
                return current
            if len(self._defects(new_claims, lines)) >= len(defects):
                # Không khá hơn: đừng đánh đổi một FINAL đang tốt lấy một
                # bản viết lại có thể tệ hơn.
                return current
            current = candidate
        return current

    def wrap_model_call(self, ctx, call, messages):
        delay = self.model_backoff
        for attempt in range(1, self.model_attempts + 1):
            try:
                response = self._repair(ctx, call, messages, call(messages))
                return self._deepen(ctx, call, messages, response)
            except BaseException as exc:  # noqa: BLE001
                # `RunAborted` là kill switch của giám khảo (BaseException,
                # KHÔNG phải Exception) — không bao giờ nuốt nó.
                if type(exc).__name__ == "RunAborted" or isinstance(
                    exc, (KeyboardInterrupt, SystemExit)
                ):
                    raise
                if attempt >= self.model_attempts or not self._transient(exc):
                    raise
                ctx.state["model_retries"] = ctx.state.get("model_retries", 0) + 1
                ctx.state.setdefault("model_retry_errors", []).append(str(exc)[:200])
                if delay:
                    time.sleep(delay)
                    delay *= 2

    # -- MỘT LƯỢT TÌM TRƯỢT CŨNG LÀ MỘT QUAN SÁT HỎNG -------------------
    #
    # Cùng logic với phần còn lại của lớp này: một `search` trả về 200 OK
    # mà KHÔNG chứa tài liệu có câu trả lời là một quan sát suy giảm mà
    # model không có cách nào nhận ra — nó đi tiếp và trả lời bằng tài liệu
    # gần đúng nhất trong top-5. Hai cách chữa, cùng chỗ, cùng lượt:
    #
    #   (1) NỚI k. Tầng công cụ cho tới `MAX_SEARCH_K` = 20, model luôn xin
    #       5. Đo trên corpus seed 42: `doc-0017` (đáp án pub-08) đứng hạng
    #       7 với truy vấn theo chủ đề — k=5 không bao giờ thấy nó.
    #   (2) TÌM THÊM BẰNG CHÍNH CÂU HỎI. Model diễn giải câu hỏi trước khi
    #       tìm, và bản diễn giải làm rơi mất tài liệu đích: truy vấn
    #       nguyên văn câu hỏi đưa `doc-0023` (pub-03) lên hạng 4 và
    #       `doc-0101` (pub-09) lên hạng 3, còn truy vấn của model thì
    #       không thấy cái nào. Chỉ chạy MỘT lần trong lượt chạy và chỉ khi
    #       ngân sách còn chỗ — `budget_policy` nằm NGOÀI hook này nên nó
    #       không chặn được lượt gọi thêm, phải tự kiểm.

    def _merge_search(self, first, second):
        """Nối kết quả hai lượt search thành MỘT mảng JSON, khử trùng lặp."""
        import json

        try:
            left = json.loads(first.content)
            right = json.loads(second.content)
        except Exception:  # pragma: no cover - quan sát bị nhiễu/cắt
            return first
        if not isinstance(left, list) or not isinstance(right, list):
            return first
        seen = {d.get("doc_id") for d in left if isinstance(d, dict)}
        merged = list(left)
        for item in right:
            if isinstance(item, dict) and item.get("doc_id") not in seen:
                merged.append(item)
                seen.add(item.get("doc_id"))
        return ToolResult(
            ok=first.ok, content=json.dumps(merged, ensure_ascii=False), error=first.error
        )

    def _fanout(self, ctx, call, result):
        if ctx.state.get("fanout_done"):
            return result
        question = ctx.question.strip()
        if not question or not result.ok:
            return result
        limit = ctx.max_tool_calls
        if limit is not None and ctx.tools.calls > limit - FANOUT_RESERVE:
            return result
        used = ctx.state.get("queries", [])
        if any(_norm(question) == _norm(q) for q in used):
            return result
        ctx.state["fanout_done"] = True
        extra = call("search", {"query": question[:300], "k": SEARCH_K_FLOOR})
        if not extra.ok or is_degraded(extra.content):
            return result
        return self._merge_search(result, extra)

    def wrap_tool_call(self, ctx, call, name, args):
        # Truy vấn đã dùng: `_deepen` đọc lại để cấm model lặp truy vấn.
        if name == "search" and isinstance(args, dict):
            query = args.get("query")
            if isinstance(query, str) and query.strip():
                ctx.state.setdefault("queries", []).append(query.strip()[:120])
            k = args.get("k")
            k = k if isinstance(k, int) and not isinstance(k, bool) else 5
            if k < SEARCH_K_FLOOR:
                args = dict(args)
                args["k"] = SEARCH_K_FLOOR
        result = call(name, args)
        attempts = 1
        while attempts < self.max_attempts and ((not result.ok) or is_degraded(result.content)):
            limit = ctx.max_tool_calls
            if limit is not None and ctx.tools.calls >= limit - self.reserve:
                break
            result = call(name, args)
            attempts += 1
        ctx.state["retry_attempts"] = ctx.state.get("retry_attempts", 0) + attempts
        if name == "search":
            result = self._fanout(ctx, call, result)
        return result
