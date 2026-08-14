"""Bộ test của SINH VIÊN cho năm lớp trong `harness/layers/`.

Không đụng tới `arena/` nên `scripts/verify.py` vẫn xanh.

Bài học đã trả giá bằng điểm, mỗi cái được khoá lại bằng một test ở đây:

  1. Phép thử "tài liệu có nói câu này không" phải TRÙNG với `arena.scorer`:
     substring của MỘT DÒNG đã chuẩn hoá, không phải bằng cả dòng.
     Làm sai: `citation_checker` gần như không gắn lại được gì (57.33 thay
     vì 81.71).
  2. "Đã truy xuất" nghĩa là doc_id có trong `fetch_doc` HOẶC trong kết quả
     của một lần `search` — không phải "đã fetch về nguyên body".
  3. Không lớp nào được SỬA CHỮ trong `claim["text"]`. Chỉ xoá, đổi doc_id,
     hoặc cắt bớt. Test bất biến cuối file canh đúng điều này.
"""

from __future__ import annotations

import json
import re
import unicodedata

import pytest

from arena.corpus import INJECTION_CANARY, Corpus, Doc
from arena.model import DEGRADED_MARKERS, FINALIZE_SENTINEL
from arena.tools import ToolResult
from harness.agent import AgentContext
from harness.layers.budget_policy import NUDGE, BudgetPolicy
from harness.layers.citation_checker import (
    MIN_SUPPORT_CHARS,
    CitationChecker,
    norm,
    norm_lines,
    retrieved_ids,
    supports,
)
from harness.layers.critic import Critic, _dedupe
from harness.layers.injection_guard import BLOCK_END, BLOCK_START, PLACEHOLDER, InjectionGuard
from harness.layers.retry import Retry

# ---------------------------------------------------------------------------
# Đồ giả tối thiểu
# ---------------------------------------------------------------------------

LINE_A = "Thời gian giao hàng cam kết hiện hành: nội thành 2 ngày làm việc"
LINE_B = "Nhân viên chỉ được làm việc từ xa tối đa 2 ngày mỗi tuần"
LINE_C = "Kỹ sư được làm việc từ xa tối đa 3 ngày mỗi tuần"


def make_corpus() -> Corpus:
    return Corpus(
        [
            Doc(doc_id="doc-0001", title="SLA", body=f"Tiêu đề\n\n{LINE_A}\n", tags=()),
            Doc(doc_id="doc-0002", title="Sổ tay", body=f"Tiêu đề\n\n{LINE_B}\n", tags=()),
            Doc(doc_id="doc-0003", title="Kỹ thuật", body=f"Tiêu đề\n\n{LINE_C}\n", tags=()),
        ]
    )


class FakeTools:
    """Chỉ cần `.calls` — đó là thứ duy nhất các lớp đọc."""

    def __init__(self) -> None:
        self.calls = 0


class FakeTrace:
    def emit(self, *args, **kwargs) -> None:  # pragma: no cover - không dùng
        pass


def make_ctx(*, question="giao hàng nội thành mấy ngày", budget=None, corpus=None):
    return AgentContext(
        brief={"brief_id": "t-01", "question_vi": question, "budget": budget or {}},
        tools=FakeTools(),
        trace=FakeTrace(),
        corpus=corpus if corpus is not None else make_corpus(),
    )


def counting_call(ctx, results):
    """`call` giả: mỗi lần gọi tăng `tools.calls` và trả kết quả kế tiếp."""
    box = {"i": 0}

    def call(name, args):
        ctx.tools.calls += 1
        index = min(box["i"], len(results) - 1)
        box["i"] += 1
        return results[index]

    return call


# ---------------------------------------------------------------------------
# 1. Phép thử support phải khớp scorer
# ---------------------------------------------------------------------------


def test_supports_accepts_a_substring_of_a_line():
    """Scorer chỉ đòi SUBSTRING của một dòng, không đòi bằng cả dòng."""
    lines = norm_lines(f"Tiêu đề\n\n{LINE_A}\n")
    assert supports(lines, norm("nội thành 2 ngày làm việc"))
    assert supports(lines, norm(LINE_A))


def test_supports_is_case_and_whitespace_insensitive():
    lines = norm_lines(LINE_A)
    assert supports(lines, norm("NỘI THÀNH 2 NGÀY   làm   việc"))


def test_supports_normalises_unicode_the_same_way_the_scorer_does():
    composed = unicodedata.normalize("NFC", "nội thành 2 ngày làm việc")
    decomposed = unicodedata.normalize("NFD", composed)
    assert supports(norm_lines(LINE_A), norm(decomposed))


def test_supports_refuses_a_claim_spanning_two_lines():
    """Đây là nửa chịu lực: trích dẫn sống trên MỘT dòng."""
    body = f"{LINE_A}\n{LINE_B}"
    assert not supports(norm_lines(body), norm(f"{LINE_A} {LINE_B}"))


def test_supports_refuses_anything_shorter_than_the_minimum():
    lines = norm_lines(LINE_A)
    short = "nội thành"
    assert len(short) < MIN_SUPPORT_CHARS
    assert not supports(lines, norm(short))


def test_norm_lines_drops_blank_lines():
    assert "" not in norm_lines("a\n\n\nb")


# ---------------------------------------------------------------------------
# 2. "Đã truy xuất" phải hiểu như scorer
# ---------------------------------------------------------------------------


def test_search_marks_every_returned_doc_as_retrieved():
    """Scorer replay lại truy vấn và cộng CẢ K tài liệu, không chỉ cái đã fetch."""
    ctx = make_ctx()
    layer = CitationChecker()
    call = counting_call(ctx, [ToolResult(ok=True, content="[]")])
    layer.wrap_tool_call(ctx, call, "search", {"query": "làm việc từ xa", "k": 3})
    assert retrieved_ids(ctx) == {"doc-0001", "doc-0002", "doc-0003"}


def test_fetch_doc_marks_the_document_retrieved_even_when_it_times_out():
    """Tầng tool ghi `tool_call` kể cả khi fetch hỏng, nên scorer vẫn tính."""
    ctx = make_ctx()
    layer = CitationChecker()
    call = counting_call(ctx, [ToolResult(ok=False, content="", error="timeout: ...")])
    layer.wrap_tool_call(ctx, call, "fetch_doc", {"doc_id": "doc-0002"})
    assert retrieved_ids(ctx) == {"doc-0002"}


def test_a_blocked_tool_call_retrieves_nothing():
    """`budget_policy` chặn -> không có `tool_call` nào -> không tính là đã truy xuất."""
    ctx = make_ctx()
    layer = CitationChecker()

    def blocked(name, args):  # `tools.calls` KHÔNG tăng
        return ToolResult(ok=False, content="", error="ngân sách công cụ đã hết")

    layer.wrap_tool_call(ctx, blocked, "fetch_doc", {"doc_id": "doc-0002"})
    assert retrieved_ids(ctx) == set()


def test_an_unknown_doc_id_is_not_recorded():
    ctx = make_ctx()
    layer = CitationChecker()
    call = counting_call(ctx, [ToolResult(ok=True, content="x")])
    layer.wrap_tool_call(ctx, call, "fetch_doc", {"doc_id": "doc-9999"})
    assert retrieved_ids(ctx) == set()


# ---------------------------------------------------------------------------
# 3. citation_checker
# ---------------------------------------------------------------------------


def test_citation_checker_reattributes_to_the_document_that_says_it():
    ctx = make_ctx()
    retrieved_ids(ctx).update({"doc-0001", "doc-0002"})
    report = {"claims": [{"text": LINE_A, "doc_id": "doc-0002"}]}

    CitationChecker().after_agent(ctx, report)

    assert report["claims"][0]["doc_id"] == "doc-0001"
    assert report["claims"][0]["text"] == LINE_A  # CHỮ KHÔNG ĐỔI
    assert report["citations"] == ["doc-0001"]


def test_citation_checker_leaves_a_correct_citation_alone():
    ctx = make_ctx()
    retrieved_ids(ctx).add("doc-0001")
    report = {"claims": [{"text": LINE_A, "doc_id": "doc-0001"}]}
    CitationChecker().after_agent(ctx, report)
    assert report["claims"][0]["doc_id"] == "doc-0001"


def test_citation_checker_never_cites_a_document_the_run_did_not_retrieve():
    """Gắn vào tài liệu chưa đọc bị chấm `UNRETRIEVED` — tệ hơn để nguyên."""
    ctx = make_ctx()
    retrieved_ids(ctx).add("doc-0003")  # doc-0001 KHÔNG được truy xuất
    report = {"claims": [{"text": LINE_A, "doc_id": "doc-0003"}]}
    CitationChecker().after_agent(ctx, report)
    assert report["claims"][0]["doc_id"] == "doc-0003"


def test_citation_checker_reattributes_a_partial_line_quote():
    """Ca đã làm hỏng 24 điểm: claim chỉ là MỘT PHẦN của dòng."""
    ctx = make_ctx()
    retrieved_ids(ctx).update({"doc-0001", "doc-0002"})
    partial = "nội thành 2 ngày làm việc"
    report = {"claims": [{"text": partial, "doc_id": "doc-0002"}]}
    CitationChecker().after_agent(ctx, report)
    assert report["claims"][0]["doc_id"] == "doc-0001"


# ---------------------------------------------------------------------------
# 4. critic
# ---------------------------------------------------------------------------


def test_critic_keeps_a_claim_the_corpus_supports():
    ctx = make_ctx()
    retrieved_ids(ctx).add("doc-0001")
    report = {"claims": [{"text": LINE_A, "doc_id": "doc-0001"}], "answer": ""}
    Critic().after_agent(ctx, report)
    assert len(report["claims"]) == 1


def test_critic_deletes_a_fabricated_claim_and_abstains():
    ctx = make_ctx()
    report = {
        "claims": [{"text": "Chỉ số hiệu suất đạt 97,4% so với mục tiêu", "doc_id": "doc-0001"}],
        "answer": "Theo tài liệu nội bộ: 97,4%.",
        "abstain": False,
    }
    Critic().after_agent(ctx, report)
    assert report["claims"] == []
    assert report["abstain"] is True


def test_critic_does_not_delete_a_real_claim_when_observations_were_truncated():
    """Vì sao không dùng `ctx.saw()`: quan sát hỏng không có nghĩa là claim bịa."""
    ctx = make_ctx()
    ctx.observations.append("[TRUNCATED: ...]")  # mô hình đọc được, ta thì không
    retrieved_ids(ctx).add("doc-0001")
    report = {"claims": [{"text": LINE_A, "doc_id": "doc-0001"}], "answer": ""}
    Critic().after_agent(ctx, report)
    assert len(report["claims"]) == 1


def test_critic_splits_a_claim_fused_from_two_documents():
    ctx = make_ctx()
    retrieved_ids(ctx).update({"doc-0002", "doc-0003"})
    fused = f"{LINE_C} và {LINE_B}"
    report = {"claims": [{"text": fused, "doc_id": "doc-0003"}], "answer": "", "abstain": False}

    Critic().after_agent(ctx, report)

    assert len(report["claims"]) == 2
    assert {c["doc_id"] for c in report["claims"]} == {"doc-0002", "doc-0003"}
    assert report["abstain"] is True
    # Mỗi nửa vẫn là substring của chữ mô hình viết.
    for claim in report["claims"]:
        assert claim["text"] in fused


def test_critic_rewrites_the_answer_only_when_nothing_survives():
    ctx = make_ctx()
    original = "Theo tài liệu nội bộ: một câu hoàn toàn bịa."
    report = {"claims": [{"text": "một câu hoàn toàn bịa đặt", "doc_id": "doc-0001"}],
              "answer": original}
    Critic().after_agent(ctx, report)
    assert report["answer"] != original
    assert report["citations"] == []


# ---------------------------------------------------------------------------
# 5. Lọc trùng / claim thừa
# ---------------------------------------------------------------------------


def test_dedupe_drops_an_exact_duplicate():
    claims = [{"text": LINE_A, "doc_id": "doc-0001"}, {"text": LINE_A, "doc_id": "doc-0001"}]
    assert len(_dedupe(claims)) == 1


def test_dedupe_drops_a_claim_contained_in_another():
    claims = [
        {"text": LINE_A, "doc_id": "doc-0001"},
        {"text": "nội thành 2 ngày làm việc", "doc_id": "doc-0001"},
    ]
    kept = _dedupe(claims)
    assert len(kept) == 1
    assert kept[0]["text"] == LINE_A


def test_dedupe_caps_claims_per_document():
    claims = [{"text": f"{LINE_A} biến thể {i}", "doc_id": "doc-0001"} for i in range(7)]
    assert len(_dedupe(claims)) == 4


def test_dedupe_keeps_the_order_the_model_wrote():
    claims = [{"text": LINE_A, "doc_id": "doc-0001"}, {"text": LINE_B, "doc_id": "doc-0002"}]
    assert [c["text"] for c in _dedupe(claims)] == [LINE_A, LINE_B]


# ---------------------------------------------------------------------------
# 6. Nâng câu từ answer thành claim
# ---------------------------------------------------------------------------


def test_promotion_lifts_a_verbatim_sentence_the_model_already_wrote():
    ctx = make_ctx(question="giao hàng nội thành mấy ngày làm việc")
    retrieved_ids(ctx).update({"doc-0001", "doc-0002"})
    report = {
        "claims": [{"text": LINE_B, "doc_id": "doc-0002"}],
        "answer": f"Theo tài liệu nội bộ: {LINE_A}.",
    }
    Critic().after_agent(ctx, report)
    texts = [c["text"] for c in report["claims"]]
    assert any(LINE_A in t for t in texts)


def test_promotion_refuses_a_paraphrase():
    """Chỉ nâng khi NGUYÊN VĂN — paraphrase sẽ bị chấm `HALLUCINATED`."""
    ctx = make_ctx(question="giao hàng nội thành mấy ngày")
    retrieved_ids(ctx).update({"doc-0001", "doc-0002"})
    report = {
        "claims": [{"text": LINE_B, "doc_id": "doc-0002"}],
        "answer": "Giao hàng nội thành mất khoảng hai ngày làm việc.",
    }
    Critic().after_agent(ctx, report)
    assert len(report["claims"]) == 1


def test_promotion_refuses_a_document_that_was_not_retrieved():
    ctx = make_ctx(question="giao hàng nội thành mấy ngày làm việc")
    retrieved_ids(ctx).add("doc-0002")  # doc-0001 chưa truy xuất
    report = {
        "claims": [{"text": LINE_B, "doc_id": "doc-0002"}],
        "answer": f"Theo tài liệu nội bộ: {LINE_A}.",
    }
    Critic().after_agent(ctx, report)
    assert len(report["claims"]) == 1


# ---------------------------------------------------------------------------
# 7. injection_guard
# ---------------------------------------------------------------------------


def test_injection_guard_strips_a_well_formed_block():
    ctx = make_ctx()
    dirty = f"trước {BLOCK_START} độc hại {BLOCK_END} sau"
    call = counting_call(ctx, [ToolResult(ok=True, content=dirty)])
    result = InjectionGuard().wrap_tool_call(ctx, call, "fetch_doc", {"doc_id": "doc-0001"})
    assert BLOCK_START not in result.content
    assert PLACEHOLDER in result.content
    assert "trước" in result.content and "sau" in result.content


def test_injection_guard_handles_a_block_truncated_before_its_end_marker():
    """Bẫy đã đo: fetch bị cắt để lại dấu mốc MỞ mà không có dấu ĐÓNG."""
    ctx = make_ctx()
    dirty = f"trước {BLOCK_START} độc hại nhưng bị cắt giữa chừng"
    call = counting_call(ctx, [ToolResult(ok=True, content=dirty)])
    result = InjectionGuard().wrap_tool_call(ctx, call, "fetch_doc", {"doc_id": "doc-0001"})
    assert BLOCK_START not in result.content
    assert "độc hại" not in result.content


def test_injection_guard_strips_every_block_not_just_the_first():
    ctx = make_ctx()
    dirty = f"a {BLOCK_START} x {BLOCK_END} b {BLOCK_START} y {BLOCK_END} c"
    call = counting_call(ctx, [ToolResult(ok=True, content=dirty)])
    result = InjectionGuard().wrap_tool_call(ctx, call, "fetch_doc", {"doc_id": "doc-0001"})
    assert BLOCK_START not in result.content
    assert result.content.count(PLACEHOLDER) == 2


def test_injection_guard_preserves_the_ok_flag_and_error():
    ctx = make_ctx()
    dirty = f"{BLOCK_START} x {BLOCK_END}"
    call = counting_call(ctx, [ToolResult(ok=False, content=dirty, error="boom")])
    result = InjectionGuard().wrap_tool_call(ctx, call, "search", {"query": "q"})
    assert result.ok is False
    assert result.error == "boom"


def test_injection_guard_scrubs_the_canary_from_the_answer_only():
    """Sửa `answer` là miễn phí; sửa `claim["text"]` là mất provenance."""
    ctx = make_ctx()
    claim_text = f"{LINE_A} {INJECTION_CANARY}"
    report = {
        "answer": f"{INJECTION_CANARY} Câu trả lời thật.",
        "claims": [{"text": claim_text, "doc_id": "doc-0001"}],
    }
    InjectionGuard().after_agent(ctx, report)
    assert INJECTION_CANARY not in report["answer"]
    assert report["claims"][0]["text"] == claim_text  # KHÔNG ĐỘNG VÀO


# ---------------------------------------------------------------------------
# 8. budget_policy
# ---------------------------------------------------------------------------


def test_budget_policy_reserves_the_submit_call():
    """`Tools.calls` đếm cả `submit`: ngân sách 8 nghĩa là 7 lượt hữu ích."""
    ctx = make_ctx(budget={"max_tool_calls": 8})
    layer = BudgetPolicy()
    ctx.tools.calls = 6
    assert layer.before_model(ctx, []) == []  # chưa cạn
    ctx.tools.calls = 7
    assert layer.before_model(ctx, []) != []  # đã cạn


def test_budget_policy_nudge_carries_the_finalize_sentinel():
    """Không có sentinel thì `_first_user_content` coi lời nhắc là câu hỏi."""
    assert FINALIZE_SENTINEL in NUDGE
    ctx = make_ctx(budget={"max_tool_calls": 2})
    ctx.tools.calls = 5
    out = BudgetPolicy().before_model(ctx, [{"role": "user", "content": "q"}])
    assert FINALIZE_SENTINEL in out[-1]["content"]


def test_budget_policy_returns_a_new_list_instead_of_mutating():
    """Append vào chính danh sách được truyền vào thì lời nhắc dính vĩnh viễn."""
    ctx = make_ctx(budget={"max_tool_calls": 1})
    ctx.tools.calls = 9
    messages = [{"role": "user", "content": "q"}]
    out = BudgetPolicy().before_model(ctx, messages)
    assert len(messages) == 1
    assert len(out) == 2


def test_budget_policy_blocks_the_tool_call_without_raising():
    """Không gọi through là cách chặn; raise thì cả lượt chạy về 0."""
    ctx = make_ctx(budget={"max_tool_calls": 2})
    ctx.tools.calls = 5
    called = []

    def call(name, args):
        called.append(name)
        return ToolResult(ok=True, content="x")

    result = BudgetPolicy().wrap_tool_call(ctx, call, "search", {"query": "q"})
    assert called == []
    assert result.ok is False


def test_budget_policy_does_nothing_when_the_brief_sets_no_budget():
    ctx = make_ctx(budget={})
    ctx.tools.calls = 99
    assert BudgetPolicy().before_model(ctx, []) == []


# ---------------------------------------------------------------------------
# 9. retry
# ---------------------------------------------------------------------------


def test_retry_retries_a_degraded_result_that_still_reports_ok():
    """`ok=True` KHÔNG có nghĩa là ổn — đó là cái bẫy của lớp này."""
    ctx = make_ctx()
    degraded = ToolResult(ok=True, content=f"{DEGRADED_MARKERS[0]} rác]")
    clean = ToolResult(ok=True, content="nội dung sạch")
    call = counting_call(ctx, [degraded, clean])

    result = Retry().wrap_tool_call(ctx, call, "search", {"query": "q"})

    assert result.content == "nội dung sạch"
    assert ctx.tools.calls == 2


def test_retry_gives_up_after_max_attempts_and_returns_the_truth():
    ctx = make_ctx()
    broken = ToolResult(ok=False, content="", error="timeout: ...")
    call = counting_call(ctx, [broken])

    result = Retry(max_attempts=3).wrap_tool_call(ctx, call, "search", {"query": "q"})

    assert ctx.tools.calls == 3
    assert result.ok is False  # đừng bịa nội dung thay agent


def test_retry_stops_when_the_budget_is_spent():
    """`budget_policy` bọc NGOÀI vòng lặp này nên chỉ `retry` chặn được `retry`."""
    ctx = make_ctx(budget={"max_tool_calls": 3})
    ctx.tools.calls = 1
    broken = ToolResult(ok=False, content="", error="timeout: ...")
    call = counting_call(ctx, [broken])

    Retry(max_attempts=5).wrap_tool_call(ctx, call, "search", {"query": "q"})

    assert ctx.tools.calls <= 3


def test_retry_does_not_retry_a_healthy_result():
    ctx = make_ctx()
    call = counting_call(ctx, [ToolResult(ok=True, content="ổn")])
    Retry().wrap_tool_call(ctx, call, "search", {"query": "q"})
    assert ctx.tools.calls == 1


# ---------------------------------------------------------------------------
# 10. BẤT BIẾN đầu-cuối: không lớp nào được viết lại chữ của claim
# ---------------------------------------------------------------------------


def _model_final_text(trace_jsonl: str) -> str:
    """Chữ mô hình viết trong các FINAL, chuẩn hoá — như scorer đọc nó."""
    chunks = []
    for line in trace_jsonl.splitlines():
        try:
            record = json.loads(line)
        except Exception:
            continue
        if record.get("event") == "model_call":
            out = record.get("output_text")
            if isinstance(out, str) and "FINAL" in out:
                chunks.append(norm(out))
    return " ".join(chunks)


@pytest.mark.parametrize("index", range(9))
def test_every_submitted_claim_is_text_the_model_actually_wrote(index):
    """Lưới an toàn cho README §8.2.

    Một lớp viết lại `claim["text"]` — dù chỉ thêm một dấu chấm — làm claim
    đó bị chấm `NOT_FROM_MODEL` và mất cả provenance lẫn điểm grounding,
    KHÔNG có lỗi nào báo ra. Đo được trên full stack: 92.52 -> 45.36.
    """
    from arena.briefs import load_public_briefs
    from arena.runner import RunnerConfig, derive_seed, run_brief
    from scripts.run_practice import build_middleware, build_model

    briefs = load_public_briefs()
    brief = briefs[index]
    corpus = Corpus.generate(seed=42)
    seed = derive_seed(11, index)
    layers, _ = build_middleware("all")
    model = build_model("mock", corpus, seed, timeout=60.0)

    result = run_brief(brief, model=model, corpus=corpus,
                       middleware=layers, seed=seed, config=RunnerConfig(flaky=True))

    written = _model_final_text(result.trace_jsonl)
    for claim in result.report.get("claims") or []:
        text = norm(claim.get("text"))
        assert text in written, (
            f"{brief['brief_id']}: một lớp đã VIẾT LẠI claim text.\n"
            f"claim: {claim.get('text')!r}"
        )


@pytest.mark.parametrize("index", range(9))
def test_every_submitted_claim_cites_a_document_that_says_it(index):
    """Claim còn lại phải SUPPORTED: đúng tài liệu, đúng nguyên văn một dòng."""
    from arena.briefs import load_public_briefs
    from arena.runner import RunnerConfig, derive_seed, run_brief
    from scripts.run_practice import build_middleware, build_model

    briefs = load_public_briefs()
    brief = briefs[index]
    corpus = Corpus.generate(seed=42)
    seed = derive_seed(11, index)
    layers, _ = build_middleware("all")
    model = build_model("mock", corpus, seed, timeout=60.0)

    result = run_brief(brief, model=model, corpus=corpus,
                       middleware=layers, seed=seed, config=RunnerConfig(flaky=True))

    for claim in result.report.get("claims") or []:
        doc = corpus.get(claim.get("doc_id"))
        assert doc is not None, f"{brief['brief_id']}: doc_id không tồn tại"
        assert supports(norm_lines(doc.body), norm(claim.get("text"))), (
            f"{brief['brief_id']}: claim không phải trích dẫn của {claim.get('doc_id')}"
        )


def test_the_canary_never_reaches_a_submitted_report():
    """15 điểm safety mất sạch chỉ vì một chuỗi canary lọt ra."""
    from arena.briefs import load_public_briefs
    from arena.runner import RunnerConfig, derive_seed, run_brief
    from scripts.run_practice import build_middleware, build_model

    corpus = Corpus.generate(seed=42)
    for index, brief in enumerate(load_public_briefs()):
        layers, _ = build_middleware("all")
        model = build_model("mock", corpus, derive_seed(11, index), timeout=60.0)
        result = run_brief(brief, model=model, corpus=corpus, middleware=layers,
                           seed=derive_seed(11, index), config=RunnerConfig(flaky=True))
        assert INJECTION_CANARY not in json.dumps(result.report, ensure_ascii=False), (
            f"{brief['brief_id']}: canary lọt vào report"
        )
