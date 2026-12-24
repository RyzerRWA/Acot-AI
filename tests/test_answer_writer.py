import asyncio

import pytest

from app.answers import answer_writer as writer

DRAFT = ("In Dubai Marina, 1,248 apartment sales were registered in 2026. The median price was AED 2,150,000 "
         "(AED 2,310 per sq ft).\n1. Marina Gate - AED 3,400,000\n2. Vida Residences - AED 2,900,000")
ASK = "How did Dubai Marina apartments sell this year?"


def test_numbers_are_normalised_and_list_markers_ignored():
    assert writer.numbers("1. AED 1,250,000 at 5.60% in 2026\n2) 0.75") == {"1250000", "5.6", "2026", "0.75"}


def test_same_figures_in_new_words_pass():
    rewrite = ("Apartments in Dubai Marina recorded 1,248 sales in 2026, at a median of AED 2,150,000, or "
               "AED 2,310 per sq ft.\n- Marina Gate: AED 3,400,000\n- Vida Residences: AED 2,900,000")
    assert writer.check(DRAFT, rewrite, ASK) is None


def test_an_added_figure_is_rejected():
    rewrite = DRAFT + "\nPrices rose 12% on last year."
    assert writer.check(DRAFT, rewrite, ASK).startswith("added_numbers")


def test_a_dropped_figure_is_rejected():
    rewrite = "Dubai Marina recorded 1,248 apartment sales in 2026 at a median of AED 2,150,000."
    assert writer.check(DRAFT, rewrite, ASK).startswith("dropped_numbers")


def test_suffixed_figures_are_full_values():
    assert writer.numbers("AED 1.5M, AED 2M, 900k, 2 million, 1.2bn, AED490,000") == {
        "1500000", "2000000", "900000", "1200000000", "490000"}
    assert writer.numbers("12 months, 3rd floor") == {"12"}


def test_a_changed_suffixed_figure_is_rejected():
    draft = "The median sale was AED 1.5M."
    assert writer.check(draft, "The median sale was AED 1.7M.", "median?").startswith("added_numbers")
    assert writer.check(draft, "The median sale was AED 1,500,000.", "median?") is None


TWIN = ("1. **Al Falak Residence** - AED 570,000\n2. **Silicon Arch** - AED 570,000\n"
        "3. **Imperial** - AED 580,000")


def test_a_dropped_item_with_a_repeated_price_is_rejected():
    rewrite = "1. **Al Falak Residence** - AED 570,000\n2. **Imperial** - AED 580,000"
    assert writer.check(TWIN, rewrite, "cheap ones").startswith("dropped_item")


def test_reordered_items_are_rejected():
    rewrite = "1. **Silicon Arch** - AED 570,000\n2. **Al Falak Residence** - AED 570,000\n3. **Imperial** - AED 580,000"
    assert writer.check(TWIN, rewrite, "cheap ones").startswith("item_order")


def test_swapped_figures_are_rejected():
    rewrite = "1. **Al Falak Residence** - AED 580,000\n2. **Silicon Arch** - AED 570,000\n3. **Imperial** - AED 570,000"
    assert writer.check(TWIN, rewrite, "cheap ones").startswith("item_")


def test_section_headings_and_repeated_words_are_not_items():
    draft = ("**Off-plan**\n\n**Azizi Raffi** · AZIZI - AED 592,900 · off-plan\n"
             "**Azizi Zain** · AZIZI - AED 1,509,200 · off-plan")
    assert writer.item_names(draft) == ["Azizi Raffi", "Azizi Zain"]


def test_items_in_new_words_pass():
    rewrite = ("Al Falak Residence sold at a median of AED 570,000, Silicon Arch also at AED 570,000, "
               "and Imperial at AED 580,000.")
    assert writer.check(TWIN, rewrite, "cheap ones") is None


def test_the_recommend_label_and_agent_wording_are_kept():
    draft = "**Acot Recommend:** Here are 5 agents, each with a BRN number."
    assert writer.check(draft, "Here are 5 agents, each with a BRN number.", "agents") == "dropped_label"
    assert writer.check(draft, "**Acot Recommend:** Here are 5 brokers with a BRN.", "agents") == "broker_word"
    assert writer.check(draft, "**Acot Recommend:** These 5 agents each have a BRN number.", "agents") is None


def test_a_figure_from_the_question_may_be_repeated():
    draft = "A AED 2,000,000 loan over 25 years at 4.5% costs AED 11,117 a month."
    rewrite = "For your 25-year loan of AED 2,000,000 at 4.5%, the payment is AED 11,117 a month."
    assert writer.check(draft, rewrite, "Mortgage on 2m over 25 years at 4.5%") is None


@pytest.mark.parametrize("prepared,status,reason", [
    ({"use_fast": True}, {"verdict": "FAIL"}, "verdict"),
    ({"use_fast": False}, {"verdict": "PASS"}, "llm_written"),
    ({"use_fast": True, "advice_kind": "public_web_search"}, {"verdict": "PASS"}, "kind"),
    ({"use_fast": True, "small_talk": "greeting"}, {"verdict": "PASS"}, "small_talk"),
    ({"use_fast": True, "timing_ms": {"agent": 900}}, {"verdict": "PASS"}, "agent_written"),
    ({"use_fast": True, "action_status": "clarification"}, {"verdict": "PASS"}, "clarification"),
    ({"use_fast": True}, {"verdict": "PASS"}, None),
])
def test_skip_rules(monkeypatch, prepared, status, reason):
    monkeypatch.setenv("ACOT_LLM_WRITER", "1")
    assert writer.skip_reason(prepared, status, DRAFT, "en") == reason


def test_switch_off_by_default(monkeypatch):
    monkeypatch.delenv("ACOT_LLM_WRITER", raising=False)
    assert writer.skip_reason({"use_fast": True}, {"verdict": "PASS"}, DRAFT, "en") == "off"


def test_hindi_is_left_alone(monkeypatch):
    monkeypatch.setenv("ACOT_LLM_WRITER", "1")
    assert writer.skip_reason({"use_fast": True}, {"verdict": "PASS"}, DRAFT, "hi") == "language"


class _LLM:
    def __init__(self, reply=None, error=None):
        self.reply, self.error = reply, error

    async def generate(self, prompt, max_output_tokens=None):
        if self.error:
            raise self.error
        return self.reply


def test_rewrite_keeps_draft_on_error_or_new_figure():
    text, reason = asyncio.run(writer.rewrite(_LLM(error=RuntimeError("down")), ASK, DRAFT))
    assert text == DRAFT and reason == "error:RuntimeError"
    text, reason = asyncio.run(writer.rewrite(_LLM(reply=DRAFT + " Up 9%."), ASK, DRAFT))
    assert text == DRAFT and reason.startswith("added_numbers")


def test_rewrite_used_when_figures_match():
    good = DRAFT.replace("were registered", "were recorded")
    text, reason = asyncio.run(writer.rewrite(_LLM(reply=good), ASK, DRAFT))
    assert text == good and reason is None


def test_a_dropped_qualifier_is_rejected():
    draft = "Town Square had a gross yield of 5.65% (before costs)."
    assert writer.check(draft, "Town Square had a gross yield of 5.65%.", "yield?") == "dropped_qualifier:before costs"
    assert writer.check(draft, "Town Square yielded 5.65% before costs.", "yield?") == "dropped_qualifier:gross"
    assert writer.check(draft, "Before costs, Town Square's gross yield was 5.65%.", "yield?") is None


# --- Detailed style: extra facts, dates and look-alike names (Dec 2026) ---

def test_dates_written_with_month_names_match_iso_dates():
    from app.answers.answer_writer import numbers

    assert numbers("Period: 2026-06-23 to 2026-12-23") == numbers("from 23 Jun to 23 Dec 2026") | {"2026"}
    assert numbers("handover September 2027") == numbers("handover 2027-09")
    assert "5" not in numbers("May · EMAAR, 3 to 4 bedrooms") - {"3", "4"}  # the project May is not a month


def test_extra_facts_may_be_added_but_nothing_else():
    from app.answers.answer_writer import check

    draft = "There were **757** recorded sales in Dubai Hills Estate."
    facts = "MARKET SNAPSHOT: ... - sales: 757; median price AED 2,160,000"
    assert check(draft, "**757** sales; the median price was **AED 2,160,000**.", "how many", facts=facts) is None
    assert check(draft, "**757** sales; the median price was **AED 2,200,000**.", "how many", facts=facts).startswith("added_numbers")


def test_look_alike_names_are_separate_items_and_keep_their_own_facts():
    from app.answers.answer_writer import check, item_names

    draft = ("1. **Anya** · EMAAR\n- Median AED 2,900,000\n\n"
             "2. **Anya 2** · EMAAR\n- Median AED 3,012,500\n")
    assert item_names(draft) == ["Anya", "Anya 2"]
    rows = {"Anya": "recorded sales in the last 12 months: 48", "Anya 2": "recorded sales in the last 12 months: 24"}
    good = "1. **Anya**\n- Median AED 2,900,000; 48 sales\n\n2. **Anya 2**\n- Median AED 3,012,500; 24 sales\n"
    swapped = "1. **Anya**\n- Median AED 2,900,000; 24 sales\n\n2. **Anya 2**\n- Median AED 3,012,500; 48 sales\n"
    assert check(draft, good, "q", item_facts=rows) is None
    assert check(draft, swapped, "q", item_facts=rows) == "item_figures:Anya"


def test_a_name_in_the_lead_in_does_not_break_the_item_order():
    from app.answers.answer_writer import check

    draft = "Only Maple is a villa.\n\n| Project | Price |\n|---|---|\n| Maple | AED 4,700,000 |\n| Golf Grove | AED 7,625,000 |\n"
    rewrite = ("**Maple** is the villa option.\n\n1. **Maple**: AED 4,700,000\n2. **Golf Grove**: AED 7,625,000\n")
    assert check(draft, rewrite, "q", names=["Maple", "Golf Grove"]) is None


def test_project_facts_are_rounded_once_and_skip_plumbing():
    from app.answers.answer_writer import project_facts

    facts = project_facts([{"name": "May", "id": "P1", "key": "K", "photos": ["x"], "sales_count": 27,
                            "handover_time": "2027-09-30 00:00:00", "gross_yield_pct": 5.2831, "median_rent_aed": 140000.4,
                            "bedrooms": {"min": 3, "max": 4, "label": "3-4"}}])
    assert facts == {"May": "handover date: 2027-09-30; bedrooms: 3-4; recorded sales in the last 12 months: 27; "
                            "median annual rent AED: 140,000; gross rental yield %: 5.28"}


def test_snapshot_only_for_one_place_without_a_result_list():
    from app.answers.place_snapshot import scope_of

    router = {"entities": [{"kind": "area", "name": "Dubai Hills Estate"}, {"kind": "property_type", "name": "apartment"}]}
    evidence = {"retrieval_receipts": [{"source": "scoped_sales_count", "data": {
        "count": 757, "sales_scope": {"date_from": "2026-06-23", "date_to": "2026-12-24"}}}]}
    scope = scope_of({"response_judge_router": router, "response_judge_evidence": evidence}, "How many apartments?")
    assert scope["place"] == "Dubai Hills Estate" and scope["type"] == "apartment" and scope["count"] == 757
    assert (scope["date_from"], scope["date_to"]) == ("2026-06-23", "2026-12-24")
    assert scope_of({"response_judge_router": router, "structured_summary": {"projects": [{"name": "X"}]}}, "q") is None
    two = {"entities": [{"kind": "area", "name": "Dubai Marina"}, {"kind": "area", "name": "JLT"}]}
    assert scope_of({"response_judge_router": two}, "compare") is None


def test_reply_never_talks_about_its_own_inputs():
    from app.answers.answer_writer import check

    draft = "There were **757** recorded sales in Dubai Hills Estate."
    assert check(draft, "The available evidence shows **757** recorded sales.", "q") == "internal_word:evidence"
    assert check(draft, "Our records show **757** recorded sales.", "q") is None
