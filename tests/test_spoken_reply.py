import asyncio

import run
from app.answers.spoken import (
    SpokenReply,
    recent_history,
    strip_stock_opener,
    build_spoken_prompt,
    spoken_facts,
    start_spoken_reply,
    template_spoken_reply,
)


class FakeLLM:
    def __init__(self, pieces=("Yes! ", "I found 2 projects."), fail=False):
        self.pieces = pieces
        self.fail = fail
        self.prompts = []

    async def stream(self, prompt, max_output_tokens=None):
        self.prompts.append(prompt)
        if self.fail:
            raise RuntimeError("model down")
        for piece in self.pieces:
            await asyncio.sleep(0)
            yield piece


class FakeRagChain:
    def __init__(self, llm):
        self.llm = llm


def prepared_with(**overrides):
    base = {
        "question": "Show me projects in Jumeirah Village Circle",
        "standalone_question": "Show me projects in Jumeirah Village Circle",
        "question_type": "browse",
        "structured_summary": {
            "projects": [{"name": "Binghatti Corner"}, {"name": "Belgravia Heights"}],
            "listings": [],
        },
        "use_fast": True,
        "fast_answer": "Here are 2 projects in JVC: Binghatti Corner, Belgravia Heights.",
        "context": None,
    }
    base.update(overrides)
    return base


def test_facts_include_counts_names_and_screen_text():
    facts = spoken_facts(prepared_with())
    assert "projects shown on screen: 2" in facts
    assert "Binghatti Corner, Belgravia Heights" in facts
    assert "Here are 2 projects in JVC" in facts
    assert "listings" not in facts  # empty groups are left out


def test_facts_without_data_say_so():
    assert "No data" in spoken_facts({"structured_summary": {}})


def test_prompt_matches_language_and_name_rules():
    english = build_spoken_prompt("Show me villas", "- facts", user_name="Charan")
    assert "Reply in English only, even if earlier messages were in Hindi" in english

    # A question in Hindi script gets a Hindi reply, so the voice switches to Hindi.
    hindi = build_spoken_prompt("दुबई मरीना में अपार्टमेंट दिखाओ", "- facts")
    assert "Reply in Hindi only" in hindi and "Reply in English only" not in hindi
    assert "Hinglish" in hindi and '"मूल्य"' in hindi  # everyday Hindi, not textbook Hindi

    # Hindi picked in voice mode: Hindi reply even for an English question, and the other way round.
    assert "Reply in Hindi only" in build_spoken_prompt("Show me villas", "- facts", language="hi")
    assert "Reply in English only" in build_spoken_prompt("दुबई में विला दिखाओ", "- facts", language="en")
    assert "friendly person chatting" in english and "contractions" in english
    rules = english.split("Conversation so far")[0]
    assert "Azizi Ruby" not in rules and "Binghatti" not in rules  # no real project names in the rules
    assert "Indian, British, American" in english
    assert "Charan" in english and "at most once" in english
    assert "let me check" in english  # tells the model not to repeat the filler
    assert '"Good question"' in english and 'Do not open with "Sure"' in english
    assert "cut off or unfinished" in english  # "Hello. So, uh," must not get a "no listings" reply
    assert "add ONE closely related fact" in english  # "What is the property type of X?": answer + one useful fact
    assert "never add details that are not in them" in english.lower()
    assert "Every project name, price and number you say must appear in the on-screen answer." in english
    assert "answer only the last thing they asked" in english

    # Arabic input still gets an English spoken reply.
    mixed = build_spoken_prompt("أرني الفلل في دبي", "- facts")
    assert "Reply in English only" in mixed
    assert "Arabic" in mixed and "Reply in Arabic" not in mixed
    assert "Do not invent a name" in mixed


def test_small_talk_is_spoken_as_is_without_a_model_call():
    async def scenario():
        llm = FakeLLM()
        reply = start_spoken_reply(llm, "hi", prepared_with(small_talk="greeting", fast_answer="Hello Charan!"))
        text = "".join([t async for t in reply.rest()])
        return text, llm.prompts

    text, prompts = asyncio.run(scenario())
    assert text == "Hello Charan!"
    assert prompts == []


def test_fast_project_browse_speaks_without_a_model_call():
    llm = FakeLLM()
    prepared = prepared_with(
        project_total=24,
        catalog_place="Jumeirah Village Circle",
    )
    prepared["structured_summary"]["project_total"] = 24
    prepared["structured_summary"]["catalog_place"] = "Jumeirah Village Circle"
    prepared["structured_summary"]["projects"] = [
        {"name": "Binghatti Corner", "price": 750_000},
        {"name": "Belgravia Heights", "starting_price_aed": 950_000},
    ]

    async def scenario():
        reply = start_spoken_reply(
            llm,
            "Show me projects in Jumeirah Village Circle",
            prepared,
            answer=prepared["fast_answer"],
        )
        return "".join([t async for t in reply.rest()]), llm.prompts

    text, prompts = asyncio.run(scenario())
    assert text == "Here are 2 projects in JVC: Binghatti Corner, Belgravia Heights."
    assert "24 projects" not in text
    assert "Recent sale prices start around" not in text
    assert prompts == []
    assert template_spoken_reply(
        "Show me projects in Jumeirah Village Circle",
        prepared,
    ) == "Here are 2 projects in JVC: Binghatti Corner, Belgravia Heights."


def test_failed_spoken_reply_ends_cleanly():
    async def scenario():
        reply = SpokenReply(FakeLLM(fail=True).stream("x"))
        text = "".join([t async for t in reply.rest()])
        return text, reply.ok

    assert asyncio.run(scenario()) == ("", False)


def _collect(mode, monkeypatch, llm):
    # Exercise the direct model stream independently of the developer's .env.
    monkeypatch.setenv("ACOT_RESPONSE_JUDGE_ENABLED", "0")
    prepared = prepared_with(rag_chain=FakeRagChain(llm))

    async def fake_prepare(question, components, *, semantic_decision=None, input_question=None):
        return prepared

    monkeypatch.setattr(run, "_prepare_acot_turn", fake_prepare)
    monkeypatch.setattr(run, "_stream_sources", lambda p: [])
    monkeypatch.setattr(run, "_followup_questions", lambda p: [])
    monkeypatch.setattr(run, "_finalize_acot_turn", lambda p, a, s: {"answer": a})

    async def scenario():
        return [e async for e in run.stream_acot("Show me projects in JVC", {}, mode=mode)]

    return asyncio.run(scenario())


def test_voice_mode_streams_speech_before_done(monkeypatch):
    events = _collect("voice", monkeypatch, FakeLLM())
    names = [name for name, _ in events]
    speech = "".join(data["text"] for name, data in events if name == "speech")

    # Fast project browse uses a template — no second model call for speech.
    assert "2 projects" in speech
    assert "Binghatti Corner" in speech
    assert names.index("speech") < names.index("done")
    assert names.index("speech_done") < names.index("done")
    assert dict(events)["speech_done"]["ok"] is True
    assert dict(events)["done"]["answer"].startswith("Here are 2 projects")


def test_text_mode_has_no_speech_and_no_extra_model_call(monkeypatch):
    llm = FakeLLM()
    events = _collect("text", monkeypatch, llm)
    assert not [name for name, _ in events if name.startswith("speech")]
    assert llm.prompts == []


def test_voice_mode_falls_back_to_answer_when_spoken_reply_fails(monkeypatch):
    # Non-fast turns still use the spoken LLM; a failure falls back to the screen answer.
    monkeypatch.setenv("ACOT_RESPONSE_JUDGE_ENABLED", "0")
    prepared = prepared_with(
        use_fast=False,
        fast_answer=None,
        context="Some context",
        rag_chain=FakeRagChain(FakeLLM(fail=True)),
    )

    async def fake_prepare(question, components, *, semantic_decision=None, input_question=None):
        return prepared

    monkeypatch.setattr(run, "_prepare_acot_turn", fake_prepare)
    monkeypatch.setattr(run, "_stream_sources", lambda p: [])
    monkeypatch.setattr(run, "_followup_questions", lambda p: [])
    monkeypatch.setattr(run, "_finalize_acot_turn", lambda p, a, s: {"answer": a})

    async def stream_answer(**kwargs):
        yield "Here are 2 projects in JVC."

    prepared["rag_chain"].stream_answer = stream_answer

    async def scenario():
        return [e async for e in run.stream_acot("Show me projects in JVC", {}, mode="voice")]

    events = asyncio.run(scenario())
    speech = "".join(data["text"] for name, data in events if name == "speech")
    assert speech == "Here are 2 projects in JVC."
    assert dict(events)["speech_done"]["ok"] is True
    assert "done" in dict(events)


def test_stock_openers_are_dropped():
    assert strip_stock_opener("Good question! In JVC we have 24 projects.") == "In JVC we have 24 projects."
    assert strip_stock_opener("That's a great question. Here you go.") == "Here you go."
    assert strip_stock_opener("Sure! I found 5 projects.") == "I found 5 projects."
    assert strip_stock_opener("Yes, there are 3 villas.") == "There are 3 villas."
    assert strip_stock_opener("Sure! Good question, there are 2.") == "There are 2."
    assert strip_stock_opener("Surely the best area is JVC.") == "Surely the best area is JVC."
    assert strip_stock_opener("In JVC there are 5 projects.") == "In JVC there are 5 projects."


def test_opener_is_removed_even_when_split_across_tokens():
    async def scenario():
        llm = FakeLLM(pieces=("Su", "re! Good ", "ques", "tion! ", "In JVC we have 24 projects right now. ", "Want more?"))
        # Force the LLM spoken path (no fast template) to test opener stripping.
        return "".join([
            t async for t in start_spoken_reply(
                llm,
                "JVC projects",
                prepared_with(use_fast=False),
            ).rest()
        ])

    assert asyncio.run(scenario()) == "In JVC we have 24 projects right now. Want more?"


class FakeMemory:
    def __init__(self, turns):
        self.turns = turns


def test_spoken_reply_sees_the_conversation_so_far():
    memory = FakeMemory([
        {"user_question": "Show me projects in JVC", "answer": "Here are 5 projects: Serenz, Dawn by Binghatti, Azizi Ruby."},
        {"user_question": "", "answer": ""},
    ])
    history = recent_history({"conversation_memory": memory})
    assert history == "User: Show me projects in JVC\nAcot: Here are 5 projects: Serenz, Dawn by Binghatti, Azizi Ruby."

    prompt = build_spoken_prompt("what about the second one?", "- facts", history=history, meaning="Tell me about Dawn by Binghatti")
    assert "Conversation so far:\nUser: Show me projects in JVC" in prompt
    assert "What the user means: Tell me about Dawn by Binghatti" in prompt

    first = build_spoken_prompt("hi", "- facts")
    assert "(this is the first question)" in first and "What the user means" not in first


def test_amenity_codes_become_names_for_the_model():
    from app.answers.amenities import amenity_labels, strip_amenity_codes

    assert amenity_labels(["PR", "SP", "SY", "SE", "PG"]) == [
        "Children's play area", "Shared pool", "Shared gym", "Security", "Private garden",
    ]
    assert amenity_labels("SP, XX") == ["Shared pool"]  # unknown codes are dropped, never guessed
    assert amenity_labels(None) == []
    assert strip_amenity_codes("PR (Private Parking), SP (Swimming Pool)") == "Private Parking, Swimming Pool"


def test_spoken_facts_drop_amenity_codes():
    facts = spoken_facts(prepared_with(
        fast_answer="Azizi Ruby includes:\n- PR (Private Parking)\n- SE (Steam Room)",
    ))
    assert "PR" not in facts and "SE" not in facts
    assert "Private Parking" in facts and "Steam Room" in facts


def test_spoken_prompt_summarises_comparisons():
    prompt = build_spoken_prompt("compare these two", "- facts")
    assert "comparison is on their screen" in prompt
    assert "Do not go through every detail" in prompt


def test_spoken_facts_list_documents_on_screen():
    prepared = prepared_with(fast_answer="Here is the brochure.")
    prepared["documents"] = [{"document_title": "Damac Bay brochure", "document_url": "https://example.com/b.pdf"}]
    assert "Documents shown on screen as links: Damac Bay brochure" in spoken_facts(prepared)
    assert "Documents shown" not in spoken_facts(prepared_with(fast_answer="x"))


def test_document_request_keeps_only_the_project_name():
    for question, name in [
        ("Can I get the Damac Bay brochure?", "Damac Bay"),
        ("Send me the floor plan for Sobha One please", "Sobha One"),
        ("Sobha One's brochure", "Sobha One"),
    ]:
        assert run._DOC_ASK.search(question)
        assert run.re.sub(r"\s+", " ", run._DOC_WORDS.sub(" ", question)).strip(" ?.!,") == name


def test_spoken_facts_put_market_signals_first():
    prepared = prepared_with(fast_answer="Five projects.")
    prepared["structured_summary"]["community"] = [{"name": "JVC", "signals": {"gross_yield_pct": 6.3}}]
    facts = spoken_facts(prepared)
    assert facts.startswith("- Market signals for JVC")
    assert "isn't financial advice" in build_spoken_prompt("is JVC a good investment", facts)


def test_area_sales_tool_is_offered_for_every_kind_of_question():
    from app.listings.prompt import tools_for
    for question in ("which area has the most sales?", "cheapest rentals in JVC", "off-plan projects to buy"):
        assert "area_sales" in {t["function"]["name"] for t in tools_for(question)}


def test_spoken_prompt_facts_contain_only_stubbed_answer():
    llm = FakeLLM(pieces=("Project A and Project B are in JVC.",))
    prepared = prepared_with(
        use_fast=False,
        fast_answer=None,
        context="Raw context mentioning Project C at AED 500,000.",
        structured_summary={
            "projects": [
                {"name": "Project A", "price": 800_000},
                {"name": "Project B", "price": 900_000},
                {"name": "Project C", "price": 500_000},
            ],
            "listings": [],
        },
    )
    stubbed_answer = "Project A starts at AED 800,000 and Project B starts at AED 900,000."

    async def scenario():
        reply = start_spoken_reply(llm, "Show me projects", prepared, answer=stubbed_answer)
        return "".join([t async for t in reply.rest()])

    asyncio.run(scenario())
    assert len(llm.prompts) == 1
    facts_section = llm.prompts[0].split("Facts:\n", 1)[1].split("\n\nWhat you say", 1)[0]
    assert "Project A" in facts_section
    assert "Project B" in facts_section
    assert "Project C" not in facts_section
    assert "500,000" not in facts_section


def test_template_spoken_reply_does_not_invent_price_and_caps_long_fast_answers():
    prepared = prepared_with(
        structured_summary={
            "projects": [{"name": "Project A", "price": 650_000}],
            "project_total": 99,
        },
        fast_answer=(
            "## Projects in JVC\n"
            "- **Project A** is ready for handover. "
            "| Unit | Size |\n|---|---|\n| 1BR | 700 sqft |\n"
            + ("It offers modern amenities and easy access to main roads. " * 6)
        ),
    )
    spoken = template_spoken_reply("Show me projects", prepared)
    assert spoken is not None
    assert "Recent sale prices start around" not in spoken
    assert "99" not in spoken
    assert "650" not in spoken
    assert "| Unit |" not in spoken
    assert spoken.endswith("The full details are on your screen.")


def test_spoken_reply_timeout_yields_complete_deterministic_fallback(monkeypatch):
    from app.answers import spoken as spoken_mod

    class SlowLLM:
        async def stream(self, prompt, max_output_tokens=None):
            await asyncio.sleep(0.3)
            yield "Too late."

    monkeypatch.setattr(spoken_mod, "SPOKEN_TIMEOUT_S", 0.02)
    prepared = prepared_with(use_fast=False, fast_answer=None)
    answer = (
        "## Overview\n"
        "**Project A** is in JVC starting at AED 850,000. "
        "Handover is expected in Q4 2027.\n\n"
        "| Type | Price |\n|---|---|\n| 1BR | AED 850,000 |\n\n"
        "See full brochure details below."
    )

    async def scenario():
        reply = SpokenReply(
            spoken_mod.stream_spoken_reply(SlowLLM(), "Tell me about Project A", prepared, answer=answer),
            timeout=0.02,
            fallback=spoken_mod.deterministic_spoken_reply(answer),
        )
        text = "".join([t async for t in reply.rest()])
        return text, reply.ok

    text, ok = asyncio.run(scenario())
    assert ok is True
    assert "Project A is in JVC starting at AED 850,000." in text
    assert "| Type |" not in text
    assert text.endswith((".", "!", "?"))


def test_stream_acot_starts_speech_after_final_answer_with_suffix_and_coverage(monkeypatch):
    monkeypatch.setenv("ACOT_RESPONSE_JUDGE_ENABLED", "0")
    llm = FakeLLM(pieces=("Alpha Tower includes Private Parking.",))
    prepared = prepared_with(
        use_fast=False,
        fast_answer=None,
        context="Context",
        companion_suffix="Additional note for you.",
        requirements=[{"kind": "missing", "text": "Coverage note."}],
        rag_chain=FakeRagChain(llm),
    )

    async def fake_prepare(question, components, *, semantic_decision=None, input_question=None):
        return prepared

    async def stream_answer(**kwargs):
        yield "Alpha Tower includes PR (Private Parking)."

    prepared["rag_chain"].stream_answer = stream_answer
    monkeypatch.setattr(run, "_prepare_acot_turn", fake_prepare)
    monkeypatch.setattr(run, "_stream_sources", lambda p: [])
    monkeypatch.setattr(run, "_followup_questions", lambda p: [])
    monkeypatch.setattr(run, "_with_requirement_coverage", lambda p, a: f"{a} Verified coverage.")
    monkeypatch.setattr(run, "_finalize_acot_turn", lambda p, a, s: {"answer": a})

    async def scenario():
        return [e async for e in run.stream_acot("Tell me about Alpha Tower", {}, mode="voice")]

    events = asyncio.run(scenario())
    names = [name for name, _ in events]
    assert names.index("delta") < names.index("speech")
    assert len(llm.prompts) == 1
    assert "Additional note for you." in llm.prompts[0]
    assert "Verified coverage." in llm.prompts[0]
    assert "PR (" not in llm.prompts[0]


def test_spoken_text_is_one_sentence_per_line():
    from app.answers.spoken import _plain_spoken_text

    text = "**Oxford leads.**\n\nLast 12 months · DLD sales\n\n### Why it stands out\n- Top yield; 10 sales"
    assert _plain_spoken_text(text) == "Oxford leads. Last 12 months, DLD sales. Why it stands out. Top yield; 10 sales."
