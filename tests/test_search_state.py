from app.memory.conversation_memory import ConversationMemory
from app.memory import search_state


def _memory(beds=2):
    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "search", "place": "Jumeirah Village Circle", "beds": beds,
                               "search_property_type": "apartment", "budget_aed": 1500000})
    memory.active_candidates = [{"name": "Regent Court", "price": 760000, "sales_count": 3},
                                {"name": "Masaar Residences", "price": 805000, "sales_count": 10}]
    return memory


def test_one_state_holds_the_filters_and_the_shown_list():
    state = search_state.current(_memory())
    assert state["bedrooms"] == 2 and state["property_type"] == "apartment"
    assert state["place"] == "Jumeirah Village Circle" and state["shown_projects"] == ["Regent Court", "Masaar Residences"]


def test_detail_of_a_shown_project_keeps_the_search_figures():
    figures = search_state.scoped_figures(_memory(), "Masaar Residences")
    assert figures["median_recorded_sale_aed"] == 805000 and "2-bedroom" in figures["search"]
    lead = search_state.scoped_lead(figures)
    assert "AED 805,000" in lead and "all unit sizes" in lead


def test_no_scope_line_without_a_narrowed_search_or_for_other_projects():
    memory = _memory()
    assert search_state.scoped_figures(memory, "Some Other Tower") is None
    memory.set_dialogue_state({"action": "search", "place": "Jumeirah Village Circle"})
    assert search_state.scoped_figures(memory, "Masaar Residences") is None


def test_engine_answer_becomes_the_current_search_until_another_turn():
    memory = _memory()
    memory.turns = [{"user_question": "1-bed rent in Dubai Marina", "answer": "AED 87,500"}]
    memory.turns, before = [], memory.turns  # the engine runs before its turn is added
    search_state.remember_engine_search(memory, {
        "table": "rents", "places": ["Dubai Marina"], "date_from": "2025-12-24", "date_to": "2026-12-24",
        "filters": [{"field": "bedrooms", "op": "eq", "value": "1"}, {"field": "property_type", "op": "eq", "value": "Apartment"}]})
    memory.turns = before
    state = search_state.current(memory)
    assert state["place"] == "Dubai Marina" and state["bedrooms"] == 1 and state["records"] == "rents"
    assert state["period"] == {"from": "2025-12-24", "to_exclusive": "2026-12-24"}
    memory.turns = before + [{"user_question": "Show me projects in JVC", "answer": "10 projects"}]
    assert search_state.current(memory)["place"] == "Jumeirah Village Circle"
