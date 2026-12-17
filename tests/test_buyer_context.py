"""Personal requirements, hypothetical edits and registered-sales cohort checks."""
from types import SimpleNamespace
from app.answers.buyer_context import apply_updates, context_action, guidance, render_context
from app.answers.plan_scope import comparison_names, resolve_sales_comparison_area


def edit(field, value, quote, operation='set'):
    return dict(field=field, value=str(value), quote=quote, operation=operation)


def test_localized_buyer_quotes_keep_original_text_and_exact_value():
    from app.answers.chat_language import _numbers

    for amount, cap, bedrooms, beds, home, kind in [
        ('१२ लाख दिरहम', 1200000, 'एक बेडरूम', 1, 'फ्लैट', 'apartment'),
        ('1.25 करोड़', 12500000, 'चार बेडरूम', 4, 'विला', 'villa'),
        ('AED 25 lakh', 2500000, 'do BHK', 2, 'townhouse', 'townhouse'),
        ('AED 9 lakhs', 900000, 'स्टूडियो', 0, 'अपार्टमेंट', 'apartment'),
    ]:
        question = f'{amount} तक {bedrooms} {home}'
        state, error = apply_updates({}, question, [
            edit('budget_aed', cap, amount), edit('bedrooms', beds, bedrooms),
            edit('property_type', kind, home)])
        assert error is None
        assert state['budget_aed'] == {'value': cap, 'quote': amount}
        assert state['bedrooms']['value'] == beds
        assert state['property_type']['value'] == kind
        if beds:
            assert _numbers(question) == _numbers(f'AED {cap} {beds} bedrooms')


def test_invalid_localized_buyer_quotes_cannot_certify_wrong_filters():
    for field, quote, value in [
        ('budget_aed', '12 लाख दिरहम', 12), ('budget_aed', '१२ लाख रुपये', 1200000),
        ('budget_aed', '12 lakh or 15 lakh', 1200000), ('bedrooms', 'दो या तीन बेडरूम', 2),
        ('bedrooms', 'तीन बेडरूम', 1), ('property_type', 'फ्लैट नहीं', 'apartment'),
        ('property_type', 'विला या फ्लैट', 'villa'),
    ]:
        state, error = apply_updates({}, quote, [edit(field, value, quote)])
        assert error and not state


def initial():
    q='For our family, need four bedrooms. Budget AED 2.4m including fees. School in Area S; work in Area W; keys within 45 days.'
    updates=[edit('purpose','family','For our family'), edit('bedrooms',4,'four bedrooms'),
             edit('budget_aed',2400000,'Budget AED 2.4m'), edit('budget_basis','including fees','including fees'),
             edit('school_destination','Area S','School in Area S'), edit('work_destination','Area W','work in Area W'),
             edit('possession_deadline','within 45 days','keys within 45 days')]
    state,error=apply_updates({},q,updates)
    assert error is None
    return state


def test_initial_requirements_and_source_quotes():
    s=initial()
    assert s['budget_aed']=={'value':2400000,'quote':'Budget AED 2.4m'}
    assert s['bedrooms']['value']==4
    assert s['school_destination']['value']=='Area S'
    assert s['work_destination']['value']=='Area W'


def test_absolute_edit_keeps_budget_basis_and_deadline():
    before=initial()
    after,error=apply_updates(before,'Increase the cap to 2.7m, a school bus is fine.',[
        edit('budget_aed',2700000,'2.7m'),edit('school_transport','a school bus is fine','a school bus is fine')])
    assert error is None and after['budget_aed']['value']==2700000
    assert after['budget_basis']==before['budget_basis'] and after['possession_deadline']==before['possession_deadline']
    assert before['budget_aed']['value']==2400000
    assert '2,700,000' in render_context(after)


def test_relative_budget_edit():
    after,error=apply_updates(initial(),'Raise it by AED 150k.',[edit('budget_aed',150000,'AED 150k','increase')])
    assert error is None and after['budget_aed']['value']==2550000


def test_reject_unsupported_field_without_discarding_valid_edits():
    before=initial()
    after,error=apply_updates(before,'Budget 2.6m. Change to two bedrooms.',[
        edit('budget_aed',2600000,'2.6m'),edit('bedrooms',3,'two bedrooms')])
    assert 'bedrooms' in error
    assert after['budget_aed']['value'] == 2600000
    assert after['bedrooms'] == before['bedrooms']
    assert after['possession_deadline'] == before['possession_deadline']


def test_property_type_accepts_singular_plural_and_equivalent_labels():
    for value, quote in (('apartment', 'apartments'), ('apartments', 'apartment'), ('apartment', 'flats')):
        after, error = apply_updates({}, f'Find {quote}.', [edit('property_type', value, quote)])
        assert error is None
        assert after['property_type'] == {'value': 'apartment', 'quote': quote}
    for quote in ('villas', 'flats or villas', 'no flats'):
        after, error = apply_updates({}, f'Find {quote}.', [edit('property_type', 'apartment', quote)])
        assert error and not after


def test_duplicate_field_does_not_discard_other_confirmed_requirements():
    after, error = apply_updates(initial(), 'Two or three bedrooms and apartments only.', [
        edit('bedrooms', 2, 'Two'), edit('bedrooms', 3, 'three'), edit('property_type', 'apartment', 'apartments')])
    assert 'bedrooms' in error and after['bedrooms']['value'] == 4
    assert after['property_type']['value'] == 'apartment'


def test_purchase_location_change_preserves_requirements_and_independent_search_does_not():
    from app.answers.turn_resolve import contextual_market_resolution
    from app.memory.conversation_memory import ConversationMemory

    memory = ConversationMemory(None)
    memory.set_dialogue_state({"action": "recommend", "place": "Area A", "beds": 3, "budget_aed": 2_100_000,
                               "ready_only": True, "search_property_type": "apartment", "goal": "family"})
    decision = {"requested_action": "search", "information_source": "market", "subject": "area", "place": "Area B"}
    continued = contextual_market_resolution("Use Area B for the same search.", memory,
                                             {**decision, "task_relation": "switch", "result_mode": "reuse"})
    assert (continued["place"], continued["beds"], continued["budget_aed"], continued["home_type"],
            continued["ready_only"], continued["goal"]) == ("Area B", 3, 2_100_000, "apartment", True, "family")
    fresh = contextual_market_resolution("Show projects in Area B.", memory, {**decision, "task_relation": "new"})
    assert not {"beds", "budget_aed", "home_type", "ready_only", "goal"} & fresh.keys()


def test_budget_edit_updates_active_purchase_only_and_restarts_old_cursor():
    from app.memory.conversation_memory import ConversationMemory

    memory = ConversationMemory(None)
    memory.buyer_context = {'budget_aed': {'value': 1_800_000, 'quote': 'AED 1.8m'}}
    memory.set_dialogue_state({"action": "search", "place": "Area A", "beds": 2, "budget_aed": 1_800_000,
                               "ready_only": True, "search_property_type": "apartment", "search_budget_operator": "lt",
                               "exclude_names": ["Old page"], "offset": 3})
    memory.project_browse = {"scope": memory.get_dialogue_state(), "pages": [[{"name": "Old page"}]]}
    plan = {'requested_action': 'brief_update', 'buyer_context_action': 'update',
            'buyer_updates': [edit('budget_aed', 200_000, 'AED 200k', 'increase')]}
    _, _, error = context_action(memory, 'Increase my budget by AED 200k.', plan)
    assert error is None
    state = memory.get_dialogue_state()
    assert (state["place"], state["beds"], state["ready_only"], state["search_property_type"],
            state["budget_aed"], state["search_budget_operator"]) == ("Area A", 2, True, "apartment", 2_000_000, "lt")
    assert state["offset"] == 0 and state["exclude_names"] == []
    assert memory.project_browse["scope"] == state
    assert memory.project_browse["cursor_start"] == 1
    assert memory.project_browse["pages"] == [[{"name": "Old page"}]]
    from app.answers.turn_resolve import contextual_market_resolution

    search = {"requested_action": "search", "subject": "area", "task_relation": "continue",
              "budget_aed": 2_200_000, "constraints": [{"field": "budget_aed", "operation": "lte", "value": "2200000"}]}
    resolved = contextual_market_resolution("Show the matches with that revised cap.", memory, search)
    assert resolved["budget_aed"] == 2_000_000
    new_cap = contextual_market_resolution("Show the matches under AED 2.2m.", memory, search)
    assert new_cap["budget_aed"] == 2_200_000
    memory.set_dialogue_state({"action": "rental_evidence", "place": "Area B", "budget_aed": 100_000})
    context_action(memory, 'Increase my budget by AED 200k.', plan)
    assert memory.get_dialogue_state()["budget_aed"] == 100_000


def test_explicit_family_goal_precedes_inferred_legacy_goals():
    from app.answers.intent_route import goal_for_route
    from run import _route_from_turn_resolution

    route = _route_from_turn_resolution({"place": "Area A", "budget_aed": 2_100_000,
                                         "purpose": "owner_occupation", "home_type": "apartment"})
    assert route["property_type"] == "apartment" and goal_for_route(route) == "family"
    assert goal_for_route({"intent": "recommend", "kind": "filtered", "subject": "Area A"}) == "invest"


def test_purchase_cap_cannot_be_used_as_a_rent_cap():
    from app.answers.rental_evidence import _rental_budget

    assert _rental_budget("I bought for AED 1.8m. Show recorded rents.") == (None, False)
    assert _rental_budget("I want to buy under AED 1.8m. Show recorded rents up to AED 95k per year.") == (95_000, False)
    assert _rental_budget("I want to buy under AED 1.8m. Show rents under AED 9k per month.") == (108_000, True)
    assert _rental_budget("Find rentals under AED 115,000 a year.") == (115_000, True)


def test_reject_partial_number_and_currency():
    before=initial()
    for q,row in [('Budget 12m',edit('budget_aed',2000000,'2m')),
                  ('Budget USD 2m',edit('budget_aed',2000000,'USD 2m'))]:
        after,error=apply_updates(before,q,[row]); assert error and after==before


def test_unrelated_tasks_do_not_change_personal_context():
    mem=SimpleNamespace(buyer_context=initial())
    before=mem.buyer_context
    result=context_action(mem,'Calculate 7% yield on 900k',{'requested_action':'calculate','buyer_context_action':'update','buyer_updates':[edit('budget_aed',900000,'900k')]})
    assert result==(None,None,None) and mem.buyer_context==before


def test_update_and_recall_use_confirmed_context():
    mem=SimpleNamespace(buyer_context=initial())
    state,mode,error=context_action(mem,'Make the cap 2.8m.',{'requested_action':'brief_update','buyer_context_action':'update','buyer_updates':[edit('budget_aed',2800000,'2.8m')]})
    assert not error and mode=='update' and state['budget_aed']['value']==2800000
    state,mode,error=context_action(mem,'Remind me of my requirements.',{'requested_action':'recall','buyer_context_action':'recall','recall_fields':['requirements']})
    assert not error and mode=='recall' and '2,800,000' in render_context(state)
    assert 'within 45 days' in render_context(state)


def test_hypothetical_transport_does_not_replace_confirmed_requirements():
    mem=SimpleNamespace(buyer_context=initial())
    state,mode,error=context_action(mem,'If we go without a car?',{'requested_action':'recommend','buyer_context_action':'screen','buyer_context_hypothetical':True,'buyer_updates':[edit('transport','without a car','without a car')]})
    assert not error and state['transport']['value']=='without a car' and 'transport' not in mem.buyer_context
    assert 'Do not assume a private car' in guidance(state)


def test_different_conversations_do_not_share_requirements():
    a=SimpleNamespace(buyer_context=initial()); b=SimpleNamespace(buyer_context={})
    assert context_action(b,'What did I say?',{'requested_action':'recall','buyer_context_action':'recall'})==(None,None,None)
    assert a.buyer_context


def test_unresolved_update_does_not_report_success():
    mem=SimpleNamespace(buyer_context=initial())
    state,mode,error=context_action(mem,'Change the cap.',{'requested_action':'brief_update','buyer_context_action':'update','buyer_updates':[]})
    assert error and state==mem.buyer_context


def test_explicit_brief_is_not_overridden():
    mem=SimpleNamespace(buyer_brief={'budget':123},buyer_context=initial())
    assert context_action(mem,'My budget is 2m',{'requested_action':'brief_update','buyer_context_action':'update','buyer_updates':[edit('budget_aed',2000000,'2m')]})==(None,None,None)
    assert mem.buyer_brief=={'budget':123}


def test_candidate_screen_passes_cap_beds_type_and_readiness():
    s=initial(); s,_=apply_updates(s,'Villas only.',[edit('property_type','Villas','Villas')])
    calls=[]
    def browse(filters,**kw): calls.append(filters); return [],3,{}
    text=guidance(s,candidates=['Area A','Area B'],resolve=lambda x:(x,'area'),browse=browse)
    assert len(calls)==2
    assert all(c['bedrooms']==4 and c['ready_only'] and c['property_types']==['villa'] and c['max_price']==240000000//104 for c in calls)
    assert 'not current unit availability' in text


def test_registered_alias_deduplicates_and_resolves_without_project_match():
    aliases={'market name':'REGISTERED MASTER'}
    names=comparison_names('How does that compare with Market Name?',{},['REGISTERED MASTER'],aliases)
    assert names==['market name']
    assert resolve_sales_comparison_area(names[0],lambda _:None,aliases)==('market name','master')
    assert resolve_sales_comparison_area('Unknown',lambda _:None,aliases) is None


def test_grounded_target_not_dropped_when_catalog_has_no_label():
    plan={'place':'Area B','entities':[{'kind':'area','role':'target','name':'Area C'}]}
    assert comparison_names('Compare with Area B',plan,[],{})==['Area B']


def test_comparison_retains_exact_period_over_redundant_year():
    from app.answers.plan_scope import comparison_date_decision
    state={'sales_scope':{'date_from':'2025-07-01','date_to':'2025-10-01'}}
    plan=comparison_date_decision('Compare those figures with Area B',{'year':2025},state)
    assert plan['year'] is None and plan['month'] is None and plan['months'] is None
    assert plan['constraints']==[{'field':'from_date','operation':'set','value':'2025-07-01'},
                                 {'field':'to_date','operation':'set','value':'2025-09-30'}]
    plan=comparison_date_decision('Compare the figures for 2024',{'year':2024},state)
    assert plan['year']==2024 and not plan.get('constraints')
