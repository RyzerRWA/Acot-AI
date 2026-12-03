"""Personal requirements, hypothetical edits and registered-sales cohort checks."""
from types import SimpleNamespace
from app.answers.buyer_context import apply_updates, context_action, guidance, render_context
from app.answers.plan_scope import comparison_names, resolve_sales_comparison_area


def edit(field, value, quote, operation='set'):
    return dict(field=field, value=str(value), quote=quote, operation=operation)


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


def test_reject_unsupported_amount_and_atomic_merge():
    before=initial()
    after,error=apply_updates(before,'Budget 2.6m. Change to two bedrooms.',[
        edit('budget_aed',2600000,'2.6m'),edit('bedrooms',3,'two bedrooms')])
    assert error and before==after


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
    assert all(c['bedrooms']==4 and c['ready_only'] and c['property_types']==['villa'] and c['max_price']==240000000//102 for c in calls)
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
