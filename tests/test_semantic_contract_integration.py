"""Exercise the real ACOT entry functions with mocked model/retrieval boundaries."""
import asyncio
from types import SimpleNamespace


def test_direct_typed_operation_never_calls_retrieval(monkeypatch):
    import run
    q='I paid 875k. Tenant rent is 5,250 a month. What percentage comes back before costs?'
    async def unexpected(*args,**kwargs):
        raise AssertionError('A user-input calculation must not retrieve market data')
    monkeypatch.setattr(run,'_contextual_analysis_turn',unexpected)
    decision={'requested_action':'calculate','information_source':'none','calculation':'typed_gross_yield',
              'requested_metric':'gross_yield','evidence_sources':['user_inputs'],'operands':[
                  {'field':'purchase_price','basis':'paid 875k','value':875000},
                  {'field':'monthly_rent','basis':'rent is 5,250 a month','value':5250}]}
    result=asyncio.run(run._execute_plan_action('What percentage comes back before costs?',{'conversation_memory':None},decision,input_question=q))
    assert '7.20%' in result['fast_answer']
    assert result['verified_calculation'] and result['execution_contract']=='typed_calculation'


def _components(monkeypatch,run):
    monkeypatch.setattr(run,'_apply_pending_place_choice',lambda question,memory: question)
    monkeypatch.setattr(run,'_classify_small_talk',lambda question: None)
    async def no_guard(*args,**kwargs): return None
    monkeypatch.setattr(run,'_whole_request_turn',no_guard)
    return dict(hybrid_retriever=None, context_builder=None, investment_analyzer=None, rag_chain=None,conversation_memory=SimpleNamespace())


def _action(q,action):
    return dict(quote=q,requested_action=action,route='delegate')


def test_pre_resolved_malformed_plan_does_not_execute_valid_subset(monkeypatch):
    import run
    comp=_components(monkeypatch,run)
    monkeypatch.setattr(run,'_llm_generate_from',lambda *args:None)
    async def unexpected(*args,**kwargs): raise AssertionError('Invalid plan must not execute a subset')
    monkeypatch.setattr(run,'_execute_plan_action',unexpected)
    monkeypatch.setattr(run,'_execute_compound_plan',unexpected)
    q='Count the sales. Show the projects.'
    p={'requested_action':'sales_count','route':'delegate','actions':[_action('Count the sales','sales_count'),_action('invented quote','search')]}
    result=asyncio.run(run._prepare_acot_turn_inner(q,comp,original_question=q,coverage_context={'decision':p}))
    assert result['execution_contract']=='invalid_plan' and result['action_status']=='clarification'


def test_structural_repair_is_bounded_and_valid_plan_dispatched(monkeypatch):
    import run
    from app.answers import turn_resolve
    comp=_components(monkeypatch,run)
    monkeypatch.setattr(run,'_llm_generate_from',lambda *args:object())
    q='Count the sales. Show the projects.'
    valid={'requested_action':'sales_count','route':'delegate','actions':[_action('Count the sales','sales_count'),_action('Show the projects','search')]}
    broken={**valid,'actions':[_action('Count the sales','sales_count'),_action('invented quote','search')]}
    calls=[]
    async def resolve(*args,**kwargs):
        calls.append(kwargs)
        return broken if len(calls)==1 else valid
    monkeypatch.setattr(turn_resolve,'resolve_contextual_turn',resolve)
    async def compound(question,components,actions,**kwargs):
        assert len(actions)==2 and actions[1]['requested_action']=='search'
        return run._fast_answer(question,'both actions dispatched')
    monkeypatch.setattr(run,'_execute_compound_plan',compound)
    ctx={}
    result=asyncio.run(run._prepare_acot_turn_inner(q,comp,original_question=q,coverage_context=ctx))
    assert len(calls)==2 and 'review' in calls[1]
    assert ctx['execution_path']=='compound' and 'plan_contract_repair' in result['timing_ms']
