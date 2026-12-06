"""Focused integration checks of actual source functions with mocked boundaries.
Full application import, model and database are exercised by the local project suite.
"""
import ast
import asyncio
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]


def source_function(path,name,env):
    tree=ast.parse(path.read_text(encoding='utf-8'))
    node=next(x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef)) and x.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),env)
    return env[name]


def test_actual_buyer_executor_retains_budget_and_updates(monkeypatch):
    catalog=ModuleType('app.retrieval.propai_catalog')
    catalog.exact_catalog_area=lambda label:(label,'area')
    calls=[]
    def browse(filters,**kwargs):
        calls.append(filters);return [],2,{}
    catalog.browse_projects_near_budget=browse
    monkeypatch.setitem(sys.modules,'app.retrieval.propai_catalog',catalog)
    execute=source_function(ROOT/'run.py','_buyer_context_turn',{'asyncio':asyncio,'_fast_answer':lambda q,a:{'fast_answer':a}})
    mem=SimpleNamespace(buyer_context={})
    plan={'requested_action':'feasibility','buyer_context_action':'feasibility','buyer_updates':[
        {'field':'budget_aed','operation':'set','value':'1600000','quote':'Budget 1.6m'},
        {'field':'bedrooms','operation':'set','value':'2','quote':'two bedrooms'},
        {'field':'budget_basis','operation':'set','value':'including fees','quote':'including fees'}]}
    result=asyncio.run(execute('Budget 1.6m including fees, two bedrooms.',mem,plan))
    assert '1,600,000' in result['fast_answer'] and mem.buyer_context['bedrooms']['value']==2
    result=asyncio.run(execute('Now make it 1.8m.',mem,{'requested_action':'brief_update','buyer_context_action':'update','buyer_updates':[
        {'field':'budget_aed','operation':'set','value':'1800000','quote':'1.8m'}]}))
    assert '1,800,000' in result['fast_answer'] and 'including fees' in result['fast_answer']
    result=asyncio.run(execute('What is my budget?',mem,{'requested_action':'recall','buyer_context_action':'recall','recall_fields':['budget']}))
    assert '1,800,000' in result['fast_answer'] and 'Bedrooms:' not in result['fast_answer']
    result=asyncio.run(execute('What if we travel without a car?',mem,{'requested_action':'recommend','buyer_context_action':'screen','buyer_context_hypothetical':True,'buyer_candidates':['Area A','Area B'], 'buyer_updates':[
        {'field':'transport','operation':'set','value':'without a car','quote':'without a car'}]}))
    assert 'Hypothetical' in result['fast_answer'] and len(calls)==2 and 'transport' not in mem.buyer_context
    assert all(c['max_price']==180000000//104 and c['bedrooms']==2 for c in calls)


def test_actual_buyer_executor_does_not_intercept_compound_plan():
    execute=source_function(ROOT/'run.py','_buyer_context_turn',{'asyncio':asyncio,'_fast_answer':lambda q,a:{'fast_answer':a}})
    mem=SimpleNamespace(buyer_context={})
    result=asyncio.run(execute('Check budget and count sales',mem,{'requested_action':'recall','buyer_context_action':'recall','secondary_actions':['sales_count']}))
    assert result is None and not mem.buyer_context


def test_actual_dated_alias_sql_keeps_exact_master_and_other_filters():
    fn=source_function(ROOT/'app/retrieval/propai_catalog.py','_cohort_sales_scope',{
        '_REGISTERED_SALE_MASTERS':{'market name':'REGISTERED MASTER'},
        'sales_place_sql':lambda *_: (_ for _ in ()).throw(AssertionError('Unexpected broad mapping')),
    })
    where,params=fn({'date_from':'2025-07-01','date_to':'2025-10-01','status':'Existing','repeat_sales':True},'Market Name',catalog_place_level='master')
    assert where[0]=='upper(btrim(master_project_prop_ai)) = %s'
    assert params==['REGISTERED MASTER','2025-07-01','2025-10-01','Existing']
    assert 'last_sale_date < instance_date' in where
