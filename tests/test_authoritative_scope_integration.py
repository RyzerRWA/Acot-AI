"""Direct executor integration with mocked model/catalog/SQL boundaries."""
import asyncio
from app.memory.dialogue_state import normalize_dialogue_state, patch_dialogue_state


class Memory:
    def __init__(self, state=None, last_user_question=None):
        self.state=normalize_dialogue_state(state)
        self.last_user_question=last_user_question
    def get_dialogue_state(self): return self.state
    def set_dialogue_state(self, state):
        self.state=normalize_dialogue_state(state); return self.state
    def patch_dialogue_state(self, updates):
        self.state=patch_dialogue_state(self.state, updates); return self.state


def decision(action, **extra):
    return {'requested_action':action,'information_source':'market','route':'delegate','subject':'area',**extra}


def setup(monkeypatch, run):
    from app.retrieval import propai_catalog
    from app.answers import area_comparison
    async def no_comparison(*args, **kwargs): return None
    monkeypatch.setattr(run,'_contextual_analysis_turn',no_comparison)
    monkeypatch.setattr(run,'_reset_market_references',lambda *args:None)
    monkeypatch.setattr(run,'_outside_dubai_market_reply',lambda *args:None)
    monkeypatch.setattr(area_comparison,'areas_in',lambda q:[])
    monkeypatch.setattr(propai_catalog,'exact_catalog_area',lambda p:(p,'area'))
    monkeypatch.setattr(run,'record_evidence',lambda *args,**kw:None)
    return propai_catalog


def test_exact_dates_reach_count_and_median_with_location_and_bed_edits(monkeypatch):
    import run
    catalog=setup(monkeypatch,run)
    calls=[]
    def latest(**kw):
        calls.append(kw); return {'count':7,'value':1250000}
    monkeypatch.setattr(catalog,'latest_sales',latest)
    monkeypatch.setattr(run,'_transaction_reply',lambda q,a,**kw:{'fast_answer':a})
    memory=Memory({'action':'search','place':'Area A','catalog_place_level':'area'})
    comp={'conversation_memory':memory}
    p=decision('sales_count',task_relation='switch',year=2025,home_type='apartment',constraints=[
        {'field':'from_date','operation':'set','value':'2025-07-01'},
        {'field':'to_date','operation':'set','value':'2025-09-30'}])
    first=asyncio.run(run._execute_plan_action('How many flats changed hands there between July and September 2025?',comp,p))
    assert '2025-09-30' in first['fast_answer']
    assert calls[-1]['sales_scope']=={'date_from':'2025-07-01','date_to':'2025-10-01'}
    assert calls[-1]['year'] is None and calls[-1]['property_type']=='apartment'
    second=asyncio.run(run._execute_plan_action('Same period for Area B',comp,decision('sales_count',place='Area B',task_relation='continue')))
    assert '2025-09-30' in second['fast_answer'] and calls[-1]['place']=='Area B'
    assert calls[-1]['sales_scope']==calls[0]['sales_scope'] and calls[-1]['property_type']=='apartment'
    third=asyncio.run(run._execute_plan_action('Two bedrooms only. Typical selling price?',comp,decision('sales_stat',task_relation='continue',requested_metric='median_sale_price',constraints=[{'field':'bedrooms','operation':'set','value':'2'}])))
    assert calls[-1]['bedrooms']==2 and calls[-1]['statistic']=='median'
    assert calls[-1]['sales_scope']==calls[0]['sales_scope'] and '2025-09-30' in third['fast_answer']
    fourth=asyncio.run(run._execute_plan_action('Same dates for all Dubai, all apartment sizes',comp,decision('sales_stat',task_relation='continue',place='Dubai',requested_metric='median_sale_price',constraints=[{'field':'bedrooms','operation':'clear','value':''}])))
    assert calls[-1]['place']=='Dubai' and calls[-1]['bedrooms'] is None
    assert calls[-1]['sales_scope']==calls[0]['sales_scope'] and '2025-09-30' in fourth['fast_answer']


def test_referenced_cap_and_location_change_keep_strict_search_state(monkeypatch):
    import run
    setup(monkeypatch,run)
    captured=[]
    def execute(q,m):
        captured.append(m.get_dialogue_state().copy()); return {'fast_answer':'screen'}
    monkeypatch.setattr(run,'_execute_search_from_state',execute)
    memory=Memory(last_user_question='If the purchase price were 1.4m instead, what would I keep?')
    comp={'conversation_memory':memory}
    asyncio.run(run._execute_plan_action('Now find ready two-bedroom apartments in Area A below that price',comp,decision('search',task_relation='switch',place='Area A',beds=2,ready=True,home_type='apartment')))
    asyncio.run(run._execute_plan_action('Same requirements in Area B',comp,decision('search',task_relation='continue',place='Area B')))
    assert len(captured)==2
    for state in captured:
        assert state['budget_aed']==1400000 and state['strict_budget']
        assert state['search_budget_operator']=='lt' and state['search_property_type']=='apartment'
        assert state['beds']==2 and state['ready_only']
    assert captured[-1]['place']=='Area B'
