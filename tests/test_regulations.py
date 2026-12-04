from app.answers.regulations import BUYER_DLD_FEE_PCT, facts_block, relevant_facts
from app.retrieval import evidence_capture as ec
from app.answers.regulations import record_facts


def ids(question):
    return {fact["id"] for fact in relevant_facts(question)}


def test_matches_fee_visa_and_guarantee_questions():
    assert ids("I heard the DLD transfer fee is always 10%") == {"dld_transfer_fee"}
    assert "golden_visa_property" in ids("Does every 1m apartment guarantee a Golden Visa?")
    assert "sale_record_scope" in ids("Find apartments guaranteeing 15% net yield")
    assert "broker_commission" in ids("For a resale at AED 2m, is 2% commission legally mandatory?")
    assert ids("Show me 2-bed apartments in JVC") == set()


def test_fee_used_for_all_in_ceilings_is_the_full_four_percent():
    assert BUYER_DLD_FEE_PCT == 4 and 2_100_000 * 100 // (100 + BUYER_DLD_FEE_PCT) == 2_019_230


def test_facts_reach_prompt_and_evidence():
    assert "4% of the property value" in facts_block(relevant_facts("what is the DLD fee"))
    with ec.capture_evidence() as receipts:
        record_facts("golden visa on a mortgaged villa?")
    assert receipts[0]["source"] == "regulation_facts" and receipts[0]["data"]["facts"][0]["id"] == "golden_visa_property"
