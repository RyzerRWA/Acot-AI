"""Curated Dubai fee, law and visa facts, each with its source and the date it was last checked.

Answers about fees and visas used to state figures from the model's memory with no evidence behind them.
These facts are given to the writer and recorded as evidence for the answer check. Where sources disagree
the fact says so, instead of picking one.

Owner: review every fact by REVIEW_BY; rules change (the Golden Visa mortgage rule changed in 2026).
"""
import re

CHECKED = "2026-12-04"
# The buyer customarily pays the whole 4% DLD fee (the rule splits it 2/2; the contract decides). Using 4%
# keeps an all-in purchase ceiling on the safe side; at 2% it overstated what the buyer can spend.
BUYER_DLD_FEE_PCT = 4
REVIEW_BY = "2027-03-04"

FACTS = (
    {
        "id": "dld_transfer_fee",
        "match": r"\b(?:transfer|registration|dld)\s+(?:fees?|charges?|costs?)\b|\bdld\b.{0,40}\bfee|\bfee\b.{0,40}\bdld\b"
                 r"|\ball[- ]?in\b|\bclosing costs?\b|\bacquisition costs?\b|\boqood\b"
                 r"|\b(?:costs?|fees|charges)\b.{0,20}\bon top\b|\b(?:buying|purchase|extra|additional|hidden|upfront) (?:costs|fees|charges)\b"
                 r"|\b(?:costs?|fees|charges)\b.{0,20}\b(?:buying|purchas(?:e|ing))\b",
        "text": "The Dubai Land Department (DLD) registration (transfer) fee is 4% of the property value; Dubai raised it "
                "from 2% to 4% in September 2013. The rule splits it 2% buyer and 2% seller, but in practice the buyer "
                "usually pays the full 4%, and the sale contract decides who pays. On top of it come a trustee office "
                "fee, a DLD admin fee and, with a mortgage, a mortgage registration fee (reported as 0.25% of the loan "
                "plus AED 290). DLD lists AED 250 for the title deed, AED 250 for an apartment or villa map, AED 20 "
                "in knowledge and innovation fees, and a trustee fee of AED 4,000 plus VAT for sales of AED 500,000 "
                "or more (AED 2,000 plus VAT below that). Confirm current amounts with a DLD trustee office before relying on them.",
        "sources": ["https://dubailand.gov.ae (registration fee increase to 4%, Sept 2013)",
                    "https://dubailand.gov.ae/en/eservices/property-sale-registration (fee schedule, checked 2026-12-26)",
                    "https://www.bayut.com/mybayut/cost-buying-property-dubai/ (secondary: admin, trustee and mortgage fees)"],
    },
    {
        "id": "golden_visa_property",
        "match": r"\bgolden\s+visa\b|\b10[- ]year\s+(?:visa|residency)\b|\bresidency\s+visa\b|\binvestor\s+visa\b",
        "text": "The UAE 10-year Golden Visa for property investors needs property worth at least AED 2 million, as "
                "valued or registered by the Dubai Land Department; a single AED 1 million apartment does not meet "
                "it. Off-plan property from approved developers can qualify if its total contract value is at least "
                "AED 2 million. For joint ownership, Wasl's guidance is that each owner's share must reach AED 2 million. "
                "Mortgaged property: guidance differs. Wasl says at least AED 2 million must be paid to the bank, "
                "while reports from 2026 say the DLD-registered value now counts rather than the amount paid. Confirm "
                "the mortgage rule with the DLD or ICP before relying on it. The property is expected to be held for "
                "at least two years from visa issue.",
        "sources": ["https://www.wasl.ae/en/node/618 (Dubai government-linked; no publication date)",
                    "https://u.ae (official UAE portal; confirm current rules)"],
    },
    {
        "id": "broker_commission",
        "match": r"\bcommission\b|\bbroker(?:age)?\s+fees?\b|\bagent(?:'s)?\s+fees?\b|\bvat\b",
        "text": "No Dubai law fixes a property broker's commission rate; it is agreed in the RERA brokerage contract "
                "(Form A between seller and broker, Form B between buyer and broker). About 2% of the price on a "
                "resale is market custom, not a legal requirement, and it is negotiable. UAE VAT at 5% applies to "
                "the broker's fee (for example 5% of a 2% commission). Commission and VAT are separate from the DLD "
                "registration fee. Only RERA-licensed brokers may charge commission.",
        "sources": ["https://tax.gov.ae (UAE VAT standard rate 5%, Federal Decree-Law No. 8 of 2017)",
                    "https://dubailand.gov.ae (RERA Form A / Form B brokerage contracts)",
                    "https://www.engelvoelkers.com/ae/en/resources/types-of-rera-forms-in-dubai-for-property-transactions (secondary)"],
    },
    {
        "id": "sale_record_scope",
        "match": r"\bguarantee\w*\b|\bguaranteed\s+(?:yield|return|rent)\b|\bdoes a dld (?:sale )?record\b",
        "text": "A DLD sale record shows that a property was transferred, the date and the registered price. It does not "
                "establish rental income, yield or any guaranteed return; a guaranteed return is a contractual promise "
                "by the seller or developer and must be read in that contract.",
        "sources": ["ACOT data scope: DLD transactions register transfers and prices, not rents or returns"],
    },
)
_COMPILED = [(fact, re.compile(fact["match"], re.I)) for fact in FACTS]


def relevant_facts(question: str) -> list[dict]:
    return [fact for fact, pattern in _COMPILED if pattern.search(question or "")]


def facts_block(facts) -> str:
    """For the writer's prompt."""
    if not facts:
        return ""
    lines = [f"- {fact['text']} (checked {CHECKED}; sources: {'; '.join(fact['sources'])})" for fact in facts]
    return ("Verified fee, law and visa facts. Use these instead of memory; keep their caveats, and do not state any "
            "other fee rate, threshold or rule as fact:\n" + "\n".join(lines) + "\n\n")


def record_facts(question: str) -> list[dict]:
    """Record the matching facts as evidence for the answer check, and return them."""
    from app.retrieval.evidence_capture import record_evidence

    facts = relevant_facts(question)
    if facts:
        record_evidence("regulation_facts", {"checked": CHECKED, "facts": [
            {"id": fact["id"], "text": fact["text"], "sources": fact["sources"]} for fact in facts]})
    return facts
