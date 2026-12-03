"""Evidence contracts for market questions that cannot use a substitute measure."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class EvidenceRequirement:
    measure: str
    required: str
    available: str


REQUIREMENTS = {
    "stock_share": EvidenceRequirement(
        "the share of homes that are occupied or vacant",
        "a dated count of occupied or vacant units and the total eligible stock, using the same area, property type and date",
        "Registered leases measure rental activity. Renewals and multiple contracts for the same unit can increase the count without changing occupancy.",
    ),
    "time_on_market": EvidenceRequirement(
        "time on market",
        "a listing history with its first listing date and a matched sale, lease or withdrawal date over the requested scope",
        "A registration date shows when a transaction was recorded. It does not show when marketing started.",
    ),
    "asking_inventory": EvidenceRequirement(
        "advertised prices or inventory for the requested period",
        "a dated inventory snapshot with asking prices and enough identifiers to distinguish units and remove reposts",
        "Asking prices alone cannot establish an achieved median. Calculate the achieved median from signed contracts "
        "for the same property type, area and observation period.",
    ),
    "unit_comparison": EvidenceRequirement(
        "a comparison at the requested unit level",
        "a comparable price band and matched unit or building records for the requested bedroom count, period and each measure",
        "Check noise at the unit: floor, orientation, glazing and visits at relevant hours. "
        "Compare tenant demand using same-bedroom building lease activity and matched asking histories. "
        "Assess liquidity from comparable sales and time-to-sale evidence. Area totals cannot establish those building or unit results.",
    ),
    "unit_availability": EvidenceRequirement(
        "current availability",
        "a specific building and unit, dated confirmation of its status, and an accepted viewing slot if a viewing is requested",
        "A completed unit can still be occupied. Project completion and previous transactions cannot establish vacant possession.",
    ),
    "current_rent": EvidenceRequirement(
        "current rent",
        "recent dated rental listings or registered leases for comparable units in the project",
        "Recorded sales cannot tell you what a unit rents for. A listing shows the asking rent, while a registered lease shows the rent agreed.",
    ),
    "accessibility_route": EvidenceRequirement(
        "an exact accessible route",
        "the building entrance, destination entrance and a current step-free route between them, including verified lifts, crossings and pavement access",
        "An advertised travel time and nearby transport alone cannot establish accessibility. Share the building name or address to identify the route to check.",
    ),
    "source_verification": EvidenceRequirement(
        "the cited source or its claim",
        "the publication title, publisher, date and a copy or reference, plus the table, method and measurement scope, including what was counted and the denominator",
        "A claim in promotional material is insufficient to identify the original source or establish what it measured.",
    ),
}


def evidence_limitation(metric: str, *, scope: str = "", timing: str = "", one_sentence=False) -> str | None:
    """Return the requirements for the selected measure, without producing a proxy result."""
    requirement = REQUIREMENTS.get(metric)
    if requirement is None:
        return None
    where = f" in **{scope}**" if scope else ""
    if one_sentence and metric == "unit_availability":
        when = f" for **{timing}**" if timing else ""
        return (f"Recorded sales don’t confirm viewing availability{where}{when}, "
                "so you would need dated confirmation for the unit and an agreed viewing time.")
    when = f" Your stated timing is **{timing}**." if timing else ""
    return (
        f"I can’t verify {requirement.measure}{where} from the available records.{when} "
        f"To verify it, I’d need {requirement.required}. {requirement.available}"
    )


def asks_to_verify_unidentified_source(question: str) -> bool:
    return bool(
        re.search(r"\b(?:unnamed|unidentified|unspecified|no title|no link|without a reference)\b", question, re.I)
        and re.search(r"\b(?:report|publication|study|source|survey|index|research)\b", question, re.I)
        and re.search(r"\b(?:verif\w+|confirm\w*|check|authentic\w*|identif\w+)\b", question, re.I)
    )


def stock_share(question, decision) -> str | None:
    """Calculate a share only from valid, expressly supplied compatible unit counts."""
    share = decision.get("share_kind")
    count, total = decision.get("numerator"), decision.get("denominator")
    if share not in {"occupied", "vacant"}:
        share = "vacant" if re.search(r"\b(?:vacan\w*|empty)\b", question, re.I) else "occupied"
    if type(count) is not int or type(total) is not int:
        return _explicit_stock_share(question, share)
    for basis, number in ((decision.get("numerator_basis"), count), (decision.get("denominator_basis"), total)):
        if not isinstance(basis, str) or not basis or basis.casefold() not in question.casefold():
            return _explicit_stock_share(question, share)
        if re.search(r"\b(?:contracts?|leases?|registrations?|listings?|transactions?)\b", basis, re.I):
            return _explicit_stock_share(question, share)
        supplied = {int(value.replace(",", "")) for value in re.findall(r"(?<![\w.])\d[\d,]*(?![\w.])", basis)}
        if supplied != {number}:
            return _explicit_stock_share(question, share)
    return _share_answer(question, share, count, total)


_STOCK_UNIT = r"(?:homes?|units?|apartments?|logements?)"
_STOCK_NUMBER = r"(\d{1,3}(?:,\d{3})+|\d+)"
_STOCK_TOTAL = re.compile(rf"\b{_STOCK_NUMBER}\s+(?:(?:eligible|total|residential)\s+)*{_STOCK_UNIT}\b", re.I)
_STOCK_AFFECTED = {
    "vacant": r"(?:empty|vacan\w*|unoccupied)", "occupied": r"(?:occupied|inhabited)",
}


def _explicit_stock_share(question, share):
    condition = _STOCK_AFFECTED[share]
    same_stock = re.compile(rf"\b{_STOCK_NUMBER}\s+{_STOCK_UNIT}\s+(?:out of|of|among|sur)\s+{_STOCK_NUMBER}\s+"
                            rf"(?:eligible\s+)?{_STOCK_UNIT}\b[^.!?]{{0,40}}\b{condition}\b", re.I)
    if match := same_stock.search(question):
        return _share_answer(question, share, *(int(value.replace(",", "")) for value in match.groups()))
    affected = re.compile(rf"\b{_STOCK_NUMBER}\s+(?:{condition}\s+{_STOCK_UNIT}|"
                          rf"(?:{_STOCK_UNIT}\s+)?(?:(?:are|were|stood|remained)\s+)?{condition})\b", re.I)
    for phrase in re.split(r"(?<=[.!?])\s+", question):
        totals = {int(match[1].replace(",", "")) for match in _STOCK_TOTAL.finditer(phrase)}
        amounts = {int(match[1].replace(",", "")) for match in affected.finditer(phrase)}
        if len(totals) > 1:
            totals.difference_update(amounts)
        if len(totals) == len(amounts) == 1:
            return _share_answer(question, share, amounts.pop(), totals.pop())
    return None


def _share_answer(question, share, count, total):
    if not 0 <= count <= total or total == 0:
        return None
    explanation = (" Registered leases and renewals count activity and cannot substitute for unit counts."
                   if re.search(r"\b(?:leases?|renewals?|contracts?)\b", question, re.I) else "")
    return (f"Using the unit counts you supplied, {count:,} of {total:,} homes are {share}. "
            f"That gives a {share} share of **{100 * count / total:.2f}%**.{explanation}")
