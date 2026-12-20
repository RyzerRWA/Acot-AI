"""Keep customer-facing reply text focused on the result."""

import re


PUBLIC_ANSWER_STYLE = (
    "Lead with the answer, figures, dates, and material limitations. Skip narration about "
    "where you pulled the information from. Use plain terms such as recorded sales, "
    "registered rental contracts, or project details. Omit internal system and provider names. "
    "Start with a direct, short paragraph. Use bullets for distinct findings, bold for the key numbers or "
    "conclusions, and a compact table when several comparable figures are easier to scan side by side. "
    "Explain what the evidence changes for the buyer when it matters. Keep simple answers brief and follow "
    "explicit length instructions. Use plain professional English that works for Indian and international readers, "
    "or the user's requested language. Keep relevant public links when needed. "
    "For partial results, give the supported facts first. Explain what evidence would settle the remaining "
    "question and suggest a specific next step. Avoid opening with a statement about your inability to answer. "
    "Distinguish a temporary lookup problem from missing records. Preserve risks and material uncertainty."
)


_ONE_SENTENCE = re.compile(
    r"(?:(?:in|with|use|give|reply|answer|tell me|keep it to)\s+(?:just\s+)?(?:one|a single|1)[ -]sentence"
    r"|\b(?:one|single|1)[ -]sentence\s+(?:only|please|pls|answer|reply|is enough)"
    r"|एक(?: ही)? वाक्य में|\bek (?:hi )?(?:sentence|vaakya) (?:mein|me)\b)",
    re.I,
)


def wants_one_sentence(question):
    return bool(_ONE_SENTENCE.search(question or ""))

_VENDOR = r"prop[\s_\-‐‑–—]{0,3}ai"
_STORAGE = r"data[\s_\-‐‑–—]{0,3}(?:bases?|sets?)"
_SOURCE = rf"(?:{_VENDOR}|{_STORAGE})"
_REPLY_TERMS = re.compile(
    rf"(?P<link>https?://[^\s<>()]+)|(?<![^\W_])(?:"
    rf"(?P<intro>I(?:[ ]am|['’]m)?[ ](?:taking|take|using|pulling|getting|got|found)[ ]"
    rf"(?:(?:(?:this|it|the[ ](?:data|information|numbers|figures))[ ])?from[ ])?"
    rf"(?:(?:this|the|our)[ ])?{_SOURCE})"
    rf"|(?P<vendor>{_VENDOR})|(?P<storage>{_STORAGE}))(?![^\W_])",
    re.IGNORECASE,
)


def _replacement(match: re.Match) -> str:
    if match.group("link"):
        return match.group()
    if match.group("intro"):
        return "Here’s what the records show"
    if match.group("vendor"):
        return "ACOT"
    return "information"


def review_text(text: str) -> str:
    """Preserve limitation signals used by the judge and recovery handlers."""
    return _REPLY_TERMS.sub(_replacement, text)


# Only rephrase first-person limitations in outgoing prose. Leave negative facts,
# such as an unpaid balance, a loss, or a project without a permit, intact.
_LIMITATION = (
    r"(?P<connector>\b(?:but|and|so|yet)[ \t]+)?"
    r"\b(?:(?:I|we)[ \t]+(?:still[ \t]+)?"
    r"(?:can(?:not|['’]?t|[ \t]+not)|could(?:n['’]?t|[ \t]+not)|"
    r"(?:am|are|was|were)[ \t]+unable[ \t]+to)|(?:I['’]m|we['’]re)[ \t]+unable[ \t]+to)"
    r"[ \t]+(?P<qualifier>(?:reliably|fully|yet|currently)[ \t]+)?"
    r"(?P<verb>verify|determine|confirm|establish|substantiate|calculate|estimate|compare|rank|"
    r"identify|match|find|check|retrieve|load|measure|say (?:which|whether))\b"
    r"(?: (?P<object>[^.!?;\n:]{1,120}?) without )?"
)
# Keep the subject and metric intact when missing inputs are stated in the passive voice.
_MISSING_INPUTS = (
    r"\b(?P<tense>was|were)(?:n['’]t| not) (?:provided|given|supplied), so "
    r"(?P<measure>[\w -]{1,28}) can(?:not|['’]t) be (?P<passive>calculated|estimated|determined)(?: yet)?(?P<stop>[.!?])"
)
_CUSTOMER_TERMS = re.compile("|".join((_REPLY_TERMS.pattern, _LIMITATION, _MISSING_INPUTS)), re.I)


def _customer_replacement(match: re.Match) -> str:
    if match.group("passive"):
        auxiliary = "are" if match.group("tense").lower() == "were" else "is"
        verb = match.group("passive").lower()[:-1]
        return f"{auxiliary} still needed to {verb} {match.group('measure')}{match.group('stop')}"
    verb = match.group("verb")
    if not verb:
        return _replacement(match)
    connector = match.group("connector") or ""
    return connector + _limitation_wording(match, verb, connector)


def _limitation_wording(match: re.Match, verb: str, connector: str) -> str:
    verb = verb.lower()
    qualifier = (match.group("qualifier") or "").strip().lower()
    if qualifier in {"fully", "reliably"}:
        verb = f"{qualifier} {verb}"
    if verb in {"say which", "say whether"}:
        verb = verb.replace("say", "determine")
    if subject := match.group("object"):
        # "A unit without a tenant" describes the unit, not a required input.
        if match.group("verb").lower() in {"estimate", "determine", "calculate", "rank", "measure", "say which", "say whether"}:
            lead = "to" if connector else "To"
            return f"{lead} {verb} {review_text(subject)}, I need "
        return f"I need more information to {verb} {review_text(subject)} without "
    if verb in {"check", "load", "retrieve"}:
        return f"A fresh lookup is needed to {verb}"
    # What the records did not establish is a finding, not a request for the customer's input.
    if verb in {"verify", "confirm", "find", "match", "identify"}:
        lead = "our" if connector else "Our"
        return f"{lead} records do not {'confirm' if verb in {'verify', 'confirm'} else 'show'}"
    return f"I need more information to {verb}"


def public_answer_text(text: str) -> str:
    return _CUSTOMER_TERMS.sub(_customer_replacement, text)


def public_summary_text(value):
    """Clean prose in the optional analysis summary without changing its shape."""
    if isinstance(value, str):
        return public_answer_text(value)
    if isinstance(value, dict):
        return {key: public_summary_text(item) for key, item in value.items()}
    if isinstance(value, list):
        return [public_summary_text(item) for item in value]
    return value


class PublicAnswerStream:
    """Apply the same rules across model chunk boundaries."""

    # Retain complete source labels and first-person phrases across chunks.
    _LOOKAHEAD = 80

    def __init__(self):
        self._pending = ""
        self._previous = ""

    def push(self, chunk: str) -> str:
        self._pending += chunk
        cut = len(self._pending) - self._LOOKAHEAD
        if cut <= 0:
            return ""
        # A match at the cut must keep its full right-hand word boundary.
        while cut and self._pending[cut - 1].isalnum() and self._pending[cut].isalnum():
            cut -= 1
        prefix = self._previous
        for match in _CUSTOMER_TERMS.finditer(prefix + self._pending, len(prefix)):
            start, end = match.start() - len(prefix), match.end() - len(prefix)
            # Only hold a pending limitation while a short "without …" clause
            # could still change its wording. Ordinary answers stream as before.
            if match.group("verb") and not match.group("object") and start < cut:
                rest = self._pending[end:]
                if len(rest) < 130 and not re.search(r"[.!?;\n:]", rest):
                    cut = start
                    break
            if start < cut < end:
                cut = start
                break
        if not cut:
            return ""
        raw, self._pending = self._pending[:cut], self._pending[cut:]
        self._previous = raw[-1]
        return public_answer_text(prefix + raw)[len(prefix):]

    def finish(self) -> str:
        result = public_answer_text(self._previous + self._pending)[len(self._previous):]
        self._pending = ""
        self._previous = ""
        return result
