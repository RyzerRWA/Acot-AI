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
    "or the user's requested language. Keep relevant public links when needed."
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


def public_answer_text(text: str) -> str:
    return _REPLY_TERMS.sub(_replacement, text)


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

    # Longer than the longest phrase in _REPLY_TERMS, including the source label.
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
        for match in _REPLY_TERMS.finditer(prefix + self._pending, len(prefix)):
            start, end = match.start() - len(prefix), match.end() - len(prefix)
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
