"""
QueryParser — temporal intent classification and date extraction for TemporalRAG.

Uses regex for obvious patterns, falls back to phi3:mini for ambiguous queries.
"""

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import requests

logger = logging.getLogger(__name__)

OLLAMA_BASE = "http://localhost:11434"

# ─── Intent taxonomy ─────────────────────────────────────────────────────────

class TemporalIntent:
    CURRENT = "current"
    POINT_IN_TIME = "point_in_time"
    CHANGE = "change"
    CURRENCY = "currency"
    TREND = "trend"


@dataclass
class ParsedQuery:
    raw_query: str
    intent: str
    target_date: Optional[datetime] = None
    date_range: Optional[tuple[datetime, datetime]] = None
    doc_reference: Optional[str] = None
    cleaned_query: str = ""


# ─── Regex patterns ──────────────────────────────────────────────────────────

_YEAR_RE = re.compile(r"\b(20\d{2}|19\d{2})\b")
_FULL_DATE_RE = re.compile(
    r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b"
    r"|\b(january|february|march|april|may|june|july|august|september|october|november|december)"
    r"\s+\d{1,2},?\s+\d{4}\b",
    re.IGNORECASE,
)

_POINT_IN_TIME_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r"\bin\s+\d{4}\b",
        r"\bas\s+of\s+",
        r"\bback\s+in\b",
        r"\bin\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)",
        r"\bprior\s+to\b",
        r"\bbefore\s+\d{4}\b",
        r"\bat\s+the\s+time\b",
        r"\bhistorical(ly)?\b",
        r"\bwas\s+the\s+policy\b",
        r"\bused\s+to\s+be\b",
    ]
]

_CHANGE_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r"\bwhat\s+(has\s+)?changed\b",
        r"\bhow\s+(did|has)\s+.{0,20}change\b",
        r"\bdifference\s+between\b",
        r"\bcompar(e|ing|ed)\b",
        r"\bupdat(e|ed|es|ing)\b.{0,20}\bfrom\b",
        r"\bamend(ed|ment)s?\b",
        r"\brevised?\b",
        r"\bbetween\s+\d{4}\s+and\s+\d{4}\b",
        r"\bfrom\s+\d{4}\s+to\s+\d{4}\b",
    ]
]

_CURRENCY_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r"\bstill\s+(current|valid|accurate|applicable|active)\b",
        r"\bup[\s-]to[\s-]date\b",
        r"\boutdated?\b",
        r"\bexpired?\b",
        r"\bsupersed(ed|es)\b",
        r"\bno\s+longer\s+valid\b",
        r"\bhas\s+.{0,20}\bchanged\s+since\b",
        r"\bis\s+.{0,30}\bstill\b",
        r"\bcurrent(ly)?\s+valid\b",
    ]
]

_TREND_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r"\bover\s+(time|the\s+years|the\s+past)\b",
        r"\btrend\b",
        r"\bevolution?\b",
        r"\bevolv(e|ed|ing)\b",
        r"\bhistory\s+of\b",
        r"\bhow\s+.{0,20}(evolved?|changed)\s+over\b",
        r"\bprogress(ion|ed)?\b",
        r"\btrajectory\b",
        r"\blong[\s-]term\b",
        r"\bchronolog\w+\b",
    ]
]

_STRIP_TEMPORAL = [
    re.compile(p, re.IGNORECASE) for p in [
        r"\bin\s+\d{4}\b",
        r"\bas\s+of\s+[\w,\s]+(?=\?|$|\s{2})",
        r"\bback\s+in\s+\d{4}\b",
        r"\bbetween\s+\d{4}\s+and\s+\d{4}\b",
        r"\bfrom\s+\d{4}\s+to\s+\d{4}\b",
        r"\bwhat\s+(has\s+)?changed\b",
        r"\bover\s+time\b",
        r"\bstill\s+current\b",
        r"\bup\s*to\s*date\b",
    ]
]

_MONTH_MAP = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}


# ─── QueryParser ─────────────────────────────────────────────────────────────

class QueryParser:
    def __init__(self, use_llm_fallback: bool = True) -> None:
        self.use_llm_fallback = use_llm_fallback

    def parse(self, query: str) -> ParsedQuery:
        intent = self.classify_intent(query)
        dates = self.extract_dates(query)
        cleaned = self._strip_temporal_markers(query)

        target_date = None
        date_range = None

        if intent == TemporalIntent.POINT_IN_TIME and dates:
            target_date = dates[0]
        elif intent == TemporalIntent.CHANGE and len(dates) >= 2:
            date_range = (min(dates), max(dates))
        elif intent == TemporalIntent.CURRENCY and dates:
            target_date = dates[0]
        elif intent == TemporalIntent.TREND and len(dates) >= 2:
            date_range = (min(dates), max(dates))

        return ParsedQuery(
            raw_query=query,
            intent=intent,
            target_date=target_date,
            date_range=date_range,
            cleaned_query=cleaned,
        )

    def classify_intent(self, query: str) -> str:
        """Classify temporal intent using regex; fall back to phi3:mini if ambiguous."""
        # Deterministic regex pass
        if any(p.search(query) for p in _CURRENCY_PATTERNS):
            return TemporalIntent.CURRENCY
        if any(p.search(query) for p in _CHANGE_PATTERNS):
            return TemporalIntent.CHANGE
        if any(p.search(query) for p in _TREND_PATTERNS):
            return TemporalIntent.TREND
        if any(p.search(query) for p in _POINT_IN_TIME_PATTERNS):
            return TemporalIntent.POINT_IN_TIME

        # If there's a year but no strong signal, call it POINT_IN_TIME
        if _YEAR_RE.search(query):
            return TemporalIntent.POINT_IN_TIME

        # LLM fallback for ambiguous cases
        if self.use_llm_fallback:
            return self._llm_classify(query)

        return TemporalIntent.CURRENT

    def _llm_classify(self, query: str) -> str:
        prompt = (
            "Classify the temporal intent of this question into exactly one category.\n\n"
            "Categories:\n"
            "- current: asking about the present state\n"
            "- point_in_time: asking about a specific past date/year\n"
            "- change: asking what changed between two time periods\n"
            "- currency: asking if information is still valid/current\n"
            "- trend: asking how something evolved over time\n\n"
            f"Question: {query}\n\n"
            "Reply with exactly one word (the category name):"
        )
        try:
            payload = {
                "model": "phi3:mini",
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": 10, "temperature": 0.0},
            }
            r = requests.post(f"{OLLAMA_BASE}/api/generate", json=payload, timeout=60)
            r.raise_for_status()
            answer = r.json()["response"].strip().lower().split()[0]
            valid = {TemporalIntent.CURRENT, TemporalIntent.POINT_IN_TIME,
                     TemporalIntent.CHANGE, TemporalIntent.CURRENCY, TemporalIntent.TREND}
            return answer if answer in valid else TemporalIntent.CURRENT
        except Exception as e:
            logger.warning("LLM intent classification failed: %s", e)
            return TemporalIntent.CURRENT

    def extract_dates(self, query: str) -> list[datetime]:
        """Extract all dates/years from the query."""
        dates = []

        # Full dates: YYYY-MM-DD or Month DD, YYYY
        for m in _FULL_DATE_RE.finditer(query):
            s = m.group(0)
            try:
                for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%B %d, %Y", "%B %d %Y"):
                    try:
                        dt = datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
                        dates.append(dt)
                        break
                    except ValueError:
                        continue
            except Exception:
                pass

        # Bare years
        for m in _YEAR_RE.finditer(query):
            year = int(m.group(1))
            if 1990 <= year <= 2030:
                dt = datetime(year, 6, 15, tzinfo=timezone.utc)  # mid-year default
                if not any(abs((dt - d).days) < 200 for d in dates):
                    dates.append(dt)

        return sorted(dates)

    def _strip_temporal_markers(self, query: str) -> str:
        cleaned = query
        for pat in _STRIP_TEMPORAL:
            cleaned = pat.sub(" ", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
        return cleaned


# ─── Quick test ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = QueryParser(use_llm_fallback=False)
    tests = [
        "What is the current policy on data retention?",
        "What was the privacy fee in 2019?",
        "What changed between 2020 and 2023 regarding travel reimbursement?",
        "Is the 2018 policy on remote work still current?",
        "How has the cybersecurity policy evolved over time?",
        "What were the scholarship requirements as of January 2021?",
    ]
    for q in tests:
        parsed = parser.parse(q)
        print(f"Q: {q}")
        print(f"  intent={parsed.intent} | target={parsed.target_date} | range={parsed.date_range}")
        print(f"  cleaned={parsed.cleaned_query}\n")
