"""Deterministic answer checking for the bilingual benchmark.

Answers stay natural-language, so checks are conservative heuristics by answer_type:
  text   : expected value(s) appear as normalized substrings
  number : expected number appears after removing dates/times/ids from the response
  time   : expected HH:MM:SS appears among normalized clock times
No LLM judge is used; correctness is always computed by code.
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any


def normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value))
    text = text.replace("\u3000", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


_DATE_ISO = re.compile(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b")
_DATE_JA = re.compile(r"\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日")
_TIME_COLON = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?(?!\d)")
_TIME_JA = re.compile(r"(\d{1,2})\s*時(?:\s*(\d{1,2})\s*分)?")
_ID_TOKEN = re.compile(r"\b[\w-]*_\w[\w-]*\b")
_ALNUM_ID = re.compile(r"\b[a-z]+\d+[a-z0-9]*\b")
_NUMBER = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)")


def strip_non_answer_numbers(text: str) -> str:
    """Remove date/time/identifier-like tokens so they don't match count answers."""
    cleaned = normalize_text(text)
    cleaned = _DATE_ISO.sub(" ", cleaned)
    cleaned = _DATE_JA.sub(" ", cleaned)
    cleaned = _TIME_COLON.sub(" ", cleaned)
    cleaned = _TIME_JA.sub(" ", cleaned)
    cleaned = _ID_TOKEN.sub(" ", cleaned)
    cleaned = _ALNUM_ID.sub(" ", cleaned)
    return cleaned


def extract_numbers(text: str) -> list[float]:
    cleaned = strip_non_answer_numbers(text)
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
    return [float(match.group(1)) for match in _NUMBER.finditer(cleaned)]


def _normalize_times(text: str) -> set[str]:
    normalized = normalize_text(text)
    times: set[str] = set()
    for match in _TIME_COLON.finditer(normalized):
        hours, minutes, seconds = match.groups()
        times.add(f"{int(hours):02d}:{int(minutes):02d}:{int(seconds or 0):02d}")
    for match in _TIME_JA.finditer(normalized):
        hours, minutes = match.groups()
        times.add(f"{int(hours):02d}:{int(minutes or 0):02d}:00")
    return times


def check_answer(item: dict[str, Any], response_text: str) -> bool:
    response = normalize_text(response_text)
    if not response:
        return False
    answer = item.get("answer")
    answer_type = item.get("answer_type")
    if answer_type == "text":
        expected_values = answer if isinstance(answer, list) else [answer]
        for value in expected_values:
            expected = normalize_text(value)
            if not expected:
                return False
            if expected not in response:
                return False
        return True
    if answer_type == "number":
        try:
            expected_number = float(answer)
        except (TypeError, ValueError):
            return False
        return any(
            math.isclose(found, expected_number, rel_tol=1e-9, abs_tol=1e-9)
            for found in extract_numbers(response_text)
        )
    if answer_type == "time":
        expected_times = _normalize_times(str(answer))
        if not expected_times:
            return False
        return bool(expected_times & _normalize_times(response_text))
    raise ValueError(f"unknown answer_type: {answer_type!r}")
