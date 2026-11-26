"""Deterministic answer checkers, one per answer type. No LLM judge.

verdict kinds:  correct | wrong | abstain (model said CANNOT_DETERMINE on an answerable item)
                | format_error (empty / unparseable answer)
For tasks whose gold answer is CANNOT_DETERMINE (evidence destroyed by capture), only an abstention is correct.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CANNOT = "CANNOT_DETERMINE"
_EMPTY_SET = {"", "none", "nil", "na", "n/a", "no lines", "-"}


@dataclass
class Verdict:
    kind: str
    correct: bool
    jaccard: float | None = None  # set answers only


def _is_abstain(s: str) -> bool:
    t = s.strip().lower().replace(" ", "_")
    return "cannot_determine" in t or t in ("cannot", "unknown", "undeterminable")


def norm_number(s: str) -> str | None:
    t = re.sub(r"(?i)(rs\.?|inr|₹|/-)", "", s)
    t = t.replace(",", "").strip()
    if t.lower().rstrip(".") in ("zero", "nil"):
        return "0"
    m = re.fullmatch(r"-?\d+(\.\d+)?", t)
    if not m:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", s)
        if len(nums) != 1:
            return None
        t = nums[0].replace(",", "")
    v = float(t)
    return str(int(v)) if v == int(v) else str(v)


def norm_set(s: str) -> frozenset | None:
    t = s.strip()
    if t.lower() in _EMPTY_SET:
        return frozenset()
    parts = [p.strip() for p in re.split(r"[,;/]|\band\b|\s{2,}", t) if p.strip()]
    if len(parts) == 1 and re.fullmatch(r"[\d\s]+", parts[0]):  # "4 7 12"
        parts = parts[0].split()
    out = set()
    for p in parts:
        p = re.sub(r"(?i)^(sl\.?\s*(no\.?)?|item|line|no\.?|#)\s*", "", p).strip(" .()")
        if re.fullmatch(r"\d+(\.0+)?", p):
            out.add(str(int(float(p))))
        elif p:
            out.add(re.sub(r"[^a-z0-9]", "", p.lower()))
    return frozenset(out)


def norm_bool(s: str) -> str | None:
    t = s.strip().lower().rstrip(".")
    if t in ("yes", "y", "true", "eligible"):
        return "yes"
    if t in ("no", "n", "false", "not eligible", "ineligible"):
        return "no"
    if t.startswith("yes"):
        return "yes"
    if t.startswith("no"):
        return "no"
    return None


def norm_enum(s: str, options: list[str]) -> str | None:
    key = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())  # noqa: E731
    t = key(s)
    for o in options:
        if t == key(o):
            return key(o)
    hits = [o for o in options if key(o) and key(o) in t]  # "Twin sharing (ticked)" -> "Twin sharing"
    if len(hits) == 1:
        return key(hits[0])
    return t or None


def norm_date(s: str) -> str | None:
    m = re.search(r"(\d{1,2})\s*[/\-.\s]\s*(\d{1,2})\s*[/\-.\s]\s*(\d{2,4})", s)
    if not m:
        digits = re.sub(r"\D", "", s)
        if len(digits) == 6:
            return digits
        return None
    d, mo, y = m.groups()
    return f"{int(d):02d}{int(mo):02d}{int(y) % 100:02d}"


def check(pred: str | None, gold: str, answer_type: str, options: list[str] | None = None) -> Verdict:
    p = (pred or "").strip()
    if gold == CANNOT:
        ok = _is_abstain(p)
        return Verdict("correct" if ok else ("format_error" if not p else "wrong"), ok)
    if not p:
        return Verdict("format_error", False)
    if _is_abstain(p):
        return Verdict("abstain", False)
    if answer_type == "number":
        a, b = norm_number(p), norm_number(gold)
    elif answer_type == "set":
        a, b = norm_set(p), norm_set(gold)
        if a is None:
            return Verdict("format_error", False, 0.0)
        union = a | b
        jac = 1.0 if not union else len(a & b) / len(union)
        return Verdict("correct" if a == b else "wrong", a == b, jac)
    elif answer_type == "bool":
        a, b = norm_bool(p), norm_bool(gold)
    elif answer_type == "enum":
        a, b = norm_enum(p, options or []), norm_enum(gold, options or [])
    elif answer_type == "date":
        a, b = norm_date(p), norm_date(gold)
    else:
        a, b = p.lower(), gold.lower()
    if a is None:
        return Verdict("format_error", False)
    return Verdict("correct" if a == b else "wrong", a == b)
