"""Parse and validate the [n] citation markers in an LLM answer."""

import re
from dataclasses import dataclass

# Numbers above this are never treated as citations (keeps "[2024]" intact).
MAX_CITATION = 50

# One item: "3", "Source 3", "^3", or a range "1-3" / "1–3".
_ITEM = r"(?:source\s*|\^)?\d+(?:\s*[-–]\s*\d+)?"
# Matches [1], [1, 3], [1-3], [Source 2], [^1], [1; 2] ...
_MARKER = re.compile(rf"\[\s*({_ITEM}(?:\s*[,;]\s*{_ITEM})*)\s*\]", re.IGNORECASE)
# gpt-oss models sometimes use their native style instead: 【1†L1-L3】 or 【2】.
_NATIVE_MARKER = re.compile(r"【\s*(\d+)(?:†[^】]*)?】")


@dataclass(frozen=True)
class CitationResult:
    text: str  # answer with invalid markers removed
    cited: list[int]  # valid source numbers (1-based), in first-cited order


def _expand(item: str) -> list[int]:
    item = re.sub(r"(?i)^(source\s*|\^)", "", item.strip())
    if m := re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", item):
        lo, hi = int(m.group(1)), int(m.group(2))
        if lo <= hi <= lo + MAX_CITATION:
            return list(range(lo, hi + 1))
        return []
    return [int(item)]


def _nums(match: re.Match[str]) -> list[int]:
    return [n for item in re.split(r"\s*[,;]\s*", match.group(1)) for n in _expand(item)]


def validate_citations(answer: str, num_sources: int) -> CitationResult:
    """Keep markers that point to a real source; drop the rest."""
    cited: list[int] = []

    def replace(match: re.Match[str]) -> str:
        numbers = _nums(match)
        if numbers and all(n > MAX_CITATION for n in numbers):
            return match.group(0)  # e.g. a year like [2024], not a citation
        valid = [n for n in numbers if 1 <= n <= num_sources]
        for n in valid:
            if n not in cited:
                cited.append(n)
        return "".join(f"[{n}]" for n in valid)

    text = _NATIVE_MARKER.sub(r"[\1]", answer)  # normalise to [n] first
    text = _MARKER.sub(replace, text)
    text = re.sub(r"【[^】]*】", "", text)  # drop any native marker we couldn't parse
    text = re.sub(r"[ \t]+([.,;:])", r"\1", text)  # tidy " ." left by removed markers
    text = re.sub(r"[ \t]{2,}", " ", text)
    return CitationResult(text=text, cited=cited)


def strip_markers(text: str) -> str:
    """Remove all citation markers, e.g. from old answers sent back as history,
    so the model can't repeat a stale [n] that now points at a different chunk."""

    def drop(match: re.Match[str]) -> str:
        return "" if any(n <= MAX_CITATION for n in _nums(match)) else match.group(0)

    text = _NATIVE_MARKER.sub("", text)
    text = _MARKER.sub(drop, text)
    return re.sub(r"[ \t]+([.,;:])", r"\1", text)
