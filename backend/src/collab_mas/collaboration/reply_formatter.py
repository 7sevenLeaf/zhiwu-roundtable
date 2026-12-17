"""Cohesive mentor reply readability & structured step formatter.

Guarantees that whenever a mentor presents ordered steps or multi-point lists
(e.g. `1. ... 2. ... 3. ...`, `1、... 2、...`, `（1）...（2）...`, `第一步...第二步...`),
every step is placed on its own paragraph separated by ONE blank line (`\\n\\n`),
while leaving decimal numbers (`3.2`, `3.85`), dates (`2026.07`), exam codes (`408`),
and inline citations (`[WEB_1]`) completely untouched.
"""
from __future__ import annotations

import re

# Matches inline ordered step markers preceded by sentence punctuation or whitespace (NOT decimals like 3.2!)
# Allows digit-leading items like "1. 408数据结构" / "2、985复试线" when '.' is followed by space or '、'/'）'/'．'.
_INLINE_ARABIC_STEP_RE = re.compile(
    r"(?:(?<=[。！？!?；;：:\n])|(?<=\s))\s*(?=(?:[1-9]|1[0-2])(?:(?:\.\s+|[、\)．]\s*)[^\s]|\.(?!\d)[^\s]))"
)
_INLINE_PAREN_STEP_RE = re.compile(
    r"(?:(?<=[。！？!?；;：:\n])|(?<=\s))\s*(?=(?:（[1-9]）|\([1-9]\))\s*[^\s])"
)
_INLINE_CN_ORDINAL_STEP_RE = re.compile(
    r"(?:(?<=[。！？!?；;：:\n])|(?<=\s))\s*(?=(?:第[一二三四五六]|[一二三四五六]、)\s*[^\s])"
)

# Line-start detector for an explicit ordered step item
_LINE_STARTS_STEP_RE = re.compile(
    r"^(?:(?:[1-9]|1[0-2])(?:(?:\.\s+|[、\)．]\s*)[^\s]|\.(?!\d)[^\s])|（[1-9]）|\([1-9]\)|第[一二三四五六](?:步|点|阶段|条|，|、|：|:)|[一二三四五六]、)"
)


def format_mentor_step_paragraphs(text: str) -> str:
    """Format ordered steps (1/2/3, 1、/2、, (1)/(2), 第一步/第二步) with one blank line (`\\n\\n`) between items."""
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return raw

    # Count candidate ordered markers; only break into step paragraphs when >= 2 ordered items appear
    # (or 1 leading step + subsequent steps) so single prose mentions like "第1志愿" are never split.
    work = _INLINE_ARABIC_STEP_RE.sub("\n\n", raw)
    work = _INLINE_PAREN_STEP_RE.sub("\n\n", work)
    work = _INLINE_CN_ORDINAL_STEP_RE.sub("\n\n", work)

    # Also ensure single-newline separated step lines get an empty blank line (`\n\n`) between them
    lines = [ln.strip() for ln in work.split("\n")]
    step_line_count = sum(1 for ln in lines if ln and _LINE_STARTS_STEP_RE.match(ln))
    if step_line_count < 2:
        # Clean up any accidental single split if fewer than 2 real ordered steps exist
        return re.sub(r"\n{3,}", "\n\n", raw).strip()

    rebuilt: list[str] = []
    for ln in lines:
        if not ln:
            continue
        if rebuilt:
            prev = rebuilt[-1]
            # Always insert a blank line before a step line, or after a step line transitioning to summary
            if _LINE_STARTS_STEP_RE.match(ln) or _LINE_STARTS_STEP_RE.match(prev):
                rebuilt.append("")
        rebuilt.append(ln)

    result = "\n".join(rebuilt)
    # Normalize any excessive blank lines to strictly ONE blank line (`\n\n`)
    result = re.sub(r"\n{3,}", "\n\n", result).strip()
    return result


def join_segments_preserving_paragraphs(texts: list[str]) -> str:
    """Join mentor reply segments while preserving step paragraph blank lines (`\\n\\n`)."""
    cleaned = [t.strip() for t in texts if t and t.strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return format_mentor_step_paragraphs(cleaned[0])
    # If any segment already starts with an ordered step marker or contains newlines, join with `\n\n`
    if any("\n" in t or _LINE_STARTS_STEP_RE.match(t) for t in cleaned):
        merged = "\n\n".join(cleaned)
    else:
        merged = " ".join(cleaned)
    return format_mentor_step_paragraphs(merged)
