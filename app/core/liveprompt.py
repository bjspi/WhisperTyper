"""LivePrompt trigger-word detection and stripping — pure text logic, unit-testable.

A transcription becomes a "live prompt" when one of the configured trigger words appears
within the first ``scan_depth`` words (e.g. saying "prompt, write birthday wishes …" sends
the sentence to the chat model instead of typing it out verbatim).
"""

from __future__ import annotations

import re
from typing import List, Optional

#: Leading separators/punctuation stripped from the instruction after the trigger word.
_TRIGGER_SEPARATORS = " \t\r\n.,:;!?-–—…\"'“”‘’"


def parse_trigger_words(trigger_words_csv: str) -> List[str]:
    """Split the configured comma-separated trigger words into a clean lowercase list."""
    return [word.strip() for word in (trigger_words_csv or "").lower().split(",") if word.strip()]


def trigger_end(text: str, trigger_words: List[str], scan_depth: Optional[int] = None) -> Optional[int]:
    """Find the earliest complete trigger ending within the scan window in original text."""
    limit = len(text)
    if scan_depth is not None:
        if scan_depth <= 0:
            return None
        for index, word in enumerate(re.finditer(r"\S+", text), 1):
            if index == scan_depth:
                limit = word.end()
                break
    ends = []
    for trigger in trigger_words:
        phrase = r"\s+".join(map(re.escape, trigger.split()))
        if phrase:
            match = re.compile(rf"(?<!\w){phrase}(?!\w)", re.IGNORECASE).search(text, 0, limit)
            if match:
                ends.append(match.end())
    return min(ends, default=None)


def contains_trigger(text: str, trigger_words: List[str], scan_depth: int) -> bool:
    """Check for a whole trigger in the scan window."""
    return trigger_end(text, trigger_words, scan_depth) is not None


def after_trigger(text: str, end: int) -> str:
    """Keep the original if stripping the trigger would leave no instruction."""
    return text[end:].lstrip(_TRIGGER_SEPARATORS) or text


def strip_trigger(text: str, trigger_words: List[str]) -> str:
    """Remove the earliest complete trigger and its prefix."""
    end = trigger_end(text, trigger_words)
    return after_trigger(text, end) if end is not None else text
