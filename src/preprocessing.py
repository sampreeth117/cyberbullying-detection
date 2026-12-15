"""NLP text preprocessing utilities for cyberbullying detection."""

import re
from typing import Iterable, List

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Preserve negation words that carry important sentiment/intent signals
_NEGATION_WORDS = {"no", "not", "nor", "never", "neither", "none", "nobody", "nothing"}
STOP_WORDS = ENGLISH_STOP_WORDS.difference(_NEGATION_WORDS)

# Expand common social-media abbreviations and obfuscated slang
SLANG_MAP = {
    "kys": "kill yourself",
    "kms": "kill myself",
    "stfu": "shut up",
    "gtfo": "get out",
    "pos": "piece of trash",
    "wtf": "what the hell",
    "af": "very",
    "bs": "nonsense",
    "ur": "your",
    "u": "you",
    "r": "are",
    "idc": "not care",
    "idgaf": "not care",
    "btch": "bitch",
    "bch": "bitch",
    "fck": "fuck",
    "fuk": "fuck",
    "sht": "shit",
    "smh": "shaking head",
    "thot": "slut",
    "ngl": "honestly",
    "npc": "mindless follower",
}

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_PATTERN = re.compile(r"@[A-Za-z0-9_]+")
_HASHTAG_SYMBOL_PATTERN = re.compile(r"#")
_NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def _expand_slang(tokens: List[str]) -> List[str]:
    """Expand known abbreviations/slang while keeping original slang token when helpful."""
    expanded: List[str] = []
    for tok in tokens:
        if tok in SLANG_MAP:
            expanded.extend(SLANG_MAP[tok].split())
            if len(tok) > 1:
                expanded.append(tok)
        else:
            expanded.append(tok)
    return expanded


def clean_text(text: str, remove_stopwords: bool = True) -> str:
    """Normalize and clean a single text string for vectorization.

    Steps:
    1. Coerce non-string/None inputs safely to empty string.
    2. Lowercase and strip URLs and @mentions.
    3. Remove '#' symbol while keeping hashtag text.
    4. Keep only lowercase ASCII letters and spaces.
    5. Expand common abbreviations/slang.
    6. Optionally filter out English stopwords (preserving negations).
    """
    if not isinstance(text, str):
        return ""

    cleaned = text.lower()
    cleaned = _URL_PATTERN.sub(" ", cleaned)
    cleaned = _MENTION_PATTERN.sub(" ", cleaned)
    cleaned = _HASHTAG_SYMBOL_PATTERN.sub("", cleaned)
    cleaned = _NON_ALPHA_PATTERN.sub(" ", cleaned)
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()

    if not cleaned:
        return ""

    tokens = _expand_slang(cleaned.split())

    if remove_stopwords:
        tokens = [tok for tok in tokens if tok not in STOP_WORDS and len(tok) > 1]
        return " ".join(tokens)

    return " ".join(tokens)


def clean_corpus(texts: Iterable[str], remove_stopwords: bool = True) -> List[str]:
    """Clean an iterable of text strings."""
    return [clean_text(t, remove_stopwords=remove_stopwords) for t in texts]
