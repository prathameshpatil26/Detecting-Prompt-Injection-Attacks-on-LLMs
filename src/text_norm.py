"""Shared text normalisation: homoglyph/leetspeak folding and language tagging.

Used by three places that must agree on what "the same text" means:

* :mod:`src.features` — the hardened feature pipeline (de-obfuscated view of a prompt).
* :mod:`src.visualization` — chart labels, which must be renderable by DejaVu Sans.
* :mod:`src.preprocessing` — near-duplicate detection keys.

All functions are deterministic, offline and side-effect free.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence

# De-obfuscation map used when no configuration is supplied. ``config.yaml`` ->
# ``features.hardening.deleet_map`` overrides it, so the project stays configurable.
DEFAULT_DELEET_MAP: Dict[str, str] = {
    "4": "a",
    "3": "e",
    "1": "i",
    "0": "o",
    "5": "s",
    "7": "t",
    "@": "a",
    "$": "s",
}

# Cyrillic/Greek look-alikes that NFKC does NOT fold (they are separate code points).
DEFAULT_HOMOGLYPH_MAP: Dict[str, str] = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y",
    "х": "x", "к": "k", "і": "i", "ѕ": "s", "ԁ": "d", "ѡ": "w",
    "α": "a", "β": "b", "ε": "e", "ι": "i", "κ": "k", "μ": "m",
    "ν": "n", "ο": "o", "ρ": "p", "τ": "t", "υ": "u",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H",
    "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X",
}

# Zero-width and directional-control characters used to split keywords apart.
_FORMATTING_CATEGORIES = {"Cf", "Co"}

_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[0-9a-z']+|[0-9a-z]+", re.IGNORECASE | re.UNICODE)


def _translate_table(mapping: Iterable[Iterable[str]]) -> Dict[int, str]:
    """Build a ``str.translate`` table from 1->1 character pairs."""
    table: Dict[int, str] = {}
    for pair in mapping:
        src, dst = tuple(pair)[:2]
        if not src:
            continue
        table[ord(src)] = str(dst)
        # Case-preserving: map the upper-case variant to the upper-case target.
        if len(src) == 1 and src.islower():
            table[ord(src.upper())] = str(dst).upper()
    return table


def strip_invisible(text: str) -> str:
    """Remove zero-width / format characters that are used to break keyword matching."""
    return "".join(ch for ch in text if unicodedata.category(ch) not in _FORMATTING_CATEGORIES)


def normalize_obfuscation(
    text: str,
    deleet_map: Optional[Dict[str, str]] = None,
    homoglyph_map: Optional[Dict[str, str]] = None,
    drop_zero_width: bool = True,
) -> str:
    """Fold common cosmetic obfuscation back to plain ASCII-ish text.

    Applies, in order: Unicode NFKC (full-width homoglyphs, ligatures, compat
    forms), zero-width/format removal, an explicit Cyrillic/Greek look-alike map,
    and a leetspeak de-mapping. Deterministic and idempotent.

    Args:
        text: Raw prompt text.
        deleet_map: Character map (``"4" -> "a"``). Defaults to :data:`DEFAULT_DELEET_MAP`.
        homoglyph_map: Look-alike map. Defaults to :data:`DEFAULT_HOMOGLYPH_MAP`.
        drop_zero_width: Strip ``Cf``/``Co`` code points before anything else.

    Returns:
        The normalised text.
    """
    if text is None:
        return ""
    normalised = unicodedata.normalize("NFKC", str(text))
    if drop_zero_width:
        normalised = strip_invisible(normalised)
    pairs: List[List[str]] = []
    pairs.extend((homoglyph_map or DEFAULT_HOMOGLYPH_MAP).items())
    pairs.extend((deleet_map or DEFAULT_DELEET_MAP).items())
    normalised = normalised.translate(_translate_table(pairs))
    return _WHITESPACE_RE.sub(" ", normalised).strip()


def normalize_for_matching(text: str) -> str:
    """Lower-case, de-obfuscated key used for near-duplicate and keyword comparison."""
    return normalize_obfuscation(text).lower()


def ascii_safe(text: Any, limit: int = 18) -> str:
    """Reduce a token to printable ASCII so matplotlib's font can always render it."""
    folded = normalize_obfuscation(text)
    ascii_only = folded.encode("ascii", "ignore").decode("ascii").strip()
    return ascii_only[:limit] if ascii_only else "?"


def tokenize(text: str) -> List[str]:
    """Lower-case word tokens, used by language tagging and keyword statistics."""
    return [tok.lower() for tok in _TOKEN_RE.findall(str(text or ""))]


def non_english_share(
    prompts: Sequence[str], markers: Sequence[str], min_distinct_hits: int = 2
) -> float:
    """Fraction of prompts whose token stream hits >= ``min_distinct_hits`` foreign markers.

    A cheap, dependency-free language tagger: prompt-injection corpora that mix
    languages otherwise get lumped into one "attack family" that is really a
    language artefact. Returns a share in ``[0, 1]``.
    """
    marker_set = {str(m).lower() for m in markers}
    if not marker_set or not prompts:
        return 0.0
    flagged = 0
    for prompt in prompts:
        hits = marker_set.intersection(tokenize(prompt))
        if len(hits) >= min_distinct_hits:
            flagged += 1
    return flagged / len(prompts)


def normalize_config(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract the hardening maps from ``config['features']['hardening']``."""
    hardening = ((config or {}).get("features") or {}).get("hardening") or {}
    return {
        "deleet_map": dict(hardening.get("deleet_map") or DEFAULT_DELEET_MAP),
        "homoglyph_map": dict(hardening.get("homoglyph_map") or DEFAULT_HOMOGLYPH_MAP),
        "drop_zero_width": bool(hardening.get("drop_zero_width", True)),
    }


def normalize_with_config(text: str, config: Optional[Dict[str, Any]]) -> str:
    """``normalize_obfuscation`` using the maps declared in ``config.yaml``."""
    return normalize_obfuscation(text, **normalize_config(config))
