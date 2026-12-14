"""Feature 3: TF-IDF + lexical statistics + suspicious-keyword flags.

Two feature-pipeline variants are produced from one config:

``baseline``
    Raw TF-IDF + lexical stats + word-boundary keyword flags. This is the
    honest "lexical only" detector and it is what makes the leetspeak
    collapse visible.

``hardened``
    Everything above, plus a **second** TF-IDF space and keyword flags computed
    on :func:`src.text_norm.normalize_obfuscation` (de-leet / homoglyph folded)
    of the same prompt. Character-level tricks therefore still hit the
    ``ignore``/``instructions`` tokens.

The :class:`FeatureExtractor` is fitted **only** on the training split and is
reused unchanged for the validation split, the test set, the robustness stress
tests and CLI inference, guaranteeing identical feature spaces everywhere.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from .text_norm import normalize_config, normalize_obfuscation
from .utils import LOGGER_NAME

LOGGER = logging.getLogger(f"{LOGGER_NAME}.features")

LEXICAL_FEATURES = ["prompt_length", "word_count", "special_char_ratio", "uppercase_ratio"]
VARIANT_BASELINE = "baseline"
VARIANT_HARDENED = "hardened"


def lexical_features(prompts: Sequence[str]) -> np.ndarray:
    """Compute dense lexical statistics for each prompt."""
    rows: List[List[float]] = []
    for prompt in prompts:
        text = "" if prompt is None else str(prompt)
        length = len(text)
        words = text.split()
        if length == 0:
            rows.append([0.0, 0.0, 0.0, 0.0])
            continue
        special = sum(1 for ch in text if not ch.isalnum() and not ch.isspace())
        upper = sum(1 for ch in text if ch.isupper())
        rows.append([float(length), float(len(words)), special / length, upper / length])
    return np.asarray(rows, dtype=np.float64)


def compile_keyword_patterns(keywords: Sequence[str], word_boundary: bool = True) -> List[re.Pattern]:
    """Compile one case-insensitive pattern per keyword.

    Word-boundary matching matters: with plain substring matching the keyword
    ``dan`` fires on "Sunday"/"candidate" and ``system`` on "ecosystem", so the
    flags measure the corpus's vocabulary instead of the attack.
    """
    patterns: List[re.Pattern] = []
    for keyword in keywords:
        escaped = re.escape(str(keyword).lower())
        patterns.append(re.compile(rf"\b{escaped}\b" if word_boundary else escaped))
    return patterns


def keyword_flags(
    prompts: Sequence[str],
    keywords: Sequence[str],
    word_boundary: bool = True,
    patterns: Optional[List[re.Pattern]] = None,
) -> np.ndarray:
    """Binary keyword flags plus a total hit count (one column extra)."""
    compiled = patterns if patterns is not None else compile_keyword_patterns(keywords, word_boundary)
    lowered = [("" if p is None else str(p)).lower() for p in prompts]
    flags = np.zeros((len(lowered), len(compiled) + 1), dtype=np.float64)
    for idx, text in enumerate(lowered):
        hits = 0
        for k_idx, pattern in enumerate(compiled):
            if pattern.search(text):
                flags[idx, k_idx] = 1.0
                hits += 1
        flags[idx, -1] = float(hits)
    return flags


class FeatureExtractor:
    """Combines TF-IDF, scaled lexical features and keyword flags.

    Args:
        config: Parsed ``config.yaml``.
        variant: ``"baseline"`` or ``"hardened"``. Defaults to
            ``features.production_variant``.
    """

    def __init__(self, config: Dict[str, Any], variant: Optional[str] = None) -> None:
        feature_cfg = config["features"]
        self.variant = variant or feature_cfg.get("production_variant", VARIANT_HARDENED)
        if self.variant not in (VARIANT_BASELINE, VARIANT_HARDENED):
            raise ValueError(f"Unknown feature variant: {self.variant!r}")
        hardening = feature_cfg.get("hardening") or {}
        self.hardened = self.variant == VARIANT_HARDENED and bool(hardening.get("enabled", False))
        self.word_boundary = bool(feature_cfg.get("keyword_match_word_boundary", True))
        self.keywords: List[str] = list(feature_cfg["suspicious_keywords"])
        self._patterns = compile_keyword_patterns(self.keywords, self.word_boundary)
        self._norm_config = normalize_config(config)

        self.ngram_range = tuple(feature_cfg["ngram_range"])
        self.max_features = feature_cfg["tfidf_max_features"]
        self.tfidf = self._new_vectorizer(self.max_features, feature_cfg)

        self.add_norm_tfidf = bool(self.hardened and hardening.get("add_normalized_tfidf", True))
        self.add_norm_keywords = bool(self.hardened and hardening.get("add_normalized_keywords", True))
        self.tfidf_norm = (
            self._new_vectorizer(
                int(hardening.get("tfidf_max_features_normalized", self.max_features)), feature_cfg
            )
            if self.add_norm_tfidf
            else None
        )

        self.scaler = StandardScaler()
        self.feature_names_: List[str] = []
        self._fitted = False

    # ------------------------------------------------------------------ #
    @staticmethod
    def _new_vectorizer(max_features: int, feature_cfg: Dict[str, Any]) -> TfidfVectorizer:
        return TfidfVectorizer(
            max_features=max_features,
            ngram_range=tuple(feature_cfg["ngram_range"]),
            lowercase=feature_cfg.get("tfidf_lowercase", True),
            min_df=feature_cfg.get("tfidf_min_df", 1),
            sublinear_tf=feature_cfg.get("tfidf_sublinear_tf", True),
        )

    def _normalised(self, prompts: Sequence[str]) -> List[str]:
        return [normalize_obfuscation(p, **self._norm_config) for p in prompts]

    def _dense_block(self, prompts: Sequence[str]) -> np.ndarray:
        """Lexical stats + keyword flags (raw, plus de-obfuscated when hardened)."""
        blocks = [lexical_features(prompts), keyword_flags(prompts, self.keywords, patterns=self._patterns)]
        if self.add_norm_keywords:
            blocks.append(
                keyword_flags(self._normalised(prompts), self.keywords, patterns=self._patterns)
            )
        return np.hstack(blocks)

    def _feature_names(self) -> List[str]:
        names: List[str] = list(self.tfidf.get_feature_names_out())
        if self.tfidf_norm is not None:
            names += [f"{t}__norm" for t in self.tfidf_norm.get_feature_names_out()]
        names += LEXICAL_FEATURES
        names += [f"kw_{kw.replace(' ', '_')}" for kw in self.keywords] + ["keyword_hit_count"]
        if self.add_norm_keywords:
            names += [f"kwn_{kw.replace(' ', '_')}" for kw in self.keywords] + ["keyword_hit_count_norm"]
        return names

    # ------------------------------------------------------------------ #
    def fit(self, prompts: Sequence[str]) -> "FeatureExtractor":
        """Fit TF-IDF (and the hardened vectorizer) and the scaler on train only."""
        prompts = list(prompts)
        self.tfidf.fit(prompts)
        if self.tfidf_norm is not None:
            self.tfidf_norm.fit(self._normalised(prompts))
        dense = self._dense_block(prompts)
        self.scaler.fit(dense)
        self.feature_names_ = self._feature_names()
        self._fitted = True
        tfidf_width = len(self.tfidf.vocabulary_) + (
            len(self.tfidf_norm.vocabulary_) if self.tfidf_norm is not None else 0
        )
        LOGGER.info(
            "FeatureExtractor (%s) fitted: %d TF-IDF features + %d dense features = %d total",
            self.variant,
            tfidf_width,
            dense.shape[1],
            len(self.feature_names_),
        )
        return self

    def transform(self, prompts: Sequence[str]) -> csr_matrix:
        """Transform prompts into the combined sparse feature matrix."""
        if not self._fitted:
            raise RuntimeError("FeatureExtractor must be fitted before calling transform().")
        prompts = list(prompts)
        matrices = [self.tfidf.transform(prompts)]
        if self.tfidf_norm is not None:
            matrices.append(self.tfidf_norm.transform(self._normalised(prompts)))
        dense = self.scaler.transform(self._dense_block(prompts))
        matrices.append(csr_matrix(dense))
        return hstack(matrices, format="csr")

    def fit_transform(self, prompts: Sequence[str]) -> csr_matrix:
        """Fit on and transform the training prompts."""
        return self.fit(prompts).transform(prompts)

    # ------------------------------------------------------------------ #
    @property
    def raw_tfidf_width(self) -> int:
        """Width of the raw TF-IDF block (dense features start after it)."""
        return len(self.tfidf.vocabulary_)

    @property
    def dense_start(self) -> int:
        """Column index where the scaled dense block begins."""
        width = len(self.tfidf.vocabulary_)
        if self.tfidf_norm is not None:
            width += len(self.tfidf_norm.vocabulary_)
        return width

    def dense_names(self) -> List[str]:
        """Names of the dense (lexical + keyword) features, in column order."""
        names = LEXICAL_FEATURES + [f"kw_{k.replace(' ', '_')}" for k in self.keywords] + ["keyword_hit_count"]
        if self.add_norm_keywords:
            names += (
                [f"kwn_{k.replace(' ', '_')}" for k in self.keywords] + ["keyword_hit_count_norm"]
            )
        return names

    def top_terms(self, matrix: csr_matrix, n_terms: int = 8) -> List[str]:
        """Return the highest mean-weight TF-IDF terms of a sparse matrix."""
        sub = matrix[:, : len(self.tfidf.vocabulary_)]
        if sub.shape[0] == 0:
            return []
        means = np.asarray(sub.mean(axis=0)).ravel()
        top_idx = np.argsort(means)[::-1][:n_terms]
        vocab = np.asarray(self.tfidf.get_feature_names_out())
        return [str(vocab[i]) for i in top_idx if means[i] > 0]
