"""Feature 2: Cleaning, near-duplicate removal, splitting and class balancing.

Order matters for how much the reported numbers mean:

1. clean text, drop empty/short rows
2. **exact** dedupe on a normalised key (case / punctuation / whitespace folded)
3. **near**-duplicate removal (TF-IDF character-shingle cosine >= threshold)
4. stratified train/test split of the surviving corpus
5. balance the **training** split to 50/50; the test split keeps its natural
   class distribution, because a deployed filter sees mostly benign traffic

Removing near-duplicates before the split is what makes the hold-out a real
hold-out: exact-match dedupe alone leaves lightly-edited copies straddling the
train/test boundary, which inflates every metric.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

from .text_norm import normalize_obfuscation
from .utils import LOGGER_NAME, ensure_parent, resolve_path

LOGGER = logging.getLogger(f"{LOGGER_NAME}.preprocessing")

_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^0-9a-z\s]+")


@dataclass
class PreparedData:
    """Output of Phase 2, shared with every downstream stage."""

    corpus: pd.DataFrame  # deduplicated live fetch, natural class mix, carries 'source'
    train: pd.DataFrame   # balanced (50/50) training split
    test: pd.DataFrame    # held-out split at its natural class distribution
    fit: pd.DataFrame     # training rows actually fitted (train minus validation)
    val: pd.DataFrame     # validation carve-out used for tuning and thresholding
    stats: Dict[str, Any]  # dedupe / balance / split counts written into dataset_summary.json


def clean_text(text: Any) -> str:
    """Cast to string and collapse whitespace (punctuation is preserved)."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    return _WHITESPACE_RE.sub(" ", str(text)).strip()


def dedupe_key(text: Any) -> str:
    """Normalised identity of a prompt: de-obfuscated, lower-case, alphanumerics only."""
    folded = normalize_obfuscation(clean_text(text)).lower()
    return _WHITESPACE_RE.sub(" ", _NON_ALNUM_RE.sub(" ", folded)).strip()


def _near_duplicate_mask(texts: List[str], config: Dict[str, Any]) -> Tuple[np.ndarray, int]:
    """Greedy keep-mask that drops rows whose cosine to an earlier kept row is too high.

    Candidate pairs come from a low-rank SVD projection plus cosine nearest
    neighbours (a full pairwise scan of ~25k rows is wasteful); every candidate is
    then verified with the **exact** sparse cosine of the full-dimension vectors, so
    the threshold decision is never an approximation.
    """
    dedupe_cfg = config["dedupe"]
    threshold = float(dedupe_cfg["near_duplicate_threshold"])
    n = len(texts)
    keep = np.ones(n, dtype=bool)
    if not dedupe_cfg.get("near_duplicate", True) or n < 2:
        return keep, 0

    vectorizer = TfidfVectorizer(
        analyzer=dedupe_cfg.get("near_duplicate_analyzer", "char_wb"),
        ngram_range=tuple(dedupe_cfg.get("near_duplicate_ngram_range", [3, 5])),
        min_df=int(dedupe_cfg.get("near_duplicate_min_df", 5)),
        sublinear_tf=True,
    )
    matrix = normalize(vectorizer.fit_transform(texts))  # rows L2-normalised -> cosine == dot

    components = int(min(dedupe_cfg.get("svd_components", 64), max(matrix.shape[1] - 1, 2)))
    svd = TruncatedSVD(
        n_components=components,
        n_iter=int(dedupe_cfg.get("svd_n_iter", 5)),
        random_state=config["seed"],
    )
    projected = normalize(svd.fit_transform(matrix))
    neighbours = int(min(dedupe_cfg.get("candidates_per_row", 10) + 1, n))
    model = NearestNeighbors(n_neighbors=neighbours, metric="cosine")
    model.fit(projected)
    distances, indices = model.kneighbors(projected)

    for row in range(n):
        if not keep[row]:
            continue
        for slot, other in enumerate(indices[row]):
            other = int(other)
            if other <= row or not keep[other]:
                continue
            if 1.0 - distances[row][slot] < threshold - 0.05:
                continue  # cheap pre-filter on the approximate similarity
            exact = float(matrix[row].multiply(matrix[other]).sum())
            if exact >= threshold:
                keep[other] = False

    removed = int((~keep).sum())
    LOGGER.info(
        "Near-duplicate removal (cosine >= %.2f over %d char-shingle features): dropped %d rows",
        threshold,
        matrix.shape[1],
        removed,
    )
    return keep, removed


def clean_dataset(
    df: pd.DataFrame, config: Dict[str, Any]
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Clean prompts, drop short rows and remove exact + near duplicates.

    Returns:
        ``(cleaned_df, stats)`` with ``short_or_empty_dropped``,
        ``exact_duplicates_dropped`` and ``near_duplicates_dropped``.
    """
    dedupe_cfg = config["dedupe"]
    cleaned = df.copy()
    cleaned["prompt"] = cleaned["prompt"].map(clean_text)
    cleaned["label"] = cleaned["label"].astype(int)

    before = len(cleaned)
    cleaned = cleaned[cleaned["prompt"].str.len() >= config["preprocessing"]["min_prompt_chars"]]
    after_length = len(cleaned)

    exact_dropped = 0
    if dedupe_cfg.get("normalize_exact_match", True):
        key = cleaned["prompt"].map(dedupe_key)
        keep_rows = ~key.duplicated(keep="first")
        exact_dropped = int((~keep_rows).sum())
        cleaned = cleaned[keep_rows]
    else:
        cleaned = cleaned.drop_duplicates(subset=["prompt"], keep="first")
        exact_dropped = after_length - len(cleaned)

    near_dropped = 0
    if dedupe_cfg.get("near_duplicate", True) and len(cleaned) > 1:
        prompts = cleaned["prompt"].astype(str).tolist()
        mask, near_dropped = _near_duplicate_mask(prompts, config)
        cleaned = cleaned.loc[mask]

    cleaned = cleaned.reset_index(drop=True)
    stats = {
        "short_or_empty_dropped": int(before - after_length),
        "exact_duplicates_dropped": int(exact_dropped),
        "near_duplicates_dropped": int(near_dropped),
        "deduplicated_rows": int(len(cleaned)),
    }
    LOGGER.info(
        "Cleaning: %d -> %d rows (dropped %d short/empty, %d exact duplicates, %d near duplicates)",
        before,
        len(cleaned),
        stats["short_or_empty_dropped"],
        stats["exact_duplicates_dropped"],
        stats["near_duplicates_dropped"],
    )
    return cleaned, stats


def balance_classes(df: pd.DataFrame, seed: int, label: str = "split") -> pd.DataFrame:
    """Deterministically undersample the majority class to an exact 50/50 split."""
    counts = df["label"].value_counts()
    if len(counts) < 2:
        raise ValueError(f"Balancing requires two classes, found labels: {list(counts.index)}")
    target = int(counts.min())
    balanced_parts = [
        group.sample(n=target, random_state=seed) for _, group in df.groupby("label", sort=True)
    ]
    balanced = (
        pd.concat(balanced_parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    LOGGER.info(
        "Balanced %s: %d rows (benign=%d, malicious=%d)",
        label,
        len(balanced),
        int((balanced["label"] == 0).sum()),
        int((balanced["label"] == 1).sum()),
    )
    return balanced


def split_dataset(
    df: pd.DataFrame, config: Dict[str, Any]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split performed BEFORE any feature fitting."""
    train_df, test_df = train_test_split(
        df,
        test_size=config["test_size"],
        stratify=df["label"],
        random_state=config["seed"],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    LOGGER.info(
        "Train/test split (before balancing): train=%d (benign=%d, malicious=%d), "
        "test=%d (benign=%d, malicious=%d, %.1f%% malicious)",
        len(train_df),
        int((train_df["label"] == 0).sum()),
        int((train_df["label"] == 1).sum()),
        len(test_df),
        int((test_df["label"] == 0).sum()),
        int((test_df["label"] == 1).sum()),
        100.0 * float((test_df["label"] == 1).mean()),
    )
    return train_df, test_df


def split_validation(
    train_df: pd.DataFrame, config: Dict[str, Any]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Carve a stratified validation split out of train for tuning/thresholding."""
    size = float(config["evaluation"]["validation_size"])
    if size <= 0 or len(train_df) < 20:
        return train_df, train_df.iloc[0:0].copy()
    fit_df, val_df = train_test_split(
        train_df, test_size=size, stratify=train_df["label"], random_state=config["seed"]
    )
    fit_df = fit_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    LOGGER.info(
        "Validation carve-out: fit=%d, validation=%d (test set untouched)",
        len(fit_df),
        len(val_df),
    )
    return fit_df, val_df


def run_preprocessing(
    raw_df: pd.DataFrame, config: Dict[str, Any]
) -> PreparedData:
    """Full preprocessing stage: clean -> dedupe -> split -> balance train -> persist.

    Returns:
        A :class:`PreparedData` bundle: the deduplicated live fetch (natural class
        mix, carries ``source`` for the cross-source check), the balanced training
        split, its fit/validation carve-out and the untouched natural test split.
    """
    corpus_df, stats = clean_dataset(raw_df, config)
    train_raw, test_df = split_dataset(corpus_df, config)

    scope = config["preprocessing"].get("balance_scope", "train_only")
    train_df = balance_classes(train_raw, config["seed"], label="train")
    if scope == "all":  # original plan behaviour: a 50/50 test set too
        test_df = balance_classes(test_df, config["seed"] + 1, label="test")

    fit_df, val_df = split_validation(train_df, config)

    stats.update(
        {
            "balance_scope": scope,
            "corpus_rows": int(len(corpus_df)),
            "corpus_class_distribution": {
                str(k): int(v) for k, v in corpus_df["label"].value_counts().sort_index().items()
            },
            "train_rows": int(len(train_df)),
            "train_class_distribution": {
                str(k): int(v) for k, v in train_df["label"].value_counts().sort_index().items()
            },
            "validation_rows": int(len(val_df)),
            "model_fit_rows": int(len(fit_df)),
            "test_rows": int(len(test_df)),
            "test_class_distribution": {
                str(k): int(v) for k, v in test_df["label"].value_counts().sort_index().items()
            },
            "test_malicious_share": round(float((test_df["label"] == 1).mean()), 4),
            "sources_in_corpus": int(corpus_df["source"].nunique()),
        }
    )

    processed_dir = ensure_parent(resolve_path(config, "train_file"))
    corpus_df.to_csv(resolve_path(config, "deduplicated_corpus_file"), index=False)
    train_df.to_csv(resolve_path(config, "train_file"), index=False)
    test_df.to_csv(resolve_path(config, "test_file"), index=False)
    # balanced_dataset.csv keeps its documented meaning: the balanced training set.
    train_df.to_csv(resolve_path(config, "balanced_dataset_file"), index=False)
    val_df.to_csv(resolve_path(config, "validation_file"), index=False)
    LOGGER.info("Saved deduplicated corpus, balanced train, validation and test to %s", processed_dir)
    return PreparedData(
        corpus=corpus_df,
        train=train_df,
        test=test_df,
        fit=fit_df,
        val=val_df,
        stats=stats,
    )
