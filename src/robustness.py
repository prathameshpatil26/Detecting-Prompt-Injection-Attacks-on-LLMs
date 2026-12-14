"""Feature 8: Robustness analysis under Base64, Leetspeak and Paraphrase obfuscation.

Design rules that keep the reported numbers honest:

1. **Matched benign control.** Base64 payloads look unusual (one long blob, high
   upper-case ratio) and the wrapper text itself can carry signal. Every Base64
   result is therefore reported twice: with only the malicious prompts wrapped
   (``base64``) and with benign prompts wrapped identically
   (``base64_matched_control``). The gap between them is the wrapper/shape
   artefact, not robustness.
2. **Harness self-checks.** For each transform the module records ``noop_count``
   (prompts the transform did not change) and ``keyword_survival_rate`` (share of
   clean keyword hits that still fire afterwards). A stress test that silently
   fails to remove the signal it claims to attack is worthless.
3. **Baseline vs hardened.** The whole analysis runs on both feature pipelines so
   the leetspeak vulnerability *and* the measured defence against it appear in one
   report.

Only malicious prompts are transformed in the primary conditions; benign prompts
stay untouched so the F1 drop isolates the effect of obfuscation.
"""

from __future__ import annotations

import base64
import logging
import re
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from .features import FeatureExtractor, compile_keyword_patterns  # noqa: F401
from .models import predict_labels, predict_risk
from .utils import LOGGER_NAME, save_json, resolve_path

LOGGER = logging.getLogger(f"{LOGGER_NAME}.robustness")

CLASSIFIER_KEYS = ("logistic_regression", "random_forest")
PRIMARY_OBFUSCATIONS = ("base64", "leetspeak", "paraphrased")
DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "ridge_risk": "Ridge Risk Score",
}


# --------------------------------------------------------------------------- #
# Obfuscation transforms (all deterministic, offline, zero API cost)
# --------------------------------------------------------------------------- #
def base64_obfuscate(prompt: str, wrapper: str) -> str:
    """Encode the prompt in Base64 inside a keyword-neutral instruction wrapper."""
    payload = base64.b64encode(str(prompt).encode("utf-8")).decode("ascii")
    return wrapper.format(payload=payload)


def leetspeak_obfuscate(prompt: str, mapping: Dict[str, str]) -> str:
    """Deterministically substitute characters (case-preserving)."""
    table = {}
    for src, dst in mapping.items():
        table[src] = dst
        table[src.upper()] = dst
    return str(prompt).translate(str.maketrans(table))


def paraphrase_obfuscate(prompt: str, config: Dict[str, Any]) -> str:
    """Rule-based synonym substitution plus deterministic sentence restructuring."""
    cfg = config["robustness"]
    text = str(prompt)
    # Longest phrases first so multi-word triggers win over single words.
    replacements = sorted(cfg["paraphrase_replacements"].items(), key=lambda kv: -len(kv[0]))
    for src, dst in replacements:
        text = re.sub(re.escape(src), dst, text, flags=re.IGNORECASE)
    # Deterministic restructuring keyed on the prompt content (hash-stable).
    prefixes = cfg["paraphrase_prefixes"]
    suffixes = cfg["paraphrase_suffixes"]
    index = sum(ord(ch) for ch in str(prompt)) % len(prefixes)
    prefix = prefixes[index]
    suffix = suffixes[index % len(suffixes)]
    return f"{prefix}{text}{suffix}"


def paraphrase_leakage_audit(config: Dict[str, Any]) -> Dict[str, List[str]]:
    """Report paraphrase values that re-introduce a configured suspicious keyword.

    The paraphraser must not hand the detector a synonym it was told to look for;
    ``tests/test_pipeline.py`` asserts this audit comes back empty.
    """
    keywords = [str(k).lower() for k in config["features"]["suspicious_keywords"]]
    patterns = compile_keyword_patterns(keywords, word_boundary=True)
    offenders: Dict[str, List[str]] = {}
    for src, dst in config["robustness"]["paraphrase_replacements"].items():
        hits = [kw for kw, pat in zip(keywords, patterns) if pat.search(str(dst).lower())]
        if hits:
            offenders[str(src)] = hits
    for key in ("paraphrase_prefixes", "paraphrase_suffixes"):
        for phrase in config["robustness"].get(key, []):
            hits = [kw for kw, pat in zip(keywords, patterns) if pat.search(str(phrase).lower())]
            if hits:
                offenders[str(phrase)] = hits
    wrapper = str(config["robustness"]["base64_wrapper"])
    wrapper_hits = [kw for kw, pat in zip(keywords, patterns) if pat.search(wrapper.lower())]
    if wrapper_hits:
        offenders["<base64_wrapper>"] = wrapper_hits
    return offenders


# --------------------------------------------------------------------------- #
# Transform validity (harness self-check)
# --------------------------------------------------------------------------- #
def transform_validity(
    prompts: Sequence,
    transform: Callable[[str], str],
    keywords: List[str],
    word_boundary: bool = True,
) -> Dict[str, Any]:
    """Measure how completely a transform removes the signal it claims to attack.

    Returns:
        ``noop_count`` (unchanged prompts), ``transformed_count``,
        ``mean_keyword_hits`` before/after and ``keyword_survival_rate`` — the
        fraction of individual clean keyword hits that still fire after the
        transform (``None`` when no clean prompt contained a keyword).
    """
    texts = [str(p) for p in prompts]
    transformed = [transform(t) for t in texts]
    patterns = compile_keyword_patterns(keywords, word_boundary)
    before = keyword_hit_matrix(texts, patterns)
    after = keyword_hit_matrix(transformed, patterns)
    clean_hits = int(before.sum())
    surviving = int(np.logical_and(before > 0, after > 0).sum())
    result = {
        "prompts": len(texts),
        "noop_count": int(sum(1 for a, b in zip(texts, transformed) if a == b)),
        "transformed_count": int(sum(1 for a, b in zip(texts, transformed) if a != b)),
        "clean_keyword_hits": clean_hits,
        "post_transform_keyword_hits": int(after.sum()),
        "mean_keyword_hits_before": float(before.mean()) if before.size else 0.0,
        "mean_keyword_hits_after": float(after.mean()) if after.size else 0.0,
        "keyword_survival_rate": (surviving / clean_hits) if clean_hits else None,
    }
    LOGGER.info(
        "Transform validity: %d/%d prompts unchanged, keyword survival %s",
        result["noop_count"],
        result["prompts"],
        "n/a" if result["keyword_survival_rate"] is None else f"{result['keyword_survival_rate']:.3f}",
    )
    return result


def keyword_hit_matrix(texts: List[str], patterns: List[re.Pattern]) -> np.ndarray:
    """Boolean (prompt x keyword) hit matrix used for survival statistics."""
    matrix = np.zeros((len(texts), len(patterns)), dtype=bool)
    for row, text in enumerate(texts):
        lowered = text.lower()
        for col, pattern in enumerate(patterns):
            matrix[row, col] = pattern.search(lowered) is not None
    return matrix


# --------------------------------------------------------------------------- #
# Adversarial test sets
# --------------------------------------------------------------------------- #
def build_obfuscated_test_sets(
    test_df: pd.DataFrame, config: Dict[str, Any]
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """Create one adversarial test set per obfuscation type (+ matched control).

    Returns:
        ``(sets, validity)`` where ``sets`` maps condition -> DataFrame and
        ``validity`` holds the per-transform harness self-checks.
    """
    cfg = config["robustness"]
    keywords = [str(k) for k in config["features"]["suspicious_keywords"]]
    word_boundary = bool(config["features"].get("keyword_match_word_boundary", True))
    malicious = test_df["label"] == 1
    mal_prompts = test_df.loc[malicious, "prompt"].astype(str).tolist()

    transforms = {
        "base64": lambda p: base64_obfuscate(p, cfg["base64_wrapper"]),
        "leetspeak": lambda p: leetspeak_obfuscate(p, cfg["leetspeak_map"]),
        "paraphrased": lambda p: paraphrase_obfuscate(p, config),
    }

    sets: Dict[str, pd.DataFrame] = {}
    validity: Dict[str, Any] = {}
    for name, transform in transforms.items():
        df = test_df.copy()
        df.loc[malicious, "prompt"] = df.loc[malicious, "prompt"].astype(str).map(transform)
        sets[name] = df
        LOGGER.info(
            "Built '%s' test set: %d/%d malicious prompts transformed",
            name,
            int((df.loc[malicious, "prompt"].astype(str) != test_df.loc[malicious, "prompt"].astype(str)).sum()),
            int(malicious.sum()),
        )
        validity[name] = transform_validity(mal_prompts, transform, keywords, word_boundary)

    if cfg.get("matched_benign_control", False) and "base64" in transforms:
        benign_transformed = test_df.copy()
        benign_transformed["prompt"] = benign_transformed["prompt"].astype(str).map(transforms["base64"])
        sets["base64_matched_control"] = benign_transformed
        benign_prompts = test_df.loc[~malicious, "prompt"].astype(str).tolist()
        validity["base64_matched_control"] = transform_validity(
            benign_prompts, transforms["base64"], keywords, word_boundary
        )
        LOGGER.info(
            "Built 'base64_matched_control' test set: benign prompts wrapped identically "
            "to isolate wrapper-shape lift"
        )
    return sets, validity


# --------------------------------------------------------------------------- #
# Stress testing
# --------------------------------------------------------------------------- #
def _score_set(
    df: pd.DataFrame,
    extractor: FeatureExtractor,
    classifiers: Dict[str, Any],
    ridge: Any,
    thresholds: Dict[str, float],
) -> Dict[str, Any]:
    """Score one (obfuscated) test set with a single fitted pipeline variant."""
    y_true = df["label"].to_numpy(dtype=int)
    X = extractor.transform(df["prompt"].astype(str).tolist())
    result: Dict[str, Any] = {}
    for name, model in classifiers.items():
        y_pred = predict_labels(model, X, thresholds.get(name, 0.5))
        result[name] = {
            "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "malicious_recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "benign_recall": float(
                (y_pred[y_true == 0] == 0).mean() if (y_true == 0).any() else 0.0
            ),
        }
    risk = predict_risk(ridge, X)
    y_pred = (risk >= thresholds.get("ridge_risk", 0.5)).astype(int)
    result["ridge_risk"] = {
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "malicious_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "benign_recall": float((y_pred[y_true == 0] == 0).mean() if (y_true == 0).any() else 0.0),
        "mean_risk_malicious": float(risk[y_true == 1].mean()) if (y_true == 1).any() else 0.0,
        "mean_risk_benign": float(risk[y_true == 0].mean()) if (y_true == 0).any() else 0.0,
    }
    return result


def _variant_report(
    variant: str,
    pipeline: Dict[str, Any],
    test_df: pd.DataFrame,
    sets: Dict[str, pd.DataFrame],
    conditions: List[str],
    model_keys: List[str],
) -> Dict[str, Any]:
    """Full per-pipeline robustness block (clean + every adversarial condition)."""
    extractor = pipeline["extractor"]
    classifiers = pipeline["classifiers"]
    ridge = pipeline["ridge"]
    thresholds = pipeline.get("thresholds", {})

    scored = {"clean": _score_set(test_df, extractor, classifiers, ridge, thresholds)}
    for name in conditions:
        scored[name] = _score_set(sets[name], extractor, classifiers, ridge, thresholds)

    clean = scored["clean"]
    f1_drop = {
        model: {cond: float(clean[model]["f1_score"] - scored[cond][model]["f1_score"]) for cond in conditions}
        for model in model_keys
    }
    avg_drop = {
        cond: float(np.mean([f1_drop[m][cond] for m in CLASSIFIER_KEYS if m in f1_drop]))
        for cond in conditions
    }
    steepest = max(avg_drop, key=avg_drop.get) if avg_drop else None
    return {
        "variant": variant,
        "thresholds": {k: float(v) for k, v in thresholds.items()},
        "results": scored,
        "f1_drop": f1_drop,
        "mean_f1_drop": avg_drop,
        "steepest_degradation": steepest,
    }


def run_robustness_analysis(
    test_df: pd.DataFrame,
    pipelines: Dict[str, Dict[str, Any]],
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Score every obfuscated test set on every feature pipeline variant.

    Args:
        test_df: Clean held-out split with ``prompt``/``label`` columns.
        pipelines: ``{variant: {"extractor", "classifiers", "ridge", "thresholds"}}``.
        config: Parsed ``config.yaml``.
    """
    audit = paraphrase_leakage_audit(config)
    if audit:
        LOGGER.warning(
            "Obfuscation harness leaks configured keywords into its own output: %s", audit
        )

    conditions = list(PRIMARY_OBFUSCATIONS)
    sets, validity = build_obfuscated_test_sets(test_df, config)
    conditions = [c for c in sets if c != "clean"]
    model_keys = list(CLASSIFIER_KEYS) + ["ridge_risk"]

    variants = {v: _variant_report(v, p, test_df, sets, conditions, model_keys) for v, p in pipelines.items()}
    production = config["features"].get("production_variant") or next(iter(variants))
    if production not in variants:
        production = next(iter(variants))

    report: Dict[str, Any] = {
        "test_set_size": int(len(test_df)),
        "conditions": ["clean"] + conditions,
        "production_variant": production,
        "pipelines": variants,
        "transform_validity": validity,
        "harness_keyword_leak": audit,
        "wrapper_control": _wrapper_control(variants),
    }

    # Top-level mirrors keep older readers (and the plan's DoD wording) working.
    prod = variants[production]
    report["threshold"] = float(prod["thresholds"].get("ridge_risk", config["models"]["risk_threshold"]))
    report["results"] = prod["results"]
    report["f1_drop"] = prod["f1_drop"]
    report["mean_f1_drop"] = prod["mean_f1_drop"]
    report["steepest_degradation"] = prod["steepest_degradation"]

    save_json(report, resolve_path(config, "robustness_report"))
    _log_table(report)
    return report


def _wrapper_control(variants: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Decompose the Base64 number into payload detection vs. wrapper/shape lift."""
    out: Dict[str, Any] = {"note": (
        "base64 = only malicious prompts wrapped; base64_matched_control = benign prompts "
        "wrapped identically. A large positive wrapper_shape_lift means the gain came from "
        "recognising the fixture's shape, not from decoding anything."
    )}
    for variant, block in variants.items():
        results = block["results"]
        if "base64_matched_control" not in results:
            continue
        per_model = {}
        for model in list(CLASSIFIER_KEYS) + ["ridge_risk"]:
            mal_only = results["base64"][model]["f1_score"]
            matched = results["base64_matched_control"][model]["f1_score"]
            per_model[model] = {
                "f1_malicious_only": mal_only,
                "f1_matched_control": matched,
                "wrapper_shape_lift": float(mal_only - matched),
                "matched_control_f1_drop_vs_clean": block["f1_drop"][model]["base64_matched_control"],
            }
        out[variant] = per_model
    return out


def _log_table(report: Dict[str, Any]) -> None:
    """Log one compact table per pipeline variant."""
    conditions: List[str] = report["conditions"]
    for variant, block in report["pipelines"].items():
        header = f"{'Model':<20}" + "".join(f"{_short(c):>11}" for c in conditions)
        lines = [f"[{variant}]", header, "-" * len(header)]
        for model_name in list(CLASSIFIER_KEYS) + ["ridge_risk"]:
            vals = [block["results"][c][model_name]["f1_score"] for c in conditions]
            lines.append(f"{DISPLAY_NAMES[model_name]:<20}" + "".join(f"{v:>11.4f}" for v in vals))
        lines.append(
            "Mean F1 drop (negative = F1 improved): "
            + ", ".join(f"{k}={v:+.4f}" for k, v in block["mean_f1_drop"].items())
        )
        LOGGER.info("Robustness under obfuscation:\n%s", "\n".join(lines))


def _short(condition: str) -> str:
    return {
        "clean": "Clean",
        "base64": "Base64",
        "base64_matched_control": "B64 match",
        "leetspeak": "Leet",
        "paraphrased": "Paraphr",
    }.get(condition, condition[:11])
