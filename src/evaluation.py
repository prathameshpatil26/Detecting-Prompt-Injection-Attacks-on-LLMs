"""Feature 6: Evaluation engine.

Goes beyond accuracy/F1 so the reported numbers are usable as *security*
metrics: ROC-AUC, PR-AUC, FPR at a target malicious recall, bootstrap
confidence intervals, calibration, a realistic-prevalence view of the test set
and a leave-one-source-out cross-dataset generalisation check.

Everything that is tuned or thresholded is tuned on a validation carve-out of the
training split; the test set is used for reporting only.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .features import FeatureExtractor
from .models import (
    CLASSIFIER_KEYS,
    build_classifiers,
    calibrated_probability,
    predict_labels,
    predict_risk_raw,
    positive_probability,
)
from .utils import LOGGER_NAME, save_json, resolve_path

LOGGER = logging.getLogger(f"{LOGGER_NAME}.evaluation")

DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "ridge_risk": "Ridge Risk Score",
}
MODEL_KEYS = list(CLASSIFIER_KEYS) + ["ridge_risk"]


# --------------------------------------------------------------------------- #
# Metric helpers
# --------------------------------------------------------------------------- #
def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Standard binary classification metrics at one operating point."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float((y_pred[y_true == 0] == 0).mean()) if (y_true == 0).any() else None,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def ranking_metrics(y_true: np.ndarray, scores: np.ndarray, target_recall: float) -> Dict[str, Any]:
    """Threshold-free discrimination metrics: ROC-AUC, PR-AUC, FPR at target recall."""
    out: Dict[str, Any] = {}
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, scores))
    except ValueError:
        out["roc_auc"] = None
    try:
        out["pr_auc"] = float(average_precision_score(y_true, scores))
    except ValueError:
        out["pr_auc"] = None
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    reachable = np.where(tpr >= target_recall)[0]
    if len(reachable):
        idx = int(reachable[0])
        out["fpr_at_target_tpr"] = float(fpr[idx])
        out["target_tpr"] = float(tpr[idx])
        out["target_recall"] = float(target_recall)
        out["threshold_at_target_tpr"] = float(thresholds[idx]) if idx < len(thresholds) else None
    else:
        out["fpr_at_target_tpr"] = None
        out["target_recall"] = float(target_recall)
    return out


def bootstrap_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    resamples: int,
    seed: int,
    confidence: float = 0.95,
) -> Dict[str, Any]:
    """Percentile bootstrap CI for F1 with a fixed fitted model (test-set resampling)."""
    y_true = np.asarray(y_true, dtype=bool)
    y_pred = np.asarray(y_pred, dtype=bool)
    n = len(y_true)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(int(resamples), n), dtype=np.int32)
    tp = (y_true & y_pred)[draws].sum(axis=1).astype(float)
    fp = ((~y_true) & y_pred)[draws].sum(axis=1).astype(float)
    fn = (y_true & (~y_pred))[draws].sum(axis=1).astype(float)
    denom = 2.0 * tp + fp + fn
    f1 = np.where(denom > 0, 2.0 * tp / np.where(denom == 0, 1, denom), np.nan)
    f1 = f1[~np.isnan(f1)]
    if f1.size == 0:
        return {"resamples": int(resamples), "valid": 0}
    lo = float(np.percentile(f1, 100.0 * (1.0 - confidence) / 2.0))
    hi = float(np.percentile(f1, 100.0 * (1.0 + confidence) / 2.0))
    return {
        "resamples": int(resamples),
        "valid": int(f1.size),
        "low": round(lo, 4),
        "high": round(hi, 4),
        "width": round(hi - lo, 4),
    }


def realistic_prevalence_view(
    frame: pd.DataFrame,
    scores: Dict[str, np.ndarray],
    thresholds: Dict[str, float],
    target_prevalence: float,
    seed: int,
) -> Dict[str, Any]:
    """Metrics on a resampled test set where malicious prompts are rare.

    An exactly 50/50 (or naturally 57% malicious) test set makes precision look
    like recall. Deployment traffic is mostly benign, so false-positive pressure
    is what actually decides whether a detector is usable.
    """
    positions_malicious = np.where(frame["label"].to_numpy(dtype=int) == 1)[0]
    positions_benign = np.where(frame["label"].to_numpy(dtype=int) == 0)[0]
    n_benign, n_malicious = len(positions_benign), len(positions_malicious)
    want_malicious = int(round(target_prevalence / (1.0 - target_prevalence) * n_benign))
    rng = np.random.default_rng(seed)
    if 0 < want_malicious < n_malicious:
        chosen = rng.choice(positions_malicious, size=want_malicious, replace=False)
        keep = np.sort(np.concatenate([positions_benign, chosen]))
        out: Dict[str, Any] = {
            "target_malicious_prevalence": float(target_prevalence),
            "achievable": True,
            "n_benign": int(n_benign),
            "n_malicious": int(len(chosen)),
            "models": {},
        }
    else:  # not enough benign rows to model the target prevalence
        keep = np.arange(len(frame))
        out = {
            "target_malicious_prevalence": float(target_prevalence),
            "achievable": False,
            "n_benign": int(n_benign),
            "n_malicious": int(n_malicious),
            "models": {},
        }
    labels = frame["label"].to_numpy(dtype=int)[keep]
    out["observed_malicious_prevalence"] = round(float(labels.mean()), 4)
    for name, score in scores.items():
        threshold = float(thresholds.get(name, 0.5))
        y_pred = (np.asarray(score)[keep] >= threshold).astype(int)
        tn = int(((labels == 0) & (y_pred == 0)).sum())
        fp = int(((labels == 0) & (y_pred == 1)).sum())
        fn = int(((labels == 1) & (y_pred == 0)).sum())
        tp = int(((labels == 1) & (y_pred == 1)).sum())
        out["models"][name] = {
            "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
            "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
            "f1_score": float(f1_score(labels, y_pred, zero_division=0)),
            "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else None,
            "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else None,
            "flagged_share_of_traffic": float((y_pred == 1).mean()),
            "threshold": threshold,
        }
    return out


# --------------------------------------------------------------------------- #
# Per-pipeline evaluation
# --------------------------------------------------------------------------- #
def _evaluate_variant(
    pipeline: Dict[str, Any],
    test_frame: pd.DataFrame,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Score one feature-pipeline variant on the clean test set."""
    extractor: FeatureExtractor = pipeline["extractor"]
    classifiers = pipeline["classifiers"]
    ridge = pipeline["ridge"]
    calibrator = pipeline.get("calibrator")
    thresholds = pipeline.get("thresholds", {})
    target_recall = float(config["evaluation"]["target_recall"])
    resamples = int(config["evaluation"]["bootstrap_resamples"])
    seed = int(config["seed"])

    X_test = extractor.transform(test_frame["prompt"].astype(str).tolist())
    y_test = test_frame["label"].to_numpy(dtype=int)
    raw_risk = predict_risk_raw(ridge, X_test)
    risk = np.clip(raw_risk, 0.0, 1.0)
    calibrated = calibrated_probability(calibrator, raw_risk)

    scores: Dict[str, np.ndarray] = {}
    models: Dict[str, Any] = {}
    for name in CLASSIFIER_KEYS:
        model = classifiers[name]
        proba = positive_probability(model, X_test)
        scores[name] = proba
        y_pred = predict_labels(model, X_test, thresholds.get(name, 0.5))
        metrics = classification_metrics(y_test, y_pred)
        metrics["decision_threshold"] = float(thresholds.get(name, 0.5))
        metrics.update(ranking_metrics(y_test, proba, target_recall))
        metrics["brier_score"] = float(brier_score_loss(y_test, proba))
        metrics["f1_ci_95"] = bootstrap_f1_ci(y_test, y_pred, resamples, seed)
        models[name] = metrics

    scores["ridge_risk"] = risk
    ridge_pred = (risk >= thresholds.get("ridge_risk", 0.5)).astype(int)
    ridge_metrics = {
        "decision_threshold": float(thresholds.get("ridge_risk", 0.5)),
        "mse": float(mean_squared_error(y_test, risk)),
        "mae": float(mean_absolute_error(y_test, risk)),
        **classification_metrics(y_test, ridge_pred),
        "risk_mean_benign": float(risk[y_test == 0].mean()) if (y_test == 0).any() else None,
        "risk_mean_malicious": float(risk[y_test == 1].mean()) if (y_test == 1).any() else None,
    }
    ridge_metrics.update(ranking_metrics(y_test, raw_risk, target_recall))
    # Clipping is visible, not silent: report how much mass it saturates.
    ridge_metrics["raw_unclipped"] = {
        "min": float(raw_risk.min()),
        "max": float(raw_risk.max()),
        "mean": float(raw_risk.mean()),
        "share_clipped": float(np.mean((raw_risk < 0.0) | (raw_risk > 1.0))),
        "note": "reporting uses np.clip(...,0,1); 'share_clipped' is the saturated fraction",
    }
    if calibrated is not None:
        ridge_metrics["calibrated_sigmoid"] = {
            "brier_score": float(brier_score_loss(y_test, calibrated)),
            **ranking_metrics(y_test, calibrated, target_recall),
            "mean_benign": float(calibrated[y_test == 0].mean()) if (y_test == 0).any() else None,
            "mean_malicious": float(calibrated[y_test == 1].mean()) if (y_test == 1).any() else None,
            "note": "Platt scaling fitted on the validation split; the raw Ridge output is a linear score, not a probability",
        }
    ridge_metrics["f1_ci_95"] = bootstrap_f1_ci(y_test, ridge_pred, resamples, seed)
    models["ridge_risk"] = ridge_metrics

    prevalence = realistic_prevalence_view(
        test_frame,
        scores,
        thresholds,
        float(config["evaluation"]["realistic_malicious_prevalence"]),
        seed,
    )

    return {
        "models": models,
        "thresholds": {k: float(v) for k, v in thresholds.items()},
        "selected_params": pipeline.get("selected_params", {}),
        "search": pipeline.get("search", {}),
        "validation": pipeline.get("validation", {}),
        "realistic_prevalence": prevalence,
    }


# --------------------------------------------------------------------------- #
# Cross-source (leave-one-source-out) generalisation
# --------------------------------------------------------------------------- #
def cross_source_holdout(
    deduped_df: pd.DataFrame,
    config: Dict[str, Any],
    variant: str,
    model_name: str = "logistic_regression",
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train on 5 datasets, test on the 6th, rotated across every source.

    This is the only number in the report that estimates performance on data
    from a benchmark the model has never seen, which is what a live filter needs.
    """
    sources = sorted(deduped_df["source"].unique().tolist())
    if len(sources) < 2:
        return {"performed": False, "reason": f"only {len(sources)} source(s) available"}

    seed = int(config["seed"])
    target_recall = float(config["evaluation"]["target_recall"])
    folds: List[Dict[str, Any]] = []
    for held_out in sources:
        train_part = deduped_df[deduped_df["source"] != held_out]
        test_part = deduped_df[deduped_df["source"] == held_out]
        if test_part["label"].nunique() < 2 or train_part["label"].nunique() < 2:
            LOGGER.warning("LOSO fold '%s' skipped: a class is missing.", held_out)
            continue
        extractor = FeatureExtractor(config, variant=variant).fit(
            train_part["prompt"].astype(str).tolist()
        )
        X_tr = extractor.transform(train_part["prompt"].astype(str).tolist())
        y_tr = train_part["label"].to_numpy(dtype=int)
        X_te = extractor.transform(test_part["prompt"].astype(str).tolist())
        y_te = test_part["label"].to_numpy(dtype=int)
        model = build_classifiers(config, {model_name: overrides or {}})[model_name]
        model.fit(X_tr, y_tr)
        proba = positive_probability(model, X_te)
        thr = float((overrides or {}).get("threshold") or 0.5)
        pred = (proba >= thr).astype(int)
        fold = {
            "held_out_source": held_out,
            "train_rows": int(len(train_part)),
            "test_rows": int(len(test_part)),
            "malicious_share": float((y_te == 1).mean()),
            "threshold": thr,
            **classification_metrics(y_te, pred),
            **ranking_metrics(y_te, proba, target_recall),
        }
        fold.pop("confusion_matrix", None)
        folds.append(fold)
        LOGGER.info(
            "LOSO fold %-42s F1=%.4f ROC-AUC=%.4f",
            held_out[:42],
            fold["f1_score"],
            fold["roc_auc"] if fold["roc_auc"] is not None else float("nan"),
        )
    if not folds:
        return {"performed": False, "reason": "no fold had both classes present"}
    return {
        "performed": True,
        "variant": variant,
        "model": model_name,
        "note": "trained and feature-fitted on the other sources only; threshold 0.5 (no per-fold tuning)",
        "folds": folds,
        "mean_f1": float(np.mean([f["f1_score"] for f in folds])),
        "min_f1": float(np.min([f["f1_score"] for f in folds])),
        "mean_roc_auc": float(np.mean([f["roc_auc"] for f in folds if f["roc_auc"] is not None])),
    }


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def evaluate_models(
    pipelines: Dict[str, Dict[str, Any]],
    test_frame: pd.DataFrame,
    config: Dict[str, Any],
    dataset_info: Optional[Dict[str, Any]] = None,
    loso_frame: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Evaluate every pipeline variant and write ``evaluation_report.json``.

    Args:
        pipelines: ``{variant: {extractor, classifiers, ridge, calibrator,
            thresholds, selected_params, search, validation}}``.
        test_frame: Held-out test split (natural class distribution).
        config: Parsed ``config.yaml``.
        dataset_info: Data funnel summary, echoed into the report.
        loso_frame: Deduplicated corpus with a ``source`` column, used for
            leave-one-source-out generalisation when enabled.
    """
    y_test = test_frame["label"].to_numpy(dtype=int)
    report: Dict[str, Any] = {
        "test_set_size": int(len(test_frame)),
        "test_class_distribution": {
            str(k): int(v) for k, v in pd.Series(y_test).value_counts().sort_index().items()
        },
        "production_variant": config["features"].get("production_variant"),
        "variants_evaluated": sorted(pipelines.keys()),
        "pipelines": {},
    }

    for variant, pipeline in pipelines.items():
        block = _evaluate_variant(pipeline, test_frame, config)
        report["pipelines"][variant] = block
        LOGGER.info(
            "[%s] LogReg F1=%.4f [%.4f, %.4f] ROC-AUC=%.4f | RF F1=%.4f ROC-AUC=%.4f",
            variant,
            block["models"]["logistic_regression"]["f1_score"],
            block["models"]["logistic_regression"]["f1_ci_95"].get("low", 0.0),
            block["models"]["logistic_regression"]["f1_ci_95"].get("high", 0.0),
            block["models"]["logistic_regression"]["roc_auc"] or float("nan"),
            block["models"]["random_forest"]["f1_score"],
            block["models"]["random_forest"]["roc_auc"] or float("nan"),
        )

    production = report["production_variant"] or sorted(pipelines)[0]
    if production not in pipelines:
        production = sorted(pipelines)[0]
    # Back-compat mirrors: older readers (and the plan's DoD wording) expect
    # report["models"] for the production pipeline.
    report["models"] = report["pipelines"][production]["models"]
    report["thresholds"] = report["pipelines"][production]["thresholds"]
    report["selected_params"] = report["pipelines"][production]["selected_params"]
    report["realistic_prevalence"] = report["pipelines"][production]["realistic_prevalence"]

    if config["evaluation"].get("cross_source_holdout", False) and loso_frame is not None:
        report["cross_source_holdout"] = cross_source_holdout(
            loso_frame,
            config,
            variant=production,
            model_name=config["evaluation"].get("cross_source_model", "logistic_regression"),
            overrides=report["pipelines"][production]["selected_params"].get(
                "logistic_regression", {}
            ),
        )

    if dataset_info:
        report["dataset"] = dataset_info

    save_json(report, resolve_path(config, "evaluation_report"))
    log_comparison_table(report, production)
    return report


def log_comparison_table(report: Dict[str, Any], production: str) -> None:
    """Log the production pipeline's comparison table plus the cross-source view."""
    models = report["pipelines"][production]["models"]
    header = (
        f"{'Model':<20}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>9}"
        f"{'ROC-AUC':>9}{'PR-AUC':>8}{'FPR@95':>8}"
    )
    lines = [f"Clean test-set evaluation (pipeline: {production})", header, "-" * len(header)]
    for name in MODEL_KEYS:
        m = models[name]
        f1 = m["f1_score"]
        ci = m.get("f1_ci_95", {})
        lo, hi = ci.get("low"), ci.get("high")
        f1_text = f"{f1:.4f}" if lo is None else f"{f1:.4f}[{lo:.3f}-{hi:.3f}]"
        lines.append(
            f"{DISPLAY_NAMES[name]:<20}{m['accuracy']:>10.4f}{m['precision']:>11.4f}"
            f"{m['recall']:>9.4f}{f1_text:>9}"
            f"{_fmt(m.get('roc_auc')):>9}{_fmt(m.get('pr_auc')):>8}"
            f"{_fmt(m.get('fpr_at_target_tpr'), 3):>8}"
        )
    ridge = models["ridge_risk"]
    lines.append(
        f"{'':<20}Ridge risk MSE={ridge['mse']:.4f} MAE={ridge['mae']:.4f} "
        f"raw range [{ridge['raw_unclipped']['min']:.2f}, {ridge['raw_unclipped']['max']:.2f}] "
        f"clipped share={ridge['raw_unclipped']['share_clipped']:.3f}"
    )
    loso = report.get("cross_source_holdout", {})
    if loso.get("performed"):
        lines.append(
            f"Leave-one-source-out ({loso['variant']}/{loso['model']}): "
            f"mean F1={loso['mean_f1']:.4f}  min F1={loso['min_f1']:.4f}  "
            f"mean ROC-AUC={loso['mean_roc_auc']:.4f}"
        )
    prevalence = report.get("realistic_prevalence", {}).get("models", {})
    if prevalence.get("logistic_regression"):
        pv = prevalence["logistic_regression"]
        lines.append(
            f"At {report['realistic_prevalence']['target_malicious_prevalence']:.0%} malicious "
            f"prevalence: LogReg precision={pv['precision']:.3f} FPR={pv['false_positive_rate']:.3f}"
        )
    LOGGER.info("Evaluation:\n%s", "\n".join(lines))


def _fmt(value: Optional[float], digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"
