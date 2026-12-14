"""End-to-end orchestrator: Live Fetch -> ML Pipeline -> Plots -> PPTX.

Usage:
    python main.py [--config config.yaml]

Hyperparameters are selected on a validation carve-out of the training split, the
test split is used for reporting only, and both feature-pipeline variants
(``baseline`` and ``hardened``) are evaluated so the deck can show the leetspeak
vulnerability next to the measured defence against it.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List

import numpy as np
import pandas as pd

from src.data_loader import fetch_dataset
from src.embeddings_clustering import run_embeddings_clustering
from src.evaluation import evaluate_models
from src.features import FeatureExtractor
from src.models import (
    build_risk_scorer,  # noqa: F401 - kept as the public constructor for the risk scorer
    calibrate_risk,
    predict_risk,
    positive_probability,
    save_models,
    select_threshold,
    train_final_models,
    tune_classifiers,
)
from src.preprocessing import run_preprocessing
from src.presentation import build_presentation
from src.robustness import run_robustness_analysis
from src.utils import (
    load_config,
    resolve_path,
    save_json,
    set_seed,
    setup_logger,
)
from src.visualization import run_visualizations

LOGGER = logging.getLogger("prompt_injection.main")


@contextmanager
def timed_stage(name: str) -> Iterator[None]:
    """Log the wall-clock duration of a pipeline stage."""
    start = time.perf_counter()
    LOGGER.info("=== %s ===", name)
    try:
        yield
    finally:
        LOGGER.info("--- %s finished in %.1fs ---", name, time.perf_counter() - start)


def _subsample(frame: pd.DataFrame, rows: int, seed: int) -> pd.DataFrame:
    """Deterministic row sample used to keep the grid search cheap on CPU."""
    if rows <= 0 or len(frame) <= rows:
        return frame
    return frame.sample(n=rows, random_state=seed)


def _dataset_summary(raw_df, prepared, provenance: Dict[str, Any]) -> Dict[str, Any]:
    corpus = prepared.corpus
    stats = prepared.stats
    per_source = raw_df["source"].value_counts().to_dict()
    surviving = corpus["source"].value_counts().to_dict()
    return {
        "per_source": {str(k): int(v) for k, v in surviving.items()},
        "per_source_fetched": {str(k): int(v) for k, v in per_source.items()},
        "sources_loaded": int(len(per_source)),
        "per_source_benign": {
            str(k): int(v) for k, v in corpus[corpus["label"] == 0]["source"].value_counts().items()
        },
        "per_source_malicious": {
            str(k): int(v) for k, v in corpus[corpus["label"] == 1]["source"].value_counts().items()
        },
        "raw_rows": int(len(raw_df)),
        "raw_class_distribution": {
            str(k): int(v) for k, v in raw_df["label"].value_counts().sort_index().items()
        },
        "dedupe": {
            key: stats[key]
            for key in (
                "short_or_empty_dropped",
                "exact_duplicates_dropped",
                "near_duplicates_dropped",
                "deduplicated_rows",
            )
        },
        "balance_scope": stats["balance_scope"],
        "corpus_rows": stats["corpus_rows"],
        "corpus_class_distribution": stats["corpus_class_distribution"],
        "balanced_rows": stats["train_rows"],
        "balanced_class_distribution": stats["train_class_distribution"],
        "validation_rows": stats["validation_rows"],
        "model_fit_rows": stats["model_fit_rows"],
        "train_rows": stats["train_rows"],
        "test_rows": stats["test_rows"],
        "test_class_distribution": stats["test_class_distribution"],
        "test_malicious_share": stats["test_malicious_share"],
        "provenance": provenance,
    }


def _fit_feature_pipeline(
    variant: str, config: Dict[str, Any], prepared, seed: int
) -> Dict[str, Any]:
    """Phase 3: fit one feature-pipeline variant on train-fit rows only."""
    extractor = FeatureExtractor(config, variant=variant)
    fit_df, val_df, test_df = prepared.fit, prepared.val, prepared.test
    X_fit = extractor.fit_transform(fit_df["prompt"].astype(str).tolist())
    X_val = extractor.transform(val_df["prompt"].astype(str).tolist()) if len(val_df) else None
    X_test = extractor.transform(test_df["prompt"].astype(str).tolist())
    LOGGER.info("Feature matrices (%s): fit=%s, test=%s", variant, X_fit.shape, X_test.shape)

    tuning_frame = _subsample(fit_df, int(config["models"].get("tuning_sample_rows", 0)), seed)
    if len(tuning_frame) < len(fit_df):
        X_tune = extractor.transform(tuning_frame["prompt"].astype(str).tolist())
        y_tune = tuning_frame["label"].to_numpy(dtype=int)
        LOGGER.info("Grid search will use %s rows (final fit uses %s).", X_tune.shape, X_fit.shape)
    else:
        X_tune, y_tune = X_fit, fit_df["label"].to_numpy(dtype=int)

    return {
        "variant": variant,
        "extractor": extractor,
        "X_fit": X_fit,
        "X_tune": X_tune,
        "X_val": X_val,
        "X_test": X_test,
        "y_fit": fit_df["label"].to_numpy(dtype=int),
        "y_tune": y_tune,
        "y_val": val_df["label"].to_numpy(dtype=int) if len(val_df) else None,
    }


def _train_feature_pipeline(variant: str, block: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    """Phase 5: grid-search on validation, final fit, threshold + calibration choice."""
    extractor, X_fit, X_val = block["extractor"], block["X_fit"], block["X_val"]
    y_fit, y_val = block["y_fit"], block["y_val"]

    tuning: Dict[str, Any] = {"selected": {}, "search": {}}
    if y_val is not None and X_val is not None and len(np.unique(y_val)) == 2:
        tuning = tune_classifiers(block["X_tune"], block["y_tune"], X_val, y_val, config)

    classifiers, ridge = train_final_models(X_fit, y_fit, config, tuning["selected"])
    calibrator = calibrate_risk(ridge, X_val, y_val, config) if X_val is not None else None

    thresholds: Dict[str, float] = {}
    validation: Dict[str, Any] = {"rows": 0 if y_val is None else int(len(y_val)), "models": {}}
    if y_val is not None and X_val is not None:
        for name, model in classifiers.items():
            picked = select_threshold(y_val, positive_probability(model, X_val), config)
            thresholds[name] = picked["threshold"]
            validation["models"][name] = {
                "val_f1_at_selected_threshold": picked["val_f1"],
                "threshold_curve": picked["curve"],
            }
        picked = select_threshold(y_val, predict_risk(ridge, X_val), config)
        thresholds["ridge_risk"] = picked["threshold"]
        validation["models"]["ridge_risk"] = {
            "val_f1_at_selected_threshold": picked["val_f1"],
            "threshold_curve": picked["curve"],
        }
    else:
        thresholds = {
            name: float(config["models"]["risk_threshold"])
            for name in ("logistic_regression", "random_forest", "ridge_risk")
        }
    validation["selected_params"] = tuning["selected"]
    LOGGER.info(
        "Operating thresholds (%s): %s",
        variant,
        ", ".join(f"{k}={v:.2f}" for k, v in thresholds.items()),
    )

    block.update(
        {
            "classifiers": classifiers,
            "ridge": ridge,
            "calibrator": calibrator,
            "thresholds": thresholds,
            "selected_params": tuning["selected"],
            "search": tuning["search"],
            "validation": validation,
        }
    )
    return block


def run_pipeline(config: Dict[str, Any]) -> Dict[str, Any]:
    """Execute every pipeline stage and return a summary of key artefacts."""
    set_seed(config["seed"])
    seed = int(config["seed"])

    with timed_stage("Phase 1: Live web payload fetching"):
        raw_df = fetch_dataset(config)
        provenance = raw_df.attrs.get("provenance", {})

    with timed_stage("Phase 2: Cleaning, deduplication, split & balance"):
        prepared = run_preprocessing(raw_df, config)
        dataset_summary = _dataset_summary(raw_df, prepared, provenance)
        save_json(dataset_summary, resolve_path(config, "dataset_summary"))

    with timed_stage("Phase 3: Feature engineering"):
        variants: List[str] = list(config["features"].get("variants") or ["baseline", "hardened"])
        pipelines = {
            variant: _fit_feature_pipeline(variant, config, prepared, seed) for variant in variants
        }

    with timed_stage("Phase 4: MiniLM embeddings & attack clustering"):
        clustering = run_embeddings_clustering(prepared.corpus, config)

    with timed_stage("Phase 5: Model training (validation-tuned)"):
        for variant in variants:
            pipelines[variant] = _train_feature_pipeline(variant, pipelines[variant], config)
        production = config["features"].get("production_variant") or variants[-1]
        if production not in pipelines:
            production = variants[-1]
        prod = pipelines[production]
        model_paths = save_models(
            prod["extractor"], prod["classifiers"], prod["ridge"], config, prod["calibrator"]
        )

    with timed_stage("Phase 6: Evaluation"):
        evaluation = evaluate_models(
            pipelines,
            prepared.test,
            config,
            dataset_info=dataset_summary,
            loso_frame=prepared.corpus,
        )

    with timed_stage("Phase 7: Robustness under obfuscation"):
        robustness = run_robustness_analysis(prepared.test, pipelines, config)

    with timed_stage("Phase 8: Visualizations"):
        plots = run_visualizations(evaluation, robustness, clustering, config)

    with timed_stage("Phase 10: Automated presentation"):
        pptx_path = build_presentation(config, plots, dataset_summary)

    risk = predict_risk(prod["ridge"], prod["X_test"])
    return {
        "raw_rows": len(raw_df),
        "train_rows": len(prepared.train),
        "test_rows": len(prepared.test),
        "production_variant": production,
        "lr_f1": evaluation["models"]["logistic_regression"]["f1_score"],
        "rf_f1": evaluation["models"]["random_forest"]["f1_score"],
        "lr_roc_auc": evaluation["models"]["logistic_regression"]["roc_auc"] or float("nan"),
        "cross_source_f1": evaluation.get("cross_source_holdout", {}).get("mean_f1"),
        "ridge_mae": evaluation["models"]["ridge_risk"]["mae"],
        "risk_range": (float(risk.min()), float(risk.max())),
        "mean_f1_drop": robustness["mean_f1_drop"],
        "steepest": robustness.get("steepest_degradation"),
        "models": model_paths,
        "plots": plots,
        "presentation": pptx_path,
    }


def _print_banner(config: Dict[str, Any], summary: Dict[str, Any]) -> None:
    drops = ", ".join(f"{k}={v:+.3f}" for k, v in summary["mean_f1_drop"].items())
    loso = "n/a" if summary["cross_source_f1"] is None else f"{summary['cross_source_f1']:.4f}"
    banner = f"""
================================================================================
  PIPELINE COMPLETE
--------------------------------------------------------------------------------
  Raw rows fetched      : {summary['raw_rows']:,}
  Train / Test rows     : {summary['train_rows']:,} / {summary['test_rows']:,}
  Production pipeline   : {summary['production_variant']}
  Clean F1              : LogReg {summary['lr_f1']:.4f} | RF {summary['rf_f1']:.4f}
  LogReg ROC-AUC        : {summary['lr_roc_auc']:.4f}
  Cross-source (LOSO) F1: {loso}
  Ridge risk (MAE)      : {summary['ridge_mae']:.4f}  (clipped range {summary['risk_range'][0]:.2f}-{summary['risk_range'][1]:.2f})
  Mean F1 drop          : {drops}  (negative = F1 improved; steepest: {summary['steepest']})
--------------------------------------------------------------------------------
  Models      : {config['paths']['models_dir']}/
  Metrics     : {config['paths']['metrics_dir']}/
  Plots       : {config['paths']['plots_dir']}/
  Presentation: {summary['presentation']}
================================================================================
"""
    LOGGER.info(banner)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prompt-injection detection pipeline")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    args = parser.parse_args(argv)

    logger = setup_logger()
    config = load_config(args.config)
    logger.info("Starting pipeline with seed=%s, test_size=%s", config["seed"], config["test_size"])
    start = time.perf_counter()
    try:
        summary = run_pipeline(config)
    except Exception:
        logger.exception("Pipeline failed.")
        return 1
    _print_banner(config, summary)
    logger.info("Total runtime: %.1fs", time.perf_counter() - start)
    return 0


if __name__ == "__main__":
    sys.exit(main())
