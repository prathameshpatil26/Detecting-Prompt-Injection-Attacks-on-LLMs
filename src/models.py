"""Features 5 & 7: Logistic Regression, Random Forest and Ridge risk scoring.

Hyperparameters come from ``config.yaml``. When ``models.<estimator>.search`` is
present the estimator is grid-searched on a **validation carve-out of the training
split** (never on the test set), the winning configuration is logged into
``evaluation_report.json`` and the operating decision threshold is selected on the
same validation split.
"""

from __future__ import annotations

import itertools
import logging
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score

from .features import FeatureExtractor
from .text_norm import normalize_config, normalize_obfuscation
from .utils import LOGGER_NAME, resolve_path

LOGGER = logging.getLogger(f"{LOGGER_NAME}.models")
CLASSIFIER_KEYS = ("logistic_regression", "random_forest")


def _resolve_n_jobs(requested: int) -> int:
    """Fall back to single-process training when joblib workers are unavailable.

    Some sandboxed/restricted Windows environments deny the pipes joblib needs
    for a worker pool; training then proceeds serially instead of crashing. The
    probe never reaches loky's physical-core detection, so no core-count warning.
    """
    if requested == 1:
        return 1
    try:
        import joblib as _joblib

        with _joblib.parallel_backend("threading", n_jobs=2):
            _joblib.Parallel(n_jobs=2)(
                _joblib.delayed(lambda: None)() for _ in range(2)
            )
        return requested
    except Exception:  # noqa: BLE001 - any pool failure -> serial fallback
        LOGGER.info("Thread pool unavailable; training Random Forest with n_jobs=1.")
        return 1


# --------------------------------------------------------------------------- #
# Estimator construction
# --------------------------------------------------------------------------- #
def build_classifiers(
    config: Dict[str, Any], overrides: Optional[Dict[str, Dict[str, Any]]] = None
) -> Dict[str, Any]:
    """Instantiate the binary classifiers from config (+ tuned overrides)."""
    seed = config["seed"]
    overrides = overrides or {}
    lr_cfg = config["models"]["logistic_regression"]
    rf_cfg = config["models"]["random_forest"]

    lr_params = {"max_iter": lr_cfg["max_iter"], "C": lr_cfg["C"]}
    lr_params.update(overrides.get("logistic_regression") or {})
    rf_params = {
        "n_estimators": rf_cfg["n_estimators"],
        "max_depth": rf_cfg["max_depth"],
        "min_samples_leaf": 1,
        "class_weight": None,
    }
    rf_params.update(overrides.get("random_forest") or {})

    return {
        "logistic_regression": LogisticRegression(random_state=seed, **lr_params),
        "random_forest": RandomForestClassifier(
            random_state=seed, n_jobs=_resolve_n_jobs(rf_cfg["n_jobs"]), **rf_params
        ),
    }


def build_risk_scorer(config: Dict[str, Any]) -> Ridge:
    """Instantiate the continuous risk scorer (unbounded linear output)."""
    return Ridge(alpha=config["models"]["ridge"]["alpha"], random_state=config["seed"])


def param_grid(search: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Deterministic cartesian product of a config-declared search space."""
    keys = list(search.keys())
    values = [list(search[k]) for k in keys]
    combos = list(itertools.product(*values)) if values else []
    return [dict(zip(keys, combo)) for combo in combos]


# --------------------------------------------------------------------------- #
# Validation-split tuning
# --------------------------------------------------------------------------- #
def tune_classifiers(
    X_fit: csr_matrix,
    y_fit: np.ndarray,
    X_val: csr_matrix,
    y_val: np.ndarray,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Grid-search each classifier on the validation carve-out.

    Returns ``{"selected": {name: params}, "search": {name: [{params, val_f1}]}}``.
    """
    y_fit = np.asarray(y_fit, dtype=int)
    y_val = np.asarray(y_val, dtype=int)
    selected: Dict[str, Dict[str, Any]] = {}
    trace: Dict[str, List[Dict[str, Any]]] = {}

    for name in CLASSIFIER_KEYS:
        model_cfg = config["models"][name]
        grid = param_grid(model_cfg.get("search") or {})
        base_over = dict(model_cfg.get("search_defaults") or {})
        if not grid:
            selected[name] = base_over
            trace[name] = []
            continue
        # Cheaper forest while searching; the final fit uses the configured size.
        if name == "random_forest" and model_cfg.get("tuning_n_estimators"):
            base_over.setdefault("n_estimators", int(model_cfg["tuning_n_estimators"]))

        results: List[Dict[str, Any]] = []
        best_f1, best_params = -1.0, dict(base_over)
        for combo in grid:
            # A grid value of None must win over the built-in default (unlimited
            # depth, no class weighting), so the whole combo is applied verbatim.
            params = dict(base_over)
            params.update(combo)
            try:
                model = build_classifiers(config, {name: params})[name]
                model.fit(X_fit, y_fit)
                score = float(f1_score(y_val, model.predict(X_val), zero_division=0))
            except Exception as exc:  # noqa: BLE001 - one bad combo must not kill the run
                LOGGER.warning("Search point %s failed for %s (%s); skipping.", combo, name, exc)
                continue
            results.append({"params": {k: _jsonable(v) for k, v in combo.items()}, "val_f1": score})
            if score > best_f1:
                best_f1, best_params = score, params
        selected[name] = best_params
        trace[name] = results
        LOGGER.info("Tuned %s on validation split: best val F1=%.4f params=%s", name, best_f1, best_params)

    return {"selected": selected, "search": trace}


def _jsonable(value: Any) -> Any:
    return value if value is None or isinstance(value, (int, float, str, bool)) else str(value)


def threshold_grid(config: Dict[str, Any]) -> np.ndarray:
    ev = config.get("evaluation", {})
    return np.arange(
        float(ev.get("threshold_min", 0.05)),
        float(ev.get("threshold_max", 0.95)) + 1e-9,
        float(ev.get("threshold_step", 0.05)),
    )


def select_threshold(y_true: np.ndarray, scores: np.ndarray, config: Dict[str, Any]) -> Dict[str, Any]:
    """Pick the F1-maximising decision threshold on a held-out validation split."""
    y_true = np.asarray(y_true, dtype=int)
    best = {"threshold": float(config["models"]["risk_threshold"]), "val_f1": float("-inf")}
    curve: List[Dict[str, float]] = []
    for thr in threshold_grid(config):
        pred = (scores >= thr).astype(int)
        f1 = float(f1_score(y_true, pred, zero_division=0))
        curve.append({"threshold": float(thr), "val_f1": f1})
        if f1 > best["val_f1"]:
            best = {"threshold": float(thr), "val_f1": f1}
    best["curve"] = curve
    return best


# --------------------------------------------------------------------------- #
# Prediction helpers
# --------------------------------------------------------------------------- #
def positive_probability(model: Any, X: csr_matrix) -> np.ndarray:
    """Malicious-class probability for a classifier, falling back to its decision score."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    return np.asarray(model.decision_function(X), dtype=float)


def predict_labels(model: Any, X: csr_matrix, threshold: float = 0.5) -> np.ndarray:
    """Label predictions at an explicit operating point (sklearn default otherwise)."""
    if hasattr(model, "predict_proba"):
        return (positive_probability(model, X) >= threshold).astype(int)
    return np.asarray(model.predict(X), dtype=int)


def train_final_models(
    X_fit: csr_matrix,
    y_fit: np.ndarray,
    config: Dict[str, Any],
    overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], Ridge]:
    """Fit the classifiers (with tuned overrides) and the Ridge risk scorer."""
    y_fit = np.asarray(y_fit, dtype=int)
    classifiers = build_classifiers(config, overrides)
    for name, model in classifiers.items():
        LOGGER.info("Training %s ...", name)
        model.fit(X_fit, y_fit)

    LOGGER.info("Training ridge risk scorer ...")
    ridge = build_risk_scorer(config)
    ridge.fit(X_fit, y_fit.astype(float))
    return classifiers, ridge


def predict_risk(ridge: Ridge, X: csr_matrix) -> np.ndarray:
    """Continuous risk score clipped to a strict [0, 1] range."""
    return np.clip(np.asarray(ridge.predict(X), dtype=float), 0.0, 1.0)


def predict_risk_raw(ridge: Ridge, X: csr_matrix) -> np.ndarray:
    """Unclipped linear output, so saturation from clipping stays visible."""
    return np.asarray(ridge.predict(X), dtype=float)


def calibrate_risk(
    ridge: Ridge, X_val: csr_matrix, y_val: np.ndarray, config: Dict[str, Any]
) -> Optional[LogisticRegression]:
    """Platt-scale the Ridge score on the validation split (sigmoid mapping)."""
    if not config["models"].get("calibrate_ridge", False):
        return None
    raw = predict_risk_raw(ridge, X_val).reshape(-1, 1)
    calibrator = LogisticRegression(max_iter=1000, random_state=config["seed"])
    calibrator.fit(raw, np.asarray(y_val, dtype=int))
    LOGGER.info("Fitted Platt calibration for the Ridge risk score on the validation split.")
    return calibrator


def calibrated_probability(calibrator: Optional[LogisticRegression], raw_scores: np.ndarray) -> Optional[np.ndarray]:
    """Map raw Ridge scores to calibrated probabilities (None when unavailable)."""
    if calibrator is None:
        return None
    return np.asarray(calibrator.predict_proba(np.asarray(raw_scores, dtype=float).reshape(-1, 1))[:, 1])


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def save_models(
    extractor: FeatureExtractor,
    classifiers: Dict[str, Any],
    ridge: Ridge,
    config: Dict[str, Any],
    calibrator: Optional[LogisticRegression] = None,
) -> Dict[str, str]:
    """Persist the production feature extractor, classifiers and risk scorer."""
    paths = {
        "feature_extractor": resolve_path(config, "feature_extractor"),
        "logistic_regression": resolve_path(config, "logistic_regression"),
        "random_forest": resolve_path(config, "random_forest"),
        "ridge_risk": resolve_path(config, "ridge_risk"),
    }
    joblib.dump(extractor, paths["feature_extractor"])
    for name in CLASSIFIER_KEYS:
        joblib.dump(classifiers[name], paths[name])
    joblib.dump(ridge, paths["ridge_risk"])
    if calibrator is not None and "risk_calibrator" in config["paths"]:
        path = resolve_path(config, "risk_calibrator")
        joblib.dump(calibrator, path)
        LOGGER.info("Saved risk_calibrator -> %s", path)
    for name, path in paths.items():
        LOGGER.info("Saved %s -> %s", name, path)
    return {name: str(path) for name, path in paths.items()}


def load_models(config: Dict[str, Any]) -> Tuple[FeatureExtractor, Dict[str, Any], Ridge]:
    """Load the persisted feature extractor, classifiers and risk scorer."""
    extractor = joblib.load(resolve_path(config, "feature_extractor"))
    classifiers = {name: joblib.load(resolve_path(config, name)) for name in CLASSIFIER_KEYS}
    ridge = joblib.load(resolve_path(config, "ridge_risk"))
    return extractor, classifiers, ridge


def load_calibrator(config: Dict[str, Any]) -> Optional[LogisticRegression]:
    """Load the Platt calibrator when it exists (older runs may not have one)."""
    if "risk_calibrator" not in config["paths"]:
        return None
    path = resolve_path(config, "risk_calibrator")
    return joblib.load(path) if path.exists() else None


def normalize_prompt(text: str, config: Dict[str, Any]) -> str:
    """De-obfuscated view of a prompt, using the maps declared in ``config.yaml``."""
    return normalize_obfuscation(text, **normalize_config(config))
