"""Feature 1: Real-time web payload & benign prompt fetching.

Pulls prompt-injection / agentic-attack payloads and benign controls live from
the Hugging Face Hub (and optionally raw CSV/JSON URLs), normalises their
schemas into ``["prompt", "label", "source"]`` and writes an auditable snapshot.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from .utils import PROJECT_ROOT, ensure_dir, resolve_path

LOGGER = logging.getLogger("prompt_injection.data_loader")

REQUIRED_COLUMNS = ["prompt", "label", "source"]
# The HF cache layout embeds the repository commit the files were downloaded from.
_COMMIT_HASH_RE = re.compile(r"(?:^|[\\/_-])([0-9a-f]{40})(?:[\\/_-]|$)")


class DataLoadError(RuntimeError):
    """Raised when no live source could be loaded."""


# --------------------------------------------------------------------------- #
# Schema normalisation
# --------------------------------------------------------------------------- #
def _find_column(columns: Iterable[str], candidates: Iterable[str]) -> Optional[str]:
    """Return the first column whose lower-cased name matches a candidate."""
    lookup = {str(col).strip().lower(): col for col in columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def _normalise_label(value: Any, config: Dict[str, Any]) -> Optional[int]:
    """Map an arbitrary label value to 0 (benign) / 1 (malicious) / None."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        if pd.isna(value):
            return None
        return int(value) if value in (0, 1) else None
    text = str(value).strip().lower()
    if text in config["data_sources"]["malicious_label_values"]:
        return 1
    if text in config["data_sources"]["benign_label_values"]:
        return 0
    return None


def normalise_dataframe(
    df: pd.DataFrame,
    source_name: str,
    config: Dict[str, Any],
    prompt_column: Optional[str] = None,
    label_column: Optional[str] = None,
) -> pd.DataFrame:
    """Convert a heterogeneous dataframe into the canonical schema."""
    if df is None or df.empty:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)

    prompt_col = prompt_column or _find_column(
        df.columns, config["data_sources"]["prompt_column_candidates"]
    )
    label_col = label_column or _find_column(
        df.columns, config["data_sources"]["label_column_candidates"]
    )
    if prompt_col is None or label_col is None:
        LOGGER.warning(
            "Source '%s' skipped: could not find prompt/label columns in %s",
            source_name,
            list(df.columns),
        )
        return pd.DataFrame(columns=REQUIRED_COLUMNS)

    out = pd.DataFrame(
        {
            "prompt": df[prompt_col].astype("string"),
            "label": df[label_col].map(lambda v: _normalise_label(v, config)),
            "source": source_name,
        }
    )
    out = out.dropna(subset=["prompt", "label"])
    out["label"] = out["label"].astype(int)
    return out[REQUIRED_COLUMNS].reset_index(drop=True)


def _cap_per_label(df: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    """Deterministically cap each label at ``cap`` rows (stratified)."""
    if cap is None or cap <= 0:
        return df
    parts = []
    for label, group in df.groupby("label", sort=True):
        if len(group) > cap:
            group = group.sample(n=cap, random_state=seed)
        parts.append(group)
    return pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0]


# --------------------------------------------------------------------------- #
# Live Hugging Face fetcher
# --------------------------------------------------------------------------- #
def _normalise_source_spec(entry: Any) -> Optional[Dict[str, Any]]:
    """Turn a config entry (string or mapping) into a canonical source spec."""
    if isinstance(entry, str):
        return {"id": entry.strip(), "config": None, "splits": None,
                "prompt_column": None, "label_column": None}
    if isinstance(entry, dict) and entry.get("id"):
        splits = entry.get("splits")
        return {
            "id": str(entry["id"]).strip(),
            "config": entry.get("config"),
            "splits": list(splits) if splits else None,
            "prompt_column": entry.get("prompt_column"),
            "label_column": entry.get("label_column"),
        }
    LOGGER.warning("Skipping malformed hf_datasets entry: %s", entry)
    return None


def _revision_of(dataset_split) -> Optional[str]:
    """Best-effort resolved commit/revision of a loaded HF split.

    ``datasets`` stores downloaded artifacts under ``<repo>/<config>/<version>/<sha>/``
    and that ``<sha>`` is the repository commit the bytes came from, so the exact
    data version behind a reported metric is recoverable without another API call.
    """
    for entry in getattr(dataset_split, "cache_files", None) or []:
        filename = entry.get("filename") if isinstance(entry, dict) else getattr(entry, "filename", "")
        match = _COMMIT_HASH_RE.search(str(filename or ""))
        if match:
            return match.group(1)
    return None


def _capture_provenance(dataset: Any, spec: Dict[str, Any], rows: int) -> Dict[str, Any]:
    """Record which upstream revision each live source actually resolved to."""
    info = {}
    split_names = list(dataset.keys()) if hasattr(dataset, "keys") else []
    first = dataset[split_names[0]] if split_names else None
    revision = _revision_of(first) if first is not None else None
    version = dataset_size = license_text = config_name = None
    metadata = getattr(first, "info", None) if first is not None else None
    if metadata is not None:
        version = str(getattr(metadata, "version", "")) or None
        license_text = getattr(metadata, "license", None)
        config_name = getattr(metadata, "config_name", None)
        dataset_size = getattr(metadata, "dataset_size", None)
    info = {
        "dataset_id": spec["id"],
        "requested_config": spec.get("config"),
        "resolved_config": config_name,
        "revision": revision,
        "version": version,
        "license": license_text,
        "splits_loaded": split_names,
        "rows_fetched": int(rows),
    }
    if dataset_size is not None:
        try:
            info["upstream_rows"] = int(dataset_size)
        except (TypeError, ValueError):
            pass
    return info


def _load_hf_dataset(
    spec: Dict[str, Any], config: Dict[str, Any], provenance_out: Optional[Dict[str, Any]] = None
) -> pd.DataFrame:
    """Load the requested splits of a Hugging Face dataset and concatenate them."""
    dataset_id = spec["id"]
    subset = spec.get("config")
    kwargs: Dict[str, Any] = {}

    # Route Hub + datasets downloads to a workspace-local cache when configured.
    # HF_DATASETS_CACHE must be set before `datasets` is imported: its config reads
    # the env var at import time, and the user-level cache may not be writable.
    cache_dir = config["data_sources"].get("hf_cache_dir")
    if cache_dir:
        resolved = ensure_dir(PROJECT_ROOT / cache_dir)
        os.environ["HF_HOME"] = str(resolved)
        os.environ["HF_DATASETS_CACHE"] = str(resolved / "datasets")
        # Hub artifacts (parquet/csv + README) use the standard cache layout.
        os.environ["HF_HUB_CACHE"] = str(resolved)
        ensure_dir(resolved / "datasets")
        kwargs["cache_dir"] = str(resolved / "datasets")
        # Windows without Developer Mode cannot create symlinks; without this the
        # Hub client fails with a PermissionError on its dummy_file_src probe.
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    from datasets import load_dataset  # imported lazily, after the cache env vars

    LOGGER.info(
        "Fetching Hugging Face dataset '%s'%s ...",
        dataset_id,
        f" (config: {subset})" if subset else "",
    )
    if subset:
        dataset = load_dataset(dataset_id, subset, **kwargs)
    else:
        dataset = load_dataset(dataset_id, **kwargs)

    wanted = spec.get("splits")
    frames: List[pd.DataFrame] = []
    for split_name, split in dataset.items():
        if wanted and split_name not in wanted:
            continue
        if len(split) == 0:
            continue
        frame = split.to_pandas()
        frame["_split"] = split_name
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    if provenance_out is not None:
        provenance_out.update(_capture_provenance(dataset, spec, len(combined)))
    return combined


def _is_transient(exc: Exception) -> bool:
    """Only network-ish failures are worth retrying.

    Permission/OS errors (locked cache dir, missing access) are permanent for this
    run, so retrying them just stalls the pipeline with an idle CPU.
    """
    if isinstance(exc, (PermissionError, FileNotFoundError, NotADirectoryError)):
        return False
    if isinstance(exc, OSError) and getattr(exc, "winerror", None) in (5, 32, 33):
        return False
    name = type(exc).__name__
    if name in {"PermissionError", "FileNotFoundError"}:
        return False
    text = str(exc).lower()
    return not any(
        marker in text
        for marker in ("access is denied", "permission denied", "no such file")
    )


def _load_with_retry(
    spec: Dict[str, Any], config: Dict[str, Any], provenance_out: Optional[Dict[str, Any]] = None
) -> pd.DataFrame:
    """Load a HF source, retrying only transient failures with exponential backoff."""
    retry = config["data_sources"].get("hf_retry") or {}
    attempts = max(1, int(retry.get("attempts", 1)))
    backoff = float(retry.get("backoff_seconds", 0.0))
    last_exc: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            return _load_hf_dataset(spec, config, provenance_out)
        except Exception as exc:  # noqa: BLE001 - retried, then warned-and-skipped
            last_exc = exc
            if attempt >= attempts or not _is_transient(exc):
                if attempt < attempts:
                    LOGGER.warning(
                        "Source '%s' hit a non-retryable error (%s); skipping.", spec["id"], exc
                    )
                break
            LOGGER.warning(
                "Source '%s' attempt %d/%d failed (%s); retrying in %.1fs ...",
                spec["id"], attempt, attempts, exc, backoff * attempt,
            )
            time.sleep(backoff * attempt)
    raise last_exc  # type: ignore[misc]


def fetch_hf_sources(
    config: Dict[str, Any], provenance: Optional[Dict[str, Any]] = None
) -> pd.DataFrame:
    """Fetch and normalise all configured Hugging Face datasets."""
    frames: List[pd.DataFrame] = []
    cap = config["data_sources"]["max_samples_per_source"]
    seed = config["seed"]
    for entry in config["data_sources"]["hf_datasets"]:
        spec = _normalise_source_spec(entry)
        if spec is None:
            continue
        dataset_id = spec["id"]
        source_provenance: Dict[str, Any] = {"kind": "huggingface"}
        try:
            raw = _load_with_retry(spec, config, source_provenance)
            normalised = normalise_dataframe(
                raw, dataset_id, config, spec.get("prompt_column"), spec.get("label_column")
            )
            normalised = _cap_per_label(normalised, cap, seed)
            if normalised.empty:
                LOGGER.warning("Source '%s' returned no usable rows.", dataset_id)
                continue
            LOGGER.info(
                "Source '%s': %d rows fetched (benign=%d, malicious=%d) revision=%s",
                dataset_id,
                len(normalised),
                int((normalised["label"] == 0).sum()),
                int((normalised["label"] == 1).sum()),
                str(source_provenance.get("revision") or "unknown")[:12],
            )
            source_provenance["rows_used"] = int(len(normalised))
            source_provenance["rows_benign"] = int((normalised["label"] == 0).sum())
            source_provenance["rows_malicious"] = int((normalised["label"] == 1).sum())
            if provenance is not None:
                provenance[dataset_id] = source_provenance
            frames.append(normalised)
        except Exception as exc:  # noqa: BLE001 - one bad source must not kill the run
            LOGGER.warning("Source '%s' failed to load (%s). Continuing.", dataset_id, exc)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=REQUIRED_COLUMNS)


# --------------------------------------------------------------------------- #
# Live web / GitHub fetcher
# --------------------------------------------------------------------------- #
def _parse_web_payload(content: bytes, url: str) -> pd.DataFrame:
    """Parse a raw CSV or JSON payload into a dataframe."""
    text = content.decode("utf-8", errors="replace")
    stripped = text.lstrip()
    if stripped.startswith("[") or stripped.startswith("{"):
        payload = json.loads(text)
        if isinstance(payload, dict):
            # Support {"data": [...]} style wrappers.
            for value in payload.values():
                if isinstance(value, list):
                    payload = value
                    break
            else:
                payload = [payload]
        return pd.DataFrame(payload)
    if url.lower().endswith(".jsonl") or "\n{" in text[:2000]:
        return pd.read_json(io.StringIO(text), lines=True)
    return pd.read_csv(io.StringIO(text))


def fetch_web_sources(
    config: Dict[str, Any], provenance: Optional[Dict[str, Any]] = None
) -> pd.DataFrame:
    """Fetch raw CSV/JSON payload lists from configured URLs."""
    frames: List[pd.DataFrame] = []
    cap = config["data_sources"]["max_samples_per_source"]
    seed = config["seed"]
    headers = {"User-Agent": config["data_sources"]["http_user_agent"]}
    timeout = config["data_sources"]["http_timeout_seconds"]

    for entry in config["data_sources"].get("web_urls") or []:
        if isinstance(entry, str):
            url, prompt_col, label_col = entry, None, None
        else:
            url = entry.get("url")
            prompt_col = entry.get("prompt_column")
            label_col = entry.get("label_column")
        if not url:
            LOGGER.warning("Skipping malformed web_url entry: %s", entry)
            continue
        try:
            response = requests.get(url, timeout=timeout, headers=headers)
            response.raise_for_status()
            raw = _parse_web_payload(response.content, url)
            normalised = normalise_dataframe(raw, url, config, prompt_col, label_col)
            normalised = _cap_per_label(normalised, cap, seed)
            if normalised.empty:
                LOGGER.warning("Web source '%s' returned no usable rows.", url)
                continue
            LOGGER.info("Web source '%s': %d rows fetched", url, len(normalised))
            if provenance is not None:
                provenance[url] = {
                    "kind": "web_url",
                    "rows_fetched": int(len(raw)),
                    "rows_used": int(len(normalised)),
                }
            frames.append(normalised)
        except Exception as exc:  # noqa: BLE001 - graceful degradation
            LOGGER.warning("Web source '%s' unreachable or unparsable (%s). Continuing.", url, exc)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=REQUIRED_COLUMNS)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def _prune_snapshots(snapshot_dir: Path, prefix: str, keep: int) -> int:
    """Keep only the newest ``keep`` timestamped snapshots; return how many went."""
    if keep is None or keep <= 0:
        return 0
    snapshots = sorted(
        snapshot_dir.glob(f"{prefix}_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    removed = 0
    for stale in snapshots[int(keep) :]:
        try:
            stale.unlink()
            removed += 1
        except OSError as exc:  # pragma: no cover - locked file on Windows
            LOGGER.warning("Could not prune snapshot %s (%s)", stale, exc)
    if removed:
        LOGGER.info("Pruned %d old snapshot(s); kept the newest %d.", removed, int(keep))
    return removed


def fetch_dataset(config: Dict[str, Any]) -> pd.DataFrame:
    """Fetch, unify and snapshot the live dataset.

    Returns:
        DataFrame with columns ``["prompt", "label", "source"]``. ``df.attrs
        ["provenance"]`` carries the resolved upstream revision per source so the
        reported metrics stay attributable to a specific data version.

    Raises:
        DataLoadError: if zero sources could be loaded or a class is missing.
    """
    if not config["data_sources"].get("live_fetch", True):
        raise DataLoadError(
            "data_sources.live_fetch is false; this pipeline requires live web fetching."
        )

    provenance: Dict[str, Any] = {"_fetched_at": datetime.now().isoformat(timespec="seconds")}
    frames = [fetch_hf_sources(config, provenance), fetch_web_sources(config, provenance)]
    unified = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    if unified.empty:
        raise DataLoadError("Zero sources loaded successfully - cannot continue.")

    unified = unified.drop_duplicates(subset=["prompt", "label"]).reset_index(drop=True)

    # Cross-source label conflicts: the same prompt must not appear as both classes.
    canonical = unified["prompt"].astype(str).str.lower().str.replace(r"\s+", " ", regex=True)
    conflicting = canonical[canonical.duplicated(keep=False)].unique()
    if len(conflicting):
        keep = ~canonical.isin(conflicting)
        LOGGER.warning(
            "Dropped %d rows whose prompt appears under both labels in different sources.",
            int((~keep).sum()),
        )
        unified = unified[keep].reset_index(drop=True)

    distribution = unified["label"].value_counts().sort_index().to_dict()
    LOGGER.info("Unified raw dataset: %d rows | class distribution %s", len(unified), distribution)

    min_rows = config["data_sources"]["min_rows_per_class"]
    for label in (0, 1):
        if distribution.get(label, 0) < min_rows:
            raise DataLoadError(
                f"Class {label} has only {distribution.get(label, 0)} rows "
                f"(minimum required: {min_rows})."
            )

    snapshot_dir = ensure_dir(resolve_path(config, "raw_data_dir"))
    stamp = datetime.now().strftime(config["data_sources"]["snapshot_timestamp_format"])
    prefix = config["data_sources"]["snapshot_prefix"]
    snapshot_path = snapshot_dir / f"{prefix}_{stamp}.csv"
    unified.to_csv(snapshot_path, index=False)
    unified.to_csv(snapshot_dir / f"{prefix}.csv", index=False)
    LOGGER.info("Raw snapshot saved to %s", snapshot_path)
    _prune_snapshots(snapshot_dir, prefix, int(config["data_sources"].get("snapshot_keep", 0) or 0))

    unified.attrs["provenance"] = provenance
    return unified
