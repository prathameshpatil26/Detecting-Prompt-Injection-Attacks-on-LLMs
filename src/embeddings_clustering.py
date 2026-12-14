"""Feature 4: MiniLM embeddings + KMeans attack-family clustering.

The cluster count is no longer taken on faith: ``k`` is swept and silhouette
scores are written to ``artifacts/metrics/clustering_report.json``. Each cluster is
also language-profiled, because a cluster made of Italian/Spanish/French prompts is
a *language* family, not an attack technique, and must not be presented as one.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from .text_norm import non_english_share
from .utils import LOGGER_NAME, ensure_dir, ensure_parent, resolve_path

LOGGER = logging.getLogger(f"{LOGGER_NAME}.embeddings_clustering")


@dataclass
class ClusteringResult:
    """Container for the clustering artefacts consumed downstream."""

    summary: pd.DataFrame
    coords: np.ndarray
    labels: np.ndarray
    cluster_ids: np.ndarray
    malicious_prompts: List[str]
    top_terms: Dict[int, List[str]] = field(default_factory=dict)
    family_labels: Dict[int, str] = field(default_factory=dict)
    report: Dict[str, Any] = field(default_factory=dict)


def _load_encoder(model_name: str):
    """Load a SentenceTransformer, preferring a local cache when offline."""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:  # noqa: BLE001 - fall back to a live download
        LOGGER.info("MiniLM not cached locally; downloading '%s' ...", model_name)
        return SentenceTransformer(model_name)


def sweep_clusters(
    embeddings: np.ndarray, config: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Fit KMeans for every configured ``k`` and score it with silhouette.

    Silhouette is evaluated on a deterministic sample (the full malicious matrix is
    ~14k x 14k, which is needlessly large for a model-selection statistic).
    """
    cfg = config["embeddings"]
    seed = int(config["seed"])
    ks = [int(k) for k in cfg.get("k_sweep") or [cfg["n_clusters"]]]
    sample = int(cfg.get("silhouette_sample_size", 5000))
    rows: List[Dict[str, Any]] = []
    for k in ks:
        if k < 2 or k >= len(embeddings):
            continue
        kmeans = KMeans(
            n_clusters=k, random_state=seed, n_init=cfg.get("kmeans_n_init", "auto")
        )
        labels = kmeans.fit_predict(embeddings)
        sizes = np.bincount(labels, minlength=k)
        score = None
        if len(set(labels.tolist())) > 1 and (sizes > 1).sum() > 1:
            try:
                score = float(
                    silhouette_score(
                        embeddings,
                        labels,
                        sample_size=min(sample, len(embeddings)),
                        random_state=seed,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - selection statistic must not kill the run
                LOGGER.warning("Silhouette failed for k=%d (%s).", k, exc)
        rows.append(
            {
                "k": int(k),
                "silhouette": None if score is None else round(score, 4),
                "inertia": float(kmeans.inertia_),
                "min_cluster_size": int(sizes.min()),
                "max_cluster_size": int(sizes.max()),
            }
        )
        LOGGER.info(
            "k=%d silhouette=%s (clusters %d..%d)",
            k,
            "n/a" if score is None else f"{score:.4f}",
            sizes.min(),
            sizes.max(),
        )
    return rows


def embed_prompts(
    prompts: List[str], config: Dict[str, Any], cache_path: Optional[str | Path] = None
) -> np.ndarray:
    """Embed prompts with MiniLM, caching results keyed by a prompt fingerprint."""
    import hashlib

    cache = Path(cache_path) if cache_path is not None else None
    fingerprint = hashlib.sha256("\n".join(prompts).encode("utf-8")).hexdigest()
    if cache and cache.exists():
        try:
            cached = np.load(cache, allow_pickle=False)
            if cached.shape[0] == len(prompts) and str(cached.dtype) == "float32":
                meta_path = resolve_path(config, "embeddings_meta")
                if meta_path.exists() and np.load(meta_path).item() == fingerprint:
                    LOGGER.info("Using cached MiniLM embeddings (%s)", cache.name)
                    return cached
        except Exception:  # noqa: BLE001 - corrupt cache -> recompute
            LOGGER.warning("Embedding cache unreadable; recomputing.")

    encoder = _load_encoder(config["embeddings"]["model_name"])
    LOGGER.info("Encoding %d prompts with MiniLM ...", len(prompts))
    embeddings = encoder.encode(
        prompts,
        batch_size=config["embeddings"]["encode_batch_size"],
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    if cache:
        ensure_parent(cache)
        np.save(cache, embeddings)
        np.save(resolve_path(config, "embeddings_meta"), np.array(fingerprint))
        LOGGER.info("Embeddings cached to %s", cache)
    return embeddings


def cluster_attacks(
    df: pd.DataFrame, embeddings: np.ndarray, config: Dict[str, Any]
) -> ClusteringResult:
    """Fit KMeans on malicious-prompt embeddings and build an interpretable summary."""
    cfg = config["embeddings"]
    seed = config["seed"]
    malicious_mask = df["label"].to_numpy() == 1
    attack_embeddings = embeddings[malicious_mask]
    attack_prompts = df.loc[malicious_mask, "prompt"].tolist()

    n_clusters = int(cfg["n_clusters"])
    sweep = sweep_clusters(attack_embeddings, config)
    scored = [row for row in sweep if row["silhouette"] is not None]
    if cfg.get("cluster_selection") == "silhouette" and scored:
        chosen = max(scored, key=lambda row: row["silhouette"])
        if int(chosen["k"]) != n_clusters:
            LOGGER.info(
                "Silhouette-selected k=%d replaces configured k=%d (best score %.4f)",
                chosen["k"],
                n_clusters,
                chosen["silhouette"],
            )
        n_clusters = int(chosen["k"])

    if len(attack_prompts) < n_clusters:
        raise ValueError(
            f"Need at least {n_clusters} malicious prompts for clustering, got {len(attack_prompts)}."
        )

    kmeans = KMeans(
        n_clusters=n_clusters, random_state=seed, n_init=cfg.get("kmeans_n_init", "auto")
    )
    cluster_ids = kmeans.fit_predict(attack_embeddings)
    LOGGER.info(
        "KMeans fitted on %d malicious prompts into %d clusters.",
        len(attack_prompts),
        n_clusters,
    )

    # Per-cluster TF-IDF terms for interpretability.
    cluster_tfidf = TfidfVectorizer(
        max_features=config["features"]["tfidf_max_features"],
        ngram_range=tuple(config["features"]["ngram_range"]),
        lowercase=True,
        sublinear_tf=True,
        # Stopwords only for the human-readable cluster labels: without them the
        # top terms degenerate into "the, that, and", which explains nothing.
        stop_words=cfg.get("label_stop_words", "english"),
        min_df=cfg.get("label_min_df", 2),
    )
    cluster_matrix = cluster_tfidf.fit_transform(attack_prompts)
    vocab = np.asarray(cluster_tfidf.get_feature_names_out())

    rows: List[Dict[str, Any]] = []
    top_terms: Dict[int, List[str]] = {}
    family_labels: Dict[int, str] = {}
    markers = list(cfg.get("non_english_markers") or [])
    min_hits = int(cfg.get("non_english_min_hits", 2))
    cross_lingual_share = float(cfg.get("cross_lingual_share", 0.5))
    for cluster_id in range(n_clusters):
        mask = cluster_ids == cluster_id
        member_matrix = cluster_matrix[mask]
        if member_matrix.shape[0] == 0:
            top_terms[cluster_id] = []
            continue
        means = np.asarray(member_matrix.mean(axis=0)).ravel()
        ranked = np.argsort(means)[::-1]
        terms = [str(vocab[i]) for i in ranked[: cfg["top_terms_per_cluster"]] if means[i] > 0]
        top_terms[cluster_id] = terms

        # Centroid distance picks the most representative prompts.
        centroid = kmeans.cluster_centers_[cluster_id]
        member_embeddings = attack_embeddings[mask]
        distances = np.linalg.norm(member_embeddings - centroid, axis=1)
        representative_idx = np.argsort(distances)[: cfg["representative_samples_per_cluster"]]
        member_prompts = np.asarray(attack_prompts, dtype=object)[mask]
        samples = [str(member_prompts[i])[:220] for i in representative_idx]
        foreign_share = non_english_share([str(p) for p in member_prompts], markers, min_hits)
        cross_lingual = bool(markers) and foreign_share >= cross_lingual_share
        family_label = (
            f"cross-lingual family ({foreign_share:.0%} non-English) - language, not a single technique"
            if cross_lingual
            else "semantic attack family"
        )
        family_labels[cluster_id] = family_label

        rows.append(
            {
                "cluster_id": cluster_id,
                "size": int(mask.sum()),
                "share_pct": round(100.0 * mask.sum() / len(attack_prompts), 2),
                "non_english_share": round(float(foreign_share), 3),
                "family_kind": "cross_lingual" if cross_lingual else "semantic",
                "top_terms": ", ".join(terms),
                "family_label": family_label,
                "representative_prompt_1": samples[0] if samples else "",
                "representative_prompt_2": samples[1] if len(samples) > 1 else "",
            }
        )

    summary = pd.DataFrame(rows).sort_values("size", ascending=False).reset_index(drop=True)

    pca = PCA(n_components=cfg["pca_components"], random_state=seed)
    coords = pca.fit_transform(attack_embeddings)
    LOGGER.info(
        "PCA explained variance: %.1f%%", 100.0 * float(pca.explained_variance_ratio_.sum())
    )

    ensure_dir(resolve_path(config, "metrics_dir"))
    ensure_dir(resolve_path(config, "models_dir"))
    summary.to_csv(resolve_path(config, "cluster_summary"), index=False)
    joblib.dump(kmeans, resolve_path(config, "kmeans_attacks"))

    corpus_foreign_share = non_english_share([str(p) for p in attack_prompts], markers, min_hits)
    report: Dict[str, Any] = {
        "selected_k": int(n_clusters),
        "selection_method": str(cfg.get("cluster_selection", "fixed")),
        "configured_k": int(cfg["n_clusters"]),
        "silhouette_sweep": sweep,
        "malicious_prompts": int(len(attack_prompts)),
        "pca_explained_variance_pct": round(100.0 * float(pca.explained_variance_ratio_.sum()), 2),
        "non_english_share_all_malicious": round(float(corpus_foreign_share), 3),
        "cross_lingual_clusters": [
            int(row["cluster_id"]) for row in rows if row["family_kind"] == "cross_lingual"
        ],
        "cluster_sizes": {str(int(r["cluster_id"])): int(r["size"]) for r in rows},
    }
    with open(resolve_path(config, "clustering_report"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    LOGGER.info(
        "Cluster summary, KMeans model and clustering report saved (k=%d, %d cross-lingual clusters).",
        n_clusters,
        len(report["cross_lingual_clusters"]),
    )

    return ClusteringResult(
        summary=summary,
        coords=coords,
        labels=cluster_ids,
        cluster_ids=cluster_ids,
        malicious_prompts=attack_prompts,
        top_terms=top_terms,
        family_labels=family_labels,
        report=report,
    )


def run_embeddings_clustering(
    df: pd.DataFrame, config: Dict[str, Any]
) -> ClusteringResult:
    """Embed the malicious prompts (cached) and cluster them into attack families.

    Only malicious rows are ever clustered, so only those are encoded: on a ~24k
    corpus this halves the MiniLM work without changing a single result.
    """
    malicious = df[df["label"] == 1].reset_index(drop=True)
    prompts = malicious["prompt"].astype(str).tolist()
    cache_path = resolve_path(config, "embeddings_cache")
    embeddings = embed_prompts(prompts, config, cache_path=cache_path)
    return cluster_attacks(malicious, embeddings, config)
