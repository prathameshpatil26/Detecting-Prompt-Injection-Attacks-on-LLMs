"""Feature 9: Presentation-ready charts saved to ``artifacts/plots/``."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

from .embeddings_clustering import ClusteringResult  # noqa: E402
from .text_norm import ascii_safe  # noqa: E402
from .utils import ensure_dir, resolve_path  # noqa: E402

LOGGER = logging.getLogger("prompt_injection.visualization")

MODEL_LABELS = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest"}
OBFUSCATION_LABELS = {
    "clean": "Clean",
    "base64": "Base64",
    "base64_matched_control": "Base64\n(matched\ncontrol)",
    "leetspeak": "Leetspeak",
    "paraphrased": "Paraphrased",
}


def _ascii_label(text: str, limit: int = 18) -> str:
    """Reduce a token to printable ASCII so matplotlib's font can always render it."""
    return ascii_safe(text, limit)


def _apply_theme(config: Dict[str, Any]) -> None:
    theme = config["visualization"]["theme"]
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.facecolor": theme["background"],
            "axes.facecolor": theme["background"],
            "savefig.facecolor": theme["background"],
            "axes.edgecolor": theme["grid"],
            "axes.labelcolor": theme["text"],
            "axes.titlecolor": theme["text"],
            "axes.titleweight": "bold",
            "xtick.color": theme["text"],
            "ytick.color": theme["text"],
            "text.color": theme["text"],
            "grid.color": theme["grid"],
            "font.family": "DejaVu Sans",
        }
    )


def plot_confusion_matrices(
    evaluation_report: Dict[str, Any], config: Dict[str, Any]
) -> str:
    """Side-by-side confusion-matrix heatmaps for LogReg and RF."""
    _apply_theme(config)
    fig, axes = plt.subplots(1, 2, figsize=tuple(config["visualization"]["figsize_wide"]))
    cmap = sns.light_palette(config["visualization"]["theme"]["highlight"], as_cmap=True)
    for ax, model_key in zip(axes, ("logistic_regression", "random_forest")):
        cm = np.asarray(evaluation_report["models"][model_key]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap,
            cbar=False,
            ax=ax,
            annot_kws={"size": 16, "weight": "bold"},
            linewidths=1,
            linecolor="#FFFFFF",
        )
        f1 = evaluation_report["models"][model_key]["f1_score"]
        ax.set_title(f"{MODEL_LABELS[model_key]}  (F1 = {f1:.3f})", fontsize=15, pad=12)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_xticklabels(["Benign", "Malicious"])
        ax.set_yticklabels(["Benign", "Malicious"], rotation=0)
    fig.suptitle("Confusion Matrices on Clean Test Set", fontsize=18, fontweight="bold")
    fig.tight_layout()
    path = resolve_path(config, "confusion_matrices_plot")
    ensure_dir(path.parent)
    fig.savefig(path, dpi=config["visualization"]["dpi"], bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", path)
    return str(path)


def plot_attack_clusters(
    clustering: ClusteringResult, config: Dict[str, Any]
) -> str:
    """2D PCA scatter of malicious-prompt embeddings coloured by KMeans cluster."""
    _apply_theme(config)
    palette = config["visualization"]["palette"]
    fig, ax = plt.subplots(figsize=tuple(config["visualization"]["figsize_square"]))
    coords = clustering.coords
    labels = clustering.labels

    for cluster_id in sorted(set(labels.tolist())):
        mask = labels == cluster_id
        color = palette[cluster_id % len(palette)]
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=22,
            alpha=0.65,
            color=color,
            label=f"Cluster {cluster_id} (n={int(mask.sum())})",
            edgecolors="none",
        )
        centroid = coords[mask].mean(axis=0)
        ax.scatter(
            centroid[0], centroid[1], s=260, marker="X", color="#0F172A",
            edgecolors="white", linewidths=1.5, zorder=5,
        )

    # Cluster labels live in a dedicated right-hand column. Slots are assigned in
    # centroid-Y order (top cluster gets the top slot), otherwise the leader lines
    # cross each other and the chart becomes unreadable.
    x_span = float(np.ptp(coords[:, 0])) or 1.0
    y_span = float(np.ptp(coords[:, 1])) or 1.0
    x_min, x_max = float(coords[:, 0].min()), float(coords[:, 0].max())
    y_min, y_max = float(coords[:, 1].min()), float(coords[:, 1].max())
    label_x = x_max + 0.15 * x_span
    centroids = {
        int(cluster_id): coords[labels == cluster_id].mean(axis=0)
        for cluster_id in sorted(set(labels.tolist()))
    }
    ordered = sorted(centroids.items(), key=lambda kv: -kv[1][1])
    label_ys = np.linspace(y_max - 0.05 * y_span, y_min + 0.05 * y_span, len(ordered))
    for slot, (cluster_id, centroid) in enumerate(ordered):
        mask = labels == cluster_id
        color = palette[cluster_id % len(palette)]
        terms = clustering.top_terms.get(cluster_id, [])[:3]
        # Attack corpora contain full-width/homoglyph characters; DejaVu Sans has no
        # glyphs for them, so normalise to ASCII for the chart label.
        terms = [_ascii_label(t) for t in terms]
        label_text = f"C{cluster_id}: " + ", ".join(terms) if terms else f"C{cluster_id}"
        ax.annotate(
            label_text,
            xy=(centroid[0], centroid[1]),
            xytext=(label_x, label_ys[slot]),
            fontsize=9,
            fontweight="bold",
            color="#0F172A",
            va="center",
            ha="left",
            arrowprops=dict(
                arrowstyle="-", color=color, lw=1.0, alpha=0.8,
                shrinkA=0, shrinkB=6, connectionstyle="arc3,rad=0.0",
            ),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, lw=1.2, alpha=0.95),
        )

    ax.set_xlim(x_min - 0.05 * x_span, x_max + 0.85 * x_span)
    ax.set_ylim(y_min - 0.08 * y_span, y_max + 0.08 * y_span)
    ax.set_title("Attack Families: MiniLM Embeddings (PCA) + KMeans", fontsize=16, pad=12)
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.legend(loc="upper left", fontsize=9, frameon=True)
    fig.tight_layout()
    path = resolve_path(config, "attack_clusters_plot")
    ensure_dir(path.parent)
    fig.savefig(path, dpi=config["visualization"]["dpi"], bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", path)
    return str(path)


def plot_robustness_comparison(
    robustness_report: Dict[str, Any], config: Dict[str, Any]
) -> str:
    """Two panels: corrected conditions on the production pipeline, and the measured
    effect of leetspeak hardening (baseline vs hardened) on the same held-out set.

    The Base64 bar pair is the point of the left panel: with only the malicious
    prompts wrapped the number looks like an *improvement*, while the matched
    control (benign prompts wrapped identically) exposes how much of that is the
    wrapper's shape rather than decoding skill.
    """
    _apply_theme(config)
    colors = config["visualization"]["palette"]
    pipelines = robustness_report.get("pipelines") or {}
    production = robustness_report.get("production_variant") or next(iter(pipelines), None)
    block = pipelines.get(production) or {
        "results": robustness_report.get("results", {}),
        "f1_drop": robustness_report.get("f1_drop", {}),
    }
    conditions = [
        c
        for c in robustness_report.get("conditions", ["clean", "base64", "leetspeak", "paraphrased"])
        if c in block["results"]
    ]
    models = [m for m in MODEL_LABELS if m in next(iter(block["results"].values()), {})]
    width = 0.36

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=tuple(config["visualization"]["figsize_wide"]),
        gridspec_kw={"width_ratios": [2.3, 1.0]},
    )

    # ------------- panel A: production pipeline, every adversarial condition -------
    x = np.arange(len(conditions))
    bar_width = 0.34
    for offset, model_key in zip((-bar_width / 2 - 0.02, bar_width / 2 + 0.02), models):
        values = [block["results"][c][model_key]["f1_score"] for c in conditions]
        bars = ax_a.bar(
            x + offset,
            values,
            bar_width,
            label=MODEL_LABELS[model_key],
            color=colors[models.index(model_key)],
            edgecolor="white",
        )
        for bar, cond, value in zip(bars, conditions, values):
            drop = (block.get("f1_drop") or {}).get(model_key, {}).get(cond, 0.0)
            annotation = f"{value:.3f}" if cond == "clean" else f"{value:.3f}\n(\u0394{drop:+.3f})"
            ax_a.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                annotation,
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color="#0F172A",
            )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(
        [" ".join(OBFUSCATION_LABELS.get(c, c.replace("_", " ")).split("\n")) for c in conditions],
        fontsize=9.5,
    )
    ax_a.set_ylabel("F1-score (malicious class)")
    ax_a.set_ylim(0, 1.34)
    ax_a.set_title(
        f"Obfuscation stress test - {production} pipeline  (\u0394F1 = clean - obfuscated)",
        fontsize=12.5,
        pad=10,
    )
    ax_a.legend(loc="upper center", ncol=2, frameon=False, fontsize=9.5)
    ax_a.grid(axis="x", visible=False)

    # ------------- panel B: baseline vs hardened under the steepest attack ---------
    baseline = (pipelines.get("baseline") or {}).get("results", {})
    hardened = block.get("results", {})
    attack = next(
        (
            c
            for c in ("leetspeak",)
            if c in baseline and c in hardened and robustness_report.get("pipelines")
        ),
        None,
    )
    if attack:
        groups = [m for m in MODEL_LABELS if m in baseline[attack] and m in hardened[attack]]
        xb = np.arange(len(groups))
        series = [
            ("Baseline (raw text only)", baseline, colors[5]),
            ("Hardened (+ de-obfuscated view)", hardened, colors[0]),
        ]
        for offset, (label, source, color) in zip((-width / 2, width / 2), series):
            values = [source[attack][m]["f1_score"] for m in groups]
            bars = ax_b.bar(xb + offset, values, width, label=label, color=color, edgecolor="white")
            for bar, value in zip(bars, values):
                ax_b.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.02,
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                    color="#0F172A",
                )
        reference = float(np.mean([hardened["clean"][m]["f1_score"] for m in groups]))
        ax_b.axhline(reference, color=colors[2], ls="--", lw=1.4)
        ax_b.text(
            -0.42,
            reference + 0.025,
            f"clean F1 ~ {reference:.3f}",
            fontsize=9,
            color=colors[2],
            ha="left",
        )
        ax_b.set_xticks(xb)
        ax_b.set_xticklabels([MODEL_LABELS[m].replace(" ", "\n") for m in groups], fontsize=9.5)
        ax_b.set_ylim(0, 1.2)
        ax_b.set_title(f"{attack.capitalize()}: baseline vs hardened", fontsize=12.5, pad=10)
        ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, frameon=False, fontsize=9)
        ax_b.grid(axis="x", visible=False)
    else:
        ax_b.axis("off")

    fig.tight_layout()
    path = resolve_path(config, "robustness_plot")
    ensure_dir(path.parent)
    fig.savefig(path, dpi=config["visualization"]["dpi"], bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", path)
    return str(path)


def run_visualizations(
    evaluation_report: Dict[str, Any],
    robustness_report: Dict[str, Any],
    clustering: ClusteringResult,
    config: Dict[str, Any],
) -> Dict[str, str]:
    """Generate all three presentation plots."""
    return {
        "confusion_matrices": plot_confusion_matrices(evaluation_report, config),
        "attack_clusters": plot_attack_clusters(clustering, config),
        "robustness_comparison": plot_robustness_comparison(robustness_report, config),
    }
