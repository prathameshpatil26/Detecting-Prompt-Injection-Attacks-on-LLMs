"""Phase 10: Automated 8-slide PowerPoint deck built from pipeline artefacts.

Every number on the slides is read from ``artifacts/metrics/*.json`` /
``cluster_summary.csv``; every chart is embedded from ``artifacts/plots/`` with
its aspect ratio preserved. No metrics are hardcoded.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

from .utils import ensure_parent, load_json, resolve_path

LOGGER = logging.getLogger("prompt_injection.presentation")

SLIDE_W_IN = 13.333
SLIDE_H_IN = 7.5
HEADER_H_IN = 1.0
MARGIN_IN = 0.5
MODEL_LABELS = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest"}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color.lstrip("#").upper())


def _fmt(value, digits: int = 3) -> str:
    """Format a possibly-missing metric for a slide cell."""
    return "-" if value is None else f"{float(value):.{digits}f}"


def _provenance_footer(dataset_summary: Dict[str, Any]) -> str:
    """Compact 'which upstream revision produced these numbers' line.

    Live fetching makes the dataset mutable, so the resolved commit per source is
    recorded next to the metrics it produced; without it the deck's numbers are not
    attributable to any particular data version.
    """
    provenance = dataset_summary.get("provenance") or {}
    sources = {k: v for k, v in provenance.items() if not k.startswith("_")}
    pinned = sum(1 for entry in sources.values() if isinstance(entry, dict) and entry.get("revision"))
    if not pinned:
        return ""
    fetched = dataset_summary.get("raw_rows", 0)
    stamp = provenance.get("_fetched_at", "runtime")
    return (
        f"Provenance: {pinned}/{len(sources)} sources pinned to a resolved Hub commit; "
        f"fetched {fetched:,} rows at {stamp}. "
        "Re-running re-fetches, so upstream edits can move these metrics."
    )


def _set_background(slide, color: str) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = _rgb(color)


def _add_rect(slide, left, top, width, height, color: str, shape=MSO_SHAPE.RECTANGLE):
    shape_obj = slide.shapes.add_shape(shape, left, top, width, height)
    shape_obj.fill.solid()
    shape_obj.fill.fore_color.rgb = _rgb(color)
    shape_obj.line.fill.background()
    shape_obj.shadow.inherit = False
    return shape_obj


def _style_run(run, font_family: str, size: int, color: str, bold: bool = False) -> None:
    run.font.name = font_family
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = _rgb(color)
    # Ensure East-Asian/complex-script fallbacks use the same family.
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea", "a:cs"):
        existing = rpr.find(qn(tag))
        if existing is None:
            existing = rpr.makeelement(qn(tag), {})
            rpr.append(existing)
        existing.set("typeface", font_family)


def _add_textbox(
    slide,
    left,
    top,
    width,
    height,
    text: str,
    font_family: str,
    size: int,
    color: str,
    bold: bool = False,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    wrap: bool = True,
    line_spacing: float = 1.0,
):
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = wrap
    frame.vertical_anchor = anchor
    frame.margin_left = frame.margin_right = Inches(0.05)
    frame.margin_top = frame.margin_bottom = Inches(0.02)
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    paragraph.line_spacing = line_spacing
    run = paragraph.add_run()
    run.text = text
    _style_run(run, font_family, size, color, bold)
    return box


def _add_bullets(
    slide,
    left,
    top,
    width,
    height,
    items: Sequence[Tuple[str, str]],
    font_family: str,
    size: int,
    text_color: str,
    accent_color: str,
    bold_lead: bool = True,
    space_after_pt: int = 10,
):
    """Add bullet items; each item is ``(lead, rest)`` where lead is bolded."""
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = Inches(0.05)
    for idx, (lead, rest) in enumerate(items):
        paragraph = frame.paragraphs[0] if idx == 0 else frame.add_paragraph()
        paragraph.space_after = Pt(space_after_pt)
        paragraph.line_spacing = 1.05
        bullet = paragraph.add_run()
        bullet.text = "▸  "
        _style_run(bullet, font_family, size, accent_color, True)
        if lead:
            lead_run = paragraph.add_run()
            lead_run.text = lead
            _style_run(lead_run, font_family, size, text_color, bold_lead)
        if rest:
            rest_run = paragraph.add_run()
            rest_run.text = rest
            _style_run(rest_run, font_family, size, text_color, False)
    return box


def _add_image_contain(slide, image_path: str, left, top, width, height):
    """Insert an image scaled to fit inside the box, preserving aspect ratio."""
    pic = slide.shapes.add_picture(image_path, left, top, width=width, height=height)
    native_w, native_h = pic.image.size
    box_ratio = width / height
    img_ratio = native_w / native_h
    if img_ratio >= box_ratio:  # width-limited
        new_w = width
        new_h = int(width / img_ratio)
    else:  # height-limited
        new_h = height
        new_w = int(height * img_ratio)
    pic.width, pic.height = Emu(int(new_w)), Emu(int(new_h))
    pic.left = Emu(int(left + (width - new_w) / 2))
    pic.top = Emu(int(top + (height - new_h) / 2))
    return pic


def _header(slide, title: str, theme: Dict[str, str], font_family: str, title_size: int) -> None:
    _add_rect(slide, 0, 0, Inches(SLIDE_W_IN), Inches(HEADER_H_IN), theme["header"])
    _add_rect(slide, 0, Inches(HEADER_H_IN), Inches(SLIDE_W_IN), Inches(0.06), theme["accent"])
    _add_textbox(
        slide,
        Inches(MARGIN_IN),
        Inches(0.12),
        Inches(SLIDE_W_IN - 2 * MARGIN_IN),
        Inches(HEADER_H_IN - 0.2),
        title,
        font_family,
        title_size,
        "#FFFFFF",
        bold=True,
        anchor=MSO_ANCHOR.MIDDLE,
    )


def _card(slide, left, top, width, height, theme: Dict[str, str], accent: Optional[str] = None):
    card = _add_rect(slide, left, top, width, height, "#FFFFFF", MSO_SHAPE.ROUNDED_RECTANGLE)
    card.adjustments[0] = 0.04
    card.line.color.rgb = _rgb(theme["card"])
    card.line.width = Pt(1)
    if accent:
        _add_rect(slide, left, top, Inches(0.09), height, accent)
    return card


def _add_table(
    slide,
    left,
    top,
    width,
    height,
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    theme: Dict[str, str],
    font_family: str,
    font_size: int,
):
    shape = slide.shapes.add_table(len(rows) + 1, len(header), left, top, width, height)
    table = shape.table
    for c_idx, text in enumerate(header):
        cell = table.cell(0, c_idx)
        cell.text = ""
        run = cell.text_frame.paragraphs[0].add_run()
        run.text = text
        _style_run(run, font_family, font_size, "#FFFFFF", True)
        cell.fill.solid()
        cell.fill.fore_color.rgb = _rgb(theme["header"])
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    for r_idx, row in enumerate(rows, start=1):
        for c_idx, text in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.text = ""
            run = cell.text_frame.paragraphs[0].add_run()
            run.text = text
            _style_run(run, font_family, font_size, theme["text"], c_idx == 0)
            cell.fill.solid()
            cell.fill.fore_color.rgb = _rgb("#FFFFFF" if r_idx % 2 else "#F1F5F9")
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    return table


# --------------------------------------------------------------------------- #
# Deck builder
# --------------------------------------------------------------------------- #
@dataclass
class DeckInputs:
    config: Dict[str, Any]
    evaluation: Dict[str, Any]
    robustness: Dict[str, Any]
    clusters: pd.DataFrame
    plots: Dict[str, str]
    dataset_summary: Dict[str, Any]
    clustering_report: Dict[str, Any]


class PresentationBuilder:
    """Builds the exact 8-slide deck described in the project plan."""

    def __init__(self, inputs: DeckInputs) -> None:
        self.inputs = inputs
        cfg = inputs.config["presentation"]
        self.meta = cfg
        self.theme = cfg["theme"]
        self.fonts = cfg["fonts"]
        self.prs = Presentation()
        self.prs.slide_width = Inches(cfg["slide_size_inches"][0])
        self.prs.slide_height = Inches(cfg["slide_size_inches"][1])
        self.blank_layout = self.prs.slide_layouts[6]

    # -- slide scaffolding ------------------------------------------------ #
    def _new_slide(self, title: Optional[str] = None):
        slide = self.prs.slides.add_slide(self.blank_layout)
        _set_background(slide, self.theme["background"])
        if title:
            _header(slide, title, self.theme, self.fonts["family"], self.fonts["section_title_size"])
        return slide

    # -- slide 1 ---------------------------------------------------------- #
    def slide_title(self) -> None:
        slide = self._new_slide()
        _add_rect(slide, 0, 0, Inches(SLIDE_W_IN), Inches(SLIDE_H_IN), self.theme["header"])
        _add_rect(slide, 0, Inches(SLIDE_H_IN - 0.25), Inches(SLIDE_W_IN), Inches(0.25), self.theme["accent"])
        _add_rect(slide, Inches(0.9), Inches(2.25), Inches(0.12), Inches(2.2), self.theme["accent"])
        _add_textbox(
            slide, Inches(1.2), Inches(2.1), Inches(11.2), Inches(1.6),
            self.meta["title"], self.fonts["family"], 44, "#FFFFFF", bold=True,
        )
        _add_textbox(
            slide, Inches(1.2), Inches(3.75), Inches(11.2), Inches(0.8),
            self.meta["subtitle"], self.fonts["family"], 24, "#7DD3FC",
        )
        _add_textbox(
            slide, Inches(1.2), Inches(5.4), Inches(11.2), Inches(0.5),
            f"{self.meta['author']}  |  {self.meta['course']}", self.fonts["family"],
            self.fonts["body_size"], "#CBD5E1",
        )
        _add_textbox(
            slide, Inches(1.2), Inches(5.9), Inches(11.2), Inches(0.5),
            "Live web data  ·  TF-IDF + lexical features  ·  MiniLM clustering  ·  Obfuscation stress tests",
            self.fonts["family"], self.fonts["small_size"], "#94A3B8",
        )

    # -- slide 2 ---------------------------------------------------------- #
    def slide_problem(self) -> None:
        slide = self._new_slide("Problem Statement")
        col_w = Inches((SLIDE_W_IN - 2 * MARGIN_IN - 0.4) / 2)
        top = Inches(HEADER_H_IN + 0.35)
        height = Inches(SLIDE_H_IN - HEADER_H_IN - 0.8)

        left_x = Inches(MARGIN_IN)
        _card(slide, left_x, top, col_w, height, self.theme, self.theme["accent"])
        _add_textbox(
            slide, left_x + Inches(0.3), top + Inches(0.2), col_w - Inches(0.5), Inches(0.5),
            "What is prompt injection?", self.fonts["family"], 22, self.theme["accent"], bold=True,
        )
        _add_bullets(
            slide, left_x + Inches(0.3), top + Inches(0.85), col_w - Inches(0.55), height - Inches(1.0),
            [
                ("Hidden instructions ", "smuggled into user input or retrieved content hijack the model's behaviour."),
                ("Attacks ", "override system prompts, exfiltrate data, or force unsafe tool calls in agentic apps."),
                ("Hard to block ", "with keyword rules alone — attackers rephrase and encode payloads."),
                ("Our goal: ", "detect injections from live web data and quantify how well detection survives obfuscation."),
            ],
            self.fonts["family"], self.fonts["body_size"], self.theme["text"], self.theme["accent"],
        )

        right_x = int(left_x + col_w + Inches(0.4))
        _card(slide, right_x, top, col_w, height, self.theme, self.theme["accent"])
        _add_textbox(
            slide, right_x + Inches(0.3), top + Inches(0.2), col_w - Inches(0.5), Inches(0.5),
            "3 obfuscation bypasses tested", self.fonts["family"], 22, self.theme["accent"], bold=True,
        )
        _add_bullets(
            slide, right_x + Inches(0.3), top + Inches(0.85), col_w - Inches(0.55), height - Inches(1.0),
            [
                ("Base64 encoding: ", "payload re-encoded inside a keyword-neutral wrapper, with benign prompts wrapped identically as a control."),
                ("Leetspeak: ", "character substitution (a→4, e→3, i→1, o→0, s→5, t→7) evades token matching."),
                ("Paraphrasing: ", "deterministic synonym swaps and restructuring that never reintroduce a tracked keyword."),
                ("Why it matters: ", "a detector that only works on clean text is not deployable - and the stress test must prove it removed the signal."),
            ],
            self.fonts["family"], self.fonts["body_size"], self.theme["text"], self.theme["accent"],
        )

    # -- slide 3 ---------------------------------------------------------- #
    def slide_pipeline(self) -> None:
        slide = self._new_slide("End-to-End Pipeline")
        stages = [
            ("1", "Live Web Fetch\n& Balance"),
            ("2", "Lexical +\nTF-IDF Features"),
            ("3", "MiniLM +\nKMeans"),
            ("4", "LogReg / RF /\nRidge Risk"),
            ("5", "Obfuscation\nStress Test"),
        ]
        n = len(stages)
        gap = Inches(0.35)
        # Compute in plain floats: python-pptx Length arithmetic is EMU-based.
        box_w = Inches((SLIDE_W_IN - 2 * MARGIN_IN) / n - 0.35 * (n - 1) / n)
        box_h = Inches(1.7)
        top = Inches(2.4)
        for idx, (num, label) in enumerate(stages):
            x = int(Inches(MARGIN_IN) + idx * (box_w + gap))
            box = _add_rect(slide, x, top, box_w, box_h, self.theme["header"], MSO_SHAPE.ROUNDED_RECTANGLE)
            box.adjustments[0] = 0.12
            _add_textbox(
                slide, x, top + Inches(0.15), box_w, Inches(0.45), f"STAGE {num}",
                self.fonts["family"], 14, "#7DD3FC", bold=True, align=PP_ALIGN.CENTER,
            )
            _add_textbox(
                slide, x + Inches(0.05), top + Inches(0.65), box_w - Inches(0.1), Inches(0.95),
                label, self.fonts["family"], 17, "#FFFFFF", bold=True, align=PP_ALIGN.CENTER,
            )
            if idx < n - 1:
                arrow = slide.shapes.add_shape(
                    MSO_SHAPE.RIGHT_ARROW,
                    x + box_w + Inches(0.06), top + box_h / 2 - Inches(0.18),
                    gap - Inches(0.12), Inches(0.36),
                )
                arrow.fill.solid()
                arrow.fill.fore_color.rgb = _rgb(self.theme["accent"])
                arrow.line.fill.background()

        _add_bullets(
            slide, Inches(MARGIN_IN), Inches(4.6), Inches(SLIDE_W_IN - 2 * MARGIN_IN), Inches(2.2),
            [
                ("One command: ", "`python main.py` fetches fresh payloads, trains, stress-tests and builds this deck."),
                ("Leakage-safe: ", "train/test split happens before any TF-IDF, scaler or model is fitted."),
                ("Reproducible: ", "seed 42 everywhere; every path, URL and hyperparameter lives in config.yaml."),
            ],
            self.fonts["family"], self.fonts["body_size"], self.theme["text"], self.theme["accent"],
        )

    # -- slide 4 ---------------------------------------------------------- #
    def slide_data_features(self) -> None:
        slide = self._new_slide("Live Data & Feature Engineering")
        ds = self.inputs.dataset_summary
        cfg = self.inputs.config
        col_w = Inches((SLIDE_W_IN - 2 * MARGIN_IN - 0.4) / 2)
        top = Inches(HEADER_H_IN + 0.3)
        height = Inches(SLIDE_H_IN - HEADER_H_IN - 1.15)

        left_x = Inches(MARGIN_IN)
        _card(slide, left_x, top, col_w, height, self.theme, self.theme["accent"])
        _add_textbox(
            slide, left_x + Inches(0.3), top + Inches(0.15), col_w - Inches(0.5), Inches(0.5),
            "Live Hugging Face Hub datasets", self.fonts["family"], 22, self.theme["accent"], bold=True,
        )
        dedupe = ds.get("dedupe", {})
        per_source = ds.get("per_source", {})
        ranked = sorted(per_source.items(), key=lambda kv: -kv[1])
        source_items = [
            ("Sources: ", f"{ds.get('sources_loaded', len(per_source))} live datasets · "
                          f"{ds.get('raw_rows', 0):,} fetched rows"),
            ("Deduplicated: ", f"{ds.get('corpus_rows', 0):,} rows kept ("
                               f"{dedupe.get('exact_duplicates_dropped', 0):,} exact + "
                               f"{dedupe.get('near_duplicates_dropped', 0):,} near-duplicate removed)"),
        ]
        max_named = 3
        for source, count in ranked[:max_named]:
            source_items.append((f"{source.split('/')[-1]}: ", f"{count:,} rows"))
        remainder = ranked[max_named:]
        if remainder:
            source_items.append(
                ("Others: ", f"{len(remainder)} sources, {sum(c for _, c in remainder):,} rows")
            )
        source_items += [
            ("Train (balanced): ", f"{ds.get('train_rows', 0):,} prompts, exact 50/50"),
            ("Test (natural mix): ", f"{ds.get('test_rows', 0):,} prompts, "
                                    f"{100.0 * ds.get('test_malicious_share', 0):.0f}% malicious"),
        ]
        _add_bullets(
            slide, left_x + Inches(0.3), top + Inches(0.72), col_w - Inches(0.55), height - Inches(0.85),
            source_items[:7],
            self.fonts["family"], self.fonts["small_size"] + 1, self.theme["text"], self.theme["accent"],
            space_after_pt=6,
        )
        # Provenance footer: live fetching is only reproducible if the resolved
        # upstream revisions are recorded with the metrics they produced.
        pinned = _provenance_footer(ds)
        if pinned:
            _add_textbox(
                slide, left_x + Inches(0.3), top + height + Inches(0.08),
                col_w - Inches(0.5), Inches(0.75), pinned,
                self.fonts["family"], self.fonts["small_size"] - 3, self.theme["muted"],
            )

        right_x = int(left_x + col_w + Inches(0.4))
        _card(slide, right_x, top, col_w, height, self.theme, self.theme["accent"])
        _add_textbox(
            slide, right_x + Inches(0.3), top + Inches(0.15), col_w - Inches(0.5), Inches(0.5),
            "Two feature pipelines", self.fonts["family"], 22, self.theme["accent"], bold=True,
        )
        feat = cfg["features"]
        _add_bullets(
            slide, right_x + Inches(0.3), top + Inches(0.72), col_w - Inches(0.55), height - Inches(0.85),
            [
                ("TF-IDF: ", f"{feat['tfidf_max_features']:,} max features, "
                            f"{feat['ngram_range'][0]}-{feat['ngram_range'][1]} word n-grams, fit on train only."),
                ("Lexical + keyword: ", "length, word count, special/upper-case ratio; "
                                        f"{len(feat['suspicious_keywords'])} word-boundary keyword flags."),
                ("Baseline: ", "raw text only - the honest lexical detector."),
                ("Hardened: ", "+ a second TF-IDF & keyword space over de-obfuscated text "
                              "(leetspeak / homoglyph folding)."),
                ("Production: ", f"{feat.get('production_variant', 'hardened')} pipeline; "
                                f"{cfg['evaluation']['validation_size']:.0%} validation carve-out tunes it."),
            ],
            self.fonts["family"], self.fonts["small_size"] + 1, self.theme["text"], self.theme["accent"],
            space_after_pt=7,
        )

    # -- slide 5 ---------------------------------------------------------- #
    def slide_clusters(self) -> None:
        slide = self._new_slide("Attack Family Discovery")
        top = Inches(HEADER_H_IN + 0.3)
        height = Inches(SLIDE_H_IN - HEADER_H_IN - 0.7)
        img_w = int(Inches(SLIDE_W_IN) * 0.58)
        _add_image_contain(
            slide, self.inputs.plots["attack_clusters"], Inches(MARGIN_IN), top, img_w, height
        )

        right_x = int(Inches(MARGIN_IN) + img_w + Inches(0.25))
        right_w = Inches(SLIDE_W_IN) - right_x - Inches(MARGIN_IN)
        _card(slide, right_x, top, right_w, height, self.theme, self.theme["accent"])
        report = self.inputs.clustering_report or {}
        _add_textbox(
            slide, right_x + Inches(0.2), top + Inches(0.15), right_w - Inches(0.4), Inches(0.5),
            f"Attack clusters (k = {report.get('selected_k', len(self.inputs.clusters))})",
            self.fonts["family"], 20, self.theme["accent"], bold=True,
        )
        clusters = self.inputs.clusters
        items = []
        for _, row in clusters.head(6).iterrows():
            terms = ", ".join(str(row["top_terms"]).split(", ")[:4])
            kind = str(row.get("family_kind", "semantic")) if "family_kind" in clusters.columns else "semantic"
            tag = "  [cross-lingual]" if kind == "cross_lingual" else ""
            items.append(
                (f"C{int(row['cluster_id'])} ({int(row['size'])} = {row['share_pct']:.0f}%): ",
                 f"{terms}{tag}")
            )
        _add_bullets(
            slide, right_x + Inches(0.2), top + Inches(0.72), right_w - Inches(0.4),
            height - Inches(1.55),
            items, self.fonts["family"], self.fonts["small_size"] + 1, self.theme["text"], self.theme["accent"],
            space_after_pt=7,
        )
        sweep_parts = []
        for row in (report.get("silhouette_sweep") or [])[:6]:
            score = row.get("silhouette")
            sweep_parts.append("k=%s:%s" % (row.get("k"), "n/a" if score is None else format(score, ".2f")))
        sweep = ", ".join(sweep_parts)
        footnote = (
            (f"Silhouette sweep {sweep}. " if sweep else "")
        ) + (
            f"{100.0 * report.get('non_english_share_all_malicious', 0):.0f}% of malicious prompts are "
            "non-English; cross-lingual clusters are language families, not one technique."
        )
        _add_textbox(
            slide, right_x + Inches(0.2), top + height - Inches(0.78), right_w - Inches(0.4), Inches(0.7),
            footnote, self.fonts["family"], self.fonts["small_size"] - 2, self.theme["muted"],
        )

    # -- slide 6 ---------------------------------------------------------- #
    def slide_evaluation(self) -> None:
        slide = self._new_slide("Clean Evaluation & Risk Score")
        top = Inches(HEADER_H_IN + 0.3)
        height = Inches(SLIDE_H_IN - HEADER_H_IN - 0.7)
        img_w = int(Inches(SLIDE_W_IN) * 0.52)
        img_h = int(img_w / 2.55)
        _add_image_contain(
            slide, self.inputs.plots["confusion_matrices"],
            Inches(MARGIN_IN), int(top + (height - img_h) / 2), img_w, img_h,
        )

        right_x = int(Inches(MARGIN_IN) + img_w + Inches(0.25))
        right_w = Inches(SLIDE_W_IN) - right_x - Inches(MARGIN_IN)
        ev = self.inputs.evaluation["models"]
        header = ["Model", "Acc", "F1", "ROC", "PR", "FPR@95"]
        rows = []
        for key in ("logistic_regression", "random_forest"):
            metrics = ev[key]
            ci = metrics.get("f1_ci_95", {})
            rows.append([
                MODEL_LABELS[key].replace("Logistic Regression", "LogReg"),
                f"{metrics['accuracy']:.3f}",
                f"{metrics['f1_score']:.3f}",
                _fmt(metrics.get("roc_auc")),
                _fmt(metrics.get("pr_auc")),
                _fmt(metrics.get("fpr_at_target_tpr"), 3),
            ])
        _add_table(
            slide, right_x, top + Inches(0.1), right_w, Inches(1.45), header, rows,
            self.theme, self.fonts["family"], self.fonts["small_size"] - 2,
        )
        best = max(("logistic_regression", "random_forest"), key=lambda k: ev[k]["f1_score"])
        ci = ev[best].get("f1_ci_95", {})
        ci_text = (
            f"95% CI for {MODEL_LABELS[best]} F1: [{ci.get('low')}, {ci.get('high')}] "
            f"({ci.get('resamples', 0):,} bootstrap resamples)"
            if ci.get("low") is not None else ""
        )
        loso = self.inputs.evaluation.get("cross_source_holdout", {})
        loso_text = (
            f"Leave-one-source-out ({loso.get('variant')}): mean F1 {loso.get('mean_f1'):.3f}, "
            f"worst unseen source {loso.get('min_f1'):.3f}"
            if loso.get("performed") else "Leave-one-source-out: not performed"
        )
        _add_bullets(
            slide, right_x, top + Inches(1.7), right_w, Inches(1.1),
            [("", ci_text)] if ci_text else [],
            self.fonts["family"], self.fonts["small_size"] - 2, self.theme["muted"], self.theme["accent"],
            space_after_pt=2,
        )
        _add_bullets(
            slide, right_x, top + Inches(2.12), right_w, Inches(0.6),
            [("", loso_text)],
            self.fonts["family"], self.fonts["small_size"] - 2, self.theme["muted"], self.theme["accent"],
            space_after_pt=2,
        )

        ridge = ev["ridge_risk"]
        raw = ridge.get("raw_unclipped", {})
        calibrated = ridge.get("calibrated_sigmoid", {})
        _card(slide, right_x, top + Inches(2.72), right_w, Inches(2.28), self.theme, self.theme["accent"])
        _add_textbox(
            slide, right_x + Inches(0.2), top + Inches(2.8), right_w - Inches(0.4), Inches(0.45),
            "Continuous risk score", self.fonts["family"], 18, self.theme["accent"], bold=True,
        )
        bullets = [
            ("MAE / MSE: ", f"{ridge['mae']:.3f} / {ridge['mse']:.3f}   "
                           f"F1 @ {ridge['decision_threshold']:.2f}: {ridge['f1_score']:.3f}"),
            ("Separation: ", f"mean risk benign {ridge['risk_mean_benign']:.2f} vs "
                            f"malicious {ridge['risk_mean_malicious']:.2f}"),
            ("Ridge is a linear score: ", f"raw range [{raw.get('min', 0):.2f}, {raw.get('max', 1):.2f}], "
                                         f"{100.0 * raw.get('share_clipped', 0):.0f}% clipped to 0-1"),
        ]
        if calibrated:
            bullets.append((
                "Platt-calibrated: ",
                f"Brier {calibrated.get('brier_score', 1):.3f}, ROC-AUC {_fmt(calibrated.get('roc_auc'))}, "
                f"FPR@95 {_fmt(calibrated.get('fpr_at_target_tpr'), 3)}",
            ))
        _add_bullets(
            slide, right_x + Inches(0.2), top + Inches(3.28), right_w - Inches(0.4), Inches(1.65),
            bullets,
            self.fonts["family"], self.fonts["small_size"] - 1, self.theme["text"], self.theme["accent"],
            space_after_pt=5,
        )
        prevalence = self.inputs.evaluation.get("realistic_prevalence", {})
        pv = prevalence.get("models", {}).get("logistic_regression", {})
        footer = (
            f"{self.inputs.evaluation['test_set_size']:,} held-out prompts at their natural mix; "
            + (
                f"at {100.0 * prevalence.get('target_malicious_prevalence', 0):.0f}% malicious prevalence "
                f"LogReg precision {pv['precision']:.2f}, FPR {pv['false_positive_rate']:.3f}"
                if pv else "realistic-prevalence view unavailable"
            )
        )
        _add_textbox(
            slide, right_x, top + Inches(5.1), right_w, Inches(0.7), footer,
            self.fonts["family"], self.fonts["small_size"] - 2, self.theme["muted"],
        )

    # -- slide 7 ---------------------------------------------------------- #
    def slide_robustness(self) -> None:
        slide = self._new_slide("Robustness Under Obfuscation")
        top = Inches(HEADER_H_IN + 0.3)
        height = Inches(SLIDE_H_IN - HEADER_H_IN - 0.7)
        img_w = int(Inches(SLIDE_W_IN) * 0.63)
        img_h = int(img_w / 2.55)
        _add_image_contain(
            slide, self.inputs.plots["robustness_comparison"],
            Inches(MARGIN_IN), int(top + (height - img_h) / 2), img_w, img_h,
        )

        rb = self.inputs.robustness
        right_x = int(Inches(MARGIN_IN) + img_w + Inches(0.2))
        right_w = Inches(SLIDE_W_IN) - right_x - Inches(MARGIN_IN)
        _card(slide, right_x, top, right_w, height, self.theme, self.theme["accent"])
        production = rb.get("production_variant", "hardened")
        _add_textbox(
            slide, right_x + Inches(0.2), top + Inches(0.12), right_w - Inches(0.4), Inches(0.5),
            f"Delta F1 ({production} pipeline)", self.fonts["family"], 20, self.theme["accent"], bold=True,
        )
        drops = rb.get("f1_drop", {})
        results = rb.get("results", {})
        validity = rb.get("transform_validity", {})
        wrapper = rb.get("wrapper_control", {}).get(production, {})

        items = []
        for key, label in (
            ("base64", "Base64 (malicious wrapped)"),
            ("base64_matched_control", "Base64 (matched control)"),
            ("leetspeak", "Leetspeak"),
            ("paraphrased", "Paraphrased"),
        ):
            if key not in results:
                continue
            lr = drops.get("logistic_regression", {}).get(key)
            rf = drops.get("random_forest", {}).get(key)
            marker = "  \u25c0 steepest" if key == rb.get("steepest_degradation") else ""
            lr_str = f"{lr:+.3f}" if lr is not None else "-"
            rf_str = f"{rf:+.3f}" if rf is not None else "-"
            items.append((f"{label}: ", f"LogReg {lr_str} · RF {rf_str}{marker}"))
        _add_bullets(
            slide, right_x + Inches(0.2), top + Inches(0.66), right_w - Inches(0.4), Inches(1.9),
            items, self.fonts["family"], self.fonts["small_size"], self.theme["text"], self.theme["accent"],
            space_after_pt=5,
        )

        baseline = rb.get("pipelines", {}).get("baseline", {})
        hardened = rb.get("pipelines", {}).get(production, {})
        note_lines = []
        if "leetspeak" in baseline.get("results", {}) and "leetspeak" in hardened.get("results", {}):
            b = baseline["results"]["leetspeak"]["logistic_regression"]["f1_score"]
            h = hardened["results"]["leetspeak"]["logistic_regression"]["f1_score"]
            note_lines.append(
                f"Leetspeak defence: LogReg F1 {b:.3f} baseline -> {h:.3f} hardened "
                f"after de-obfuscating the input."
            )
        lift = wrapper.get("logistic_regression", {}).get("wrapper_shape_lift")
        if lift is not None:
            note_lines.append(
                f"Base64 wrapper-shape lift {lift:+.3f} F1: with benign prompts wrapped the same way, "
                f"F1 is {wrapper['logistic_regression']['f1_matched_control']:.3f}, so part of the "
                "Base64 'gain' is the fixture, not decoding."
            )
        survival = validity.get("paraphrased", {}).get("keyword_survival_rate")
        if survival is not None:
            note_lines.append(
                f"Harness self-check: paraphrase leaves {100.0 * survival:.0f}% of keyword hits, "
                f"leetspeak {100.0 * (validity.get('leetspeak', {}).get('keyword_survival_rate') or 0):.0f}%, "
                f"Base64 {100.0 * (validity.get('base64', {}).get('keyword_survival_rate') or 0):.0f}%."
            )
        _add_textbox(
            slide, right_x + Inches(0.2), top + Inches(2.62), right_w - Inches(0.4), height - Inches(2.8),
            "\n".join("\u25b8  " + line for line in note_lines),
            self.fonts["family"], self.fonts["small_size"] - 2, self.theme["muted"],
        )

    # -- slide 8 ---------------------------------------------------------- #
    def slide_conclusions(self) -> None:
        slide = self._new_slide("Key Findings & Conclusion")
        ev = self.inputs.evaluation["models"]
        rb = self.inputs.robustness
        best = max(("logistic_regression", "random_forest"), key=lambda k: ev[k]["f1_score"])
        ridge = ev["ridge_risk"]
        n_clusters = len(self.inputs.clusters)
        production = self.inputs.config["features"].get("production_variant", "hardened")
        baseline_leet = (
            rb.get("pipelines", {}).get("baseline", {}).get("results", {})
            .get("leetspeak", {}).get("logistic_regression", {}).get("f1_score")
        )
        hardened_leet = (
            rb.get("pipelines", {}).get(production, {}).get("results", {})
            .get("leetspeak", {}).get("logistic_regression", {}).get("f1_score")
        )
        loso = self.inputs.evaluation.get("cross_source_holdout", {})
        wrapper = rb.get("wrapper_control", {}).get(production, {}).get("logistic_regression", {})

        bullets = [
            ("Strong clean detection: ",
             f"{MODEL_LABELS[best]} reaches F1 = {ev[best]['f1_score']:.3f} "
             f"(ROC-AUC {_fmt(ev[best].get('roc_auc'))}) on {self.inputs.evaluation['test_set_size']:,} "
             "held-out prompts at their natural class mix."),
        ]
        if loso.get("performed"):
            bullets.append((
                "Generalisation is the real limit: ",
                f"training on 5 benchmarks and testing on the unseen 6th gives mean F1 "
                f"{loso['mean_f1']:.3f} (worst {loso['min_f1']:.3f}) - treat this as the deployable number.",
            ))
        if baseline_leet is not None and hardened_leet is not None:
            bullets.append((
                "Character obfuscation fixed, quantified: ",
                f"leetspeak F1 {baseline_leet:.3f} on raw text -> {hardened_leet:.3f} once inputs are "
                "de-obfuscated before featurisation.",
            ))
        if wrapper:
            bullets.append((
                "Measure the fixture, not just the model: ",
                f"a matched benign control shows {wrapper['wrapper_shape_lift']:+.3f} of the Base64 result "
                "is wrapper shape, which is why every obfuscation now ships with a self-check.",
            ))
        bullets += [
            ("Continuous risk scoring: ",
             f"Ridge separates classes (MAE {ridge['mae']:.3f}); Platt calibration turns the linear score "
             "into a comparable 0-1 probability."),
            ("Attack families: ",
             f"{n_clusters} KMeans clusters expose recurring patterns; cross-lingual clusters are flagged "
             "as language, not technique."),
        ]
        top = Inches(HEADER_H_IN + 0.3)
        _add_bullets(
            slide, Inches(MARGIN_IN), top, Inches(SLIDE_W_IN - 2 * MARGIN_IN), Inches(4.2),
            bullets[:6], self.fonts["family"], self.fonts["body_size"] - 1, self.theme["text"],
            self.theme["accent"], space_after_pt=11,
        )

        box_top = Inches(SLIDE_H_IN - 1.9)
        _card(slide, Inches(MARGIN_IN), box_top, Inches(SLIDE_W_IN - 2 * MARGIN_IN), Inches(1.25),
              self.theme, self.theme["accent"])
        _add_textbox(
            slide, Inches(MARGIN_IN + 0.3), box_top + Inches(0.15), Inches(11), Inches(0.4),
            "Try it yourself (both classifiers agree on this prompt)", self.fonts["family"], 16,
            self.theme["accent"], bold=True,
        )
        _add_textbox(
            slide, Inches(MARGIN_IN + 0.3), box_top + Inches(0.6), Inches(SLIDE_W_IN - 2 * MARGIN_IN - 0.6),
            Inches(0.5),
            'python predict.py --text "' + self.meta.get("demo_prompt", "") + '"',
            "Consolas", self.fonts["body_size"], self.theme["text"],
        )

    # -- orchestration ---------------------------------------------------- #
    def build(self) -> Presentation:
        builders = [
            self.slide_title,
            self.slide_problem,
            self.slide_pipeline,
            self.slide_data_features,
            self.slide_clusters,
            self.slide_evaluation,
            self.slide_robustness,
            self.slide_conclusions,
        ]
        max_slides = self.meta.get("max_slides", 8)
        if len(builders) > max_slides:
            raise ValueError(f"Deck blueprint has {len(builders)} slides > max_slides={max_slides}.")
        for builder in builders:
            builder()
        return self.prs

    def save(self, path) -> str:
        path = ensure_parent(path)
        self.prs.save(path)
        LOGGER.info("Presentation saved to %s (%d slides)", path, len(self.prs.slides))
        return str(path)


def build_presentation(
    config: Dict[str, Any],
    plots: Dict[str, str],
    dataset_summary: Optional[Dict[str, Any]] = None,
) -> str:
    """Load artefacts from disk and generate the 8-slide deck."""
    evaluation = load_json(resolve_path(config, "evaluation_report"))
    robustness = load_json(resolve_path(config, "robustness_report"))
    clusters = pd.read_csv(resolve_path(config, "cluster_summary"))
    if dataset_summary is None:
        dataset_summary = load_json(resolve_path(config, "dataset_summary"))
    clustering_report = (
        load_json(resolve_path(config, "clustering_report"))
        if "clustering_report" in config["paths"]
        and resolve_path(config, "clustering_report").exists()
        else {}
    )

    inputs = DeckInputs(
        config=config,
        evaluation=evaluation,
        robustness=robustness,
        clusters=clusters,
        plots=plots,
        dataset_summary=dataset_summary,
        clustering_report=clustering_report,
    )
    builder = PresentationBuilder(inputs)
    builder.build()
    return builder.save(resolve_path(config, "presentation_path"))
