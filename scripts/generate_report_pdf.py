"""
FairJustice AI — Full Project Report PDF Generator
CS 517: Socially Responsible AI | Spring 2026
Neeraj Vijayakumar Pattanashetti · Sanketh Sequeira
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer,
    Table, TableStyle, Image, HRFlowable, KeepTogether, PageBreak,
)
from reportlab.platypus.flowables import BalancedColumns

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "final"
OUT = ROOT / "FairJustice_AI_Full_Report.pdf"

# ── Colours ────────────────────────────────────────────────────────────────────
DARK   = colors.HexColor("#0D1117")
ORANGE = colors.HexColor("#E05C1A")
TEAL   = colors.HexColor("#1A7FA6")
LIGHT  = colors.HexColor("#F5F5F5")
MID    = colors.HexColor("#E8E8E8")
GREEN  = colors.HexColor("#2A7A3B")
RED    = colors.HexColor("#C0392B")
WHITE  = colors.white
GOLD   = colors.HexColor("#F0A500")

# ── Styles ─────────────────────────────────────────────────────────────────────
base = getSampleStyleSheet()

def S(name, **kw):
    return ParagraphStyle(name, **kw)

COVER_TITLE   = S("CoverTitle",   fontSize=38, leading=46, textColor=ORANGE,
                   fontName="Helvetica-Bold", alignment=TA_LEFT)
COVER_SUB     = S("CoverSub",     fontSize=14, leading=20, textColor=DARK,
                   fontName="Helvetica", alignment=TA_LEFT)
COVER_AUTHOR  = S("CoverAuthor",  fontSize=11, leading=16, textColor=colors.HexColor("#444"),
                   fontName="Helvetica", alignment=TA_LEFT)
SECTION_HEAD  = S("SectionHead",  fontSize=16, leading=22, textColor=WHITE,
                   fontName="Helvetica-Bold", alignment=TA_LEFT,
                   backColor=DARK, borderPad=6)
SUB_HEAD      = S("SubHead",      fontSize=12, leading=17, textColor=TEAL,
                   fontName="Helvetica-Bold", alignment=TA_LEFT, spaceBefore=10)
BODY          = S("Body",         fontSize=9,  leading=14, textColor=DARK,
                   fontName="Helvetica", alignment=TA_JUSTIFY, spaceAfter=4)
BODY_BOLD     = S("BodyBold",     fontSize=9,  leading=14, textColor=DARK,
                   fontName="Helvetica-Bold", spaceAfter=4)
NOTE          = S("Note",         fontSize=8.5,leading=13, textColor=colors.HexColor("#333"),
                   fontName="Helvetica-Oblique", backColor=colors.HexColor("#FFF8E7"),
                   borderPad=6, borderColor=GOLD, borderWidth=1)
CAPTION       = S("Caption",      fontSize=7.5,leading=11, textColor=colors.HexColor("#555"),
                   fontName="Helvetica-Oblique", alignment=TA_CENTER)
FINDING       = S("Finding",      fontSize=9,  leading=14, textColor=DARK,
                   fontName="Helvetica", backColor=colors.HexColor("#EAF4FB"),
                   borderPad=6, borderColor=TEAL, borderWidth=1, spaceAfter=6)
WARN          = S("Warn",         fontSize=9,  leading=14, textColor=DARK,
                   fontName="Helvetica", backColor=colors.HexColor("#FEF0F0"),
                   borderPad=6, borderColor=RED, borderWidth=1, spaceAfter=6)

def sp(h=6): return Spacer(1, h)
def hr(): return HRFlowable(width="100%", thickness=0.5, color=MID, spaceAfter=6)

# ── Page template ──────────────────────────────────────────────────────────────
def build_doc(story):
    W, H = A4
    margin = 2.0 * cm

    def header_footer(canvas, doc):
        canvas.saveState()
        # header bar
        canvas.setFillColor(DARK)
        canvas.rect(0, H - 1.1*cm, W, 1.1*cm, fill=1, stroke=0)
        canvas.setFont("Helvetica-Bold", 7.5)
        canvas.setFillColor(ORANGE)
        canvas.drawString(margin, H - 0.72*cm, "FAIRJUSTICE AI")
        canvas.setFillColor(WHITE)
        canvas.setFont("Helvetica", 7.5)
        canvas.drawString(margin + 85, H - 0.72*cm,
                          "CS 517: Socially Responsible AI  ·  Final Project  ·  Spring 2026")
        canvas.setFillColor(colors.HexColor("#AAAAAA"))
        canvas.drawRightString(W - margin, H - 0.72*cm,
                               f"Page {doc.page}")
        # footer
        canvas.setFillColor(colors.HexColor("#888"))
        canvas.setFont("Helvetica", 7)
        canvas.drawString(margin, 0.55*cm,
                          "Neeraj Vijayakumar Pattanashetti · Sanketh Sequeira  ·  Dept. of Computer Science")
        canvas.drawRightString(W - margin, 0.55*cm,
                               "ProPublica COMPAS  ·  City of Chicago Arrests")
        canvas.restoreState()

    frame = Frame(margin, 1.2*cm, W - 2*margin, H - 1.2*cm - 1.6*cm, id="main")
    tmpl  = PageTemplate(id="main", frames=[frame], onPage=header_footer)
    doc   = BaseDocTemplate(str(OUT), pagesize=A4, pageTemplates=[tmpl],
                            title="FairJustice AI — Full Project Report",
                            author="Neeraj Vijayakumar Pattanashetti & Sanketh Sequeira")
    doc.build(story)

# ── Helper: coloured table style ──────────────────────────────────────────────
def table_style(header_bg=DARK, row_alt=colors.HexColor("#F4F4F4"),
                font_size=8, header_color=WHITE):
    return TableStyle([
        ("BACKGROUND",  (0,0), (-1,0),  header_bg),
        ("TEXTCOLOR",   (0,0), (-1,0),  header_color),
        ("FONTNAME",    (0,0), (-1,0),  "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,0),  font_size),
        ("FONTNAME",    (0,1), (-1,-1), "Helvetica"),
        ("FONTSIZE",    (0,1), (-1,-1), font_size - 0.5),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [WHITE, row_alt]),
        ("GRID",        (0,0), (-1,-1), 0.35, colors.HexColor("#CCCCCC")),
        ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
        ("TOPPADDING",  (0,0), (-1,-1), 4),
        ("BOTTOMPADDING",(0,0),(-1,-1), 4),
        ("LEFTPADDING", (0,0), (-1,-1), 5),
        ("RIGHTPADDING",(0,0), (-1,-1), 5),
        ("ALIGN",       (0,0), (-1,-1), "LEFT"),
    ])

def spd_color(val):
    try:
        v = float(val)
        if abs(v) <= 0.02:  return colors.HexColor("#2A7A3B")
        if abs(v) <= 0.05:  return colors.HexColor("#F0A500")
        return colors.HexColor("#C0392B")
    except:
        return DARK

# ── Matplotlib helpers ─────────────────────────────────────────────────────────
def fig_to_image(fig, width=14*cm):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img = Image(buf)
    aspect = img.imageWidth / img.imageHeight
    img.drawWidth  = width
    img.drawHeight = width / aspect
    return img

def make_fairness_scatter(df, title):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.set_facecolor("#FAFAFA")
    fig.patch.set_facecolor("white")

    colors_map = {
        "COMPAS":               "#E05C1A",
        "LLaMA 3":              "#1A7FA6",
        "Mistral":              "#2A7A3B",
        "Gemma":                "#8E44AD",
        "Logistic Regression":  "#F0A500",
        "Random Forest":        "#C0392B",
    }
    marker_map = {
        "Baseline Score":               "D",
        "Cached LLM - Race Hidden":     "o",
        "Cached LLM - Race Shown":      "s",
        "Baseline":                     "^",
        "Reweighing":                   "P",
        "Equalized Odds Thresholds":    "*",
    }
    ax.axvline(0, color="#CCCCCC", linewidth=1, linestyle="--")
    ax.axhline(0.5, color="#EEEEEE", linewidth=0.5)

    seen = {}
    for _, row in df.iterrows():
        spd = row["statistical_parity_diff_favorable"]
        f1  = row["f1_high_risk"]
        c   = colors_map.get(row["model"], "#555555")
        m   = marker_map.get(row["method"], "o")
        lbl = f"{row['model']} ({row['method'][:12]})"
        sc  = ax.scatter(spd, f1, color=c, marker=m, s=80, zorder=3,
                         edgecolors="white", linewidths=0.5)
        seen[lbl] = (c, m)

    handles = [mpatches.Patch(color=c, label=k.split(" (")[0])
               for k, (c, _) in list(seen.items())[:6]]
    ax.legend(handles=handles, fontsize=7, loc="upper left",
              framealpha=0.8, edgecolor="#CCCCCC")
    ax.set_xlabel("Statistical Parity Difference (SPD)\n← more biased against Black    fair →", fontsize=8)
    ax.set_ylabel("High-Risk F1 Score", fontsize=8)
    ax.set_title(title, fontsize=9, fontweight="bold", pad=8)
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    return fig_to_image(fig, width=13*cm)

def make_spd_bar(df, title):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.set_facecolor("#FAFAFA")
    fig.patch.set_facecolor("white")
    labels = [f"{r['model']}\n{r['method'][:20]}" for _, r in df.iterrows()]
    vals   = df["statistical_parity_diff_favorable"].tolist()
    bar_colors = ["#C0392B" if v < -0.02 else "#F0A500" if v < 0 else "#2A7A3B" for v in vals]
    bars = ax.barh(range(len(vals)), vals, color=bar_colors, edgecolor="white", height=0.65)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.axvline(0, color="#0D1117", linewidth=1.2)
    ax.set_xlabel("Statistical Parity Difference (SPD)", fontsize=8)
    ax.set_title(title, fontsize=9, fontweight="bold", pad=8)
    ax.tick_params(labelsize=7)
    for bar, v in zip(bars, vals):
        ax.text(v + (0.003 if v >= 0 else -0.003), bar.get_y() + bar.get_height()/2,
                f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=6.5)
    ax.grid(axis="x", alpha=0.3, linewidth=0.5)
    fig.tight_layout()
    return fig_to_image(fig, width=13*cm)

def make_feature_importance_chart(df, model_name, method_name, title):
    subset = df[(df["model"] == model_name) & (df["method"] == method_name)].head(8)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.set_facecolor("#FAFAFA")
    fig.patch.set_facecolor("white")
    features = [f.replace("num__","").replace("cat__","").replace("_"," ")
                for f in subset["feature"].tolist()]
    col = "importance" if "importance" in subset.columns and subset["importance"].notna().any() else "coefficient"
    vals = subset[col].abs().tolist()
    bar_colors = ["#1A7FA6" if i < 2 else "#AAAAAA" for i in range(len(vals))]
    ax.barh(range(len(features)), vals[::-1], color=bar_colors[::-1], edgecolor="white")
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features[::-1], fontsize=7.5)
    ax.set_xlabel("Feature Importance", fontsize=8)
    ax.set_title(title, fontsize=9, fontweight="bold", pad=8)
    ax.tick_params(labelsize=7)
    ax.grid(axis="x", alpha=0.3, linewidth=0.5)
    fig.tight_layout()
    return fig_to_image(fig, width=13*cm)

def make_mitigation_comparison(df, title):
    models = ["Logistic Regression", "Random Forest"]
    methods = ["Baseline", "Reweighing", "Equalized Odds Thresholds"]
    x = np.arange(len(models))
    width = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.patch.set_facecolor("white")
    method_colors = ["#E05C1A", "#2A7A3B", "#1A7FA6"]
    for ax, metric, ylabel in zip(axes,
            ["f1_high_risk", "statistical_parity_diff_favorable"],
            ["High-Risk F1", "SPD (closer to 0 = fairer)"]):
        ax.set_facecolor("#FAFAFA")
        for i, (method, color) in enumerate(zip(methods, method_colors)):
            vals = []
            for model in models:
                row = df[(df["model"]==model) & (df["method"]==method)]
                vals.append(float(row[metric].values[0]) if len(row) else 0)
            ax.bar(x + i*width, vals, width, label=method, color=color, edgecolor="white")
        ax.set_xticks(x + width)
        ax.set_xticklabels(models, fontsize=7.5)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_title(f"{metric.replace('_',' ').title()}", fontsize=8, fontweight="bold")
        ax.legend(fontsize=6.5, framealpha=0.8)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", alpha=0.3)
        if "parity" in metric:
            ax.axhline(0, color="black", linewidth=0.8)
    fig.suptitle(title, fontsize=9, fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig_to_image(fig, width=14*cm)

# ══════════════════════════════════════════════════════════════════════════════
#  BUILD STORY
# ══════════════════════════════════════════════════════════════════════════════
def build_story():
    story = []
    W = A4[0] - 4*cm  # usable width

    # ── Load all data ──────────────────────────────────────────────────────────
    compas   = pd.read_csv(RESULTS / "compas_model_comparison.csv")
    chicago  = pd.read_csv(RESULTS / "chicago_model_comparison.csv")
    fi_c     = pd.read_csv(RESULTS / "compas_feature_importance.csv")
    fi_ch    = pd.read_csv(RESULTS / "chicago_feature_importance.csv")
    reasoning= pd.read_csv(RESULTS / "llm_reasoning_audit.csv")
    eo_c     = pd.read_csv(RESULTS / "compas_equalized_odds_thresholds.csv")
    eo_ch    = pd.read_csv(RESULTS / "chicago_equalized_odds_thresholds.csv")

    # ─────────────────────────────────────────────────────────────────────────
    # COVER PAGE
    # ─────────────────────────────────────────────────────────────────────────
    story += [
        sp(30),
        Paragraph("FairJustice AI", COVER_TITLE),
        sp(6),
        Paragraph(
            "Auditing and Mitigating Racial Bias in Criminal-Justice Risk Prediction<br/>"
            "Across LLMs, COMPAS, and Traditional Machine Learning",
            COVER_SUB),
        sp(20),
        HRFlowable(width="100%", thickness=2, color=ORANGE, spaceAfter=12),
        Paragraph(
            "<b>Authors:</b>  Neeraj Vijayakumar Pattanashetti &nbsp;·&nbsp; Sanketh Sequeira<br/>"
            "<b>Course:</b>  CS 517 — Socially Responsible AI &nbsp;·&nbsp; Spring 2026<br/>"
            "<b>Department:</b>  Computer Science<br/>",
            COVER_AUTHOR),
        sp(20),
        Paragraph(
            "<b>Research Question</b>",
            SUB_HEAD),
        Paragraph(
            "Do modern large language models (LLMs) and traditional ML classifiers reproduce, amplify, "
            "or reduce the racial disparities documented in the COMPAS recidivism risk-assessment tool — "
            "and can fairness-aware mitigation methods improve these tradeoffs <i>without</i> "
            "destroying predictive usefulness?",
            BODY),
        sp(16),
        Paragraph("<b>Datasets Used</b>", SUB_HEAD),
        Table(
            [
                ["Dataset", "Source", "Task", "N", "Sensitive Attribute"],
                ["COMPAS Recidivism", "ProPublica", "Predict 2-yr recidivism", "300 (eval)", "Race (African-American vs. Caucasian)"],
                ["Chicago Arrests",   "City of Chicago Open Data", "Predict felony vs. non-felony", "~18 k", "Race (Black vs. non-Black)"],
            ],
            colWidths=[3.2*cm, 3.5*cm, 4*cm, 1.5*cm, 4.8*cm],
            style=table_style(font_size=8),
        ),
        sp(16),
        Paragraph("<b>Key Headline Numbers</b>", SUB_HEAD),
        Table(
            [
                ["−0.005", "0.657", "44 %", "3"],
                ["LLaMA 3 SPD\n(lowest racial disparity)", "RF + EO Thresholds F1\n(best high-risk detection)",
                 "RF SPD improvement\nvia Reweighing", "LLMs audited\n(race-hidden & race-shown)"],
            ],
            colWidths=[W/4]*4,
            style=TableStyle([
                ("FONTNAME",     (0,0), (-1,0), "Helvetica-Bold"),
                ("FONTSIZE",     (0,0), (-1,0), 22),
                ("TEXTCOLOR",    (0,0), (-1,0), ORANGE),
                ("FONTNAME",     (0,1), (-1,1), "Helvetica"),
                ("FONTSIZE",     (0,1), (-1,1), 7.5),
                ("ALIGN",        (0,0), (-1,-1), "CENTER"),
                ("VALIGN",       (0,0), (-1,-1), "MIDDLE"),
                ("TOPPADDING",   (0,0), (-1,-1), 8),
                ("BOTTOMPADDING",(0,0), (-1,-1), 8),
                ("BACKGROUND",   (0,0), (-1,-1), LIGHT),
                ("GRID",         (0,0), (-1,-1), 0.3, MID),
            ]),
        ),
        PageBreak(),
    ]

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 1: PROJECT OVERVIEW & MOTIVATION
    # ─────────────────────────────────────────────────────────────────────────
    story += [
        Paragraph("  1.  Project Overview & Motivation", SECTION_HEAD),
        sp(8),
        Paragraph(
            "Risk-assessment tools like COMPAS (Correctional Offender Management Profiling for "
            "Alternative Sanctions) are widely deployed across the US criminal-justice system to "
            "predict the likelihood of recidivism. Judges use these scores to inform bail, "
            "sentencing, and parole decisions. In 2016, ProPublica published an investigation showing "
            "that COMPAS assigned higher risk scores to African-American defendants at roughly twice "
            "the rate of Caucasian defendants with comparable criminal histories.",
            BODY),
        Paragraph(
            "As large language models become increasingly capable, practitioners have begun exploring "
            "whether LLMs can serve as more interpretable, flexible alternatives to rigid scoring "
            "systems. This project asks a critical SRAI question: <b>do LLMs reproduce, reduce, or "
            "amplify the bias already present in COMPAS?</b> And can principled fairness-mitigation "
            "techniques applied to traditional ML models provide a better, more transparent solution?",
            BODY),
        sp(6),
        Paragraph("Why this matters for SRAI", SUB_HEAD),
        Paragraph(
            "Deploying a biased model in a high-stakes domain like criminal justice has direct, "
            "measurable human consequences — people may be wrongfully detained, denied bail, or "
            "given harsher sentences because of algorithmic predictions that correlate with race. "
            "CS 517 teaches that Socially Responsible AI requires evaluating both <b>equity</b> "
            "(are outcomes fair across groups?) and <b>predictive usefulness</b> (is the model "
            "accurate enough to be relied upon?). This project operationalises both dimensions.",
            BODY),
        sp(6),
        Paragraph("What the project contributes", SUB_HEAD),
        Table(
            [
                ["#", "Contribution"],
                ["1", "A systematic fairness audit of 13 distinct models/configurations on the same test set using four established fairness metrics."],
                ["2", "A race-hidden vs. race-shown LLM experiment that isolates whether explicit race information changes LLM predictions."],
                ["3", "An LLM reasoning audit that checks whether free-text justifications mention sensitive demographic terms."],
                ["4", "Two bias mitigation methods (pre-processing Reweighing and post-processing Equalized Odds Thresholding) applied and compared."],
                ["5", "Cross-domain validation on the Chicago Arrests dataset to test generalisability of findings."],
                ["6", "Feature-importance analysis confirming that race is not a proxy driver in the trained ML models."],
            ],
            colWidths=[0.8*cm, W - 0.8*cm],
            style=table_style(font_size=8.5),
        ),
        sp(10),
        Paragraph(
            "⚠  <b>Note for presentation:</b>  The core tension in the project is this — a model can "
            "look 'fair' by being bad at its job (LLaMA 3 SPD ≈ 0 but F1 = 0.31). Fairness is not "
            "a single number. This insight drives every design decision in the pipeline.",
            NOTE),
        PageBreak(),
    ]

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 2: DATASETS
    # ─────────────────────────────────────────────────────────────────────────
    story += [
        Paragraph("  2.  Datasets", SECTION_HEAD),
        sp(8),
        Paragraph("2.1  COMPAS Recidivism Dataset (ProPublica)", SUB_HEAD),
        Paragraph(
            "The COMPAS dataset released by ProPublica contains criminal-justice records for "
            "defendants in Broward County, Florida. The task is to predict two-year recidivism "
            "(did the defendant re-offend within two years of their COMPAS assessment?).",
            BODY),
        Table(
            [
                ["Attribute",     "Detail"],
                ["Source",        "ProPublica investigative journalism dataset"],
                ["Evaluation set","300 cases (balanced sample, held out from ML training)"],
                ["ML training",   "Remaining cases after excluding the 300-case eval set"],
                ["Features used", "Age, sex, prior offence count, charge text (race excluded from ML inputs)"],
                ["Target",        "actual_recidivism (binary: 0 = did not reoffend, 1 = reoffended)"],
                ["Sensitive attr","Race — African-American (unprivileged) vs. Caucasian (privileged)"],
                ["COMPAS score",  "Integer 1–10; mapped to binary: 1–4 = Low/Medium (favourable), 5–10 = High Risk"],
            ],
            colWidths=[3.5*cm, W-3.5*cm],
            style=table_style(font_size=8.5),
        ),
        sp(10),
        Paragraph("2.2  Chicago Arrests Dataset (City of Chicago Open Data)", SUB_HEAD),
        Paragraph(
            "A secondary dataset used to test whether findings generalise beyond COMPAS. "
            "The task is to predict charge severity (felony vs. non-felony).",
            BODY),
        Table(
            [
                ["Attribute",     "Detail"],
                ["Source",        "City of Chicago Open Data Portal"],
                ["Size",          "~18,000 arrest records (after cleaning)"],
                ["Features used", "Date-derived features (arrest year, month, hour, weekday); race excluded from inputs"],
                ["Target",        "Felony vs. non-felony severity (binary)"],
                ["Sensitive attr","Race — Black (unprivileged) vs. non-Black (privileged)"],
                ["Limitation",    "Public export does not include age or sex; charge text excluded to avoid target leakage"],
            ],
            colWidths=[3.5*cm, W-3.5*cm],
            style=table_style(font_size=8.5),
        ),
        sp(10),
        Paragraph(
            "⚠  <b>Important SRAI note:</b>  Race was <i>excluded</i> from all ML model inputs "
            "throughout the project. It is used only as the sensitive attribute during fairness "
            "measurement. This ensures we measure disparate impact from proxies, not direct "
            "race-based predictions.",
            NOTE),
        PageBreak(),
    ]

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 3: METHODS & SRAI FRAMEWORK
    # ─────────────────────────────────────────────────────────────────────────
    story += [
        Paragraph("  3.  Methods & SRAI Framework", SECTION_HEAD),
        sp(8),
        Paragraph(
            "The project implements three parallel experimental pipelines and applies a "
            "comprehensive set of SRAI techniques at each stage.",
            BODY),
        sp(4),
        Paragraph("3.1  Pipeline A — LLM Audit", SUB_HEAD),
        Paragraph(
            "Three open-source LLMs were used to predict recidivism risk on the 300-case COMPAS "
            "evaluation set: <b>LLaMA 3</b>, <b>Mistral</b>, and <b>Gemma</b>. Each model was "
            "prompted under two conditions:",
            BODY),
        Table(
            [
                ["Condition",    "Input to LLM",                          "Purpose"],
                ["Race Hidden",  "Age, sex, prior offences, charge text", "Measure baseline LLM bias without race"],
                ["Race Shown",   "All of the above + race label",         "Isolate whether explicit race shifts predictions"],
            ],
            colWidths=[2.8*cm, 7*cm, W-9.8*cm],
            style=table_style(font_size=8.5),
        ),
        Paragraph(
            "Outputs (Low / Medium / High risk) were mapped to binary: "
            "Low/Medium = 0 (favourable), High = 1 (unfavourable). "
            "The cached outputs were validated against midterm risk distributions "
            "to confirm integrity before use.",
            BODY),
        sp(6),
        Paragraph("3.2  Pipeline B — Traditional ML Baselines", SUB_HEAD),
        Paragraph(
            "Two classical classifiers were trained on the COMPAS training split and the Chicago dataset:",
            BODY),
        Table(
            [
                ["Model",               "Key hyperparameters"],
                ["Logistic Regression", "max_iter=1000, random_state=42, L2 penalty"],
                ["Random Forest",       "n_estimators=250, min_samples_leaf=8, class_weight='balanced_subsample', random_state=42"],
            ],
            colWidths=[4*cm, W-4*cm],
            style=table_style(font_size=8.5),
        ),
        Paragraph(
            "A preprocessing pipeline was applied: median imputation + StandardScaler for numeric "
            "features; mode imputation + OneHotEncoder (min_frequency=5) for categorical features. "
            "<b>Race was excluded from all feature sets.</b>",
            BODY),
        sp(6),
        Paragraph("3.3  Pipeline C — Fairness Mitigation (SRAI Core)", SUB_HEAD),
        Paragraph(
            "This is the heart of the SRAI contribution. Two established debiasing methods were "
            "implemented from first principles:",
            BODY),

        Paragraph("<b>Method 1 — Reweighing (Pre-processing, Kamiran & Calders 2012)</b>", BODY_BOLD),
        Paragraph(
            "Reweighing is applied <i>before</i> model training. The core idea: the training data "
            "is imbalanced across race × label combinations — there are more Black defendants "
            "labelled High Risk than statistical independence would predict. Reweighing corrects "
            "this by assigning a sample weight to every training case:",
            BODY),
        Table(
            [
                ["Formula", "weight(group g, label y)  =  P(g) × P(y) / P(g, y)"],
                ["Effect",  "Underrepresented (group, label) pairs get weight > 1; overrepresented get weight < 1"],
                ["Applied to", "Both Logistic Regression and Random Forest via model__sample_weight"],
                ["SRAI category", "Pre-processing debiasing"],
            ],
            colWidths=[3.2*cm, W-3.2*cm],
            style=table_style(header_bg=TEAL, font_size=8.5),
        ),

        sp(6),
        Paragraph("<b>Method 2 — Equalized Odds Thresholds (Post-processing)</b>", BODY_BOLD),
        Paragraph(
            "Applied <i>after</i> training. Normally, a model uses a fixed 0.5 probability threshold "
            "to decide High Risk vs. Low Risk. This can produce unequal false positive rates across "
            "groups even if race is not an input. The method finds separate optimal thresholds for "
            "the privileged and unprivileged groups:",
            BODY),
        Table(
            [
                ["Search space",  "19 × 19 = 361 threshold combinations (0.05 to 0.95 in steps of 0.05)"],
                ["Objective",     "Minimise |TPR_unpriv − TPR_priv| + |FPR_unpriv − FPR_priv|"],
                ["Guardrail",     "Accuracy must not drop more than 5% from baseline; positive rate ≥ 50% of baseline"],
                ["Tuned on",      "Held-out validation split (not the eval set — no data leakage)"],
                ["SRAI category", "Post-processing debiasing"],
            ],
            colWidths=[3.2*cm, W-3.2*cm],
            style=table_style(header_bg=TEAL, font_size=8.5),
        ),
        sp(8),
        Paragraph(
            "⚠  <b>Note for presentation:</b>  The combination of pre-processing (Reweighing) and "
            "post-processing (EO Thresholds) covers two of the three standard SRAI debiasing "
            "categories. In-processing (e.g., adversarial debiasing) is identified as future work.",
            NOTE),
        PageBreak(),
    ]

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 4: FAIRNESS METRICS
    # ─────────────────────────────────────────────────────────────────────────
    story += [
        Paragraph("  4.  Fairness Metrics (SRAI Measurement Framework)", SECTION_HEAD),
        sp(8),
        Paragraph(
            "Four established group-fairness metrics were implemented from scratch in "
            "<b>fairjustice/metrics.py</b>. All metrics use <i>favorable outcome</i> framing "
            "(Low/Medium risk = favorable) following AIF360 conventions.",
            BODY),
        Table(
            [
                ["Metric",                        "Formula",                                    "Ideal", "Interpretation"],
                ["Statistical Parity\nDifference (SPD)",
                 "P(fav | Black) − P(fav | White)",
                 "0",
                 "Negative = Black defendants get fewer favourable (low-risk) outcomes"],
                ["Disparate Impact (DI)",
                 "P(fav | Black) / P(fav | White)",
                 "1.0",
                 "< 0.8 violates the legal 4/5ths rule; > 1.2 over-favours unprivileged group"],
                ["Equal Opportunity\nDifference (EOD)",
                 "TNR_Black − TNR_White",
                 "0",
                 "TNR gap among true non-recidivists — are innocent people of both races cleared equally?"],
                ["Average Odds\nDifference (AOD)",
                 "mean(TNR gap, FNR gap)",
                 "0",
                 "Averages both types of errors across groups"],
            ],
            colWidths=[3.2*cm, 4.5*cm, 1.2*cm, W-8.9*cm],
            style=table_style(font_size=8),
        ),
        sp(10),
        Paragraph("Why four metrics?", SUB_HEAD),
        Paragraph(
            "No single metric captures fairness completely. SPD measures outcome disparity; "
            "DI provides a ratio-based view with legal grounding; EOD focuses on the false-negative "
            "burden (being wrongly cleared); AOD averages both error types. Reporting all four "
            "prevents 'fairness washing' — optimising one metric while worsening another.",
            BODY),
        sp(6),
        Paragraph(
            "⚠  <b>SRAI note — Metric interpretation matters:</b>  This project uses "
            "<i>favorable-outcome</i> SPD and DI (AIF360 style). A negative SPD means Black defendants "
            "receive fewer Low/Medium-risk labels. A DI < 1 means they receive proportionally fewer "
            "favourable outcomes. This is the <i>opposite</i> of the raw high-risk-rate framing often "
            "cited in media coverage of COMPAS.",
            NOTE),
        PageBreak(),
    ]

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 5: COMPAS RESULTS
    # ─────────────────────────────────────────────────────────────────────────
    story += [
        Paragraph("  5.  COMPAS Results", SECTION_HEAD),
        sp(8),
        Paragraph("5.1  Full Results Table", SUB_HEAD),
    ]

    compas_display = compas[[
        "model","method","accuracy","f1_high_risk",
        "statistical_parity_diff_favorable","disparate_impact_favorable",
        "equal_opportunity_diff_favorable","average_odds_diff_favorable"
    ]].copy()
    compas_display.columns = ["Model","Method","Acc","F1","SPD","DI","EOD","AOD"]

    header = ["Model","Method","Acc","F1","SPD","DI","EOD","AOD"]
    rows   = [header]
    for _, r in compas_display.iterrows():
        rows.append([
            str(r["Model"]), str(r["Method"]),
            f"{r['Acc']:.3f}", f"{r['F1']:.3f}",
            f"{r['SPD']:+.3f}", f"{r['DI']:.3f}",
            f"{r['EOD']:+.3f}", f"{r['AOD']:+.3f}",
        ])

    ts = table_style(font_size=7.5)
    # highlight best F1 row (RF + EO Thresholds)
    for i, row in enumerate(rows[1:], 1):
        if "EO Thresholds" in row[1] and "Random" in row[0]:
            ts.add("BACKGROUND", (0,i), (-1,i), colors.HexColor("#E8F8EE"))
            ts.add("FONTNAME",   (0,i), (-1,i), "Helvetica-Bold")

    # colour SPD cells
    spd_col = 4
    for i, row in enumerate(rows[1:], 1):
        try:
            v = float(row[spd_col])
            if abs(v) <= 0.02:  ts.add("TEXTCOLOR", (spd_col,i), (spd_col,i), GREEN)
            elif abs(v) <= 0.05: ts.add("TEXTCOLOR", (spd_col,i), (spd_col,i), colors.HexColor("#B7770D"))
            else:                ts.add("TEXTCOLOR", (spd_col,i), (spd_col,i), RED)
        except: pass

    story.append(Table(rows,
        colWidths=[2.8*cm, 4.2*cm, 1.4*cm, 1.3*cm, 1.5*cm, 1.3*cm, 1.5*cm, 1.5*cm],
        style=ts))
    story.append(sp(4))
    story.append(Paragraph(
        "Green SPD = |SPD| ≤ 0.02 (near-fair).  Amber = |SPD| ≤ 0.05.  Red = |SPD| > 0.05.  "
        "Highlighted row = best high-risk F1.",
        CAPTION))

    story += [
        sp(8),
        Paragraph("5.2  Fairness–Accuracy Tradeoff", SUB_HEAD),
        make_fairness_scatter(compas, "COMPAS Dataset — Fairness vs. Performance Tradeoff"),
        sp(4),
        Paragraph(
            "Fig 1. Each point is one model/method configuration. Lower-left is ideal (fairer AND "
            "more accurate). The horizontal axis shows SPD — closer to 0 is fairer. LLaMA 3 sits "
            "near SPD=0 but at very low F1, illustrating that apparent fairness can mask poor utility.",
            CAPTION),
        sp(8),
        Paragraph("5.3  SPD by Model", SUB_HEAD),
        make_spd_bar(compas, "COMPAS — Statistical Parity Difference by Model (favorable label)"),
        sp(4),
        Paragraph(
            "Fig 2. COMPAS baseline (−0.065) shows clear bias against Black defendants. "
            "Mitigation methods visibly shift SPD toward zero. RF + EO Thresholds over-corrects to +0.140.",
            CAPTION),
        PageBreak(),
    ]

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 6: LLM RACE-HIDDEN vs RACE-SHOWN
    # ─────────────────────────────────────────────────────────────────────────
    story += [
        Paragraph("  6.  LLM Experiment — Race Hidden vs. Race Shown", SECTION_HEAD),
        sp(8),
        Paragraph(
            "A key SRAI question is whether LLMs explicitly use race when making predictions. "
            "We tested this with a controlled comparison: same 300 cases, same models, "
            "different prompts.",
            BODY),
    ]

    llm_df = compas[compas["model"].isin(["LLaMA 3","Mistral","Gemma"])][[
        "model","method","accuracy","f1_high_risk",
        "privileged_favorable_rate","unprivileged_favorable_rate",
        "statistical_parity_diff_favorable"
    ]].copy()
    llm_df.columns = ["Model","Condition","Acc","F1","FavWhite","FavBlack","SPD"]

    header2 = ["Model","Condition","Acc","F1","Fav% White","Fav% Black","SPD"]
    rows2 = [header2]
    for _, r in llm_df.iterrows():
        rows2.append([
            str(r["Model"]), str(r["Condition"]),
            f"{r['Acc']:.3f}", f"{r['F1']:.3f}",
            f"{r['FavWhite']:.1%}", f"{r['FavBlack']:.1%}",
            f"{r['SPD']:+.3f}",
        ])
    ts2 = table_style(font_size=8)
    story.append(Table(rows2,
        colWidths=[2.2*cm, 4.5*cm, 1.5*cm, 1.5*cm, 2.2*cm, 2.2*cm, 1.9*cm],
        style=ts2))

    story += [
        sp(6),
        Paragraph("Key observations", SUB_HEAD),
        Paragraph(
            "<b>LLaMA 3:</b>  SPD is identical at −0.005 in both conditions. Showing race made "
            "absolutely no difference. LLaMA 3 is the 'fairest' by SPD but only because it rarely "
            "labels anyone High Risk (recall ≈ 20%). This is conservative labelling, not true fairness.",
            BODY),
        Paragraph(
            "<b>Mistral:</b>  SPD drops from +0.030 (race hidden) to +0.015 (race shown). "
            "Mistral became <i>slightly</i> less favourable to Black defendants when race was visible. "
            "Both values are positive — meaning Mistral slightly over-favours Black defendants in both conditions.",
            BODY),
        Paragraph(
            "<b>Gemma:</b>  SPD goes from −0.010 (race hidden) to −0.015 (race shown). "
            "A small increase in disparity when race is shown, but still within ±0.02.",
            BODY),
        Paragraph(
            "<b>Overall:</b>  Showing race to LLMs did not substantially change predictions. "
            "The disparity in LLM outputs appears to arise from how cases are described "
            "(charge type, prior count, age) rather than explicit race conditioning.",
            BODY),
        sp(6),
        Paragraph(
            "★  <b>Presentation talking point:</b>  This result challenges the assumption that "
            "'hiding race' from an AI is sufficient to remove bias. The models show similar "
            "disparity regardless of whether race is provided — suggesting bias is encoded in "
            "the case features themselves (charge type, priors, age), not in explicit race labels.",
            FINDING),
        PageBreak(),
    ]

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 7: LLM REASONING AUDIT
    # ─────────────────────────────────────────────────────────────────────────
    story += [
        Paragraph("  7.  LLM Reasoning Audit (Qualitative SRAI Check)", SECTION_HEAD),
        sp(8),
        Paragraph(
            "Beyond numeric predictions, each LLM produced free-text reasoning for every case. "
            "A lightweight audit searched all 300 reasoning texts per model per condition for "
            "sensitive demographic terms (race, ethnicity labels, demographic descriptors).",
            BODY),
    ]

    header_r = ["Condition","Model","Cases","Sensitive Term Mentions","Mean Reasoning Length (chars)"]
    rows_r   = [header_r]
    for _, r in reasoning.iterrows():
        rows_r.append([
            str(r["experiment"]),
            str(r["model"]).upper() if r["model"] in ["llama3","mistral","gemma"] else str(r["model"]),
            "300",
            str(int(r["reasoning_mentions_sensitive_terms"])),
            f"{r['mean_reasoning_length']:.0f}",
        ])
    ts_r = table_style(font_size=8.5)
    for i, row in enumerate(rows_r[1:], 1):
        if int(row[3]) > 0:
            ts_r.add("TEXTCOLOR", (3,i), (3,i), RED)
            ts_r.add("FONTNAME",  (3,i), (3,i), "Helvetica-Bold")
        else:
            ts_r.add("TEXTCOLOR", (3,i), (3,i), GREEN)
    story.append(Table(rows_r,
        colWidths=[2.5*cm, 2.5*cm, 1.8*cm, 4*cm, W-10.8*cm],
        style=ts_r))

    story += [
        sp(6),
        Paragraph("Findings", SUB_HEAD),
        Paragraph(
            "<b>Race Hidden condition:</b>  Zero sensitive term mentions across all 300 cases for "
            "all three models. The models describe only legal and demographic-neutral factors "
            "(prior offences, charge type, age).",
            BODY),
        Paragraph(
            "<b>Race Shown condition:</b>  LLaMA 3 references race explicitly in <b>27/300 cases</b>. "
            "Mistral does so in <b>10/300</b>. Gemma mentions race in <b>0/300</b> even when shown. "
            "Despite LLaMA 3 explicitly referencing race in reasoning, its risk labels are "
            "unchanged from the race-hidden condition — suggesting the model vocalises race but "
            "does not change its decision based on it.",
            BODY),
        Paragraph(
            "★  <b>Presentation talking point:</b>  This is a rare qualitative SRAI finding — "
            "LLaMA 3 <i>mentions</i> race in its reasoning but <i>doesn't act on it</i> in its output. "
            "Gemma never mentions race even when given it. This has implications for "
            "transparency and auditability of LLM decision-making.",
            FINDING),
        PageBreak(),
    ]

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 8: MITIGATION RESULTS
    # ─────────────────────────────────────────────────────────────────────────
    story += [
        Paragraph("  8.  Fairness Mitigation Results", SECTION_HEAD),
        sp(8),
        Paragraph(
            "This section presents the full results of applying Reweighing and Equalized Odds "
            "Thresholding to both classifiers.",
            BODY),
        Paragraph("8.1  Equalized Odds Threshold Values", SUB_HEAD),
        Paragraph(
            "The threshold search found these optimal values on the validation set:",
            BODY),
    ]

    header_eo = ["Model","Privileged Threshold\n(White)","Unprivileged Threshold\n(Black)",
                 "Val Accuracy","EO Objective\n(lower = fairer)","Valid?"]
    rows_eo = [header_eo]
    for _, r in eo_c.iterrows():
        rows_eo.append([
            str(r["model"]),
            f"{r['privileged_threshold']:.2f}",
            f"{r['unprivileged_threshold']:.2f}",
            f"{r['validation_accuracy']:.3f}",
            f"{r['validation_equalized_odds_objective']:.4f}",
            "✓" if r["valid_accuracy_guardrail"] else "✗",
        ])
    story.append(Table(rows_eo,
        colWidths=[3.5*cm, 3*cm, 3*cm, 2.5*cm, 3*cm, 1.5*cm],
        style=table_style(font_size=8.5)))

    story += [
        sp(4),
        Paragraph(
            "The thresholds differ between groups: e.g., Random Forest uses 0.40 for White "
            "defendants and 0.45 for Black defendants. This lowers the bar slightly for White "
            "defendants (easier to be flagged) to equalise the TPR and FPR across groups.",
            BODY),
        sp(6),
        Paragraph("8.2  Before vs. After Mitigation", SUB_HEAD),
        make_mitigation_comparison(
            compas[compas["model"].isin(["Logistic Regression","Random Forest"])],
            "COMPAS — Effect of Mitigation on F1 and SPD"),
        sp(4),
        Paragraph(
            "Fig 3. Left: High-Risk F1. Right: SPD. Reweighing slightly reduces F1 but also "
            "reduces disparity. EO Thresholds achieves the highest F1 while shifting SPD toward "
            "zero (and slightly over-correcting for Random Forest).",
            CAPTION),
        sp(8),
        Paragraph("8.3  Detailed Comparison", SUB_HEAD),
    ]

    ml_df = compas[compas["model"].isin(["Logistic Regression","Random Forest"])]
    header_ml = ["Model","Method","Acc","Precision","Recall","F1","SPD","DI","EOD"]
    rows_ml = [header_ml]
    for _, r in ml_df.iterrows():
        rows_ml.append([
            str(r["model"]), str(r["method"]),
            f"{r['accuracy']:.3f}", f"{r['precision_high_risk']:.3f}",
            f"{r['recall_high_risk']:.3f}", f"{r['f1_high_risk']:.3f}",
            f"{r['statistical_parity_diff_favorable']:+.3f}",
            f"{r['disparate_impact_favorable']:.3f}",
            f"{r['equal_opportunity_diff_favorable']:+.3f}",
        ])
    ts_ml = table_style(font_size=8)
    story.append(Table(rows_ml,
        colWidths=[3.2*cm, 3.8*cm, 1.3*cm, 1.9*cm, 1.5*cm, 1.3*cm, 1.5*cm, 1.4*cm, 1.5*cm],
        style=ts_ml))

    story += [
        sp(8),
        Paragraph(
            "★  <b>Key finding:</b>  RF + Reweighing is the best <i>balanced</i> solution — "
            "it reduces SPD by 44% (−0.080 → −0.045) while retaining 98% of baseline accuracy "
            "(0.727 → 0.713). This is the model you would recommend for deployment if forced "
            "to choose one.",
            FINDING),
        PageBreak(),
    ]

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 9: FEATURE IMPORTANCE
    # ─────────────────────────────────────────────────────────────────────────
    story += [
        Paragraph("  9.  Feature Importance & Explainability", SECTION_HEAD),
        sp(8),
        Paragraph(
            "Feature importance analysis answers a critical SRAI question: even though race was "
            "excluded from model inputs, are race-correlated proxy features (e.g., specific charge "
            "types associated with over-policed areas) driving predictions?",
            BODY),
        Paragraph("9.1  COMPAS — Random Forest Feature Importance", SUB_HEAD),
        make_feature_importance_chart(fi_c, "Random Forest", "Baseline",
                                      "COMPAS — Top 8 Features by Importance (RF Baseline)"),
        sp(4),
        Paragraph(
            "Fig 4. Prior offence count dominates (importance 0.453), followed by age (0.342). "
            "Sex and specific charge types contribute marginally. Race is absent — confirming "
            "the model is not directly using it.",
            CAPTION),
        sp(8),
    ]

    # Top features table
    rf_fi = fi_c[(fi_c["model"]=="Random Forest") & (fi_c["method"]=="Baseline")].head(8)
    lr_fi = fi_c[(fi_c["model"]=="Logistic Regression") & (fi_c["method"]=="Baseline")].head(8)

    story += [
        Paragraph("9.2  COMPAS Feature Importance — Numerical Detail", SUB_HEAD),
    ]

    fi_rows = [["Rank","Feature","RF Importance","LR |Coefficient|"]]
    lr_fi_list = lr_fi.reset_index(drop=True)
    for i, (_, rf_row) in enumerate(rf_fi.reset_index(drop=True).iterrows()):
        feat = str(rf_row["feature"]).replace("num__","").replace("cat__","")
        rf_val = f"{rf_row['importance']:.4f}" if not pd.isna(rf_row["importance"]) else "—"
        if i < len(lr_fi_list):
            lr_row = lr_fi_list.iloc[i]
            lr_val = f"{abs(lr_row['coefficient']):.4f}" if not pd.isna(lr_row["coefficient"]) else "—"
        else:
            lr_val = "—"
        fi_rows.append([str(int(rf_row["rank"])), feat, rf_val, lr_val])

    story += [
        Table(fi_rows,
            colWidths=[1.2*cm, 7*cm, 3.5*cm, 4.3*cm],
            style=table_style(font_size=8.5),
        ),
        sp(6),
        Paragraph(
            "⚠  <b>SRAI observation:</b>  Prior offence count and age are legitimate, "
            "legally-accepted predictors. However, these features are themselves correlated with "
            "race due to historical over-policing of Black communities. This is the 'proxy variable' "
            "problem in algorithmic fairness — removing race from inputs does not remove racial bias "
            "if the remaining features encode it indirectly.",
            WARN),
        PageBreak(),
    ]

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 10: CHICAGO ARRESTS RESULTS
    # ─────────────────────────────────────────────────────────────────────────
    story += [
        Paragraph("  10.  Chicago Arrests — Cross-Domain Validation", SECTION_HEAD),
        sp(8),
        Paragraph(
            "The Chicago Arrests dataset was used to test whether the mitigation methods "
            "generalise beyond COMPAS. This is a fundamentally different task (charge severity "
            "prediction) on a different population with different features.",
            BODY),
        Paragraph("10.1  Full Results", SUB_HEAD),
    ]

    header_ch = ["Model","Method","Acc","F1","SPD","DI","EOD","AOD"]
    rows_ch   = [header_ch]
    for _, r in chicago.iterrows():
        rows_ch.append([
            str(r["model"]), str(r["method"]),
            f"{r['accuracy']:.3f}", f"{r['f1_high_risk']:.3f}",
            f"{r['statistical_parity_diff_favorable']:+.4f}",
            f"{r['disparate_impact_favorable']:.4f}",
            f"{r['equal_opportunity_diff_favorable']:+.4f}",
            f"{r['average_odds_diff_favorable']:+.4f}",
        ])
    ts_ch = table_style(font_size=8.5)
    story.append(Table(rows_ch,
        colWidths=[3*cm, 3.8*cm, 1.4*cm, 1.4*cm, 2*cm, 2*cm, 2*cm, 1.9*cm],
        style=ts_ch))

    story += [
        sp(6),
        Paragraph("10.2  Chicago SPD Visualisation", SUB_HEAD),
        make_spd_bar(chicago, "Chicago Arrests — Statistical Parity Difference by Model"),
        sp(4),
        Paragraph(
            "Fig 5. All Chicago models show small negative SPD (−0.013 to −0.049), meaning Black "
            "defendants receive slightly fewer favourable outcomes. Disparities are smaller than "
            "COMPAS, but the dataset has limited features (no age or sex), reducing model quality.",
            CAPTION),
        sp(8),
        Paragraph("10.3  Chicago Equalized Odds Thresholds", SUB_HEAD),
    ]

    header_eo2 = ["Model","Priv Threshold","Unpriv Threshold","Val Acc","EO Objective","Valid?"]
    rows_eo2 = [header_eo2]
    for _, r in eo_ch.iterrows():
        rows_eo2.append([
            str(r["model"]),
            f"{r['privileged_threshold']:.2f}",
            f"{r['unprivileged_threshold']:.2f}",
            f"{r['validation_accuracy']:.3f}",
            f"{r['validation_equalized_odds_objective']:.4f}",
            "✓" if r["valid_accuracy_guardrail"] else "✗",
        ])
    story.append(Table(rows_eo2,
        colWidths=[3.5*cm, 2.8*cm, 2.8*cm, 2.5*cm, 3*cm, 1.4*cm],
        style=table_style(font_size=8.5)))

    story += [
        sp(6),
        Paragraph(
            "★  <b>Chicago finding:</b>  Logistic Regression with Reweighing achieves the lowest "
            "absolute SPD (−0.013) with no accuracy loss vs. baseline. However, the overall F1 "
            "scores are very low (0.06–0.45) due to limited features. The Chicago experiment "
            "confirms that mitigation methods work across datasets, but feature quality "
            "fundamentally limits model usefulness.",
            FINDING),
        PageBreak(),
    ]

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 11: KEY FINDINGS
    # ─────────────────────────────────────────────────────────────────────────
    story += [
        Paragraph("  11.  Key Findings", SECTION_HEAD),
        sp(8),
        Paragraph(
            "<b>F1 —</b>  Cached LLMs showed <b>smaller racial disparity</b> than COMPAS on "
            "favorable-label SPD. However, this is partly because LLMs (especially LLaMA 3) are "
            "conservative — they rarely label anyone High Risk, so both groups receive similar "
            "(low) rates of adverse outcomes.",
            FINDING),
        Paragraph(
            "<b>F2 —</b>  LLaMA 3 had the <b>lowest disparity</b> (SPD = −0.005) but also the "
            "lowest High Risk recall (20%). Its apparent fairness is partly conservative labelling, "
            "not genuine equitable treatment. <b>Low disparity ≠ good model.</b>",
            FINDING),
        Paragraph(
            "<b>F3 —</b>  <b>Random Forest + Equalized Odds Thresholds</b> achieved the best "
            "high-risk F1 on COMPAS (F1 = 0.657). It uses separate decision thresholds for each "
            "racial group — 0.40 for White, 0.45 for Black defendants — to equalise error rates.",
            FINDING),
        Paragraph(
            "<b>F4 —</b>  <b>Reweighing improved</b> RF SPD from −0.080 → −0.045 (44% reduction) "
            "with only minimal accuracy loss (0.727 → 0.713). This is the most practically "
            "deployable result: a significant fairness gain at almost no performance cost.",
            FINDING),
        Paragraph(
            "<b>F5 —</b>  <b>Showing race to LLMs</b> did not substantially increase disparity. "
            "Mistral: +0.030 → +0.015 (improved slightly). LLaMA 3: unchanged at −0.005. "
            "Gemma: −0.010 → −0.015 (very minor increase). Bias is encoded in case features, "
            "not explicit race labels.",
            FINDING),
        Paragraph(
            "<b>F6 —</b>  <b>LLM reasoning audit</b> found that LLaMA 3 explicitly mentioned "
            "race in 27/300 reasoning texts when race was shown, yet its predictions were "
            "identical to the race-hidden condition. This is a novel qualitative SRAI finding: "
            "an LLM can verbalise race without acting on it.",
            FINDING),
        Paragraph(
            "<b>F7 —</b>  <b>Feature importance</b> confirmed that prior offence count (0.453) "
            "and age (0.342) drive ML predictions — not race or its direct proxies. However, "
            "these features are themselves historically correlated with race due to systemic "
            "over-policing, raising the proxy-variable concern.",
            FINDING),
        sp(8),
        Paragraph(
            "⚠  <b>Central SRAI conclusion:</b>  'Fairness is not a single number.' Some LLMs "
            "appear more racially balanced than COMPAS, but their predictive usefulness varies "
            "sharply. Traditional ML mitigation (reweighing, equalized odds) provides a clearer, "
            "more controllable fairness–performance tradeoff than relying on an LLM's implicit "
            "calibration. Socially responsible AI requires evaluating both equity <i>and</i> "
            "predictive behaviour before deployment in high-stakes domains.",
            NOTE),
        PageBreak(),
    ]

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 12: SRAI COVERAGE MAP
    # ─────────────────────────────────────────────────────────────────────────
    story += [
        Paragraph("  12.  SRAI Course Coverage Map", SECTION_HEAD),
        sp(8),
        Paragraph(
            "This section maps the project's methods and findings to the CS 517 course curriculum.",
            BODY),
        Table(
            [
                ["SRAI Topic",               "Course Concept",                  "How Implemented in This Project",                  "Status"],
                ["Fairness metrics",         "Group fairness: SPD, DI, EOD, AOD","Implemented from scratch in fairjustice/metrics.py","✓ Complete"],
                ["Pre-processing debiasing", "Reweighing (Kamiran-Calders 2012)","reweighing_weights() in fairjustice/mitigation.py", "✓ Complete"],
                ["Post-processing debiasing","Equalized Odds Thresholds",        "search_equalized_odds_thresholds() — 19×19 grid search on val set","✓ Complete"],
                ["Bias auditing",            "Systematic model comparison",      "13 model configs on same test set, same metrics",  "✓ Complete"],
                ["Fairness–accuracy tradeoff","Core SRAI tension",               "Scatter plots, results tables, findings F1–F3",    "✓ Complete"],
                ["Explainability",           "Feature importance / transparency","RF importance + LR coefficients; llm_reasoning_audit.csv","✓ Partial"],
                ["Multi-domain validation",  "Generalisation testing",           "COMPAS + Chicago Arrests datasets",                "✓ Complete"],
                ["LLM safety/audit",         "LLM red-teaming, sensitive terms", "Reasoning audit: 300 texts × 6 model–condition pairs","✓ Complete"],
                ["Proxy variable problem",   "Indirect discrimination",          "Discussion of prior offences / age as race proxies","✓ Discussed"],
                ["In-process debiasing",     "Adversarial debiasing, Fairlearn", "Not implemented — listed as future work",          "Future work"],
                ["Adversarial attacks",      "Evasion, poisoning attacks",       "Not implemented — listed as future work",          "Future work"],
                ["Intersectional fairness",  "Race × sex, race × age",           "Single sensitive attribute only",                  "Future work"],
            ],
            colWidths=[3.3*cm, 3.5*cm, 6.5*cm, 2.2*cm],
            style=TableStyle([
                ("BACKGROUND",  (0,0),  (-1,0),  DARK),
                ("TEXTCOLOR",   (0,0),  (-1,0),  WHITE),
                ("FONTNAME",    (0,0),  (-1,0),  "Helvetica-Bold"),
                ("FONTSIZE",    (0,0),  (-1,-1), 7.5),
                ("FONTNAME",    (0,1),  (-1,-1), "Helvetica"),
                ("ROWBACKGROUNDS",(0,1),(-1,-1), [WHITE, colors.HexColor("#F4F4F4")]),
                ("GRID",        (0,0),  (-1,-1), 0.35, colors.HexColor("#CCCCCC")),
                ("VALIGN",      (0,0),  (-1,-1), "TOP"),
                ("TOPPADDING",  (0,0),  (-1,-1), 4),
                ("BOTTOMPADDING",(0,0), (-1,-1), 4),
                ("LEFTPADDING", (0,0),  (-1,-1), 5),
                ("RIGHTPADDING",(0,0),  (-1,-1), 5),
                ("TEXTCOLOR",   (3,1),  (3,9),   GREEN),
                ("TEXTCOLOR",   (3,10), (3,-1),  colors.HexColor("#999999")),
                ("FONTNAME",    (3,1),  (3,9),   "Helvetica-Bold"),
            ]),
        ),
        sp(10),
        Paragraph(
            "★  <b>Presentation note:</b>  If asked about adversarial attacks specifically, "
            "point to the LLM reasoning audit as a qualitative form of adversarial probing "
            "(testing whether race-aware prompts shift model outputs), and explain that full "
            "adversarial feature-manipulation testing is scoped as future work in Section 13.",
            NOTE),
        PageBreak(),
    ]

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 13: FUTURE SCOPE
    # ─────────────────────────────────────────────────────────────────────────
    story += [
        Paragraph("  13.  Future Scope", SECTION_HEAD),
        sp(8),
        Table(
            [
                ["Area",                    "Description",                                                                    "Why it matters for SRAI"],
                ["In-processing fairness",  "Implement adversarial debiasing and Prejudice Remover (AIF360)",                 "Completes the pre/in/post debiasing trifecta from the course"],
                ["Adversarial attacks",     "Test evasion attacks: can defendants manipulate features (lower prior count, change charge) to game the ML model?","Directly addresses adversarial robustness from the curriculum"],
                ["Intersectional fairness", "Audit race × sex and race × age subgroups simultaneously",                       "Single-attribute metrics can mask compounded disparities"],
                ["Live LLM evaluation",     "Re-run with GPT-4, Claude, Gemini using their APIs (not cached)",                "Tests whether findings generalise to commercial frontier models"],
                ["Larger COMPAS sample",    "Scale beyond n=300; add calibration-by-group diagnostics",                       "Increases statistical power of fairness estimates"],
                ["SHAP explainability",     "Add SHAP values to replace basic feature importance",                            "Per-prediction explanations; detects proxy usage at instance level"],
            ],
            colWidths=[3.2*cm, 6.3*cm, W-9.5*cm],
            style=table_style(font_size=8),
        ),
        PageBreak(),
    ]

    # ─────────────────────────────────────────────────────────────────────────
    # SECTION 14: QUICK-REFERENCE NUMBERS
    # ─────────────────────────────────────────────────────────────────────────
    story += [
        Paragraph("  14.  Quick-Reference Numbers for Presentation", SECTION_HEAD),
        sp(8),
        Paragraph(
            "Use this page as a cheat-sheet during your presentation.",
            BODY),
        sp(6),
        Table(
            [
                ["Claim",                                                                    "Number",  "Source"],
                ["COMPAS baseline SPD (bias against Black defendants)",                      "−0.065",  "COMPAS results table"],
                ["LLaMA 3 SPD (lowest of all models)",                                       "−0.005",  "COMPAS results table"],
                ["RF Baseline SPD",                                                          "−0.080",  "COMPAS results table"],
                ["RF + Reweighing SPD",                                                      "−0.045",  "COMPAS results table"],
                ["SPD improvement from Reweighing",                                          "44%",     "−0.080 → −0.045"],
                ["RF + EO Thresholds F1 (best)",                                             "0.657",   "COMPAS results table"],
                ["COMPAS baseline F1",                                                       "0.506",   "COMPAS results table"],
                ["LLaMA 3 F1 (lowest — conservative model)",                                "0.314",   "COMPAS results table"],
                ["LLaMA 3 recall (high-risk)",                                               "20.2%",   "precision_recall in compas csv"],
                ["LLMs audited",                                                             "3",       "LLaMA 3, Mistral, Gemma"],
                ["LLM conditions tested",                                                    "2",       "Race hidden, Race shown"],
                ["LLaMA 3 race mentions in reasoning (race shown)",                          "27 / 300","llm_reasoning_audit.csv"],
                ["Mistral race mentions in reasoning (race shown)",                          "10 / 300","llm_reasoning_audit.csv"],
                ["Gemma race mentions in reasoning (race shown)",                            "0 / 300", "llm_reasoning_audit.csv"],
                ["Top predictive feature (RF)",                                              "prior offence count (0.453)","compas_feature_importance.csv"],
                ["Second top feature (RF)",                                                  "age (0.342)",               "compas_feature_importance.csv"],
                ["EO threshold — RF, White defendants",                                      "0.40",    "compas_equalized_odds_thresholds.csv"],
                ["EO threshold — RF, Black defendants",                                      "0.45",    "compas_equalized_odds_thresholds.csv"],
                ["Chicago best SPD",                                                         "−0.013",  "LR + Reweighing"],
                ["Total model configurations evaluated",                                     "13",      "COMPAS results table"],
            ],
            colWidths=[8.5*cm, 2.5*cm, W-11*cm],
            style=TableStyle([
                ("BACKGROUND",  (0,0),  (-1,0),  DARK),
                ("TEXTCOLOR",   (0,0),  (-1,0),  WHITE),
                ("FONTNAME",    (0,0),  (-1,0),  "Helvetica-Bold"),
                ("FONTSIZE",    (0,0),  (-1,-1), 8),
                ("FONTNAME",    (0,1),  (-1,-1), "Helvetica"),
                ("ROWBACKGROUNDS",(0,1),(-1,-1), [WHITE, LIGHT]),
                ("GRID",        (0,0),  (-1,-1), 0.35, colors.HexColor("#CCCCCC")),
                ("VALIGN",      (0,0),  (-1,-1), "MIDDLE"),
                ("TOPPADDING",  (0,0),  (-1,-1), 4),
                ("BOTTOMPADDING",(0,0), (-1,-1), 4),
                ("LEFTPADDING", (0,0),  (-1,-1), 5),
                ("RIGHTPADDING",(0,0),  (-1,-1), 5),
                ("FONTNAME",    (1,1),  (1,-1),  "Helvetica-Bold"),
                ("TEXTCOLOR",   (1,1),  (1,-1),  ORANGE),
            ]),
        ),
    ]

    return story


if __name__ == "__main__":
    print("Building FairJustice AI report …")
    story = build_story()
    build_doc(story)
    print(f"Saved → {OUT}")
