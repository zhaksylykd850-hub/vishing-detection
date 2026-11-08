"""Figures for the Vestnik ToU article. Run from the project root:
    python paper_vestnik/make_figures.py [scheme|screens|results|all]
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image, ImageDraw, ImageFont

OUT = os.path.join("paper_vestnik", "figures")
plt.rcParams["font.family"] = "Times New Roman"
INK, LINE, BLUE, TINT, GREY = "#1f2933", "#52606d", "#1f5fa8", "#e3eefb", "#8a94a0"
DPI = 300
what = sys.argv[1] if len(sys.argv) > 1 else "all"


def box(ax, x, y, w, h, title, lines=(), accent=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                fc=TINT if accent else "white", ec=BLUE if accent else LINE, lw=1.8 if accent else 1.1))
    ax.text(x + w / 2, y + h - 0.32, title, fontsize=12, fontweight="bold", color=INK, ha="center", va="center")
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.7 - i * 0.32, line, fontsize=10.5, color=INK, ha="center", va="center")


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, lw=1.2, color=LINE, shrinkA=0, shrinkB=0))


def scheme():
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.set_xlim(0, 15.4)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    w, h, y = 2.6, 2.3, 1.6
    xs = [0.1, 3.3, 6.5, 9.7, 12.7]
    box(ax, xs[0], y, w, h, "Текст", ["200 текстов корпуса", "(100 + 100)", "32 текста", "контрольного набора"])
    box(ax, xs[1], y, w, h, "Синтез речи", ["Windows OneCore", "голос Irina (жен.)", "голос Pavel (муж.)"])
    box(ax, xs[2], y, w, h, "Канал и шум", ["clean", "phone: 300–3400 Гц,", "8 кГц, μ-закон", "+ babble 10 / 0 дБ"], accent=True)
    box(ax, xs[3], y, 2.4, h, "Whisper", ["tiny / base / small", "язык ru, CPU"])
    box(ax, xs[4], y, w, h, "Классификатор", ["ruBERT + ансамбль", "P(fraud)", "порог 0,5 или", "подобранный"], accent=True)
    for a, b in zip(xs[:-1], xs[1:]):
        right = a + (2.4 if a == xs[3] else w)
        arrow(ax, (right, y + h / 2), (b, y + h / 2))
    ax.text(7.7, 0.75, "Метрики: WER по исходному тексту; полнота, ложные тревоги, F1, ROC-AUC по меткам текста",
            fontsize=11, color=INK, ha="center")
    ax.text(7.7, 0.25, "Перенос порога: подбор на транскриптах одного голоса, проверка на другом",
            fontsize=11, color=INK, ha="center")
    fig.savefig(os.path.join(OUT, "fig1_scheme.png"), dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def screens():
    names = [("a1_transcript.png", "а"), ("a3_result_mid.png", "б"), ("b1_legit.png", "в")]
    ims = [Image.open(os.path.join(OUT, n)).convert("RGB") for n, _ in names]
    gap, lab = 40, 110
    W = sum(i.width for i in ims) + gap * (len(ims) - 1)
    H = max(i.height for i in ims) + lab
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("times.ttf", 70)
    except OSError:
        font = ImageFont.load_default()
    x = 0
    for im, (_, letter) in zip(ims, names):
        canvas.paste(im, (x, 0))
        draw.rectangle([x, 0, x + im.width - 1, im.height - 1], outline="#9aa5b1", width=3)
        draw.text((x + im.width // 2, im.height + lab // 2), letter + ")", fill="black", font=font, anchor="mm")
        x += im.width + gap
    scale = 2200 / W
    canvas = canvas.resize((int(W * scale), int(H * scale)), Image.LANCZOS)
    canvas.save(os.path.join(OUT, "fig2_screens.png"), dpi=(DPI, DPI))


from matplotlib.ticker import FuncFormatter

COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
COND = ["clean", "phone", "phone_b10", "phone_b0"]
COND_RU = ["чистый", "телефон", "телефон\n+ шум 10 дБ", "телефон\n+ шум 0 дБ"]


def results():
    r = json.load(open(os.path.join("experiments", "results", "channel_study.json"), encoding="utf-8"))
    c = r["conditions"]
    # Fig 3: WER and recall by condition, two voices
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(COND))
    for k, (voice, col, lab) in enumerate((("irina", BLUE, "Irina"), ("pavel", GREY, "Pavel"))):
        wer = [c[f"base|{voice}|{cd}"]["wer_mean"] * 100 for cd in COND]
        rec = [c[f"base|{voice}|{cd}"]["subsets"]["corpus_test"]["recall"] for cd in COND]
        for ax, vals, fmt in ((axes[0], wer, "{:.1f}"), (axes[1], rec, "{:.2f}")):
            bars = ax.bar(x + (k - 0.5) * 0.36, vals, 0.36, color=col, label=lab)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v).replace(".", ","),
                        ha="center", va="bottom", fontsize=9)
    text_rec = r["text"]["corpus_test"]["recall"]
    axes[1].axhline(text_rec, color=INK, ls="--", lw=1)
    axes[1].text(3.55, text_rec + 0.01, "исходный текст", fontsize=9, ha="right", va="bottom")
    axes[0].set_ylabel("WER, %")
    axes[1].set_ylabel("Полнота (recall), порог 0,5")
    axes[1].set_ylim(0, 1.05)
    axes[1].yaxis.set_major_formatter(COMMA)
    for ax, t in zip(axes, ("а) Ошибка распознавания", "б) Полнота обнаружения")):
        ax.set_xticks(x)
        ax.set_xticklabels(COND_RU, fontsize=10)
        ax.set_title(t, fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_channel.png"), dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Fig 4: score distributions (fraud vs normal) on clean text and on the noisiest condition
    import pandas as pd
    p = pd.read_csv(os.path.join("experiments", "results", "channel_predictions.csv"), dtype={"id": str})
    p = p[(p["asr_model"] == "base") & (p["subset"] == "corpus_test")]
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.9), sharey=True)
    bins = np.linspace(0, 1, 21)
    for ax, cd, t in zip(axes, COND, COND_RU):
        g = p[p["condition"] == cd]
        ax.hist(g[g["label"] == "normal"]["p"], bins, color=GREY, alpha=0.75, label="normal")
        ax.hist(g[g["label"] == "fraud"]["p"], bins, color=BLUE, alpha=0.75, label="fraud")
        ax.axvline(0.5, color=INK, ls="--", lw=1)
        ax.set_title(t.replace("\n", " "), fontsize=10.5)
        ax.set_xlabel("P(fraud)", fontsize=10)
        ax.xaxis.set_major_formatter(COMMA)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Число записей (2 голоса)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_scores.png"), dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if what in ("scheme", "all"):
    scheme()
if what in ("screens", "all"):
    screens()
if what in ("results", "all"):
    results()
print("ok")
