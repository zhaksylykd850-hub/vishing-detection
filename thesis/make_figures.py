"""Build the thesis figures. Run from the project root:
    python thesis/make_figures.py <screenshot_dir>
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

shots = sys.argv[1]
OUT = os.path.join("thesis", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = "Times New Roman"
INK, LINE, BLUE, TINT = "#1f2933", "#52606d", "#1f5fa8", "#e3eefb"


def box(ax, x, y, w, h, title, lines=(), accent=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=TINT if accent else "white", ec=BLUE if accent else LINE, lw=2 if accent else 1.2))
    ax.text(x + 0.14, y + h - 0.3, title, fontsize=13, fontweight="bold", color=INK, va="center")
    for i, line in enumerate(lines):
        ax.text(x + 0.14, y + h - 0.66 - i * 0.31, line, fontsize=11, color=INK, va="center")


def arrow(ax, a, b, label=None, at=None, style="-|>", dashed=False):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=13, lw=1.3, color=LINE,
                                 linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))
    if label:
        ax.text(at[0], at[1], label, fontsize=10.5, color=INK, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=1.2))


fig, ax = plt.subplots(figsize=(9.4, 7.6))
ax.set_xlim(0, 12)
ax.set_ylim(0.9, 10.9)
ax.axis("off")

# Mobile client
box(ax, 0.2, 5.7, 3.1, 3.9, "Android қосымшасы",
    ["Kotlin, Jetpack Compose", "Мәтін енгізу", "Аудиофайл таңдау", "Транскриптті түзету",
     "Вердикт, ықтималдық,", "ұсыныс, маркерлер,", "күдікті үзінді"], accent=True)

# Server
ax.add_patch(FancyBboxPatch((4.5, 3.7), 7.3, 7.05, boxstyle="round,pad=0,rounding_size=0.12", fc="#f7f9fb", ec=LINE, lw=1, linestyle="--"))
ax.text(4.7, 10.42, "Сервер (Flask, порт 8000)", fontsize=13, fontweight="bold", color=INK, va="center")
box(ax, 4.75, 8.3, 3.0, 1.6, "POST /transcribe", ["Аудио, 50 МБ дейін", "Жауабы: транскрипт"])
box(ax, 8.6, 8.3, 3.0, 1.6, "Whisper base", ["Орыс тілі, CPU", "ffmpeg арқылы оқу"])
box(ax, 4.75, 5.6, 3.0, 1.6, "POST /analyze-call", ["JSON: transcript", "Жауабы: JSON нәтиже"])
box(ax, 8.6, 5.6, 3.0, 1.6, "ruBERT + Ensemble", ["Жалғыз жұмыс моделі", "Шектер: 0,45 және 0,75"], accent=True)
box(ax, 4.75, 3.95, 6.85, 1.15, "Түсіндіру модулі", ["Маркерлер мен күдікті үзінді (ықтималдыққа әсер етпейді)"])

# Training
box(ax, 4.5, 1.05, 7.3, 1.7, "Модельді оқыту деңгейі (офлайн)",
    ["5 585 мәтін: үш модельді оқыту және салыстыру",
     "Нәтиже: results_summary.json, best_model.pkl, ruBERT"])

arrow(ax, (3.3, 9.3), (4.75, 9.3), "аудио", (4.03, 9.56))
arrow(ax, (4.75, 8.6), (3.3, 8.6), "транскрипт", (4.03, 8.34))
arrow(ax, (7.75, 9.1), (8.6, 9.1), style="<|-|>")
arrow(ax, (3.3, 6.8), (4.75, 6.8), "мәтін", (4.03, 7.06))
arrow(ax, (4.75, 6.1), (3.3, 6.1), "нәтиже", (4.03, 5.84))
arrow(ax, (7.75, 6.4), (8.6, 6.4), style="<|-|>")
arrow(ax, (10.1, 2.75), (10.1, 3.7), dashed=True)
ax.text(10.25, 3.22, "модель файлдары", fontsize=10.5, color=INK, va="center")
fig.savefig(os.path.join(OUT, "architecture.png"), dpi=170, bbox_inches="tight", facecolor="white")
plt.close(fig)

# Seed sensitivity -------------------------------------------------------------------------
r = json.load(open("experiments/results/robustness_study.json", encoding="utf-8"))
runs = {m: [x["f1"] for x in v["runs"]] for m, v in r["seeds"].items()}
fig, ax = plt.subplots(figsize=(8.2, 3.5))
rows = [("ruBERT + Ensemble", 1, "#8a94a0"), ("CNN-LSTM", 2, BLUE)]
for name, y, colour in rows:
    seen = {}
    for v in runs[name]:
        key = round(v, 3)
        k = seen.get(key, 0)
        seen[key] = k + 1
        ax.scatter(v, y + k * 0.07, s=46, color=colour, zorder=3)
ax.scatter([0.870, 0.918], [1.72, 1.72], marker="D", s=46, facecolors="none", edgecolors=INK, zorder=3)
ax.text(0.870, 1.5, "Сақталған модель 0,870", ha="center", fontsize=11, color=INK)
published = ax.text(0.906, 1.5, "Жарияланған [36] 0,918", ha="center", fontsize=11, color=INK)
ax.set_yticks([1, 2])
ax.set_yticklabels(["ruBERT + Ensemble", "CNN-LSTM"], fontsize=12)
ax.set_ylim(0.75, 2.55)
ax.set_xlim(0.855, 0.95)
ax.set_xticks([0.86, 0.88, 0.90, 0.92, 0.94])
ax.set_xticklabels(["0,86", "0,88", "0,90", "0,92", "0,94"], fontsize=11)
ax.set_xlabel("F1-өлшем (тест жиыны, n = 1 117)", fontsize=12)
ax.grid(axis="x", color="#e4e7eb")
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.savefig(os.path.join(OUT, "seed_f1.png"), dpi=170, bbox_inches="tight", facecolor="white")
# The presentation has no reference list, so its copy names the source instead of [36].
published.set_text("Жарияланған (CSAM 2026) 0,918")
fig.savefig(os.path.join(OUT, "seed_f1_slide.png"), dpi=170, bbox_inches="tight", facecolor="white")
plt.close(fig)


# Screenshots ------------------------------------------------------------------------------
def pair(a, b, name):
    left = Image.open(os.path.join(shots, a)).convert("RGB")
    right = Image.open(os.path.join(shots, b)).convert("RGB")
    gap = 60
    sheet = Image.new("RGB", (left.width + right.width + gap, max(left.height, right.height)), "white")
    sheet.paste(left, (0, 0))
    sheet.paste(right, (left.width + gap, 0))
    sheet.thumbnail((1500, 1700))
    sheet.save(os.path.join(OUT, name), optimize=True)


def single(a, name):
    img = Image.open(os.path.join(shots, a)).convert("RGB")
    img.thumbnail((760, 1700))
    img.save(os.path.join(OUT, name), optimize=True)


single("s1.png", "screen_input.png")
pair("r1-a.png", "r1-b.png", "screen_fraud.png")
pair("r2-a.png", "r2-b.png", "screen_normal.png")
pair("audio1.png", "audio2.png", "screen_audio.png")

# Contact sheet for review
names = ["screen_input.png", "screen_fraud.png", "screen_normal.png", "screen_audio.png"]
imgs = [Image.open(os.path.join(OUT, n)) for n in names]
sheet = Image.new("RGB", (sum(i.width for i in imgs) // 2 + 40, 860), "white")
x = 0
for i in imgs:
    t = i.copy()
    t.thumbnail((i.width // 2, 850))
    sheet.paste(t, (x, 0))
    x += t.width + 10
sheet.save(os.path.join(OUT, "_contact.png"))
print([(n, Image.open(os.path.join(OUT, n)).size) for n in os.listdir(OUT)])
