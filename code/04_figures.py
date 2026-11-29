import json, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "font.size": 10})
os.makedirs("fig", exist_ok=True)
R = json.load(open("results_main.json")); S = json.load(open("results_dataset_stats.json"))
NAMES = {"twitter": "Twitter hate speech", "wikipedia": "Wikipedia personal attacks"}

# ---- Fig 4.1 architecture ----
fig, ax = plt.subplots(figsize=(3.6, 2.5)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 70)
boxes = [(1, 40, "Twitter and\nWikipedia\ndatasets"), (35, 40, "Pre-processing\n(clean, tokenize,\nstop words, stem)"), (69, 40, "Feature extraction\n(BoW, TF-IDF,\nWord2Vec)"),
         (18, 4, "Classifiers\n(SVM, RF, MLP,\nDT, NB)"), (52, 4, "Prediction and\nperformance\nanalysis")]
for x, y, t in boxes:
    ax.add_patch(FancyBboxPatch((x, y), 29, 24, boxstyle="round,pad=0.5", fc="white", ec="black", lw=1))
    ax.text(x + 14.5, y + 12, t, ha="center", va="center", fontsize=7.5)
for (x1, y1, x2, y2) in [(31, 52, 34.2, 52), (65, 52, 68.2, 52), (83.5, 39, 33, 29.5), (48, 16, 51.2, 16)]:
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, color="black"))
fig.savefig("fig/fig41_architecture.png", dpi=220, bbox_inches="tight"); plt.close(fig)

# ---- confusion matrices ----
def cm_fig(ds, key, out):
    cm = np.array(R[ds][key]["cm"]); fig, ax = plt.subplots(figsize=(3.4, 2.9))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=11, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["No attack", "Attack"]); ax.set_yticks([0, 1], ["No attack", "Attack"], rotation=90, va="center")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); fig.tight_layout(); fig.savefig(out, dpi=220); plt.close(fig)
cm_fig("twitter", "TF-IDF|SVM", "fig/fig51_cm_twitter.png")
cm_fig("wikipedia", "TF-IDF|SVM", "fig/fig52_cm_wikipedia.png")

# ---- class distribution pies ----
def pie(pos, tot, title, out):
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    w_, t_, at_ = ax.pie([tot - pos, pos], labels=["No attack", "Attack"], colors=["#3b6fd4", "#d9462c"], startangle=90, counterclock=False,
           autopct=lambda p: f"{p:.1f}%", textprops={"fontsize": 9, "color": "black"}, pctdistance=0.62)
    for a_ in at_: a_.set_color("white")
    ax.set_title(title, fontsize=10); fig.tight_layout(); fig.savefig(out, dpi=220); plt.close(fig)
pie(S["wiki_dedup"]["final_pos"], S["wiki_dedup"]["final"], "Wikipedia personal attacks", "fig/fig53_pie_wikipedia.png")
pie(S["twitter_dedup"]["final_pos"], S["twitter_dedup"]["final"], "Hate speech on Twitter", "fig/fig54_pie_twitter.png")

# ---- F1 comparison ----
fig, axs = plt.subplots(2, 1, figsize=(3.5, 4.6), sharex=True)
models = ["DNN", "SVM", "RF", "DT", "NB"]; feats = ["BoW", "TF-IDF", "Word2Vec"]; cols = ["#8da0cb", "#3b6fd4", "#fc8d62"]
for ax, ds in zip(axs, ["twitter", "wikipedia"]):
    for i, f in enumerate(feats):
        v = [R[ds][f"{f}|{m}"]["f1"] * 100 for m in models]
        ax.bar(np.arange(5) + (i - 1) * 0.27, v, 0.27, label=f, color=cols[i])
    ax.set_xticks(range(5), ["MLP" if m == "DNN" else m for m in models]); ax.set_title(NAMES[ds], fontsize=10); ax.set_ylim(0, 85); ax.grid(axis="y", alpha=.3)
    ax.set_ylabel("F1 of attack class (%)", fontsize=9)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, fontsize=9, ncol=3, loc="lower center", frameon=False)
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig("fig/fig55_f1_comparison.png", dpi=220); plt.close(fig)
print(os.listdir("fig"))
