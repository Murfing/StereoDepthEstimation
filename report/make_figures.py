"""Generate the report's charts (vector PDF) from our measured numbers.

    python report/make_figures.py      -> report/figures/{pipeline,tradeoff,per_scene}.pdf

Numbers: docs/my_notes.md (run 1, Protocol A; KITTI-15 test 160 images; Middlebury trainingH 15 scenes, non-occluded)
and inference/outputs/classical_baseline/*/summary.json.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, GREY, INK = "#2F6DB5", "#C8641A", "#6B7686", "#15202E"
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# (KITTI-15 test D1-all %, Middlebury BP-2 %)
RES = {"BM": (23.1891, 29.0340), "SGBM": (18.0544, 23.5551), "Zero-shot": (2.8561, 1.0987), "E0": (1.8623, 2.4225),
       "E1": (1.4979, 2.1074), "E2": (1.6191, 2.2676), "E3a": (1.5747, 2.1765), "E3b": (1.5752, 2.3446)}


def tradeoff():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for name, (x, y) in RES.items():
        c = GREY if name in ("BM", "SGBM") else BLUE if name == "Zero-shot" else ORANGE
        a.scatter(x, y, s=40, color=c, zorder=3, edgecolor="white", linewidth=0.8)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlim(1, 40); a.set_ylim(0.8, 45)
    a.annotate("BM", RES["BM"], xytext=(-28, 4), textcoords="offset points")
    a.annotate("SGBM", RES["SGBM"], xytext=(-40, -4), textcoords="offset points")
    a.annotate("Zero-shot", RES["Zero-shot"], xytext=(6, -4), textcoords="offset points")
    a.annotate("fine-tuned\n(E0, E1–E3b)", (1.6, 2.25), xytext=(4, 10), textcoords="offset points")
    a.set_xlabel("KITTI-15 D1-all (%)"); a.set_ylabel("Middlebury BP-2 (%)")
    a.set_title("(a) All methods, log scale", fontsize=10)
    offs = {"Zero-shot": (-52, 6), "E0": (6, -2), "E1": (-16, -12), "E2": (6, 2), "E3a": (6, -8), "E3b": (-20, 6)}
    for name, (x, y) in RES.items():
        if name in ("BM", "SGBM"):
            continue
        c = BLUE if name == "Zero-shot" else ORANGE
        b.scatter(x, y, s=40, color=c, zorder=3, edgecolor="white", linewidth=0.8)
        b.annotate(name, (x, y), xytext=offs[name], textcoords="offset points", fontsize=9)
    b.set_xlim(1.4, 3.0); b.set_ylim(0.9, 2.6)
    b.set_xlabel("KITTI-15 D1-all (%)"); b.set_ylabel("Middlebury BP-2 (%)")
    b.set_title("(b) Learned models, linear scale", fontsize=10)
    for ax in (a, b):
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.text(0.02, 0.03, "lower-left = better", transform=ax.transAxes, color=GREY, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "tradeoff.pdf")
    plt.close(fig)


def per_scene():
    # Middlebury BP-2 per scene (%), zero-shot vs E1 (run 1)
    zs = {"ArtL": 1.13, "PianoL": 0.56, "Piano": 0.51, "Shelves": 0.64, "Adirondack": 0.28, "Pipes": 1.56, "Recycle": 0.51,
          "PlaytableP": 0.98, "Playtable": 0.96, "Motorcycle": 1.41, "MotorcycleE": 1.44, "Jadeplant": 3.70,
          "Vintage": 0.50, "Teddy": 1.31, "Playroom": 1.73}
    e1 = {"ArtL": 4.01, "PianoL": 1.95, "Piano": 1.71, "Shelves": 1.84, "Adirondack": 0.71, "Pipes": 3.94, "Recycle": 1.20,
          "PlaytableP": 1.80, "Playtable": 1.74, "Motorcycle": 2.55, "MotorcycleE": 2.36, "Jadeplant": 5.96,
          "Vintage": 0.71, "Teddy": 1.50, "Playroom": 1.60}
    names = list(zs)
    fig, ax = plt.subplots(figsize=(9.5, 3.2))
    xs = range(len(names))
    ax.bar([i - 0.2 for i in xs], [zs[n] for n in names], 0.4, color=BLUE, label="Zero-shot")
    ax.bar([i + 0.2 for i in xs], [e1[n] for n in names], 0.4, color=ORANGE, label="E1 (fine-tuned on KITTI)")
    for i, n in enumerate(names):
        ax.text(i + 0.2, e1[n] + 0.08, f"×{e1[n] / zs[n]:.1f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(list(xs)); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Middlebury BP-2 (%)"); ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(OUT / "per_scene.pdf")
    plt.close(fig)


def pipeline():
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    facecolor=color + "22", edgecolor=color, linewidth=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.2, color=INK)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, color=GREY, linewidth=1))

    box(1, 25, 17, 11, "Data\nMiddlebury v3 (H)\nKITTI 2012 / 2015", GREY)
    box(1, 5, 17, 11, "Released checkpoint\nFoundationStereo\nViT-L (23-51-11)", BLUE)
    box(25, 25, 19, 11, "Protocol A / B splits\n(rng 2025)\n194 train · 40 val · 160 test", GREY)
    box(25, 5, 19, 11, "Zero-shot evaluation\n32 GRU iters, pad /32\nMiddlebury + KITTI", BLUE)
    box(51, 25, 21, 11, "Fine-tuning on KITTI 2012\nE0 full · E1 BN locked\nE2 GRU only · E3a/b LoRA", ORANGE)
    box(51, 5, 21, 11, "Classical baselines\nOpenCV BM / SGBM\nsame splits + metrics", GREY)
    box(79, 15, 20, 11, "Evaluation\nKITTI-15 test: EPE, D1\nMiddlebury: EPE, BP-2", INK)
    arrow(18.8, 30.5, 24.2, 30.5); arrow(18.8, 10.5, 24.2, 10.5); arrow(44.8, 30.5, 50.2, 30.5)
    arrow(44.8, 10.5, 50.2, 30.0); arrow(72.8, 30.5, 78.2, 22.5); arrow(72.8, 10.5, 78.2, 18.5)
    arrow(44.8, 12.5, 78.2, 20.5)
    ax.text(59, 0.8, "early stopping on KITTI-15 val (40 images, every 50 steps)", ha="center", fontsize=7.5, color=GREY)
    fig.tight_layout()
    fig.savefig(OUT / "pipeline.pdf")
    plt.close(fig)


if __name__ == "__main__":
    tradeoff(); per_scene(); pipeline()
    print("written:", sorted(p.name for p in OUT.glob("*.pdf")))
