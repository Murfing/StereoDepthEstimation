"""Redraw the Kaggle test-pair figures from the saved disparity maps (no model run needed).

    python inference/kaggle/make_test_figures.py --outputs outputs --pairs <folder with pairs/testN/left.*>

Each figure: left image | zero-shot disparity | E1 disparity, one shared colour scale with a colour bar (pixels).
"""
import argparse
import glob
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs", help="folder with <test>/zero_shot_disp.npy and E1_disp.npy")
    ap.add_argument("--pairs", required=True, help="dataset folder containing pairs/<test>/left.*")
    ap.add_argument("--dpi", type=int, default=130)
    args = ap.parse_args()

    for d in sorted(Path(args.outputs).glob("test*")):
        zs, e1 = np.load(d / "zero_shot_disp.npy"), np.load(d / "E1_disp.npy")
        left_path = glob.glob(str(Path(args.pairs) / "pairs" / d.name / "left.*"))[0]
        left = cv2.cvtColor(cv2.imread(left_path), cv2.COLOR_BGR2RGB)
        assert left.shape[:2] == zs.shape == e1.shape, (d.name, left.shape, zs.shape)
        lo, hi = np.percentile(np.concatenate([zs.ravel(), e1.ravel()]), [1, 99])   # same scale for both models
        h, w = zs.shape
        panel_w = 6.0
        fig = plt.figure(figsize=(3 * panel_w + 0.9, panel_w * h / w + 0.75))
        gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.045], wspace=0.04)
        axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
        axes[0].imshow(left)
        axes[0].set_title("left image", fontsize=13)
        for ax, disp, title in ((axes[1], zs, "zero-shot"), (axes[2], e1, "E1 (KITTI fine-tuned)")):
            im = ax.imshow(disp, cmap="turbo", vmin=lo, vmax=hi)
            ax.set_title(title, fontsize=13)
        for ax in axes:
            ax.axis("off")
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[0, 3]))
        cb.set_label("disparity (px)  ·  high = near", fontsize=12)
        cb.ax.tick_params(labelsize=11)
        out = d / "comparison_colorbar.png"
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"{d.name}: colour range {lo:.0f}-{hi:.0f} px -> {out}")


if __name__ == "__main__":
    main()
