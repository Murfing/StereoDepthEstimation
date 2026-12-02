"""Single large images per test pair: left image, zero-shot disparity (+ colour bar), E1 disparity (+ colour bar).

    python inference/kaggle/make_single_figures.py --outputs outputs --pairs <folder with pairs/testN/left.*>
Writes outputs/<test>/single_left.png, single_zero_shot.png, single_E1.png (same colour scale for both models).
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
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--pairs", required=True)
    args = ap.parse_args()
    for d in sorted(Path(args.outputs).glob("test*")):
        zs, e1 = np.load(d / "zero_shot_disp.npy"), np.load(d / "E1_disp.npy")
        left_path = glob.glob(str(Path(args.pairs) / "pairs" / d.name / "left.*"))[0]
        left = cv2.imread(left_path)
        h, w = zs.shape
        scale = min(1.0, 1800 / max(h, w))
        cv2.imwrite(str(d / "single_left.png"), cv2.resize(left, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
        lo, hi = np.percentile(np.concatenate([zs.ravel(), e1.ravel()]), [1, 99])
        for name, disp in (("zero_shot", zs), ("E1", e1)):
            fig_h = 9.0 if h >= w else 9.0 * h / w + 0.2
            fig_w = fig_h * w / h + 1.1
            fig = plt.figure(figsize=(fig_w, fig_h))
            gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.035], wspace=0.03)
            ax = fig.add_subplot(gs[0, 0])
            im = ax.imshow(disp, cmap="turbo", vmin=lo, vmax=hi)
            ax.axis("off")
            cb = fig.colorbar(im, cax=fig.add_subplot(gs[0, 1]))
            cb.set_label("disparity (px)", fontsize=14)
            cb.ax.tick_params(labelsize=12)
            fig.savefig(d / f"single_{name}.png", dpi=200 if h >= w else 170, bbox_inches="tight", facecolor="white")
            plt.close(fig)
        print(d.name, "done")


if __name__ == "__main__":
    main()
