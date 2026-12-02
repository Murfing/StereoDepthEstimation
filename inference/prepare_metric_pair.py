"""
Prepare a NOT-quite-rectified stereo pair from a fixed, calibrated rig WITHOUT destroying metric disparity.

    python inference/prepare_metric_pair.py <left> <right> --out_dir DIR [--shift K]
    python inference/prepare_metric_pair.py images_test/test2/0L.png images_test/test2/0R.png --out_dir inference/test_images/test2_metric

Why not rectify_pair.py: that script rotates the views with an estimated focal length and slides the right image by an
unknown amount, so the disparity it gives is only RELATIVE (depth = F*B/d is wrong). Here we only touch the image in
ways we can undo exactly:

  1. Vertical-only fix. SIFT + RANSAC matches give the row offset dy = y_left - y_right. We fit it as a plane
     dy = a*x_r + b*y_r + c and move the right image's rows (remap), never its columns -> horizontal disparity unchanged.
  2. Known sideways crop. Disparities can be larger than FoundationStereo's search range (416 px). We crop the first K
     columns off the LEFT image and the last K columns off the RIGHT image. For every point the model then sees
     d' = d - K, so after inference:   true disparity d = d' + K   (in pixels of these images, at full resolution).
     K is chosen so the 5th-percentile matched disparity becomes ~--margin px (default 40).

Writes into --out_dir: left.png, right.png (RGB), prep_info.json (K, dy fit, residual check). Use the K from
prep_info.json when converting to depth:  Z = F * B / (d' + K).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def sift_matches(L, R, n=20000, ratio=0.75):
    sift = cv2.SIFT_create(n)
    kl, dl = sift.detectAndCompute(cv2.cvtColor(L, cv2.COLOR_BGR2GRAY), None)
    kr, dr = sift.detectAndCompute(cv2.cvtColor(R, cv2.COLOR_BGR2GRAY), None)
    m = cv2.BFMatcher().knnMatch(dl, dr, k=2)
    good = [a for a, b in (p for p in m if len(p) == 2) if a.distance < ratio * b.distance]
    pl = np.float32([kl[a.queryIdx].pt for a in good])
    pr = np.float32([kr[a.trainIdx].pt for a in good])
    _, mask = cv2.findFundamentalMat(pl, pr, cv2.FM_RANSAC, 1.5, 0.999)
    keep = mask.ravel() == 1
    return pl[keep], pr[keep]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("left"); ap.add_argument("right")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shift", type=int, help="sideways crop K in px (default: auto from matches)")
    ap.add_argument("--margin", type=float, default=40, help="auto K leaves the smallest disparity at ~this many px")
    args = ap.parse_args()

    L, R = cv2.imread(args.left), cv2.imread(args.right)  # BGR, alpha dropped
    if L is None or R is None or L.shape != R.shape:
        raise SystemExit("ERROR: could not read the images, or they have different sizes")
    H, W = L.shape[:2]

    # 1. vertical-only alignment
    pl, pr = sift_matches(L, R)
    dy = pl[:, 1] - pr[:, 1]
    A = np.c_[pr[:, 0], pr[:, 1], np.ones(len(pr))]
    a, b, c = np.linalg.lstsq(A, dy, rcond=None)[0]
    # output row y (left frame) samples the right image at y_r where y_r + a*x + b*y_r + c = y
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    map_y = ((ys - a * xs - c) / (1 + b)).astype(np.float32)
    R_fix = cv2.remap(R, xs, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    # residual check on the corrected pair
    pl2, pr2 = sift_matches(L, R_fix)
    dy2, dx2 = pl2[:, 1] - pr2[:, 1], pl2[:, 0] - pr2[:, 0]

    # 2. known sideways crop
    # 5th percentile, not min: repetitive textures (checkerboards) give a few wrong matches one pattern period off
    K = args.shift if args.shift is not None else max(0, int(np.floor(np.percentile(dx2, 5) - args.margin)))
    L_out, R_out = L[:, K:], R_fix[:, :W - K]

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "left.png"), L_out)
    cv2.imwrite(str(out / "right.png"), R_out)
    info = {
        "source_left": str(args.left), "source_right": str(args.right), "source_size_wh": [W, H],
        "shift_K_px": K, "note": "true disparity = model disparity + shift_K_px; left.png = source_left[:, K:]",
        "dy_fit": {"a_x": float(a), "b_y": float(b), "c": float(c)},
        "before": {"n": int(len(dy)), "dy_median": float(np.median(dy)), "abs_dy_p95": float(np.percentile(abs(dy), 95))},
        "after": {"n": int(len(dy2)), "dy_median": float(np.median(dy2)), "abs_dy_p95": float(np.percentile(abs(dy2), 95)),
                  "dx_min": float(dx2.min()), "dx_median": float(np.median(dx2)), "dx_max": float(dx2.max())},
        "output_size_wh": [W - K, H],
    }
    (out / "prep_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    if info["after"]["abs_dy_p95"] > 2:
        print("[warn] rows still > 2 px apart for some matches - a plane fit is not enough; needs real calibration")


if __name__ == "__main__":
    main()
