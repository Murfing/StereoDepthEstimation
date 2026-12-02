"""Builds the Kaggle notebook that measures METRIC depth on test1 / test2 with the zero-shot model.

    python inference/kaggle/make_metric_notebook.py          (only writes files; run the notebook on Kaggle)
    kaggle kernels push -p inference/kaggle/metric_depth

test2's raw pair is ~20 px out of row alignment and has disparities of ~500-630 px (more than the 416 px the model
searches). The earlier run fixed that with rectify_pair.py, which slides/rotates the images by unknown amounts and so
destroys metric disparity. This notebook instead (same logic as inference/prepare_metric_pair.py):
  1. moves the right image's rows only (fitted plane dy = a*x + b*y + c), never its columns,
  2. crops K columns off the left of the LEFT image and the right of the RIGHT image -> model sees d - K; we add K back,
  3. crops the same rows from both images (black top/bottom) to save GPU memory (does not change disparity).
Checks: chessboard corners found in both images give an exact sparse disparity to compare the model against.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
KDIR = HERE / "metric_depth"
NB_NAME = "foundationstereo_kaggle_metric_depth.ipynb"

MD_INTRO = """# FoundationStereo zero-shot: metric depth on test1 and test2

Depth = F x B / disparity, with F (px), B (mm) and the measured depth from each pair's `metadata.txt`.

* **test1** is used as-is (already row-aligned).
* **test2** is prepared so that disparity stays metric: rows aligned by moving the right image up/down only, then a
  known sideways crop K (the model sees disparity - K, we add K back), then the same rows cropped from both images.

Reference without trusting the metadata: chessboard corners (test2) / SIFT matches (test1) found in both images give an
exact disparity at those points. Outputs in `/kaggle/working/outputs_metric/` (+ `outputs_metric.zip`)."""

CFG = '''# ===== 1. Settings =====
META = {                 # from images_test/<pair>/metadata.txt: focal F (px), baseline B (mm), measured depth (mm)
    "test1": {"F": 2000, "B": 100, "Z": 1000, "left": "originals/test1/000000_color_1791200542972000_1280x720.png",
              "right": "originals/test1/right_view.png"},
    "test2": {"F": 2300, "B": 200, "Z": 600, "left": "originals/test2/0L.png", "right": "originals/test2/0R.png"},
}
ITERS = 32               # GRU iterations (our evaluation setting)
FP16 = True              # falls back to FP32 automatically if NaNs appear
MAX_PIXELS = 2.4e6       # shrink the input above this many pixels (T4 16 GB); OOM also triggers a retry at lower scale
SHIFT_MARGIN = 40        # test2: after the shift the 5th-percentile disparity is ~this many px
OUT = "/kaggle/working/outputs_metric"'''

SETUP = r'''# ===== 2. Setup =====
import glob, json, os, sys, time, types, gc
from pathlib import Path
import numpy as np, torch, cv2
import matplotlib.pyplot as plt

def find_one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under /kaggle/input - attach the dataset/model (Input panel)")
    return hits[0]

CKPT = find_one("zero_shot_foundationstereo.pth")
CFG_YAML = str(Path(CKPT).parent / "cfg.yaml") if (Path(CKPT).parent / "cfg.yaml").exists() else find_one("cfg.yaml")
CODE = Path(find_one("core/foundation_stereo.py")).parent.parent
print("checkpoint:", CKPT, "\ncfg:", CFG_YAML, "\ncode:", CODE)

for pkg in ["omegaconf", "timm", "einops"]:
    try: __import__(pkg)
    except ImportError: os.system(f"pip -q install {pkg}")
for optional in ["open3d", "trimesh", "joblib"]:
    try: __import__(optional)
    except ImportError: sys.modules[optional] = types.ModuleType(optional)
sys.path.insert(0, str(CODE))
from omegaconf import OmegaConf
from core.foundation_stereo import FoundationStereo
from core.utils.utils import InputPadder
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "(no GPU - enable it in Settings)")'''

HELPERS = r'''# ===== 3. Helpers: model, matching, prep =====
def read_rgb(rel):
    img = cv2.imread(find_one(rel), cv2.IMREAD_COLOR)          # drops the alpha channel of test2's RGBA pngs
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def load_model():
    cfg = OmegaConf.load(CFG_YAML)
    cfg["vit_size"] = cfg.get("vit_size", "vitl"); cfg["mixed_precision"] = FP16; cfg["valid_iters"] = ITERS
    model = FoundationStereo(cfg)
    state = torch.load(CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"] if "model" in state else state, strict=True)
    del state; gc.collect()
    return model.to(DEVICE).eval()

@torch.no_grad()
def predict(model, left, right, scale):
    H, W = left.shape[:2]
    if scale != 1.0:
        left = cv2.resize(left, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = left.shape[:2]
    x0 = torch.from_numpy(left).to(DEVICE).float().permute(2, 0, 1)[None]
    x1 = torch.from_numpy(right).to(DEVICE).float().permute(2, 0, 1)[None]
    padder = InputPadder(x0.shape, divis_by=32, force_square=False)
    x0, x1 = padder.pad(x0, x1)
    def run(amp):
        model.args.mixed_precision = amp
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=amp):
            out = model.forward(x0, x1, iters=ITERS, test_mode=True)
        return padder.unpad(out.float()).cpu().numpy().reshape(h, w)
    t0 = time.perf_counter()
    disp = run(FP16 and DEVICE.type == "cuda")
    if not np.isfinite(disp).all():
        print("    NaNs in FP16 -> rerunning in FP32"); disp = run(False)
    sec = time.perf_counter() - t0
    if scale != 1.0:
        disp = cv2.resize(disp, (W, H), interpolation=cv2.INTER_LINEAR) / scale   # back to full-res pixels
    return disp.astype(np.float32), sec

def predict_safe(model, left, right):
    scale = 1.0
    while scale * scale * left.shape[0] * left.shape[1] > MAX_PIXELS:
        scale *= 0.9
    for _ in range(6):
        try:
            disp, sec = predict(model, left, right, scale)
            return disp, sec, scale
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); gc.collect(); scale *= 0.8
            print(f"    out of GPU memory -> retry at scale {scale:.2f}")
    raise RuntimeError("could not fit the pair in GPU memory")

def sift_matches(L, R, n=20000, ratio=0.75):
    sift = cv2.SIFT_create(n)
    kl, dl = sift.detectAndCompute(cv2.cvtColor(L, cv2.COLOR_RGB2GRAY), None)
    kr, dr = sift.detectAndCompute(cv2.cvtColor(R, cv2.COLOR_RGB2GRAY), None)
    good = [a for a, b in (p for p in cv2.BFMatcher().knnMatch(dl, dr, k=2) if len(p) == 2) if a.distance < ratio * b.distance]
    pl = np.float32([kl[a.queryIdx].pt for a in good]); pr = np.float32([kr[a.trainIdx].pt for a in good])
    _, mask = cv2.findFundamentalMat(pl, pr, cv2.FM_RANSAC, 1.5, 0.999)
    keep = mask.ravel() == 1
    return pl[keep], pr[keep]

def vertical_fix(L, R):
    """Move the right image's ROWS so matches line up; columns untouched -> horizontal disparity stays metric."""
    pl, pr = sift_matches(L, R)
    dy = pl[:, 1] - pr[:, 1]
    A = np.c_[pr[:, 0], pr[:, 1], np.ones(len(pr))]
    keep = np.ones(len(dy), bool)
    for _ in range(2):                                          # refit without mismatches (repetitive checkerboard)
        coef = np.linalg.lstsq(A[keep], dy[keep], rcond=None)[0]
        keep = np.abs(A @ coef - dy) < 2.0
    a, b, c = coef
    H, W = L.shape[:2]
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    map_y = ((ys - a * xs - c) / (1 + b)).astype(np.float32)
    return cv2.remap(R, xs, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT), dict(a=a, b=b, c=c), dy

def chessboard(gray):
    for size in [(6, 7), (7, 6), (6, 8), (8, 6), (7, 8), (8, 7), (5, 6), (6, 5), (5, 7), (7, 5), (6, 6), (7, 7), (5, 5)]:
        ok, pts = cv2.findChessboardCornersSB(gray, size, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if ok:
            pts = pts.reshape(-1, 2)
            if pts[0].sum() > pts[-1].sum():                    # same corner order in both images
                pts = pts[::-1]
            return size, pts
    return None, None

def sample(d, pts):
    x = np.clip(np.round(pts[:, 0]).astype(int), 0, d.shape[1] - 1); y = np.clip(np.round(pts[:, 1]).astype(int), 0, d.shape[0] - 1)
    return d[y, x]

def colorize(x, lo, hi, cmap=cv2.COLORMAP_TURBO, invalid=None):
    n = np.clip((np.nan_to_num(x, nan=lo) - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = cv2.applyColorMap((n * 255).astype(np.uint8), cmap)[..., ::-1].copy()
    if invalid is not None: rgb[invalid] = 0
    return rgb'''

RUN = r'''# ===== 4. Run =====
os.makedirs(OUT, exist_ok=True)
t0 = time.perf_counter(); model = load_model(); print(f"model loaded in {time.perf_counter() - t0:.0f}s")
results = {}

# ---- test1: used as-is ----
m = META["test1"]; L, R = read_rgb(m["left"]), read_rgb(m["right"])
d1, sec, used = predict_safe(model, L, R)
pl, pr = sift_matches(L, R); dx = pl[:, 0] - pr[:, 0]
H, W = L.shape[:2]
cen = (abs(pl[:, 0] - W / 2) < 0.15 * W) & (abs(pl[:, 1] - H / 2) < 0.15 * H)           # the box in the middle
ref, mod = np.median(dx[cen]), np.median(sample(d1, pl[cen]))
results["test1"] = dict(ref_points="SIFT matches, centre (box)", n=int(cen.sum()), scale=used, seconds=round(sec, 1),
                        disp_reference=float(ref), disp_model=float(mod), disp_expected_from_metadata=m["F"] * m["B"] / m["Z"],
                        point_error_px=float(np.median(np.abs(sample(d1, pl[cen]) - dx[cen]))),
                        depth_model_mm=float(m["F"] * m["B"] / mod), depth_metadata_mm=m["Z"])
np.save(f"{OUT}/test1_zero_shot_disp.npy", d1)
print("test1", json.dumps(results["test1"], indent=1, default=float))

# ---- test2: rows aligned, known shift K, row crop ----
m = META["test2"]; L, R0 = read_rgb(m["left"]), read_rgb(m["right"])
H, W = L.shape[:2]
R, dyfit, dy_before = vertical_fix(L, R0)
pl, pr = sift_matches(L, R); dx2, dy2 = pl[:, 0] - pr[:, 0], pl[:, 1] - pr[:, 1]
K = max(0, int(np.floor(np.percentile(dx2, 5) - SHIFT_MARGIN)))
gray = cv2.cvtColor(L, cv2.COLOR_RGB2GRAY)
rows = np.where((gray > 40).mean(1) > 0.05)[0]
y0, y1 = max(0, rows.min() - 64), min(H, rows.max() + 64)
print(f"test2: rows off by median {np.median(dy_before):.1f} px before, {np.median(dy2):.2f} px after (|dy| p90 "
      f"{np.percentile(abs(dy2), 90):.2f}); shift K = {K}; rows {y0}:{y1}")
dc, sec, used = predict_safe(model, L[y0:y1, K:], R[y0:y1, :W - K])
d2 = np.full((H, W), np.nan, np.float32); d2[y0:y1, K:] = dc + K                       # true disparity, full frame
np.save(f"{OUT}/test2_zero_shot_disp.npy", d2)

size, cl = chessboard(gray)
_, cr = chessboard(cv2.cvtColor(R, cv2.COLOR_RGB2GRAY)) if size else (None, None)
if cl is not None and cr is not None and len(cl) == len(cr) and np.median(abs(cl[:, 1] - cr[:, 1])) < 3:
    pts, ref_d, ref_name = cl, cl[:, 0] - cr[:, 0], f"chessboard corners {size}"
else:
    print("chessboard not found in both images -> using SIFT matches on the board area instead")
    on = (pl[:, 0] > 0.25 * W) & (pl[:, 0] < 0.75 * W) & (pl[:, 1] > 0.38 * H) & (pl[:, 1] < 0.72 * H)
    pts, ref_d, ref_name = pl[on], dx2[on], "SIFT matches on the board area"
md = sample(d2, pts)
results["test2"] = dict(ref_points=ref_name, n=int(len(pts)), shift_K=K, rows=[int(y0), int(y1)], scale=round(used, 3),
                        seconds=round(sec, 1), dy_fit={k: float(v) for k, v in dyfit.items()},
                        disp_reference=float(np.median(ref_d)), disp_model=float(np.nanmedian(md)),
                        disp_expected_from_metadata=m["F"] * m["B"] / m["Z"],
                        point_error_px=float(np.nanmedian(np.abs(md - ref_d))),
                        depth_model_mm=m["F"] * m["B"] / float(np.nanmedian(md)),
                        depth_reference_mm=m["F"] * m["B"] / float(np.median(ref_d)), depth_metadata_mm=m["Z"])
print("test2", json.dumps(results["test2"], indent=1, default=float))
json.dump(results, open(f"{OUT}/results.json", "w"), indent=1, default=float)
TEST2 = dict(L=L, d=d2, pts=pts, rows=(y0, y1))'''

VIS = r'''# ===== 5. Figures and summary table =====
import pandas as pd
def depth_fig(name, L, d, F, B, rows=None, pts=None):
    Z = F * B / np.where(d > 0, d, np.nan)
    if rows: L, d, Z = L[rows[0]:rows[1]], d[rows[0]:rows[1]], Z[rows[0]:rows[1]]
    valid = np.isfinite(Z) & (cv2.cvtColor(L, cv2.COLOR_RGB2GRAY) > 25)
    lo, hi = np.nanpercentile(d[valid], [2, 98]); zlo, zhi = np.nanpercentile(Z[valid], [2, 98])
    fig, ax = plt.subplots(1, 3, figsize=(21, 7 * L.shape[0] / L.shape[1] + 1))
    ax[0].imshow(L); ax[0].set_title(f"{name}: left")
    ax[1].imshow(colorize(d, lo, hi)); ax[1].set_title(f"disparity (px) {lo:.0f}..{hi:.0f}, red = near")
    ax[2].imshow(colorize(Z, zlo, zhi, invalid=~valid)); ax[2].set_title(f"depth (mm) {zlo:.0f}..{zhi:.0f}, black = dark/no texture")
    if pts is not None:
        p = pts - [0, rows[0] if rows else 0]
        for a in ax: a.plot(p[:, 0], p[:, 1], "w+", ms=5)
    for a in ax: a.axis("off")
    plt.tight_layout(); plt.savefig(f"{OUT}/{name}_depth.png", dpi=100); plt.show()

depth_fig("test1", read_rgb(META["test1"]["left"]), np.load(f"{OUT}/test1_zero_shot_disp.npy"), META["test1"]["F"], META["test1"]["B"])
depth_fig("test2", TEST2["L"], TEST2["d"], META["test2"]["F"], META["test2"]["B"], rows=TEST2["rows"], pts=TEST2["pts"])

table = pd.DataFrame([{"pair": k, "reference points": v["ref_points"], "n": v["n"],
                       "disparity expected by metadata (px)": round(v["disp_expected_from_metadata"], 1),
                       "disparity in the images (px)": round(v["disp_reference"], 1),
                       "disparity from model (px)": round(v["disp_model"], 1),
                       "model vs images, median |err| (px)": round(v["point_error_px"], 2),
                       "depth from model (mm)": round(v["depth_model_mm"]), "depth in metadata (mm)": v["depth_metadata_mm"]}
                      for k, v in results.items()])
table.to_csv(f"{OUT}/summary.csv", index=False)
table.T'''

ZIP = r'''# ===== 6. Pack outputs =====
import shutil
shutil.make_archive("/kaggle/working/outputs_metric", "zip", OUT)
print(sorted(os.listdir(OUT)))'''


def cell(kind, src):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update({"execution_count": None, "outputs": []})
    return c


nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [cell("markdown", MD_INTRO), cell("code", CFG), cell("code", SETUP), cell("code", HELPERS),
                cell("code", RUN), cell("code", VIS), cell("code", ZIP)]}
meta = {
    "id": "murf08/foundationstereo-metric-depth-test1-test2",
    "title": "FoundationStereo Metric Depth Test1 Test2",
    "code_file": NB_NAME, "language": "python", "kernel_type": "notebook", "is_private": False,
    "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "keywords": ["gpu"],
    "dataset_sources": ["murf08/foundationstereo-test-pairs"], "kernel_sources": [], "competition_sources": [],
    "model_sources": ["murf08/foundationstereo-zero-shot/PyTorch/default/1"],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf",
    "machine_shape": "NvidiaTeslaT4",
}
KDIR.mkdir(exist_ok=True)
(KDIR / NB_NAME).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf8")
(KDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
print("written", KDIR / NB_NAME, "and kernel-metadata.json")
