"""Builds foundationstereo_kaggle_inference.ipynb (Kaggle GPU notebook: zero-shot vs KITTI-E1 on the test pairs).

    python inference/kaggle/make_kaggle_notebook.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

MD_INTRO = """# FoundationStereo on Kaggle: zero-shot vs KITTI fine-tuned (E1)

Runs two FoundationStereo models on every stereo pair of the dataset and compares them:

| Model | Kaggle model | What it is |
|---|---|---|
| **zero_shot** | `murf08/foundationstereo-zero-shot` | NVIDIA's released ViT-L checkpoint (`23-51-11`), no fine-tuning |
| **E1** | `murf08/foundationstereo-kitti-e1-bn-locked` | our fine-tune on KITTI 2012 with BatchNorm statistics locked (KITTI-15 D1 1.54 %, Middlebury BP-2 2.08 %) |

**Inputs** (already attached in *Input* on the right): dataset `murf08/foundationstereo-test-pairs` (rectified pairs, `pairs.json`,
FoundationStereo code bundle) and the two models.
**Settings:** *Accelerator* → **GPU** (T4 or P100), *Internet* on (only needed if a pip package is missing). Then **Run all**.

**Outputs** in `/kaggle/working/outputs/` (download from the *Output* tab):
`<pair>/<model>_disp.npy` (float32 disparity in pixels, full resolution), `<pair>/<model>_disp.png` (colour map),
`<pair>/comparison.png` (left | zero-shot | E1 | difference), `summary.csv`, and `outputs.zip`.

There is no ground truth for these pairs, so the notebook shows the predictions and how much the two models differ, not an
accuracy number. Project: https://github.com/Murfing/FoundationStereo_finetuning · License: NVIDIA FoundationStereo license
(non-commercial research use)."""

CFG = '''# ===== 1. Settings =====
MODELS = {                       # name -> checkpoint file name inside the attached Kaggle models
    "zero_shot": "zero_shot_foundationstereo.pth",
    "E1": "E1_bn_locked.pth",
}
ITERS = 32                       # GRU refinement iterations (paper / our evaluation setting)
FP16 = True                      # mixed precision on GPU (falls back to FP32 automatically if NaNs appear)
SCALE_OVERRIDE = {}              # e.g. {"test3": 0.4}; otherwise the scale from pairs.json is used
MAX_PIXELS = 1.6e6               # extra safety: shrink further if a pair is still larger than this after scaling
OUT = "/kaggle/working/outputs"'''

SETUP = r'''# ===== 2. Setup: find inputs, unpack the code, import FoundationStereo =====
import glob, json, os, sys, time, types, zipfile, gc
from pathlib import Path
import numpy as np
import torch

def find_one(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under /kaggle/input - attach the dataset/models (Input panel)")
    return hits[0]

PAIRS_JSON = find_one("pairs.json")
DATA_ROOT = Path(PAIRS_JSON).parent
CKPT = {name: find_one(fname) for name, fname in MODELS.items()}
CFG_YAML = str(Path(CKPT["zero_shot"]).parent / "cfg.yaml")
if not Path(CFG_YAML).exists():
    CFG_YAML = find_one("cfg.yaml")
print("pairs.json :", PAIRS_JSON)
for k, v in CKPT.items():
    print(f"{k:10s}:", v, f"({Path(v).stat().st_size / 1e9:.2f} GB)")
print("cfg.yaml   :", CFG_YAML)

# code bundle (a .zip, or already extracted by Kaggle)
CODE = Path("/kaggle/working/fs_code")
if not (CODE / "core" / "foundation_stereo.py").exists():
    found = glob.glob("/kaggle/input/**/core/foundation_stereo.py", recursive=True)
    if found:
        CODE = Path(found[0]).parent.parent
    else:
        CODE.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(find_one("foundationstereo_source_bundle.zip")) as z:
            z.extractall(CODE)
        hit = next(CODE.rglob("core/foundation_stereo.py"))
        CODE = hit.parent.parent
print("code       :", CODE)

for pkg in ["omegaconf", "timm", "einops"]:
    try:
        __import__(pkg)
    except ImportError:
        os.system(f"pip -q install {pkg}")
for optional in ["open3d", "trimesh", "joblib"]:          # imported by the repo but not needed for inference
    try:
        __import__(optional)
    except ImportError:
        sys.modules[optional] = types.ModuleType(optional)
sys.path.insert(0, str(CODE))
from omegaconf import OmegaConf
from core.foundation_stereo import FoundationStereo
from core.utils.utils import InputPadder

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device     :", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "(no GPU - enable it in Settings)")'''

HELPERS = r'''# ===== 3. Helpers =====
import cv2
import matplotlib.pyplot as plt

def read_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def resolve(rel):
    p = DATA_ROOT / rel
    if p.exists():
        return p
    hits = glob.glob(f"/kaggle/input/**/{rel}", recursive=True)      # Kaggle may nest unzipped folders
    if not hits:
        raise FileNotFoundError(rel)
    return Path(hits[0])

def load_model(ckpt_path):
    cfg = OmegaConf.load(CFG_YAML)
    cfg["vit_size"] = cfg.get("vit_size", "vitl")
    cfg["mixed_precision"] = FP16
    cfg["valid_iters"] = ITERS
    model = FoundationStereo(cfg)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"] if "model" in state else state, strict=True)
    del state; gc.collect()
    return model.to(DEVICE).eval()

@torch.no_grad()
def predict(model, left, right, scale, fp16=FP16):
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

    use_amp = fp16 and DEVICE.type == "cuda"
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    disp = run(use_amp)
    if use_amp and not np.isfinite(disp).all():               # some GPUs give NaNs in FP16
        print("    NaNs in FP16 -> rerunning in FP32")
        disp = run(False)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    if scale != 1.0:
        disp = cv2.resize(disp, (W, H), interpolation=cv2.INTER_LINEAR) / scale   # back to full-res pixels
    return disp.astype(np.float32), sec

def predict_safe(model, left, right, scale):
    """Shrink the input if it is too large or the GPU runs out of memory."""
    while scale * scale * left.shape[0] * left.shape[1] > MAX_PIXELS:
        scale *= 0.8
    for _ in range(5):
        try:
            disp, sec = predict(model, left, right, scale)
            return disp, sec, scale
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); gc.collect()
            scale *= 0.75
            print(f"    out of GPU memory -> retry at scale {scale:.2f}")
    raise RuntimeError("could not fit the pair in GPU memory")

def colorize(disp, lo, hi):
    n = np.clip((disp - lo) / max(hi - lo, 1e-6), 0, 1)
    return cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]   # RGB'''

RUN = r'''# ===== 4. Run both models on every pair =====
pairs = json.load(open(PAIRS_JSON))["pairs"]
os.makedirs(OUT, exist_ok=True)
rows, preds = [], {p["name"]: {} for p in pairs}
for name, ckpt in CKPT.items():
    t0 = time.perf_counter()
    model = load_model(ckpt)
    print(f"\n=== {name}: loaded in {time.perf_counter() - t0:.1f}s ===")
    for p in pairs:
        left, right = read_rgb(resolve(p["left"])), read_rgb(resolve(p["right"]))
        scale = SCALE_OVERRIDE.get(p["name"], p.get("scale", 1.0))
        disp, sec, used = predict_safe(model, left, right, scale)
        d = Path(OUT) / p["name"]; d.mkdir(parents=True, exist_ok=True)
        np.save(d / f"{name}_disp.npy", disp)
        preds[p["name"]][name] = disp
        rows.append({"pair": p["name"], "model": name, "width": left.shape[1], "height": left.shape[0],
                     "scale": round(used, 3), "seconds": round(sec, 2),
                     "disp_min": round(float(np.nanmin(disp)), 1), "disp_median": round(float(np.nanmedian(disp)), 1),
                     "disp_max": round(float(np.nanmax(disp)), 1)})
        print(f"  {p['name']:6s} {left.shape[1]}x{left.shape[0]} scale {used:.2f}  {sec:5.1f}s  "
              f"disparity {rows[-1]['disp_min']}..{rows[-1]['disp_max']} px")
    del model; gc.collect(); torch.cuda.empty_cache()'''

VIS = r'''# ===== 5. Save colour maps and side-by-side comparisons =====
import pandas as pd
for p in pairs:
    d = Path(OUT) / p["name"]
    left = read_rgb(resolve(p["left"]))
    zs, e1 = preds[p["name"]]["zero_shot"], preds[p["name"]]["E1"]
    lo, hi = np.percentile(np.concatenate([zs.ravel(), e1.ravel()]), [1, 99])      # same colour range for both
    for name, disp in (("zero_shot", zs), ("E1", e1)):
        cv2.imwrite(str(d / f"{name}_disp.png"), colorize(disp, lo, hi)[..., ::-1])
    diff = np.abs(zs - e1)
    fig, ax = plt.subplots(1, 4, figsize=(22, 22 * left.shape[0] / left.shape[1] / 4 + 1.2))
    for a, img, title in zip(ax, [left, colorize(zs, lo, hi), colorize(e1, lo, hi), None],
                             ["left image", "zero-shot", "E1 (KITTI fine-tuned)", "|zero-shot - E1| (px)"]):
        if img is None:
            im = a.imshow(diff, cmap="magma", vmin=0, vmax=max(np.percentile(diff, 99), 1)); plt.colorbar(im, ax=a, fraction=0.03)
        else:
            a.imshow(img)
        a.set_title(f"{p['name']}: {title}"); a.axis("off")
    plt.tight_layout(); plt.savefig(d / "comparison.png", dpi=110); plt.show()
    print(f"{p['name']}: median |difference| {np.median(diff):.2f} px, pixels differing by > 2 px: {100 * np.mean(diff > 2):.1f} %")

summary = pd.DataFrame(rows)
summary.to_csv(Path(OUT) / "summary.csv", index=False)
summary'''

ZIP = r'''# ===== 6. Pack everything for download (Output tab) =====
import shutil
shutil.make_archive("/kaggle/working/outputs", "zip", OUT)
print("saved /kaggle/working/outputs.zip", round(os.path.getsize("/kaggle/working/outputs.zip") / 1e6, 1), "MB")'''


def cell(kind, src):
    lines = src.splitlines(keepends=True)
    c = {"cell_type": kind, "metadata": {}, "source": lines}
    if kind == "code":
        c.update({"execution_count": None, "outputs": []})
    return c


nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [cell("markdown", MD_INTRO), cell("code", CFG), cell("code", SETUP), cell("code", HELPERS),
                cell("code", RUN), cell("code", VIS), cell("code", ZIP)]}
out = HERE / "foundationstereo_kaggle_inference.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf8")
print("written", out)
