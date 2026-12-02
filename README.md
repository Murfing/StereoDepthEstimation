# StereoDepthEstimation: FoundationStereo zero-shot reproduction, KITTI fine-tuning and metric depth

Course project (CS 6350 Computer Vision, instructor Prof. Sukhendu Das) by **Archit Shukla (CH23B072)** and
**Akshit Singh (CH23B071)**.

We reproduce the zero-shot results of **FoundationStereo** (Wen et al., CVPR 2025, [arXiv:2501.09898](https://arxiv.org/abs/2501.09898),
[official code](https://github.com/NVlabs/FoundationStereo)), fine-tune it on KITTI, measure how much zero-shot
generalization is lost on Middlebury, test four ways to reduce that loss (BatchNorm locking, refinement-only training,
LoRA), compare with classical stereo (OpenCV BM / SGBM), and run the model on the stereo samples given during the viva,
including metric depth (`Z = f·B / d`).

TPA 15: *DL-based depth estimation of landmarks/salient points and 3D scene reconstruction from an arbitrary pair of
stereo views.*

- Report: [`report/`](report/) (LaTeX; changes after the review are in red) · Slides: see [`docs/presentation.md`](docs/presentation.md)
- Public Kaggle notebooks, dataset and models: links in Step 5 and Section 3
- Lab notes with every experiment, metric and caveat: [`docs/my_notes.md`](docs/my_notes.md)

---

## 1. Results

### Benchmarks
KITTI 2015 test = Protocol A held-out split (160 images); Middlebury = Eval3 trainingH, 15 scenes, half resolution,
non-occluded pixels. Errors in %, lower is better.

| Model | Trainable params | KITTI-15 D1-all | Middlebury BP-2 |
|---|---|---|---|
| BM (OpenCV, classical) | – | 23.19 | 29.03 |
| SGBM (OpenCV, classical) | – | 18.05 | 23.56 |
| FoundationStereo zero-shot (paper: 2.8 / 1.1) | – | 2.86 | **1.10** |
| E0 full fine-tune | 39.2 M | 1.86 | 2.42 |
| E1 BatchNorm locked | 39.2 M | **1.50** | 2.11 |
| E2 GRU + upsampler only | 16.4 M | 1.62 | 2.27 |
| E3a LoRA (r = 8) on all layers | 1.86 M | 1.57 | 2.18 |
| E3b LoRA (r = 8) on GRU only | 0.67 M | 1.58 | 2.34 |

### Viva samples (`images_test/`), metric depth with the zero-shot model
| | test1 (office box) | test2 (checkerboard) |
|---|---|---|
| Given F (px), B, measured Z (`metadata.txt`) | 2000, 100, 1000 | 2300, 200, 600 |
| Disparity the given values imply, F·B/Z | 200 px | 767 px |
| Disparity measured in the images (exact points) | 144.0 px (29 SIFT points) | 622.8 px (42 chessboard corners) |
| Disparity from the model | 143.99 px | 622.68 px |
| Depth from the model | 1389 | 739 (first run, uncalibrated rectification: ≈ 2995) |

The model matches the measurable image shift to ~0.1 px; the remaining gap to the given depths is in the given
calibration (e.g. a principal-point offset), not in the matching. Details: report Section "Samples given during the viva".

---

## 2. Datasets (download links)

| Dataset | Used for | Download |
|---|---|---|
| Middlebury Stereo v3, half resolution, images | zero-shot / retention evaluation (15 trainingH scenes) | https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-data-H.zip |
| Middlebury Stereo v3, half resolution, ground truth | same | https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-GT0-H.zip |
| KITTI Stereo 2015 (`data_scene_flow.zip`, ~1.7 GB) | validation (40) and test (160) | https://s3.eu-central-1.amazonaws.com/avg-kitti/data_scene_flow.zip |
| KITTI Stereo 2012 (`data_stereo_flow.zip`) | fine-tuning (194 pairs) | https://s3.eu-central-1.amazonaws.com/avg-kitti/data_stereo_flow.zip |
| Viva samples test1–test4 | qualitative test + metric depth | included in this repository: [`images_test/`](images_test/) |

Dataset pages: [Middlebury v3](https://vision.middlebury.edu/stereo/submit3/) ·
[KITTI 2015](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo) ·
[KITTI 2012](https://www.cvlibs.net/datasets/kitti/eval_stereo_flow.php?benchmark=stereo).
The Colab notebooks download Middlebury and KITTI automatically; for local use, the folder layout is in
[`data/README.md`](data/README.md).

## 3. Model weights

| Model | Where to get it | Save as |
|---|---|---|
| Zero-shot FoundationStereo (NVIDIA, ViT-L `23-51-11`) | [official release](https://github.com/NVlabs/FoundationStereo#model-weights) (Google Drive folder `23-51-11`: `model_best_bp2.pth` + `cfg.yaml`), or our unchanged re-upload on Kaggle: [murf08/foundationstereo-zero-shot](https://www.kaggle.com/models/murf08/foundationstereo-zero-shot) | `inference/models/zero_shot_foundationstereo.pth` and `inference/models/cfg.yaml` |
| E1 (our KITTI fine-tune, BatchNorm locked) | Kaggle: [murf08/foundationstereo-kitti-e1-bn-locked](https://www.kaggle.com/models/murf08/foundationstereo-kitti-e1-bn-locked) | `inference/models/E1_bn_locked.pth` |
| Our other fine-tuned models (E0_B, E2, E3a, E3b) and LoRA adapters | from the authors on request (1.5 GB per checkpoint, 3–8 MB per adapter) | file names in `inference/models.json` |

Checkpoints are not stored in git.

---

## 4. How to run (step by step)

All model runs use a GPU in the cloud (Google Colab or Kaggle); nothing heavy needs a local GPU.

### Step 0: get the code
```bash
git clone https://github.com/Murfing/StereoDepthEstimation.git
cd StereoDepthEstimation
pip install -r requirements.txt        # only needed for local scripts
```

### Step 1: zero-shot reproduction on Middlebury (Google Colab)
1. Open [colab.research.google.com](https://colab.research.google.com) → *File → Upload notebook* →
   `experiments/01_middlebury_zero_shot/foundationstereo_middlebury_reproduction.ipynb`.
2. *Runtime → Change runtime type → GPU*.
3. In the file panel, upload `experiments/foundationstereo_source_bundle.zip` (the FoundationStereo code).
4. *Runtime → Run all*. The notebook downloads the checkpoint and Middlebury itself and prints BP-2 / EPE.
   Expected: Middlebury BP-2 ≈ 1.10 %.

### Step 2: zero-shot on KITTI + KITTI fine-tuning E0, Protocols A and B (Google Colab)
Same procedure with `experiments/02_kitti_finetuning_E0/foundationstereo_kitti_finetuning.ipynb` (+ the source bundle).
It downloads KITTI 2012/2015, evaluates the zero-shot model (KITTI-2015 D1 ≈ 2.86 %), fine-tunes and re-evaluates.
Our results are in `experiments/02_kitti_finetuning_E0/results/`.

### Step 3: retention experiments E1, E2, E3a, E3b (Google Colab)
Same procedure with the notebook in `experiments/03_retention_E1_E3/`. Each run trains, evaluates on KITTI-2015 and
Middlebury, and saves per-image rows for the bootstrap tests. Our results: `experiments/03_retention_E1_E3/results/`.

### Step 4: classical baselines (CPU)
```bash
python inference/classical_baseline.py --datasets middlebury,kitti --methods sgbm,bm --download_kitti
```
Outputs: `inference/outputs/classical_baseline/`.

### Step 5: viva samples and metric depth (Kaggle, GPU)
**Quickest way (public notebooks, inputs already attached):** open
[FoundationStereo Metric Depth Test1 Test2](https://www.kaggle.com/code/murf08/foundationstereo-metric-depth-test1-test2)
or [FoundationStereo Inference Zero-Shot vs E1](https://www.kaggle.com/code/murf08/foundationstereo-inference-zero-shot-vs-e1)
→ *Copy & Edit* → *Settings → Accelerator: GPU T4* → *Run all*. The dataset
([murf08/foundationstereo-test-pairs](https://www.kaggle.com/datasets/murf08/foundationstereo-test-pairs): viva samples +
code) and the models are public and attached.

**From scratch (your own Kaggle copies):**
1. On [kaggle.com](https://www.kaggle.com) create a **Dataset** containing `images_test/` (rename the folder to
   `originals/`, so the files are `originals/test1/...`, `originals/test2/0L.png`, ...) and the folder `FoundationStereo/`
   of this repository (the notebook looks for `core/foundation_stereo.py`).
2. Create a **Model** (or a second dataset) with the zero-shot checkpoint renamed to `zero_shot_foundationstereo.pth`
   and its `cfg.yaml`.
3. Build the notebook: `python inference/kaggle/make_metric_notebook.py` → upload
   `inference/kaggle/metric_depth/foundationstereo_kaggle_metric_depth.ipynb` as a new Kaggle notebook (or
   `kaggle kernels push -p inference/kaggle/metric_depth` after changing the ids in `kernel-metadata.json`).
4. *Settings → Accelerator: GPU T4*, attach the dataset and the model (*Add Input*), then *Run all*.
5. Output (`/kaggle/working/outputs_metric/`): `summary.csv` (the table above), `results.json`, disparity `.npy` and the
   depth figures. Our outputs: [`outputs/metric_depth/outputs_metric/`](outputs/metric_depth/outputs_metric/).

The notebook keeps disparity metric for pairs that are not row-aligned (test2): it moves only the rows of the right image,
crops a known number of columns K so the disparity fits the network's 416 px range, and adds K back
(`inference/prepare_metric_pair.py` contains the same steps as a script).
The zero-shot vs E1 comparison on all four samples is `inference/kaggle/foundationstereo_kaggle_inference.ipynb`
(built by `make_kaggle_notebook.py`, outputs in [`outputs/test1`–`test4`](outputs/)).

### Step 6: any model on your own pair (Colab/Kaggle GPU, or a local GPU)
```bash
python inference/infer.py --list                                        # models found in inference/models/
python inference/infer.py --model zero_shot --left L.png --right R.png  # disparity (+ depth with --focal/--baseline)
python inference/infer.py --model zero_shot,E1 --test_images            # every pair in inference/test_images/
python inference/check_rectification.py L.png R.png                     # are the rows aligned?
```
GPUs with ≤ 4 GB need `--fp32 --scale 0.5` (lower accuracy). All commands with explanations: `inference/RUN_COMMANDS.txt`.

---

## 5. Repository layout
```
├── FoundationStereo/        official NVlabs code (commit 6e88068) + one local patch (LOCAL_CHANGES_vs_upstream_6e88068.patch)
├── experiments/
│   ├── 01_middlebury_zero_shot/   Colab notebook, scripts, per-scene metrics
│   ├── 02_kitti_finetuning_E0/    Colab notebook, Protocol A / B results
│   ├── 03_retention_E1_E3/        Colab notebook, results of E1, E2, E3a, E3b (two runs)
│   └── foundationstereo_source_bundle.zip   code bundle uploaded next to each notebook
├── images_test/             stereo samples given during the viva (test1–test4; metadata.txt = F, B, measured depth)
├── inference/
│   ├── infer.py                   run any model (zero-shot / fine-tuned / LoRA) on images, with metrics if GT is given
│   ├── classical_baseline.py      OpenCV BM / SGBM evaluated with the same metrics and splits
│   ├── prepare_metric_pair.py     row-only alignment + known shift, keeps disparity metric
│   ├── check_rectification.py, rectify_pair.py   check / rectify hand-held phone pairs (relative depth only)
│   ├── kaggle/                    Kaggle notebooks: zero-shot vs E1 on the viva samples, metric depth on test1/test2
│   ├── foundationstereo_inference_colab.ipynb    inference on Colab
│   ├── models.json                model registry (checkpoint files are not in git)
│   ├── outputs/classical_baseline/   BM / SGBM summaries and visualizations
│   ├── test_images/               demo pairs (Middlebury Adirondack, official demo)
│   └── RUN_COMMANDS.txt           every command with explanations
├── outputs/                 results on the viva samples (comparisons, metric depth)
├── data/README.md           dataset folder layout (data itself not in git)
├── docs/                    lab notes, presentation speaker notes
├── report/                  TPA report (LaTeX, IEEEtran) + figures + figure script
└── requirements.txt
```

## 6. Acknowledgements and license
- FoundationStereo code and weights © NVIDIA, [NVIDIA license](FoundationStereo/LICENSE): non-commercial research use only;
  our fine-tuned weights are derivatives and fall under the same terms.
- DepthAnything V2 and DINOv2 are included through the FoundationStereo code with their own licenses.
- Datasets: Middlebury Stereo (Scharstein et al.), KITTI (Geiger et al., Menze & Geiger).
- AI assistance: [Claude Code](https://claude.com/claude-code) (Anthropic) was used for code, analysis and documentation support.
