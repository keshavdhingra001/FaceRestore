<div align="center">

# FACERESTORE

**A matte-black face masking and reconstruction darkroom.**<br>
Paint over any region of a portrait — or click an auto-detected facial landmark — and reconstruct it with alignment-aware deep inpainting.

<p>
  <a href="https://facerestore.salmonbay-35fb2f75.uaenorth.azurecontainerapps.io/">
    <img src="https://img.shields.io/badge/LIVE_APP-OPEN_DARKROOM-ff5a1f?style=for-the-badge" alt="Live App">
  </a>
  <a href="https://github.com/keshavdhingra001/FaceRestore/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/keshavdhingra001/FaceRestore/ci.yml?branch=main&style=for-the-badge&label=CI" alt="CI Status">
  </a>
  <a href="https://github.com/keshavdhingra001/FaceRestore/pkgs/container/facerestore">
    <img src="https://img.shields.io/badge/GHCR-facerestore%3Alatest-171717?style=for-the-badge&logo=docker&logoColor=ededed" alt="GHCR Container Image">
  </a>
  <img src="https://img.shields.io/badge/PyTorch-2.14-171717?style=for-the-badge&logo=pytorch&logoColor=ff5a1f" alt="PyTorch">
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-171717?style=for-the-badge" alt="MIT License">
  </a>
</p>

<p>
  <a href="https://facerestore.salmonbay-35fb2f75.uaenorth.azurecontainerapps.io/">Try Live Demo</a>
  &nbsp;&middot;&nbsp;
  <a href="#the-darkroom-ui">Darkroom UI</a>
  &nbsp;&middot;&nbsp;
  <a href="#how-it-works">Pipeline</a>
  &nbsp;&middot;&nbsp;
  <a href="#models--benchmarks">Models &amp; Benchmarks</a>
  &nbsp;&middot;&nbsp;
  <a href="#quick-start">Quick Start</a>
  &nbsp;&middot;&nbsp;
  <a href="#api">API</a>
  &nbsp;&middot;&nbsp;
  <a href="#training">Training</a>
</p>

<br>

<a href="https://facerestore.salmonbay-35fb2f75.uaenorth.azurecontainerapps.io/">
  <img src="docs/assets/ui-darkroom.png" width="100%" alt="FaceRestore redesigned matte-black and signal-orange darkroom UI showing CodeFormer restoring landmark-masked eyes with an interactive before/after comparison slider">
</a>

<sub><em>Redesigned matte-black &amp; signal-orange darkroom UI — landmark-masked eyes on <code>01 Source</code> reconstructed by CodeFormer with an interactive before/after split comparator on <code>02 Restored</code>.</em></sub>

</div>

<br>

> **Live Deployment (Azure Container Apps):** [facerestore.salmonbay-35fb2f75.uaenorth.azurecontainerapps.io](https://facerestore.salmonbay-35fb2f75.uaenorth.azurecontainerapps.io/)
> Stateless by design — nothing is stored on the server. Each request carries only the portrait and RGBA mask.

---

## The Darkroom UI

Built as a focused, high-contrast studio workspace (`#0a0a0a` matte black, `#ff5a1f` signal orange, `IBM Plex Mono` + `Inter`):

| Feature | What it does |
| :--- | :--- |
| **Dual `512×512` Stage** | Paint masks directly on **`01 Source`** with real-time mask coverage (`Mask %`) and inspect results on **`02 Restored`** via a draggable **Before / After** split handle. |
| **Landmark Auto-Masking** | **`03 Face Regions`** uses YuNet 5-point landmarks to compute 9 scale- and roll-aware ellipses (*Both eyes, Left eye, Right eye, Nose, Mouth, Forehead, Left cheek, Right cheek, Chin*). Hover to preview, click to mask. |
| **Live Engine Switcher** | Hot-swap between loaded restoration engines (`CodeFormer`, `FaceRestore`, `Upstream PConv`, `LaMa`) from the top bar and compare outputs on the exact same mask. |
| **Studio Brush & History** | Switch between `Mask` and `Erase`, tune brush radius (`2–64 px`) and overlay opacity (`15–95%`), step through full `Undo` / `Redo` history, drag-and-drop portraits (`PNG`, `JPG`, `WEBP`), or export lossless `PNG`. |

**Keyboard shortcuts:** `B` Mask &nbsp;&middot;&nbsp; `E` Erase &nbsp;&middot;&nbsp; `[` `]` Brush size &nbsp;&middot;&nbsp; `Ctrl+Z` / `Ctrl+Y` Undo / Redo &nbsp;&middot;&nbsp; `Ctrl+S` Export PNG

---

## How It Works

<p align="center">
  <img src="docs/assets/pipeline.svg" width="100%" alt="FaceRestore 5-stage inference pipeline: Detect, Align, Inpaint, Warp Back, Composite">
</p>

1. **Detect (`facerestore/align.py`)** — OpenCV's YuNet ONNX detector finds the primary face and extracts 5 facial landmarks (both eyes, nose tip, mouth corners), powering both alignment and the 9 UI auto-mask ellipses.
2. **Align (`facerestore/pipeline.py`)** — An LMEDS similarity transform (`cv2.estimateAffinePartial2D`) warps the portrait and mask onto the exact geometry the active model saw in training (`512×512` FFHQ for CodeFormer, `256×256` CelebA for PConv).
3. **Inpaint (`facerestore/engines.py`)** — Runs the selected engine through a unified `(image, hole) -> filled` interface.
4. **Warp Back & Composite** — Inverse-warps the filled crop back into original photo space using bicubic resampling with a 1-pixel eroded interior mask so crop-edge padding never bleeds into the face. Unmasked pixels remain byte-exact; holes outside the face crop (hair, background) or faces without a detection fall back to square edge-padded restoration.

---

## Models & Benchmarks

| Engine ID | Architecture | Work Size | Weights Source |
| :--- | :--- | :---: | :--- |
| **`codeformer`** *(default)* | [CodeFormer](https://github.com/sczhou/CodeFormer) codebook-lookup transformer (S-Lab, 2023), FFHQ-trained | `512×512` | `codeformer_inpainting.pth` (official release) |
| **`facerestore`** | Partial-Convolution U-Net + `32×32` Self-Attention, fine-tuned on CelebA from `upstream` | `256×256` | `weights/facerestore.pt` (repo release) |
| **`upstream`** | 2019 Partial-Convolution U-Net from [karfly/inpaint](https://github.com/karfly/inpaint) | `256×256` | Converted via `scripts/convert_legacy.py` |
| **`lama`** *(optional)* | [LaMa](https://github.com/advimman/lama) Big-LaMa (Places2 scenes, TorchScript) | `512×512` | `fetch_weights.py --only lama` |

> Default selection follows `codeformer` &rarr; `facerestore` &rarr; `upstream` &rarr; `lama` (first available on disk), or override with `FACERESTORE_DEFAULT_ENGINE`.

### Held-Out CelebA Evaluation

Scored with [`evaluate.py`](evaluate.py) across **200 held-out official CelebA test faces** (every 100th test image, identical deterministic masks across free-form, eyes, nose, mouth, and large holes, running the full app alignment pipeline):

| Engine | LPIPS *(lower is better)* | PSNR in hole *(higher is better)* | SSIM *(higher is better)* |
| :--- | :---: | :---: | :---: |
| `upstream` | `0.0243` | `19.31 dB` | `0.9706` |
| **`codeformer`** | **`0.0154`** *(&minus;36.6%)* | **`21.39 dB`** *(+2.08 dB)* | **`0.9771`** |

### Custom Model Architecture (`facerestore/model.py`)

- **Partial Convolutions** ([Liu et al., 2018](https://arxiv.org/abs/1804.07723)) — Every convolution conditions strictly on valid pixels while shrinking the hole mask layer by layer across a 7-level encoder/decoder U-Net (`64 → 128 → 256 → 512×4`) with skip connections.
- **Zero-Initialized Self-Attention** ([Zhang et al., 2018](https://arxiv.org/abs/1805.08318)) — Inserted on the `32×32` decoder feature map (`attention_after_up=3`) so one side of a face can inform the other (e.g., matching eye color, lighting, and gaze). Its residual gate `gamma` initializes at `0`, letting fine-tuning from `upstream` start from the exact pretrained distribution.
- **Multi-Term Loss (`facerestore/losses.py`)** — Valid L1 (`1.0`), hole L1 (`6.0`), ImageNet VGG-16 perceptual (`0.05`) and Gram-matrix style (`120.0`), plus 1-pixel hole-border total variation (`0.1`). Pass `--adv-weight` to add a spectral-normalized PatchGAN discriminator ([Yu et al., 2019](https://arxiv.org/abs/1806.03589)).
- **Self-Describing Checkpoints (`facerestore/checkpoint.py`)** — Stores `ModelConfig` alongside weights so inference always mirrors training hyperparameters.

---

## Quick Start

### 1. Run the Prebuilt Container (GHCR)

```bash
docker run --rm -p 8003:8000 ghcr.io/keshavdhingra001/facerestore:latest
```

### 2. Build & Run with Docker Compose

```bash
docker compose up --build
```

Open **[http://localhost:8003](http://localhost:8003)**. The Docker build automatically downloads model weights and verifies every SHA-256 checksum via [`scripts/fetch_weights.py`](scripts/fetch_weights.py).

### 3. Run Locally Without Docker (CPU)

```bash
pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
pip install -r requirements.txt
python scripts/fetch_weights.py
python -m app.server              # http://127.0.0.1:8003
```

<details>
<summary><strong>Environment variables &amp; CLI flags</strong></summary>

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `FACERESTORE_WEIGHTS` | `./weights` | Directory containing ONNX detector &amp; engine weights |
| `FACERESTORE_DEVICE` | `cpu` | PyTorch device (`cpu`, `cuda`, `mps`) |
| `FACERESTORE_DEFAULT_ENGINE` | First available | Force default engine (`codeformer`, `facerestore`, `upstream`, `lama`) |
| `FACERESTORE_THREADS` | `max(1, cores // 2)` | PyTorch intra-op CPU threads |
| `FACERESTORE_MODEL_URL` | GitHub release URL | Custom download URL for `facerestore.pt` in `fetch_weights.py` |

Dev server flags: `python -m app.server --weights weights --device cpu --engine codeformer --port 8003`

</details>

---

## API

The Flask/Gunicorn server (`app/server.py`) is completely stateless (`MAX_SIDE = 1024 px`, `16 MB` max payload, EXIF orientation aware):

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/healthz` | `GET` | Health probe returning `{ ok, engines, default }` |
| `/api/engines` | `GET` | Ordered list of loaded engines (`id`, `label`) and active default |
| `/api/sample` | `GET` | Returns a random built-in CelebA-HQ sample portrait (`image/png`) |
| `/api/detect` | `POST` | Multipart `image` &rarr; JSON face boxes, scores, 5 landmarks, and 8 anatomical region ellipses |
| `/api/inpaint` | `POST` | Multipart `image`, RGBA `mask`, optional `engine` &rarr; restored `image/png` with `X-Engine` and `X-Face-Found` headers |

---

## Training

Training requires a GPU. [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) runs the full pipeline end-to-end on a free Kaggle GPU (download CelebA, prepare crops/landmarks, fine-tune, and benchmark).

To run locally:

```bash
pip install -r requirements-train.txt   # plus CUDA-enabled PyTorch

# 1. Convert CelebA aligned faces (https://huggingface.co/datasets/nielsr/CelebA-faces)
#    into 256x256 crops + YuNet landmarks
python scripts/prepare_celeba.py \
  --parquet-dir data/celeba_parquet \
  --out data/celeba256 \
  --detector weights/face_detection_yunet_2023mar.onnx

# 2. Fine-tune from upstream PConv weights with 32x32 self-attention
python train.py \
  --data data/celeba256 \
  --init weights/upstream.pt \
  --attention-after-up 3 \
  --out runs/ft1

# 3. Benchmark against all available engines on held-out test faces
python evaluate.py \
  --data data/celeba256 \
  --weights weights \
  --engine ours=runs/ft1/best.pt
```

- **Strict split:** Follows the official CelebA partition (`1–162,770` train, `162,771–182,637` val, `182,638–202,599` test) so test faces never leak into training.
- **Realistic training masks (`facerestore/masks.py`):** Mixes free-form strokes (45%), landmark-anchored face-part ellipses (40%), and boxes (15%) — with 25% compound masks — matching how users actually mask whole eyes, noses, and mouths.
- **Model selection:** Validates every 2,000 steps and saves the lowest-LPIPS checkpoint to `best.pt`. Copy it to `weights/facerestore.pt` to serve it in the app.

---

## Project Layout & Tests

```text
FaceRestore/
├── app/                     # Flask server (server.py), darkroom UI (templates/, static/), 26 samples
├── facerestore/             # Model, checkpoints, alignment, masks, losses, metrics, engines, pipeline
│   └── codeformer/          # CodeFormer & VQGAN architectures (S-Lab License 1.0)
├── scripts/                 # Weight downloader (SHA-256), CelebA prep, legacy weight converter
├── notebooks/               # End-to-end Kaggle GPU training notebook
├── tests/                   # Model & Flask API test suites (pytest)
├── docs/assets/             # UI screenshot and pipeline diagram
├── train.py / evaluate.py   # Training loop and multi-mask LPIPS / PSNR / SSIM evaluator
└── Dockerfile               # Multi-arch production image (Gunicorn, non-root user, healthcheck)
```

Run the test suite locally:

```bash
python scripts/fetch_weights.py --only detector
pytest -q
```

[GitHub Actions CI](.github/workflows/ci.yml) runs `pytest`, builds and smoke-tests the Docker container on both **`amd64`** and **`arm64`** by restoring a real sample face via `/api/inpaint`, and publishes `ghcr.io/keshavdhingra001/facerestore:latest` on pushes to `main`.

---

## Credits & Licenses

- Originated from [karfly/inpaint](https://github.com/karfly/inpaint) (MIT); its architecture layout and released weights serve as `upstream`.
- [CodeFormer](https://github.com/sczhou/CodeFormer) — S-Lab License 1.0 (non-commercial). Network code resides in `facerestore/codeformer/` with its license.
- [LaMa](https://github.com/advimman/lama) — Apache-2.0, TorchScript weights via [IOPaint](https://github.com/Sanster/IOPaint).
- [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) face detector — MIT.
- [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) is restricted to non-commercial research; models trained on it inherit that license. Built-in samples in `app/static/samples/` are from CelebA-HQ.

Repository code is licensed under [MIT](LICENSE).
