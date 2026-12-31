<div align="center">

<h1>UniFlow-IAD: A Unified Multimodal Model for Industrial Anomaly Detection, Grounding, and Generation</h1>

<p>
  <strong>Haoyu Zheng</strong><sup>1</sup> &nbsp;&middot;&nbsp;
  <strong>Jiaqi Zhu</strong><sup>2</sup> &nbsp;&middot;&nbsp;
  <strong>Wenqiao Zhang</strong><sup>1*</sup> &nbsp;&middot;&nbsp;
  <strong>Juncheng Li</strong><sup>1</sup> &nbsp;&middot;&nbsp;
  <strong>Jun Xiao</strong><sup>1</sup> &nbsp;&middot;&nbsp;
  <strong>Yueting Zhuang</strong><sup>1</sup>
</p>
<p>
  <sup>1</sup>Zhejiang University &nbsp;&nbsp;&nbsp;
  <sup>2</sup>National University of Singapore &nbsp;&nbsp;&nbsp;
  <sup>*</sup>Corresponding author
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2F6E4E?style=for-the-badge" alt="License: Apache 2.0"/></a>
</p>

<p>
  <em>One unified pixel-flow MoT model for industrial anomaly detection, pixel segmentation, diagnostic QA, visual grounding, target-free defect synthesis, and controllable multi-turn editing.</em>
</p>

<img src="assets/teaser.png" alt="UniFlow-IAD Teaser" width="96%"/>

</div>

[Project page source](docs/) · Open `docs/index.html` locally to explore the interactive figures. Paper, weights and dataset links are pending.

Optional VLM evaluation and synthesis require `IAD_VLM_URL` and `IAD_VLM_MODEL`. Use a trusted Messages API endpoint that handles authentication. Only submit images you are authorized to share.

---

## Highlights

> **Core Insight:** *Generation captures normal and defective appearance in pixels; understanding diagnoses logical faults, localizes targets, and controls interactive edits.*

- **One Merged Model, Zero Target-Domain Training Images:** Adapts `SenseNova-U1.5-8B-MoT` with a single merged LoRA adapter ($r{=}128, \alpha{=}256$; 1,176 matrices, 4.62% of inner MoT weights) trained strictly on **184 public source categories** (`Real-IAD` + `Real-IAD_Variety`), verified with **0 confirmed duplicates** across 350k source vs. 27.6k held-out target images (`audits/zero_leakage_certificate_all5_mmad.json`).
- **Counterfactual Generative Flow (CGF) as a Pre-Edit Anomaly Sensor:** Contrasting repair and preserve velocities under identical noisy states and matched normal references turns the rectified-flow generator into a pixel anomaly detector. Combining native CGF ($G_{\text{cal}}$) with understanding log-odds ($U$) reaches **79.48% encoder-free 4-suite I-AUROC** across 38 target categories (surpassing `AnomalyDINO` and `MuSc`), and **82.28% I-AUROC / 36.20% P-AP** when fused with frozen `DINOv2-L`.
- **Fast Target-Free Synthesis & Selective Multi-Defect Repair:** Localized 20-step Euler ODEs with 4-px cosine feathering lead all target-free baselines on MVTec U-13 (**68.75% P-AUC, 25.36% P-AP, 53.38% PRO@30, 83.37% I-AUC**; **44.9x faster** than `AnomalyAny`) and VisA All-12 (**14.38% P-AP, 75.08% I-AUC**), while autonomous box-guided repair achieves **+11.24 pp** target suppression over shifted placebos ($p = 5.6\text{e-}9$) with **97.25%** non-target retention.
- **Anchored Two-Stage Integer-Epoch Adaptation:** Stage 1 (`1.0 ep` joint SFT) followed by Stage 2 (`1.0 ep` anchored understanding SFT with KL + shared-KV + option-swap regularization and all **588/588** generation LoRA tensors bit-identically frozen, $\max|\Delta_{\text{gen}}|{=}0$) tops `MMAD-BBox` (**32.96% ACC@0.5, 47.99% ACC@0.3**), preserves `MMAD-MCQ 4K` (**77.12%**), and ties 13B modular pipelines on `IAD-InteractBench-600` (**94.33% routing**) with **0/224 false edits** and **35.26 dB** background PSNR.

---

## Method Overview

<div align="center">
  <img src="assets/architecture.png" alt="UniFlow-IAD Architecture and Two-Stage Training" width="96%"/>
</div>

**UniFlow-IAD** couples an understanding expert (**Und**) and a rectified-flow pixel generator (**Gen**) inside a single Mixture-of-Transformers (`SenseNova-U1.5-8B-MoT`) via shared KV prefixes:

1. **Symmetric Matched-Reference CGF (Detection & Segmentation):** Evaluates paired repair ($C_{\text{rep}}$) and preserve ($C_{\text{keep}}$) velocities on the *same* noisy latent $(z_t, t, \varepsilon)$ and *identical* normal reference bank $R$ across $t \in \{0.25, 0.45, 0.65\}$ ($2$ shared noise draws each), producing pixel map $A(u) = \mathbb{E}_{t,\varepsilon}[\|d(:, u)\|_2]$ (source-calibrated to $G_{\text{cal}}$) paired with reference-conditioned understanding log-odds ($U$).
2. **Understanding-Controlled Localized ODEs (Grounding, Synthesis & Editing):** Without external detectors, **Und** predicts normalized boxes, answers diagnostic questions, and dispatches actions gated jointly by `[ACTION: NONE|REPAIR|INJECT]` and the native `<img>` token. Valid edit triggers run a 20-step Euler ODE with 4-px raised-cosine feathering and exterior projection.
3. **Two-Stage Integer-Epoch Source Post-Training:**
   - **Stage 1 (`1.0 ep`, 1,000 steps):** Joint LoRA training (`400` Und steps × batch `64` = 25,600 trajectories interleaved with `400` repair/preserve + `200` injection flow steps × batch `48`) with exterior preservation ($\mathcal{L}_{\text{idem}}$), paired in-mask supervision ($\mathcal{L}_{\text{pair}}$), $\lambda_{\text{bg}}{=}2.0$, and bounded KV gradient scaling.
   - **Stage 2 (`1.0 ep`, 300 steps):** Anchored **Und** refinement (19,200 curated rows, `300 × 64`) with all 588 **Gen** LoRA tensors frozen ($\max|\Delta_{\text{gen}}|{=}0$), asymmetric LRs ($\text{lr}_A{=}1.5\text{e-}6, \text{lr}_B{=}9.0\text{e-}6$), KL anchoring ($\lambda_{\text{KL}}{=}1.40$), shared-KV regularization ($\lambda_{\text{KV}}{=}0.25$), and option-swap consistency ($\lambda_{\text{swap}}{=}0.25$).

---

## Main Results

All UniFlow-IAD numbers below come from **one unified Stage-2 model** (no task-specific adapters or weight switching).

### 1. Four-Suite Anomaly Detection & Pixel Segmentation (38 Categories, 8,442 Images)

Evaluated across `MVTec-AD`, `VisA`, `MVTec-LOCO`, and `GoodsAD` (3-seed 4-shot splits; single-H200 batch=1 latency).

| Method | Backbone / Signals | Protocol | I-AUROC | P-AUROC | PRO@30 | P-AP | P-F1max | ms/img |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PatchCore` | WRN-50-2 | 4-shot | 73.29 | 88.13 | 70.50 | 29.45 | 32.23 | — |
| `WinCLIP+` | CLIP ViT-L/14 | 4-shot | 70.22 | 87.83 | 71.79 | 23.61 | 29.91 | 48.5 |
| `AnomalyCLIP` | ViT-L/14@336 | 0-shot | 72.74 | 81.13 | 72.13 | 19.82 | 26.14 | — |
| `MuSc` | Transductive | 0-shot | 78.80 | 89.08 | 79.50 | 36.01 | — | — |
| `AnomalyVFM` | C-RADIOv4-H | 0-shot | 80.57 | 83.81 | 77.06 | 26.37 | 30.90 | — |
| `AnomalyDINO` | DINOv2-L | 4-shot | 79.15 | **91.70** | 77.84 | 36.13 | — | — |
| `DINOv2-L` *(frozen baseline)* | DINOv2-L (frozen) | 4-shot | 80.30 | 90.32 | 80.97 | 34.93 | 39.29 | 23.7 |
| **UniFlow-IAD (Pure CGF $G_{\text{cal}}$)** | MoT Gen only *(native)* | 4-shot | 71.56 | 79.13 | 63.99 | 20.63 | 25.49 | 845.5 |
| **UniFlow-IAD (Native $G+U$)** | MoT Gen + Und *(native)* | 4-shot | 79.48 | 79.13 | 63.99 | 20.63 | 25.49 | 967.3 |
| **UniFlow-IAD (+DINOv2-L + Und, fast)** | MoT Und + DINOv2-L | 4-shot | 82.03 | 90.32 | 80.97 | 34.93 | 39.29 | 142.3 |
| **UniFlow-IAD (+DINOv2-L + CGF)** | MoT Gen + DINOv2-L | 4-shot | 81.18 | 90.39 | **81.50** | **36.20** | **39.97** | 869.3 |
| **UniFlow-IAD (+DINOv2-L + CGF + Und)** | MoT + DINOv2-L *(gated+U)* | 4-shot | **82.28** | 90.40 | 81.49 | 36.03 | 39.86 | 987.9 |

---

### 2. Target-Free Defect Synthesis (MVTec U-13, 519 Test IDs, 5-Seed `ResNet18-UNet`)

32 synthetic defects + real normals per class under uniform 5-seed `ResNet18-UNet` training (`manifests/synth_split_178a2eb_mvtec_u13_519.json`; bold marks best target-free result per mode; `†` marks in-domain target-trained baseline).

| Mode | Method | Target-Free | Time/img | PSNR $\uparrow$ | FD $\downarrow$ | P-AUC (%) | P-AP (%) | PRO@30 (%) | I-AUC (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Unclamped* | `BAGEL-7B-MoT` | Yes | — | 9.95 | 0.738 | 60.97 ± 3.03 | 5.13 ± 0.74 | 28.52 ± 3.43 | 53.64 ± 4.93 |
| *Unclamped* | `OmniGen2` | Yes | — | 12.01 | 0.639 | 57.56 ± 4.04 | 5.01 ± 0.36 | 25.81 ± 3.15 | 55.55 ± 3.46 |
| *Unclamped* | `FLUX.2-klein-4B` | Yes | — | 18.94 | 0.476 | 60.06 ± 5.55 | 8.88 ± 1.59 | 34.51 ± 5.22 | 66.39 ± 3.36 |
| *Unclamped* | `Base SenseNova-U1.5` | Yes | **1.93 s** | 13.80 | 0.580 | 54.68 ± 4.13 | 14.32 ± 2.46 | 37.34 ± 4.67 | **73.93 ± 2.35** |
| *Unclamped* | `Anomagic`<sup>†</sup> *(in-domain)* | No | 0.44 s | 35.84 | 0.409 | 75.22 ± 2.30 | 25.38 ± 0.95 | 62.61 ± 1.55 | 77.36 ± 2.24 |
| *Unclamped* | `AnomalyAny` | Yes | 87.0 s | **33.43** | **0.423** | **67.10 ± 2.93** | **18.20 ± 1.59** | **47.10 ± 3.58** | 70.13 ± 2.26 |
| *Unclamped* | **UniFlow-IAD (unclamped)** | Yes | **1.93 s** | 17.68 | 0.544 | 59.11 ± 2.17 | 15.11 ± 0.62 | 42.69 ± 1.25 | 70.58 ± 3.37 |
| *Feathered (4-px)* | `BAGEL-7B-MoT` | Yes | — | 36.23 | 0.474 | 57.07 ± 5.54 | 18.10 ± 2.98 | 38.79 ± 6.39 | 79.56 ± 1.09 |
| *Feathered (4-px)* | `OmniGen2` | Yes | — | 38.39 | 0.445 | 56.45 ± 4.68 | 16.80 ± 1.37 | 40.63 ± 4.91 | 72.53 ± 3.01 |
| *Feathered (4-px)* | `FLUX.2-klein-4B` | Yes | — | 40.57 | 0.396 | 62.21 ± 3.54 | 20.59 ± 1.24 | 46.11 ± 2.92 | 76.96 ± 2.70 |
| *Feathered (4-px)* | `Base SenseNova-U1.5` (post-hoc / in-ODE) | Yes | 1.93 / 1.94 s | 38.02 / 41.80 | 0.464 / 0.414 | 59.48 / 63.36 | 20.15 / 22.77 | 43.39 / 51.16 | 79.26 / 80.07 |
| *Feathered (4-px)* | `Anomagic`<sup>†</sup> *(in-domain)* | No | 0.44 s | 53.39 | 0.388 | 70.55 ± 1.70 | 23.42 ± 2.65 | 56.58 ± 2.55 | 74.51 ± 2.99 |
| *Feathered (4-px)* | `AnomalyAny` | Yes | 87.0 s | **51.54** | **0.391** | 61.01 ± 3.58 | 17.36 ± 0.81 | 43.04 ± 3.95 | 71.31 ± 3.11 |
| *Feathered (4-px)* | **UniFlow-IAD (post-hoc)** | Yes | **1.93 s** | 38.38 | 0.439 | 61.60 ± 3.69 | 23.17 ± 2.40 | 49.15 ± 5.40 | 83.06 ± 1.36 |
| *Feathered (4-px)* | **UniFlow-IAD (in-ODE)** | Yes | 1.94 s | 43.12 | 0.404 | **68.75 ± 2.92** | **25.36 ± 0.97** | **53.38 ± 2.00** | **83.37 ± 1.75** |

> On **VisA All-12** (480 aligned test IDs, `manifests/synth_split_178a2eb_visa_all12_480.json`), feathered UniFlow-IAD (post-hoc) leads *all* methods (including in-domain `Anomagic`) on **P-AP (14.38%)** and **I-AUC (75.08%)**, while in-ODE projection leads target-free **P-AUC (66.06%)** and **PRO@30 (46.51%)**.

---

### 3. Held-Out Grounding (`MMAD-BBox`), Visual QA (`MMAD-MCQ 4K`), & Interactive Editing (`IAD-InteractBench-600`)

| Model | Family | MMAD Union mIoU | MMAD ACC@0.5 | MMAD ACC@0.3 | MMAD-MCQ 4K | IB-600 Routing | IB-600 False Edits $\downarrow$ | IB-600 Repair | IB-600 Inject F1 | IB-600 BG PSNR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AD-Copilot-7B-Thinking` *(+ FLUX.2)* | VLM / 2-Mod (11B) | **33.19** | 32.45 | 46.65 | **79.05** | 85.33 | 56/224 | 158/188 | **99.20** | 32.30 dB |
| `Qwen3.5-9B` *(+ FLUX.2)* | VLM / 2-Mod (13B) | 20.46 | 14.70 | 29.94 | 77.72 | **94.33** | 14/224 | 176/188 | 96.77 | 31.82 dB |
| `BAGEL-7B-MoT` | Unified UMM (7B) | 22.60 | 17.57 | 33.69 | 76.82 | 74.50 | 120/224 | 169/188 | 95.34 | 29.19 dB |
| `OmniGen2` | Unified UMM (7B) | 11.73 | 7.78 | 14.56 | 71.60 | 91.67 | **0/224** | **182/188** | 86.75 | 27.86 dB |
| `Base SenseNova-U1.5` | Unified Base (8B) | 26.63 | 23.11 | 39.03 | 77.02 | 37.33 | 0/224 *(no edits)* | 0/188 | 0.00 | — |
| `UniFlow-IAD (Stage 1, 1.0 ep)` | Unified UMM (8B) | 25.09 | 25.97 | 36.72 | 76.48 | 89.50 | 1/224 | 171/188 | 86.4 | — |
| **UniFlow-IAD (Stage 2, Ours)** | **Unified UMM (8B)** | 33.13 | **32.96** | **47.99** | 77.12 | **94.33** | **0/224** | 170/188 | 95.56 | **35.26 dB** |

---

### Qualitative Showcase & Mechanism Analyses

<div align="center">
  <img src="assets/qualitative.png" alt="Qualitative Defect Synthesis, Repair, and Hold" width="94%"/>
  <p><em>Qualitative defect synthesis (4-px feathering across held-out materials), box-guided repair on <code>pipe_fryum</code> (+24.5% vs. -0.3% shifted), and Turn-2 no-edit hold on normal <code>candle</code>.</em></p>
</div>

<details>
<summary><strong>Click to expand: Cross-Task Synergy, 9-Arm Selective Repair Controls, & Stage-2 Shared-KV Stability</strong></summary>

<br/>

<div align="center">
  <img src="assets/synergy.png" alt="Cross-Task Complementarity and Error Rescue" width="92%"/>
  <p><em><b>Signal Factorization & Mutual Error Rescue:</b> Encoder-free G+U (79.48%) beats every single branch and AnomalyDINO; U rescues 1,025 errors of V+G and V+G rescues 716 errors of U across 9,017 split evaluations (only 11 regressions).</em></p>
</div>

<br/>

<div align="center">
  <img src="assets/repair_controls.png" alt="9-Arm Controlled Multi-Defect Repair Probe" width="92%"/>
  <p><em><b>Controlled Multi-Defect Repair (120 real images, 60 MVTec-AD + 60 VisA):</b> Autonomous box-guided repair suppresses target defect energy by +11.24 pp over equal-area shifted masks (p = 5.6e-9) with 97.25% non-target retention, outperforming classical inpainting (Telea/Blur) and avoiding Ref-Paste collateral erasure.</em></p>
</div>

<br/>

<div align="center">
  <img src="assets/stage2_stability.png" alt="Stage-1 to Stage-2 Gains and Shared-KV Stability" width="92%"/>
  <p><em><b>Stage 1 &rarr; Stage 2 Anchoring & Shared-KV Stability:</b> With 588/588 Gen LoRA tensors frozen (max |&Delta;<sub>gen</sub>| = 0), Stage 2 resolves Stage 1's box-parse collapse (55.7% &rarr; 99.8%) while keeping 130 unclamped 20-step ODEs closely aligned (38.68 / 35.68 dB PSNR; SSIM 0.964 / 0.945).</em></p>
</div>

</details>

---

## Quickstart

### 1. Environment Setup

```bash
git clone https://github.com/Chihaya-Anon-chan/UniFlow-IAD.git
cd UniFlow-IAD
pip install -r requirements.txt
```

Run the offline unit test suite to verify your local environment:

```bash
PYTHONPATH=. pytest tests/
```

### 2. External Base Models & Public Datasets

Download the third-party base models and public benchmarks separately under `models/` and `data/datasets/` (or override paths via environment variables):

- **Base Backbone:** [`SenseNova/SenseNova-U1.5-8B-MoT`](https://huggingface.co/SenseNova/SenseNova-U1.5-8B-MoT) & official [`SenseNova-U1`](https://github.com/SenseNova-U1/SenseNova-U1) reference code (`models/sensenova/SenseNova-U1.5-8B-MoT`, `models/ref_code/SenseNova-U1`)
- **Optional Vision Ruler:** [`facebook/dinov2-large`](https://huggingface.co/facebook/dinov2-large) (`models/facebook/dinov2-large`)
- **Source Training Datasets (184 categories, zero target images):** `Real-IAD` and `Real-IAD_Variety` (`data/datasets/Real-IAD`, `data/datasets/Real-IAD_Variety`)
- **Held-Out Evaluation Datasets:** `MMAD` (`MVTec-AD`, `VisA`, `MVTec-LOCO`, `GoodsAD`, `DS-MVTec` under `data/datasets/MMAD`)

### 3. Download Released Weights & Verify SHA-256

Download the merged **Stage-2 BF16 LoRA adapter** (`checkpoints/uniflow_iad_stage2_lora/`, 1,176 tensors, 814.7M params) and the source-fitted **FP32 CGF calibrator** (`checkpoints/cgf_calibrator/calibrator.pt`) from Hugging Face when available, then verify integrity:

```bash
huggingface-cli download "${HF_MODEL_REPO_ID:?Set the model repository ID first}" --local-dir checkpoints
(cd checkpoints && sha256sum -c SHA256SUMS.txt)
```

### 4. Run Evaluations

```bash
# 1. Four-suite symmetric CGF detection & segmentation (38 categories, 4-shot, 3 seeds)
BENCH=detection NUM_GPUS=8 bash scripts/eval_all.sh

# 2. Target-free defect synthesis (MVTec-AD / VisA, 20-step ODE, 4-px feathering)
BENCH=synthesis SYNTH_DATASET=mvtec_ad DEVICE=cuda:0 bash scripts/eval_all.sh

# 3. Held-out visual grounding (MMAD-BBox 5,076) & diagnostic QA (MMAD-MCQ 4K)
BENCH=grounding_qa NUM_GPUS=8 bash scripts/eval_all.sh

# 4. Multi-turn interactive editing (IAD-InteractBench-600) & causal controls
BENCH=interact_controls NUM_GPUS=8 bash scripts/eval_all.sh

# Run all four primary suites sequentially
BENCH=all NUM_GPUS=8 bash scripts/eval_all.sh
```

### 5. Two-Stage Training Reproduction (Source-Only, 184 Categories)

Download the source-only training trajectories from the forthcoming dataset release into `data/`, regenerate the deterministic relational-kit scenes from public `Real-IAD` + `Real-IAD_Variety`, and run the two integer-epoch stages:

```bash
# Step 0: Regenerate deterministic relational scene assets (1,600 train + 150 dev)
DATA_ROOT=data/datasets IMAGE_ROOT=work bash scripts/prepare_relational_assets.sh

# Step 1: Stage-1 Joint Unified SFT (1.0 epoch, 1,000 steps: 400 Und + 600 Gen)
NPROC=8 UND_JSONL=data/stage1_sft_25600.jsonl OUT_DIR=work/stage1_sft \
  bash scripts/train_stage1.sh

# Step 2: Stage-2 Anchored Understanding SFT (1.0 epoch, 300 steps, 588/588 Gen frozen)
# (Set LAMBDA_KL=0.0, LAMBDA_KV=0.0, or LAMBDA_SWAP=0.0 for single-anchor ablations)
NPROC=8 INIT_ADAPTER=work/stage1_sft/ckpt_step_001000/standard_peft_export \
  TRAIN_JSONL=data/stage2_anchored_19200.jsonl OUT_DIR=work/stage2_anchored_und \
  bash scripts/train_stage2.sh
```

---

## Repository Structure

```text
UniFlow-IAD/
├── assets/                          # Paper figures & visual previews
├── audits/                          # Two-tier SHA-256 + pHash/NCC zero-leakage certificate
├── benchmarks/                      # IAD-InteractBench-600 (600 multi-turn episodes + metadata)
├── manifests/                       # Deterministic manifests (120 multi-defect repair, MVTec U-13, VisA All-12)
├── iadu/
│   ├── data/                        # Real-IAD loaders, source-only split guards & lineage checks
│   ├── eval/                        # Detection, pixel segmentation & open-benchmark metrics
│   ├── fixpoint/                    # SenseNova MoT adapter, symmetric CGF, calibrator & Stage-1 DDP trainer
│   ├── synth/                       # Procedural mask & defect utilities
│   └── train/                       # Preemption-safe atomic checkpointing
├── scripts/
│   ├── prepare_relational_assets.sh # Deterministic relational scene generator from public Real-IAD archives
│   ├── train_stage1.sh              # Stage-1 Joint Unified SFT (1.0 ep, 1,000 steps)
│   ├── train_stage2.sh              # Stage-2 Anchored Understanding SFT (1.0 ep, 300 steps, KL/KV/Swap)
│   └── eval_all.sh                  # Unified evaluation launcher (Detection / Synthesis / Grounding & QA / Interact)
├── tools/                           # Stage-2 trainer, 4-task evaluators, causal controls & zero-leakage auditor
├── tests/                           # Offline unit test suite (pytest)
├── requirements.txt
└── LICENSE                          # Apache License 2.0
```

---

## Citation

If you find **UniFlow-IAD** useful in your research, please consider citing:

```bibtex
@article{zheng2026uniflowiad,
  title   = {UniFlow-IAD: A Unified Multimodal Model for Industrial Anomaly Detection, Grounding, and Generation},
  author  = {Zheng, Haoyu and Zhu, Jiaqi and Zhang, Wenqiao and Li, Juncheng and Xiao, Jun and Zhuang, Yueting},
  journal = {arXiv preprint},
  year    = {2026}
}
```

---

## License & Acknowledgements

- Code, self-built evaluation benchmarks/manifests, and released adapter weights are licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).
- Third-party pretrained models (`SenseNova-U1.5-8B-MoT`, `DINOv2-L`) and public datasets (`Real-IAD`, `Real-IAD_Variety`, `MMAD`, `MVTec-AD`, `VisA`, `MVTec-LOCO`, `GoodsAD`) remain subject to their respective upstream licenses.
- We thank the authors of `SenseNova-U1`, `Real-IAD`, `MMAD`, and `DINOv2` for making their models and benchmarks publicly available.
