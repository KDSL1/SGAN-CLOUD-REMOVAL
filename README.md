<div align="center">

<a href="https://github.com/KDSL1/SGAN-CLOUD-REMOVAL">
  <img src="./readme_images/hero_banner.svg" alt="SGAN Cloud Removal Banner" width="100%">
</a>

<br>

<p>
  <img alt="Repo Size" src="https://img.shields.io/github/repo-size/KDSL1/SGAN-CLOUD-REMOVAL?style=flat-square&label=SIZE&color=0ea5e9">
  <img alt="Language" src="https://img.shields.io/github/languages/top/KDSL1/SGAN-CLOUD-REMOVAL?style=flat-square&label=LANG&color=6366f1">
  <img alt="Framework" src="https://img.shields.io/badge/STACK-PyTorch-ee4c2c?style=flat-square">
  <img alt="Benchmarks" src="https://img.shields.io/badge/DATA-RICE1%20%7C%20RICE2-14b8a6?style=flat-square">
  <img alt="License" src="https://img.shields.io/github/license/KDSL1/SGAN-CLOUD-REMOVAL?style=flat-square&label=LICENSE&color=f59e0b">
</p>

<p>
  <sub><b>SEE THROUGH THE ATMOSPHERE.</b> &nbsp;·&nbsp; Spatial attention meets adversarial synthesis for 512 × 512 optical satellite restoration.</sub>
</p>

</div>

---

<table>
<tr>
<td width="50%" valign="top">

### `00 // THE BOTTLENECK`
Earth-observing optical sensors deliver sharp geometry and rich spectral detail—until weather intervenes. Semi-transparent haze blurs land boundaries, dense cloud decks wipe out surface radiance outright, and cast shadows corrupt downstream analytics. Classical filtering pipelines lean on fragile hand-tuned priors, while naive adversarial translators either smear fine texture or fracture spatial continuity.

</td>
<td width="50%" valign="top">

### `00 // THE RESPONSE`
**SGAN Cloud Removal** reframes de-clouding as *selective, attention-directed restoration*. Rather than treating every pixel alike, a **Spatial Attentive Network (SPANet)** sweeps each feature map in four cardinal directions, drafts an explicit cloud-probability heatmap, and subtracts atmospheric interference strictly where occlusion lives—leaving clear terrain faithfully intact.

</td>
</tr>
</table>

> **Core Finding:** Paired attention supervision pushes reconstruction quality to **30.232 dB PSNR / 0.954 SSIM** under thin clouds (**RICE1**) and **28.368 dB PSNR / 0.906 SSIM** under heavy cloud cover (**RICE2**)—delivering decisive margins over both Conditional GAN and CycleGAN baselines.

---

### `INDEX // FLIGHT PLAN`

| Sector | Section | What You Will Find |
| :---: | :--- | :--- |
| `01` | [Signal Flow & Engine Architecture](#01--signal-flow--engine-architecture) | End-to-end pipeline SVG, SPANet mechanics, PatchGAN critic & training losses |
| `02` | [Benchmark Telemetry](#02--benchmark-telemetry) | Interactive vector chart, PSNR/SSIM matrix & error-margin analysis |
| `03` | [Visual Proof Gallery](#03--visual-proof-gallery) | Attention heatmaps alongside RICE1 thin-cloud & RICE2 thick-cloud panels |
| `04` | [Quick-Start Flight Manual](#04--quick-start-flight-manual) | Environment setup, RICE staging, training, batch inference & live demo |
| `05` | [Pretrained Checkpoints & Config](#05--pretrained-checkpoints--config) | Ready-to-deploy 200-epoch weights and `config.yml` parameter sheet |
| `06` | [Research Group & Provenance](#06--research-group--provenance) | Contributors, institutional credit, BibTeX citation & MIT license |

---

## `01 // Signal Flow & Engine Architecture`

<p align="center">
  <img src="./readme_images/architecture_overview.svg" alt="End-to-End SGAN Architecture Overview" width="100%">
</p>

Instead of relying on an opaque encoder-decoder, **SpA GAN** splits cloud removal into three disciplined operations implemented across `models/gen/SPANet.py`, `models/dis/dis.py`, and `train.py`:

| Stage | Module | Role Inside the Pipeline |
| :---: | :--- | :--- |
| **Encode** | Initial `Conv` + `3× Residual Blocks` | Extracts clean low-level edge, coastline, and parcel representations from raw `3×512×512` RGB observations. |
| **Locate & Suppress** | `4× Spatial Attentive Blocks (SAB)` | Each SAB executes a **Spatial Attentive Module (SAM)** using **two stacked four-directional `irnn_layer` sweeps** (↑ ↓ ← →) modulated by sigmoid directional weights to propagate local cues into global context—emitting a 2D attention mask $A$ that drives **3× SARB negative residual updates**. |
| **Reconstruct & Audit** | `2× Residual + Conv` · **Dual-Branch PatchGAN** | Rebuilds cloud-free pixels while a conditional PatchGAN critic encodes the cloudy input and candidate target separately (`32 + 32 → 64 → 128 → 256 → 512 → 1`), judging realism over local spatial patches. |

<details>
<summary><b>▸ Inspect Original Layer Schematics (SPANet &amp; Discriminator)</b></summary>
<br>
<p align="center">
  <img src="./readme_images/SPANet.jpg" alt="SPANet Detailed Layer Diagram" width="90%">
  <br><sub><b>SPANet Generator:</b> Feature extraction, four progressive SAB stages, and final background reconstruction (<code>models/gen/SPANet.py</code>).</sub>
</p>
<br>
<p align="center">
  <img src="./readme_images/dis.jpg" alt="Discriminator Detailed Layer Diagram" width="72%">
  <br><sub><b>Conditional Discriminator:</b> Stacked Convolution (<b>C</b>), Batch Normalization (<b>B</b>), and Leaky ReLU (<b>R</b>) layers (<code>models/dis/dis.py</code>).</sub>
</p>
</details>

<details>
<summary><b>▸ Expand Training Objective &amp; Loss Formulation (Matches <code>train.py</code>)</b></summary>
<br>

Training optimizes a balanced three-term objective with Adam (`lr = 0.0004`, `betas = (0.5, 0.999)`, `weight_decay = 1e-5`):

$$\mathcal{L}_{G} = \mathcal{L}_{\text{adv}} + \lambda \cdot \mathcal{L}_{L_1} + \mathcal{L}_{\text{Att}}$$

1. **Softplus Conditional Adversarial Loss** — Discriminator evaluates paired inputs `(cloudy, target)` using numerically stable softplus logits over the patch output grid ($W \times H$):
   $$\mathcal{L}_{D} = \frac{1}{BWH}\sum \operatorname{softplus}(D(I_{\text{in}}, G(I_{\text{in}}))) + \operatorname{softplus}(-D(I_{\text{in}}, I_{\text{gt}}))$$
   $$\mathcal{L}_{\text{adv}} = \frac{1}{BWH}\sum \operatorname{softplus}(-D(I_{\text{in}}, G(I_{\text{in}})))$$
2. **Weighted Radiometric $L_1$ Loss** ($\lambda = 100$ in `config.yml`) — Enforces pixel-faithful color and geometry alignment against the cloudless reference $I_{\text{gt}}$:
   $$\mathcal{L}_{L_1} = \left\| I_{\text{gt}} - G(I_{\text{in}}) \right\|_{1}$$
3. **Explicit Attention MSE Loss** — Anchors the predicted 2D attention map $A$ directly onto the ground-truth cloud difference mask $M$:
   $$\mathcal{L}_{\text{Att}} = \left\| A - M \right\|_{2}^{2}$$

</details>

---

## `02 // Benchmark Telemetry`

<p align="center">
  <img src="./readme_images/benchmark_chart.svg" alt="PSNR and SSIM Benchmark Comparison Chart" width="100%">
</p>

All models were benchmarked on the public **RICE** test splits after **200 epochs** (`batchsize = 1`, `lr = 0.0004`). Higher scores denote tighter radiometric and structural fidelity.

| Regime | Dataset Split | CycleGAN | Conditional GAN | **SpA GAN (Ours)** | Gain vs. cGAN | Gain vs. CycleGAN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Thin Clouds** | RICE1 · `PSNR (dB)` ↑ | 25.880 | 26.547 | **30.232** | **`+3.685 dB`** | **`+4.352 dB`** |
| **Thin Clouds** | RICE1 · `SSIM` ↑ | 0.893 | 0.903 | **0.954** | **`+0.051`** | **`+0.061`** |
| **Thick Clouds** | RICE2 · `PSNR (dB)` ↑ | 23.910 | 25.386 | **28.368** | **`+2.982 dB`** | **`+4.458 dB`** |
| **Thick Clouds** | RICE2 · `SSIM` ↑ | 0.793 | 0.811 | **0.906** | **`+0.095`** | **`+0.113`** |

> **Why It Matters:** CycleGAN lags farthest behind because unpaired cycle consistency lacks direct pixel alignment cues. Conditional GAN stabilizes coarse layout yet blurs fine detail under dense cloud banks. Adding explicit **local-to-global spatial attention** sharpens both structural boundaries (**+0.095 SSIM** on RICE2) and pixel fidelity across every tested regime.

---

## `03 // Visual Proof Gallery`

### `A · Attention Heatmaps & Single-Scene Recovery`
<sub>Sequence from left to right: <b>Cloudy Input</b> &nbsp;→&nbsp; <b>Learned Attention Map</b> (warmer = denser cloud focus) &nbsp;→&nbsp; <b>SpA GAN Output</b> &nbsp;→&nbsp; <b>Ground Truth</b></sub>

<p align="center">
  <img src="./readme_images/test_0000.png" alt="Cloud Removal Sample 0000" width="96%">
  <br><br>
  <img src="./readme_images/test_0026.png" alt="Cloud Removal Sample 0026" width="96%">
</p>

### `B · Head-to-Head Model Comparisons`
<sub>Sequence from left to right: <b>Cloudy Input</b> &nbsp;·&nbsp; <b>Conditional GAN</b> &nbsp;·&nbsp; <b>CycleGAN</b> &nbsp;·&nbsp; <b>SpA GAN (Ours)</b> &nbsp;·&nbsp; <b>Ground Truth</b></sub>

<table>
<tr>
<td align="center"><b>RICE1 — Semi-Transparent Thin Cloud Removal</b> (Google Earth · 512 × 512)</td>
</tr>
<tr>
<td><img src="./readme_images/rice1_result.png" alt="RICE1 Qualitative Comparison" width="100%"></td>
</tr>
<tr>
<td align="center"><b>RICE2 — Dense Thick Cloud &amp; Shadow Reconstruction</b> (Landsat 8 OLI/TIRS · 512 × 512)</td>
</tr>
<tr>
<td><img src="./readme_images/rice2_result.png" alt="RICE2 Qualitative Comparison" width="100%"></td>
</tr>
</table>

---

## `04 // Quick-Start Flight Manual`

<table>
<tr>
<td width="50%" valign="top">

**`STEP 01` · Clone &amp; Install Stack**
```bash
git clone https://github.com/KDSL1/SGAN-CLOUD-REMOVAL.git
cd SGAN-CLOUD-REMOVAL

python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install torch torchvision numpy opencv-python \
  pyyaml tqdm attrdict matplotlib scikit-image
```

</td>
<td width="50%" valign="top">

**`STEP 02` · Stage RICE Benchmark**

Fetch the open-source dataset from [BUPTLdy/RICE_DATASET](https://github.com/BUPTLdy/RICE_DATASET) or [Google Drive](https://drive.google.com/file/d/1Tsm9qEugNyDKLe4bu06e-2IqEhENu64D/view?usp=sharing):

| Subset | Source | Size | Split |
| :--- | :--- | :---: | :---: |
| **RICE1** | Google Earth | 500 pairs | 400 train / 100 test |
| **RICE2** | Landsat 8 | 736 groups | 588 train / 148 test |

Drop PNG pairs into `data/RICE_DATASET/<SUBSET>/cloudy_image/` and `ground_truth/`.

</td>
</tr>
<tr>
<td width="50%" valign="top">

**`STEP 03` · Train From Scratch**
```bash
# Adjust dataset path, GPU ID, epochs, or lamb in config.yml
python train.py
```
<sub>Each run auto-increments a job folder under <code>results/000001/</code>, archives the exact <code>config.yml</code>, logs loss curves, and writes snapshots every 50 epochs.</sub>

</td>
<td width="50%" valign="top">

**`STEP 04` · Single-Image Live Demo**
```bash
python demo.py \
  --test_filepath ./path/to/cloudy.png \
  --pretrained ./pretrained_models/RICE1/gen_model_epoch_200.pth \
  --cuda
```
<sub>Displays a live horizontal strip: Input · Cloud-Free Reconstruction · Attention Heatmap.</sub>

</td>
</tr>
</table>

### Batch Evaluation &amp; Attention Export (`predict.py`)

```bash
# RICE1 (Thin Clouds)
python predict.py \
  --config ./pretrained_models/RICE1/config.yml \
  --test_dir ./data/RICE_DATASET/RICE1/cloudy_image \
  --out_dir ./results/rice1_pred \
  --pretrained ./pretrained_models/RICE1/gen_model_epoch_200.pth \
  --cuda

# RICE2 (Thick Clouds)
python predict.py \
  --config ./pretrained_models/RICE2/config.yml \
  --test_dir ./data/RICE_DATASET/RICE2/cloudy_image \
  --out_dir ./results/rice2_pred \
  --pretrained ./pretrained_models/RICE2/gen_model_epoch_200.pth \
  --cuda
```

---

## `05 // Pretrained Checkpoints & Config`

Ready-to-run 200-epoch generator weights ship directly inside this repository:

| Profile | Weights | Config File | Regime |
| :--- | :--- | :--- | :--- |
| **`RICE1-200e`** | [`pretrained_models/RICE1/gen_model_epoch_200.pth`](./pretrained_models/RICE1/gen_model_epoch_200.pth) | [`RICE1/config.yml`](./pretrained_models/RICE1/config.yml) | Thin / semi-transparent clouds |
| **`RICE2-200e`** | [`pretrained_models/RICE2/gen_model_epoch_200.pth`](./pretrained_models/RICE2/gen_model_epoch_200.pth) | [`RICE2/config.yml`](./pretrained_models/RICE2/config.yml) | Dense thick clouds & shadows |

<details>
<summary><b>▸ Open <code>config.yml</code> Control Sheet</b></summary>
<br>

| Key | Default | Meaning |
| :--- | :---: | :--- |
| `datasets_dir` | `./data/RICE_DATASET/RICE1/` | Root directory holding `cloudy_image/` and `ground_truth/` |
| `validation_size` | `0.2` | Fraction of training pool reserved for per-epoch validation |
| `epoch` | `200` | Total adversarial training epochs |
| `batchsize` / `validation_batchsize` | `1` / `1` | Mini-batch sizing for train and validation loaders |
| `width` / `height` | `512` / `512` | Input/output spatial patch resolution |
| `lr` / `beta1` | `0.0004` / `0.5` | Adam learning rate and first-moment decay |
| `lamb` | `100` | Multiplier applied to pixel-wise $L_1$ loss |
| `minimax` | `1` | Discriminator update cadence (every `minimax` epochs) |
| `snapshot_interval` | `50` | Checkpoint & visual comparison dump frequency |
| `manualSeed` | `0` | Deterministic RNG seed for reproducible splits |

</details>

<details>
<summary><b>▸ Open Complete Repository Blueprint</b></summary>
<br>

```text
SGAN-CLOUD-REMOVAL/
├── config.yml                         # Central YAML experiment configuration
├── train.py                           # End-to-end SpA GAN adversarial trainer
├── predict.py                         # Folder-level inference + heatmap exporter
├── demo.py                            # Interactive single-image viewer
├── eval.py                            # MSE / PSNR / SSIM validation loop
├── data_manager.py                    # PyTorch Dataset loaders & mask builder
├── log_report.py                      # Training/validation curve serializer
├── utils.py                           # Device setup, checkpointing & colormaps
├── models/
│   ├── gen/SPANet.py                  # Generator: Bottleneck, IRNN, Attention, SAM, SAB
│   ├── dis/dis.py                     # Dual-branch conditional PatchGAN discriminator
│   ├── layers.py                      # CBR building blocks
│   └── models_utils.py                # Weight initialization helpers
├── pretrained_models/
│   ├── RICE1/                         # Thin-cloud checkpoint + config.yml
│   └── RICE2/                         # Thick-cloud checkpoint + config.yml
├── data/RICE_DATASET/                 # Split manifests (train_list.txt, test_list.txt)
└── readme_images/                     # Vector telemetry banners, charts & visual results
```

</details>

---

## `06 // Research Group & Provenance`

<table>
<tr>
<td align="center" colspan="5">
<b>Department of Allied Computer Science &amp; Engineering</b><br>
<sub>Vignan's Lara Institute of Technology &amp; Science · Vadlamudi, Guntur, India</sub>
</td>
</tr>
<tr>
<td align="center" width="20%"><sub><b>Kattepogu Venkata<br>Subba Rao</b></sub></td>
<td align="center" width="20%"><sub><b>Kara Divya<br>Sreelekha</b></sub></td>
<td align="center" width="20%"><sub><b>Mattapalli<br>Kavya</b></sub></td>
<td align="center" width="20%"><sub><b>Chinthalapudi<br>Sai</b></sub></td>
<td align="center" width="20%"><sub><b>Nenavathu Mahesh<br>Naik</b></sub></td>
</tr>
</table>

<details>
<summary><b>▸ BibTeX Citation &amp; Upstream Acknowledgements</b></summary>
<br>

This repository packages and documents the **SpA GAN** cloud removal pipeline originally introduced by **Heng Pan** (`arXiv:2009.13015`), building on the **SPANet** attention backbone (`Wang et al., CVPR 2019`) and evaluated on **RICE** (`Lin et al., 2019`).

```bibtex
@article{Pan2020SpAGAN,
  title   = {Cloud Removal for Remote Sensing Imagery via Spatial Attention Generative Adversarial Network},
  author  = {Heng Pan},
  journal = {arXiv preprint arXiv:2009.13015},
  year    = {2020}
}
```

- Upstream implementation: [Penn000/SpA-GAN_for_cloud_removal](https://github.com/Penn000/SpA-GAN_for_cloud_removal)
- Spatial attentive backbone: [stevewongv/SPANet](https://github.com/stevewongv/SPANet)
- Benchmark dataset: [BUPTLdy/RICE_DATASET](https://github.com/BUPTLdy/RICE_DATASET)

</details>

---

<div align="center">

<sub>Released under the <a href="./LICENSE"><b>MIT License</b></a> &nbsp;·&nbsp; <a href="https://github.com/KDSL1/SGAN-CLOUD-REMOVAL">github.com/KDSL1/SGAN-CLOUD-REMOVAL</a> &nbsp;·&nbsp; Optical Cloud Removal Research</sub>

</div>
