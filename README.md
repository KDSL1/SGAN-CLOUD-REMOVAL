<div align="center">

# 🛰️ SGAN Cloud Removal

### Spatial Attention-Guided Generative Adversarial Framework for Optical Satellite Image Cloud Removal

<p align="center">
  <a href="https://github.com/KDSL1/SGAN-CLOUD-REMOVAL"><img alt="GitHub Repo Size" src="https://img.shields.io/github/repo-size/KDSL1/SGAN-CLOUD-REMOVAL?style=for-the-badge&color=2ea44f"></a>
  <a href="https://github.com/KDSL1/SGAN-CLOUD-REMOVAL"><img alt="Top Language" src="https://img.shields.io/github/languages/top/KDSL1/SGAN-CLOUD-REMOVAL?style=for-the-badge&color=3776ab"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"></a>
  <a href="./LICENSE"><img alt="License" src="https://img.shields.io/github/license/KDSL1/SGAN-CLOUD-REMOVAL?style=for-the-badge&color=blue"></a>
</p>

<p align="center">
  <a href="https://github.com/KDSL1/SGAN-CLOUD-REMOVAL/stargazers"><img alt="GitHub Stars" src="https://img.shields.io/github/stars/KDSL1/SGAN-CLOUD-REMOVAL?style=social"></a>
  <a href="https://github.com/KDSL1/SGAN-CLOUD-REMOVAL/network/members"><img alt="GitHub Forks" src="https://img.shields.io/github/forks/KDSL1/SGAN-CLOUD-REMOVAL?style=social"></a>
  <a href="https://github.com/KDSL1/SGAN-CLOUD-REMOVAL/watchers"><img alt="GitHub Watchers" src="https://img.shields.io/github/watchers/KDSL1/SGAN-CLOUD-REMOVAL?style=social"></a>
</p>

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-installation">Installation</a> •
  <a href="#-dataset-preparation">Dataset</a> •
  <a href="#-usage">Usage</a> •
  <a href="#-benchmarks--visual-results">Benchmarks</a> •
  <a href="#-research-team">Team</a> •
  <a href="#-citation">Citation</a>
</p>

</div>

---

## 🌍 Overview

Optical remote sensing imagery is foundational to environmental monitoring, national security, urban planning, and meteorological science. However, atmospheric interference—particularly **thin clouds**, **thick clouds**, and **cloud shadows**—frequently degrades satellite observations and blocks underlying terrain information.

**SGAN Cloud Removal** implements a **Spatial Attention Generative Adversarial Network (SpA GAN)** that embeds a local-to-global spatial attention mechanism directly into an adversarial image-to-image translation framework. Inspired by the human visual system, the network explicitly localizes cloud-contaminated pixels via four-directional recurrent attention and concentrates reconstruction capacity on obscured regions—delivering crisp, structurally faithful cloud-free imagery without distorting unobstructed terrain.

### ✨ Key Highlights

- **Local-to-Global Spatial Attention (SAM):** Two-round, four-directional Identity-initialized RNNs (IRNNs) scan up, down, left, and right to capture both local texture cues and global scene context.
- **Negative Residual Cloud Suppression (SARB):** Attention-guided residual blocks remove cloud layers progressively across four stages while preserving clear background features.
- **Composite Multi-Task Objective:** Jointly optimizes conditional adversarial realism ($\mathcal{L}_{\text{cGAN}}$), per-pixel radiometric fidelity ($\mathcal{L}_{L_1}$), and explicit cloud-mask attention supervision ($\mathcal{L}_{\text{Att}}$).
- **Pretrained Checkpoints Included:** Ready-to-run 200-epoch weights for both **RICE1** (thin clouds) and **RICE2** (thick clouds & shadows).
- **State-of-the-Art Benchmark Gains:** Outperforms Conditional GAN and CycleGAN by **+3.69 dB / +4.35 dB** on RICE1 and **+2.98 dB / +4.46 dB** on RICE2.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["Cloudy Satellite Input"] --> B["Conv + 3× Residual Blocks"]
    B --> C["4× Spatial Attentive Blocks (SAB)"]
    C --> D["2× Residual Blocks + Conv"]
    D --> E["Cloudless Output"]
    C -. "2-Round 4-Dir IRNN (SAM)" .-> F["2D Spatial Attention Map (A)"]
    F -. "Guides Negative Residuals (SARB)" .-> C
    E --> G["CNN Discriminator (C-B-R)"]
    G --> H["Real / Fake"]
```

### 1. Generator — Spatial Attentive Network (`models/gen/SPANet.py`)
The generator extracts shallow features through an initial convolutional layer and three standard residual blocks, processes them across **four sequential Spatial Attentive Blocks (SABs)**, and reconstructs the clean surface with two residual blocks and a final convolution. Each SAB pairs a **Spatial Attentive Module (SAM)** with three **Spatial Attentive Residual Blocks (SARBs)**.

<div align="center">
  <img src="./readme_images/SPANet.jpg" alt="SPANet Generator Architecture" width="90%">
  <p><em>SPANet generator pipeline featuring Spatial Attentive Blocks (SAB), Spatial Attentive Residual Blocks (SARB), and four-directional IRNN Spatial Attentive Modules (SAM).</em></p>
</div>

### 2. Discriminator — Convolutional Classifier (`models/dis/dis.py`)
The discriminator is a convolutional network built from stacked **Convolution (C)**, **Batch Normalization (B)**, and **Leaky ReLU (R)** layers that distinguishes ground-truth cloudless scenes from synthesized reconstructions.

<div align="center">
  <img src="./readme_images/dis.jpg" alt="SpA GAN Discriminator Architecture" width="75%">
  <p><em>Convolutional discriminator architecture (C: Conv, B: BatchNorm, R: Leaky ReLU).</em></p>
</div>

### 3. Composite Loss Function
SpA GAN is trained end-to-end with a three-part objective:

$$\mathcal{L}_{\text{SpA}} = \arg\min_{G}\max_{D}\,\mathcal{L}_{\text{cGAN}}(G, D) + \mathcal{L}_{L_1}(G) + \mathcal{L}_{\text{Att}}$$

- **Conditional Adversarial Loss:**
  $$\mathcal{L}_{\text{cGAN}}(G, D) = \mathbb{E}_{x,y \sim p_{\text{data}}(x,y)}[\log D(x, y)] + \mathbb{E}_{x \sim p_{\text{data}}(x),\, z \sim p_z(z)}[\log(1 - D(x, G(x, z)))]$$
- **Pixel-Wise $L_1$ Reconstruction Loss** ($\lambda_c = 1$):
  $$\mathcal{L}_{L_1}(G) = \frac{1}{CHW}\sum_{c=1}^{C}\sum_{v=1}^{H}\sum_{u=1}^{W}\lambda_c \left| I_{\text{gt}}(u, v, c) - G(I_{\text{in}})(u, v, c) \right|$$
- **Spatial Attention Loss** (where $A$ is the predicted attention map and $M = |I_{\text{in}} - I_{\text{gt}}|_1$ is the cloud mask):
  $$\mathcal{L}_{\text{Att}} = \| A - M \|_{2}^{2}$$

---

## 📁 Repository Structure

```text
SGAN-CLOUD-REMOVAL/
├── config.yml                       # Training & dataset hyperparameters
├── train.py                         # End-to-end SpA GAN training script
├── predict.py                       # Batch inference + attention heatmap export
├── demo.py                          # Single-image interactive cloud removal demo
├── eval.py                          # PSNR / SSIM evaluation routines
├── data_manager.py                  # PyTorch Dataset loaders (train/val/test)
├── log_report.py                    # Training metrics & checkpoint logger
├── utils.py                         # GPU management, image saving, heatmap utils
├── models/
│   ├── gen/SPANet.py                # SPANet generator (SAB, SAM, SARB, IRNN)
│   ├── dis/dis.py                   # Convolutional discriminator
│   ├── layers.py                    # Custom convolutional & residual layers
│   └── models_utils.py              # Weight initialization & helper utilities
├── pretrained_models/
│   ├── RICE1/                       # Pretrained 200-epoch model & config (Thin Clouds)
│   └── RICE2/                       # Pretrained 200-epoch model & config (Thick Clouds)
├── data/RICE_DATASET/               # Dataset folder structure & train/test split lists
└── readme_images/                   # Architecture diagrams & qualitative result previews
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.7+
- PyTorch with CUDA support (recommended for training and fast inference)

### Setup
```bash
# 1. Clone this repository
git clone https://github.com/KDSL1/SGAN-CLOUD-REMOVAL.git
cd SGAN-CLOUD-REMOVAL

# 2. Create and activate a virtual environment (optional)
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

# 3. Install core dependencies
pip install torch torchvision numpy opencv-python pyyaml tqdm attrdict matplotlib scikit-image
```

---

## 📦 Dataset Preparation

This project is evaluated on the open-source **RICE (Remote Sensing Image Cloud Removing)** dataset:

| Subset | Source | Resolution | Total Samples | Train / Test Split | Cloud Characteristics |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **RICE1** | Google Earth | 512 × 512 | 500 pairs | 400 / 100 | Predominantly thin clouds |
| **RICE2** | Landsat 8 OLI/TIRS | 512 × 512 | 736 groups | 588 / 148 | Thick clouds & cloud shadows |

Download the dataset from the [Official RICE Repository](https://github.com/BUPTLdy/RICE_DATASET) or [Google Drive](https://drive.google.com/file/d/1Tsm9qEugNyDKLe4bu06e-2IqEhENu64D/view?usp=sharing), and place the images into the following directory layout:

```text
data/
└── RICE_DATASET/
    ├── RICE1/
    │   ├── cloudy_image/    # 0.png, 1.png, ...
    │   ├── ground_truth/    # 0.png, 1.png, ...
    │   ├── train_list.txt
    │   └── test_list.txt
    └── RICE2/
        ├── cloudy_image/    # 0.png, 1.png, ...
        └── ground_truth/    # 0.png, 1.png, ...
```

---

## 🚀 Usage

### 1. Training
Edit `config.yml` to configure dataset paths, GPU IDs, and training hyperparameters:

| Parameter | Default | Description |
| :--- | :---: | :--- |
| `datasets_dir` | `./data/RICE_DATASET/RICE1/` | Path containing `cloudy_image/` and `ground_truth/` |
| `epoch` | `200` | Total training epochs |
| `batchsize` | `1` | Mini-batch size |
| `lr` | `0.0004` | Initial learning rate (Adam, $\beta_1 = 0.5$) |
| `width` / `height` | `512` / `512` | Input and output spatial resolution |
| `lamb` | `100` | Weighting factor for pixel-wise $L_1$ loss |
| `snapshot_interval` | `50` | Checkpoint save frequency (in epochs) |

Start training:
```bash
python train.py
```

### 2. Batch Inference & Attention Map Generation
Use `predict.py` with the included pretrained weights to generate side-by-side **Cloudy Input | Cloudless Output | Spatial Attention Heatmap** visualizations:

```bash
# Inference on RICE1 (Thin Clouds)
python predict.py \
  --config ./pretrained_models/RICE1/config.yml \
  --test_dir ./data/RICE_DATASET/RICE1/cloudy_image \
  --out_dir ./results/rice1_pred \
  --pretrained ./pretrained_models/RICE1/gen_model_epoch_200.pth \
  --cuda

# Inference on RICE2 (Thick Clouds)
python predict.py \
  --config ./pretrained_models/RICE2/config.yml \
  --test_dir ./data/RICE_DATASET/RICE2/cloudy_image \
  --out_dir ./results/rice2_pred \
  --pretrained ./pretrained_models/RICE2/gen_model_epoch_200.pth \
  --cuda
```

### 3. Single-Image Interactive Demo
Run cloud removal on a single satellite image and inspect the result immediately:
```bash
python demo.py \
  --test_filepath ./path/to/cloudy_image.png \
  --pretrained ./pretrained_models/RICE1/gen_model_epoch_200.pth \
  --cuda
```

### Pretrained Checkpoints

| Dataset | Checkpoint Path | Config Path | Epochs |
| :--- | :--- | :--- | :---: |
| **RICE1** | [`pretrained_models/RICE1/gen_model_epoch_200.pth`](./pretrained_models/RICE1/gen_model_epoch_200.pth) | [`config.yml`](./pretrained_models/RICE1/config.yml) | 200 |
| **RICE2** | [`pretrained_models/RICE2/gen_model_epoch_200.pth`](./pretrained_models/RICE2/gen_model_epoch_200.pth) | [`config.yml`](./pretrained_models/RICE2/config.yml) | 200 |

---

## 📊 Benchmarks & Visual Results

### Quantitative Comparison (PSNR & SSIM)

| Model | RICE1 PSNR (dB) ↑ | RICE1 SSIM ↑ | RICE2 PSNR (dB) ↑ | RICE2 SSIM ↑ |
| :--- | :---: | :---: | :---: | :---: |
| Conditional GAN | 26.547 | 0.903 | 25.386 | 0.811 |
| CycleGAN | 25.880 | 0.893 | 23.910 | 0.793 |
| **SpA GAN (Ours)** | **30.232** *(+3.685)* | **0.954** *(+0.051)* | **28.368** *(+2.982)* | **0.906** *(+0.095)* |

### Attention Map & Reconstruction Previews
*Left to right: Cloudy Input · Learned Spatial Attention Heatmap · SpA GAN Output · Cloudless Ground Truth*

<div align="center">
  <img src="./readme_images/test_0000.png" alt="Sample Cloud Removal Result 1" width="95%">
  <br><br>
  <img src="./readme_images/test_0026.png" alt="Sample Cloud Removal Result 2" width="95%">
</div>

### Qualitative Comparison on RICE1 (Thin Clouds)
*Left to right: Cloudy Input · Conditional GAN · CycleGAN · SpA GAN · Ground Truth*

<div align="center">
  <img src="./readme_images/rice1_result.png" alt="RICE1 Qualitative Comparison" width="95%">
</div>

### Qualitative Comparison on RICE2 (Thick Clouds)
*Left to right: Cloudy Input · Conditional GAN · CycleGAN · SpA GAN · Ground Truth*

<div align="center">
  <img src="./readme_images/rice2_result.png" alt="RICE2 Qualitative Comparison" width="95%">
</div>

---

## 👥 Research Team

**Department of Allied Computer Science & Engineering**  
*Vignan's Lara Institute of Technology & Science, Vadlamudi, Guntur, India*

- **Kattepogu Venkata Subba Rao**
- **Kara Divya Sreelekha**
- **Mattapalli Kavya**
- **Chinthalapudi Sai**
- **Nenavathu Mahesh Naik**

---

## 📚 Citation & Acknowledgements

This codebase builds upon the foundational **SpA GAN** architecture and **SPANet** spatial attention design. If you use this repository or reference the underlying method in your research, please cite:

```bibtex
@article{Pan2020SpAGAN,
  title   = {Cloud Removal for Remote Sensing Imagery via Spatial Attention Generative Adversarial Network},
  author  = {Heng Pan},
  journal = {arXiv preprint arXiv:2009.13015},
  year    = {2020}
}
```

- Original SpA-GAN implementation by [Heng Pan](https://github.com/Penn000/SpA-GAN_for_cloud_removal).
- Spatial Attentive Network (SPANet) backbone inspired by [Wang et al. (CVPR 2019)](https://github.com/stevewongv/SPANet).
- Benchmark evaluation performed on the [RICE Dataset](https://github.com/BUPTLdy/RICE_DATASET).

---

## 📄 License

This project is released under the **MIT License** — see the [LICENSE](./LICENSE) file for details.
