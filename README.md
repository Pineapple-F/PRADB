# Trust the Prior but Not Everywhere: Adaptive Diffusion Bridge for Long-Horizon Irregular Multivariate Time Series Forecasting

### 🔥 News
- **[2026-12]**: 🚀 We released the official PyTorch implementation of **PRADB** (AAAI 2027).

## 🌟 Overview

**PRADB** (Prior-Reliability-Adaptive Diffusion Bridge) is a diffusion generative framework for long-horizon irregular multivariate time series forecasting. Rather than trusting structural priors uniformly across all variables and forecast steps, PRADB extracts structural priors from irregular history, estimates variable–position prior reliability from historical and structural evidence, and uses this reliability to adapt prior guidance along the diffusion bridge path.

<div align="center">
  <img src="assets/framework.png" alt="PRADB Framework" width="100%">
</div>

## 🛠️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/Pineapple-F/PRADB.git
cd PRADB
```

### 2. Install dependencies

Using `conda`:

```bash
conda env create -f environment.yml
conda activate pradb-aaai27
```

Or using `pip`:

```bash
pip install -r requirements.txt
```

## 🚀 Training & Evaluation

### Step 1: Prepare Data

Download the eight irregular multivariate benchmarks from [Time-IMM](https://github.com/blacksnail789521/Time-IMM) and place them under `./data/`:

<div align="center">

| Dataset | Vars. | Window | Length | Missing Rate |
| :--- | :---: | :---: | :---: | :---: |
| **CESNET** | 10 | 7d → 7d | 161 → 161 | 7.4% |
| **ClusterTrace** | 11 | 12h → 12h | 228 → 228 | 58.2% |
| **GDELT** | 5 | 14d → 14d | 292 → 292 | 66.6% |
| **ILINet** | 11 | 36w → 36w | 37 → 37 | 30.1% |
| **RepoHealth** | 10 | 31d → 31d | 31 → 31 | 35.0% |
| **StudentLife** | 9 | 31d → 31d | 31 → 31 | 37.7% |
| **FNSPID** | 6 | 93d → 93d | 66 → 66 | 4.5% |
| **EPA-Air** | 4 | 14d → 14d | 336 → 336 | 76.4% |

</div>

```text
data/
├── CESNET/
├── ClusterTrace/
├── EPA-Air/
├── FNSPID/
├── GDELT/
├── ILINet/
├── RepoHealth/
└── StudentLife/
```

### Step 2: Run Training and Evaluation

Run a single dataset:

```bash
python train.py --datasets ILINet --seeds 1 --device 0
```

Reproduce the full 8-dataset × 5-seed benchmark (MSE, MAE, and 20-sample Brownian bridge CRPS):

```bash
python train.py \
  --datasets all \
  --seeds 1 2 3 4 5 \
  --eval_samples 20 \
  --device 0 \
  --out runs/results.json
```

### Key Arguments
- `--datasets`: Dataset name(s) or `all` (default: `ILINet`).
- `--seeds`: Random seed(s) for evaluation (default: `1`).
- `--data_root`: Root directory containing the Time-IMM datasets (default: `./data`).
- `--device`: Device to run on: `cpu`, `mps`, or CUDA GPU index such as `0` (default: `cpu`).
- `--epochs` / `--patience` / `--batch_size`: Training schedule (default: `300` / `15` / `8`).
- `--eval_samples`: Number of reverse Brownian bridge trajectories for empirical CRPS (default: `20`).
- `--out`: Optional JSON file path to save evaluation metrics.

## 📚 Citation

If you find our work helpful, please cite:

```bibtex
@inproceedings{xu2027pradb,
  title     = {Trust the Prior but Not Everywhere: Adaptive Diffusion Bridge for Long-Horizon Irregular Multivariate Time Series Forecasting},
  author    = {Xu, Zifeng and Xue, Xin and Chen, Tianyu and Xu, Runhua and Zhou, Haoyi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## 🙏 Acknowledgements

We thank the authors of [Time-IMM](https://github.com/blacksnail789521/Time-IMM) for making the irregular multivariate time series datasets and benchmark pipeline publicly available.

This project is released under the [MIT License](LICENSE).
