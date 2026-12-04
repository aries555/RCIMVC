# RCIMVC

PyTorch implementation of **Rarity-Guided Contrastive Learning for Imbalanced Multi-view Clustering**.

**Authors:** Shudong Hou, Xiaopeng Cheng, Jiacheng Ma, and Feng Chen.

RCIMVC addresses class imbalance in multi-view clustering through rarity-guided view fusion and frequency-aware cluster-level contrastive learning.

## Abstract

Multi-view contrastive clustering exploits the consistency and complementarity among different views to discover cluster structure without labels. However, under class imbalance, majority clusters can dominate feature fusion and contrastive learning, weakening the representations of minority clusters.

We propose RCIMVC, an imbalance-aware multi-view contrastive clustering framework. The rarity-guided view fusion module derives sample-specific view weights from soft cluster assignments. The frequency-aware cluster-level contrastive objective uses frequencies estimated from fused predictions to strengthen rare-cluster alignment. Both modules use self-information-based weighting to alleviate majority-cluster dominance.

## Framework

<img src="./fig/framework.png" alt="RCIMVC framework" width="100%">

View-specific autoencoders extract latent features Z<sup>v</sup>, from which high-level features H<sup>v</sup> and soft cluster assignments Q<sup>v</sup> are learned. The rarity-guided view fusion module uses Q<sup>v</sup> to compute sample-specific fusion weights and combines H<sup>v</sup> into a consensus representation H<sup>c</sup>. The fused prediction P provides frequency estimates for cluster-level contrastive learning and is aligned with view-specific assignments through KL divergence.

## Repository Structure

```text
RCIMVC/
├── data/             # Dataset files
├── fig/              # Framework and result figures
├── dataloader.py     # Dataset loading
├── im_dataset.py     # Construction of imbalanced subsets
├── loss.py           # Contrastive objectives
├── main.py           # Training and evaluation entry point
├── metric.py         # Clustering metrics and evaluation
├── network.py        # RCIMVC model
├── train.py          # Pretraining and joint training
└── README.md
```

## Implementation Status

The current `dataloader.py` implements the Hdigit dataset loader. The default experiment list in `main.py` includes BDGP, COIL20, Scene15, Handwritten, and Fashion, whose loaders must be added before running the corresponding manuscript experiments.

The manuscript experiments require the exact feature files, preprocessing procedures, and configurations used to obtain the reported results. These must be provided together with the dataset download instructions.

## Environment Setup

Clone the repository:

```bash
git clone https://github.com/aries555/RCIMVC.git
cd RCIMVC
```

Create and activate a Python environment:

```bash
conda create -n rcimvc python=3.8 -y
conda activate rcimvc
```

Install a PyTorch and torchvision combination compatible with your operating system and CUDA installation. Follow the instructions at:

https://pytorch.org/get-started/locally/

Install the remaining dependencies:

```bash
python -m pip install numpy scipy scikit-learn h5py pillow
```

Check the PyTorch installation:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

The code automatically selects CUDA when available and otherwise uses the CPU.

For reproducibility, the exact environment used for the manuscript experiments should be supplied as `requirements.txt` or `environment.yml`. A tested environment and hardware configuration have not yet been documented in this repository.

## Data Preparation

Place dataset files in the `data/` directory and run commands from the repository root.

### Hdigit

The current loader expects:

```text
data/Hdigit.mat
```

The MATLAB file is read using the following fields:

- `truelabel[0][0]`: labels for 10,000 samples.
- `data[0][0]`: the first view, transposed by the loader.
- `data[0][1]`: the second view, transposed by the loader.

The expected input dimensions are 784 and 256 for the two views.

### Datasets Used in the Manuscript

The manuscript reports experiments on BDGP, COIL20, Scene15, Handwritten, and Fashion.

Before reproducing these experiments, the repository needs:

1. Download links to the exact dataset versions used.
2. The expected filenames and MATLAB field names.
3. The number and dimensions of the views.
4. Any normalization, feature extraction, or conversion procedures.
5. A working loader and configuration for each dataset.

Dataset names alone are insufficient to identify the feature representation used in an experiment. In particular, the COIL20 multi-view features and Fashion feature representations must match those used in the manuscript.

## Construction of Imbalanced Subsets

The current implementation uses an exponential class-size schedule in `im_dataset.py`:

\[
n_c =
\operatorname{round}\left(
\frac{N}{K} R^{c/(K-1)}
\right),
\qquad c=0,\ldots,K-1,
\]

where \(N\) is the original sample count, \(K\) is the number of classes, and \(R\) controls the relative size of the smallest and largest target classes.

Smaller values of \(R\) produce more severe imbalance. The default ratios in `main.py` are:

```python
IM_ratios = [0.1, 0.5, 0.9]
```

The sampler uses NumPy seed 0 and applies the same selected sample indices to every view, preserving object correspondence across views.

For an originally imbalanced dataset, or when a class contains fewer samples than requested, the realized class sizes can differ from the target schedule. The program prints the resulting class distribution.

Ground-truth labels are used to construct the benchmark subsets and compute evaluation metrics. The training objectives do not use these labels as supervised targets.

## Running the Current Hdigit Implementation

Before running the current repository, set the experiment list in `main.py` to:

```python
DatasetList = ["Hdigit"]
```

To run one imbalance setting, set:

```python
IM_ratios = [0.1]
```

Then execute:

```bash
python main.py
```

To run all three imbalance settings, use:

```python
IM_ratios = [0.1, 0.5, 0.9]
```

and execute the same command.

The current Hdigit configuration sets the PyTorch training seed to 10. The imbalanced subset construction separately uses NumPy seed 0.

### Training Procedure

Training consists of two stages:

1. **Reconstruction pretraining:** optimize the reconstruction objective for 200 epochs.
2. **Joint training:** optimize reconstruction, feature contrastive learning, frequency-aware cluster contrastive learning, and alignment objectives for 100 epochs.

The default configuration includes:

| Parameter | Default value |
|---|---:|
| Batch size | 256 |
| Learning rate | 0.0003 |
| Weight decay | 0 |
| Feature temperature | 0.5 |
| Cluster temperature | 1.0 |
| Reconstruction pretraining epochs | 200 |
| Joint training epochs | 100 |
| Contrastive loss weight, alpha | 1 |
| Alignment loss weight, beta | 0.05 |
| RVF temperature, tau | 1.0 |

These are the current code defaults. Dataset-specific settings used in the manuscript must be documented separately if they differ.

## Evaluation and Output Files

The implementation reports:

- **ACC:** clustering accuracy after cluster-label matching.
- **NMI:** normalized mutual information.
- **PUR:** clustering purity.

During joint training, evaluation runs every 10 epochs.

The current implementation writes:

```text
result.txt   # Dataset settings, evaluated epochs, losses, metrics, and summaries
show.txt     # Summary results
models/      # Directory created by the training script
```

The log files use append mode. Save or rename existing logs before starting a new experiment if separate records are required.

### Result Selection

The current script selects the evaluated epoch with the highest ACC and reports NMI and PUR from that same epoch.

This selection uses ground-truth evaluation labels. It must be stated explicitly when reporting results and must match the protocol used in the manuscript.

Model checkpoint saving is currently commented out in `main.py`. Enable checkpoint saving to retain the trained model associated with a reported result.

The current script runs each setting once (`T = 1`). Mean and standard deviation across independent training runs require an explicit seed list and separate records for each run.

## Reproducing the Manuscript Tables

The manuscript reports results for five datasets at three imbalance ratios:

| Figure file | Imbalance ratio | Datasets |
|---|---:|---|
| `fig/Table2.png` | 0.1 | BDGP, COIL20, Scene15, Handwritten, Fashion |
| `fig/Table3.png` | 0.5 | BDGP, COIL20, Scene15, Handwritten, Fashion |
| `fig/Table4.png` | 0.9 | BDGP, COIL20, Scene15, Handwritten, Fashion |

The current release does not yet provide the complete loaders, data preparation instructions, and experiment configurations needed to reproduce these tables.

A complete reproducibility release should include commands for every table, the seed list, raw run-level results, and the exact result aggregation procedure.

## Reported Results

### Imbalance Ratio R = 0.1

<img src="./fig/Table2.png" alt="Results at imbalance ratio 0.1" width="100%">

### Imbalance Ratio R = 0.5

<img src="./fig/Table3.png" alt="Results at imbalance ratio 0.5" width="100%">

### Imbalance Ratio R = 0.9

<img src="./fig/Table4.png" alt="Results at imbalance ratio 0.9" width="100%">

The figures show results reported in the manuscript. They are not outputs generated automatically by the current repository.

## Questions

For questions about the implementation, dataset preparation, or experiment settings, please open an issue:

https://github.com/aries555/RCIMVC/issues
