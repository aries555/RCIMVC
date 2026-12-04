# RCIMVC
Shudong Hou, Xiaopeng Cheng, Jiacheng Ma, FengChen, Rarity-Guided Contrastive Learning for
Imbalanced Multi-view Clustering. (PyTorch Code).

## Abstract
Multi-view contrastive clustering has achieved significant progress in unsupervised clustering by exploiting the consistency and complementarity among
different views. However, most existing methods assume a balanced class distribution and struggle to handle long-tailed data commonly found in real-world
scenarios. Under class-imbalanced conditions, majority-class samples tend to
dominate feature fusion and contrastive learning, weakening the discriminative
features of minority classes and leading to ambiguous clustering boundaries
and degraded performance. To address this issue, this paper proposes an
imbalance-aware multi-view contrastive clustering framework, termed Rarityguided Contrastive learning for Imbalanced Multi-view Clustering (RCIMVC).
The framework constructs a unified rarity signal based on the self-information of
pseudo-label cluster frequencies, requiring no ground-truth labels or additional
learnable parameters, and uses it to drive a dual debiasing mechanism. First,
a rarity-guided view fusion strategy dynamically assigns weights according to
each view’s response to rare clusters, allowing views that better identify minority
classes to receive greater attention. Second, a frequency-aware cluster-level contrastive learning strategy weights positive pairs according to cluster frequencies,
strengthening cross-view semantic alignment for rare clusters. The two modules
share the same rarity signal and jointly alleviate class-imbalance bias at both the
feature fusion and cluster-level contrastive learning stages. Experiments on multiple benchmark datasets demonstrate that the proposed method outperforms
existing methods under different imbalance ratios, validating the effectiveness of
the proposed strategies.

## Framework
<img src="./fig/framework.png" width = "100%" height="50%">

The framework of the proposed method. View-specific autoencoders extract the latent features Z<sup>v</sup>, from which high-level features H<sup>v</sup> and semantic assignments Q<sup>v</sup> are learned for instance-level and frequency-aware cluster-level contrastive learning. Guided by rarity weights derived from pseudo-label cluster frequencies, the RVF module adaptively fuses the high-level features from all views into the consensus representation H<sup>c</sup>. Its clustering prediction P is aligned with each Q<sup>v</sup> via KL divergence, yielding an imbalance-robust clustering structure.

## Requirements
- Python 3.8
- PyTorch 1.20.0
- numpy
- scikit-learn

## Datasets
The used datasets could be downloaded from baidu  (链接: https://pan.baidu.com/s/12hL3Z5Ngoo__3bBr3R0Bhw?pwd=daai 提取码: daai ).

## Training

### 1. Prepare the Data

Place the required `.mat` dataset files in the `./data/` directory. Dataset loading and preprocessing are implemented in `dataloader.py`, while imbalanced subset construction is implemented in `im_dataset.py`.

The current repository provides a loader for Hdigit. To run this dataset, ensure that `data/Hdigit.mat` is available and set the dataset list in `main.py` to:

```python
DatasetList = ["Hdigit"]
```

For BDGP, COIL20, Scene15, Handwritten, and Fashion, the corresponding dataset files and loaders must be provided before running the experiments.

### 2. Select the Imbalance Settings

Set the imbalance ratios in `main.py`:

```python
IM_ratios = [0.1, 0.5, 0.9]
```

The program runs each selected dataset at every specified imbalance ratio. To run a single setting, use:

```python
IM_ratios = [0.1]
```

The implementation constructs imbalanced subsets using an exponential class-size schedule. Smaller ratios produce more severe imbalance. The sampling seed is fixed to 0 in `im_dataset.py`, and the same selected sample indices are applied to all views to preserve object correspondence.

Ground-truth labels are used to construct the benchmark subsets and evaluate clustering performance. They are not used as supervised targets in the training objectives.

### 3. Configure the Model

The main training settings are defined in `main.py`:

| Parameter | Default value | Description |
|---|---:|---|
| `batch_size` | 256 | Training batch size |
| `learning_rate` | 0.0003 | Adam learning rate |
| `weight_decay` | 0 | Weight decay |
| `mse_epochs` | 200 | Reconstruction pretraining epochs |
| `con_epochs` | 100 | Joint training epochs |
| `temperature_f` | 0.5 | Feature-level contrastive temperature |
| `temperature_l` | 1.0 | Cluster-level contrastive temperature |
| `alpha` | 1 | Contrastive loss weight |
| `beta` | 0.05 | Alignment loss weight |

For the current Hdigit implementation, the training seed is set to 10. The program automatically uses a CUDA GPU when available and otherwise runs on the CPU.

### 4. Run Training

Open a terminal in the repository root and execute:

```bash
python main.py
```

Training proceeds in two stages:

1. **Reconstruction pretraining.** The view-specific autoencoders are pretrained by minimizing the reconstruction loss.
2. **Joint training.** The model jointly optimizes reconstruction, instance-level contrastive learning, frequency-aware cluster-level contrastive learning, and cross-view alignment.

The rarity-guided fusion weights are computed from the current soft cluster assignments. Cluster-frequency weights are estimated from the fused predictions during joint training.

### 5. Check the Results

The program evaluates clustering performance every 10 joint training epochs and reports:

- **ACC:** clustering accuracy.
- **NMI:** normalized mutual information.
- **PUR:** clustering purity.

Results are saved in the repository root:

```text
result.txt   # Evaluated epochs, training losses, metrics, and summary results
show.txt     # Summary results for each dataset and imbalance ratio
```

The current script selects the evaluated epoch with the highest ACC and reports NMI and PUR from that same epoch. Each setting is run once by default (`T = 1`).

Both output files use append mode. Rename or archive previous logs before starting a new experiment if separate records are needed.

## Comparison with the State-of-the-Art
<div align=center>TABLE III: Experimental results on BDGP, COIL20, Scene15, Handwirtten, Fashion with R = 0.1.</div>
<div align=center><img src="./fig/Table2.png" width = "50%" height="50%"></div>

<div align=center>TABLE IV: Experimental results on BDGP, COIL20, Scene15, Handwirtten, Fashion with R = 0.5.</div>
<div align=center><img src="./fig/Table3.png" width = "50%" height="50%"></div>

<div align=center>TABLE V: Experimental results on BDGP, COIL20, Scene15, Handwirtten, Fashion with R = 0.9.</div>
<div align=center><img src="./fig/Table4.png" width = "50%" height="50%"></div>

