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
<img src="./RCIMVC/fig/framework.png" width = "100%" height="50%">

The framework of the proposed method. View-specific autoencoders extract the latent features Z<sup>v</sup>, from which high-level features H<sup>v</sup> and semantic assignments Q<sup>v</sup> are learned for instance-level and frequency-aware cluster-level contrastive learning. Guided by rarity weights derived from pseudo-label cluster frequencies, the RVF module adaptively fuses the high-level features from all views into the consensus representation H<sup>c</sup>. Its clustering prediction P is aligned with each Q<sup>v</sup> via KL divergence, yielding an imbalance-robust clustering structure.

## Requirements
- Python 3.8
- PyTorch 1.20.0
- numpy
- scikit-learn

## Training

To train a new model, run:

   python main.py

## Datasets
The used datasets could be downloaded from baidu  (链接: https://pan.baidu.com/s/1wS88ZsinLUYgocVbEZp0fg 提取码: kt19 ).

## Comparison with the State-of-the-Art
<div align=center>TABLE III: Experimental results on BDGP, COIL20, Scene15, Handwirtten, Fashion with R = 0.1.</div>
<div align=center><img src="./RCIMVC/fig/Table2.png" width = "50%" height="50%"></div>

<div align=center>TABLE IV: Experimental results on BDGP, COIL20, Scene15, Handwirtten, Fashion with R = 0.5.</div>
<div align=center><img src="./RCIMVC/fig/Table3.png" width = "50%" height="50%"></div>

<div align=center>TABLE V: Experimental results on BDGP, COIL20, Scene15, Handwirtten, Fashion with R = 0.9.</div>
<div align=center><img src="./RCIMVC/fig/Table4.png" width = "50%" height="50%"></div>

