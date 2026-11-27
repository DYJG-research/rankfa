<h1 align="center">RankFA</h1>

<p align="center">
  <strong>Beyond Averaging: Modeling Cross-Judge Dependence for LLM Evaluation without Ground-Truth Supervision</strong>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>
</p>

## ⚡ Overview

**RankFA** is a multi-judge aggregation method for large language model (LLM) evaluation without ground-truth supervision. It is motivated by the hypothesis that cross-judge dependence contains information about the relative contributions of individual judges to aggregation.

RankFA consists of three components:

1. **Within-judge rank transformation** maps each judge's outputs through an empirical mid-distribution, providing a common ordinal representation while preserving within-judge ordering and ties.
2. **Cross-judge dependence modeling** estimates the shared dependence structure of the transformed judgments with a one-factor model.
3. **Judge weight estimation** combines the oriented factor loading and lower-bounded residual variance to obtain non-negative aggregation weights.

The same aggregation procedure applies to continuous scores, binary judgments, and numerically encoded pairwise preferences.

<div align="center">
  <img src="figures/fig_rankfa_overview.png" width="92%" alt="RankFA framework">
</div>

## 📚 Methodology

Let $x_{ij}$ denote the judgment produced by judge $j$ for observation $i$, and let $\mathcal{E}$ denote the observations used to estimate RankFA.

### Within-Judge Rank Transformation

For each judge $j$, RankFA applies the empirical mid-distribution function

```math
\widehat F^{\mathrm{mid}}_{j,\mathcal{E}}(x)
=
\frac{1}{|\mathcal{E}|}
\left[
\sum_{\ell\in\mathcal{E}}\mathbb{I}(x_{\ell j}<x)
+
\frac{1}{2}\sum_{\ell\in\mathcal{E}}\mathbb{I}(x_{\ell j}=x)
\right],
```

and defines

```math
u_{ij}=\widehat F^{\mathrm{mid}}_{j,\mathcal{E}}(x_{ij}).
```

The transformation depends only on the within-judge ordering and ties of the observed outputs. Equal outputs therefore receive the same transformed value.

### Cross-Judge Dependence Modeling

The transformed values are standardized separately for each judge before fitting a one-factor model,

```math
\mathbf z_i=\mathbf a f_i+\boldsymbol\epsilon_i,
\qquad
\mathrm{Var}(\boldsymbol\epsilon_i)=\mathrm{diag}(\boldsymbol\psi).
```

The factor model is estimated by maximum likelihood. To resolve the sign indeterminacy of the one-factor solution, RankFA identifies the loading with the largest absolute magnitude and orients the loading vector so that this anchor loading is positive.

### Judge Weight Estimation and Aggregation

The estimated residual variances are lower-bounded as

```math
\widetilde\psi_j=\max(\widehat\psi_j,10^{-6}).
```

The normalized RankFA weight for judge $j$ is

```math
w_j=
\frac{\max(\widehat a_j,0)/\widetilde\psi_j}
{\sum_{k=1}^{J}\max(\widehat a_k,0)/\widetilde\psi_k}.
```

The aggregate score is

```math
s_i=\sum_{j=1}^{J}w_j u_{ij}.
```

The standardized values are used only to estimate the one-factor dependence model; aggregation is performed on the rank-transformed judgments.

### Application to New Observations

Once RankFA has been estimated on $\mathcal{E}$, the same judge-specific empirical transformations and judge weights are applied to new observations. Ground-truth labels are not used to estimate the transformations, factor model, or judge weights.

For the ReIFE-style pairwise encoding, values $0$ and $1$ represent order-consistent preferences for the first and second responses in the original pair, respectively. A value of $0.5$ represents an order-inconsistent outcome in which the judge selects the same displayed position under both response orders; it is not an explicit indifference label.

## 📊 Experimental Validation

### Evaluation Setting

RankFA is evaluated under grouped five-fold out-of-sample estimation on seven datasets covering continuous scores, binary judgments, and pairwise preferences.

| Dataset | Judgment format | Evaluation units | Judges |
| --- | --- | ---: | ---: |
| ASSET | Continuous | 4,485 scored examples | 17 |
| CivilComments | Binary | 1,000 comments | 25 |
| Instrusum | Pairwise | 411 response pairs | 31 |
| MT-Bench | Pairwise | 200 response pairs | 30 |
| LLMBar-Natural | Pairwise | 100 response pairs | 29 |
| LLMBar-Adversarial | Pairwise | 319 response pairs | 30 |
| JudgeBench | Pairwise | 350 response pairs | 10 |

ASSET is evaluated with Spearman's rank correlation coefficient, CivilComments with AUROC, and the five preference datasets with pairwise accuracy.

### Main Results

Across the seven evaluation datasets, RankFA consistently outperforms unweighted aggregation, remains competitive with established crowdsourcing methods for categorical annotations, and outperforms CARE under the evaluated settings.

| Dataset | Metric | RankFA |
| --- | --- | ---: |
| ASSET | Spearman | 0.6705 |
| CivilComments | AUROC | 0.8459 |
| Instrusum | Pairwise accuracy | 0.8102 |
| MT-Bench | Pairwise accuracy | 0.8300 |
| LLMBar-Natural | Pairwise accuracy | 0.9900 |
| LLMBar-Adversarial | Pairwise accuracy | 0.9154 |
| JudgeBench | Pairwise accuracy | 0.8743 |

The component ablations show that replacing the estimated judge weights with uniform weights reduces performance across all seven datasets. Replacing the rank transformation with z-score standardization produces comparatively small changes, consistent with the role of the rank transformation in providing rank alignment before cross-judge dependence is estimated.

### Judge Weight--Quality Correspondence

The estimated judge weights show positive correspondence with judge quality measured independently on held-out data. The mean Spearman correlation between estimated judge weights and held-out judge quality is positive on all seven datasets and exceeds 0.87 on five of them. Judges in the lowest-quality quartile also receive less total weight than under uniform weighting on every dataset.

<div align="center">
  <img src="figures/fig_weight_quality.png" width="86%" alt="Judge weight-quality correspondence">
</div>

### Stability Analysis

RankFA remains stable under substantial reductions in the amount of estimation data on most evaluated datasets. The analysis with reduced judge availability further shows that several datasets retain performance close to the full-judge setting when fewer judges are used.

<div align="center">
  <img src="figures/fig_stability.png" width="96%" alt="RankFA stability analysis">
</div>

## 🚀 Quick Start

### Environment Setup

Python 3.10 is recommended. Create the Conda environment with

```bash
git clone https://github.com/DYJG-research/rankfa.git
cd rankfa

conda env create -f environment.yml
conda activate rankfa
pip install -e .
```

Alternatively, install the Python dependencies directly:

```bash
pip install -r requirements.txt
pip install -e .
```

### Python API

A minimal RankFA workflow is

```python
from rankfa import RankFA, load_dataset

dataset = load_dataset("asset")
model = RankFA.fit(dataset.judgments)
scores = model.score(dataset.judgments)

print(model.weight_table())
print(scores)
```

The judge columns and their order in a target judgment matrix must match those used for estimation.

RankFA uses a one-factor model estimated by maximum likelihood, with convergence tolerance `1e-5`, maximum 2,000 iterations, factor-estimator random state `0`, and residual-variance lower bound `1e-6`.

### Command-Line Usage

Run RankFA on one of the included datasets with

```bash
python scripts/run_rankfa.py --dataset asset
```

The fitted judge weights and aggregate scores are written to `outputs/<dataset>/`.

## 🗂️ Datasets

The `datasets/` directory contains the seven datasets used in the study:

| Dataset | File |
| --- | --- |
| ASSET | `datasets/ASSET.csv` |
| CivilComments | `datasets/CivilComments.csv` |
| Instrusum | `datasets/Instrusum.csv` |
| MT-Bench | `datasets/MT-Bench.csv` |
| LLMBar-Natural | `datasets/LLMBar-Natural.csv` |
| LLMBar-Adversarial | `datasets/LLMBar-Adversarial.csv` |
| JudgeBench | `datasets/JudgeBench.csv` |

For the four ReIFE datasets, the values combine original- and swapped-order judgments into $\{0,0.5,1\}$. Values $0$ and $1$ denote order-consistent preferences, while $0.5$ denotes an order-inconsistent outcome. JudgeBench represents each response pair with two rows, corresponding to responses A and B, and RankFA aggregates the two candidate responses separately.

## 📖 Citation

If RankFA is useful for your research, please cite:

```bibtex
@misc{shang2026rankfa,
  title  = {Beyond Averaging: Modeling Cross-Judge Dependence for LLM Evaluation without Ground-Truth Supervision},
  author = {Shang, Zhaoyang and Yang, Boci and Guo, Jianbin and Wang, Sen and Yu, Zhengjie and Zhao, Heng and Wang, Xiaobao and Luo, Yin and Dong, Lifeng and Zhang, Peng},
  year   = {2026},
  url    = {https://github.com/DYJG-research/rankfa}
}
```
