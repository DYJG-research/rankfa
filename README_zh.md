<h1 align="center">RankFA</h1>

<p align="center">
  <strong>Beyond Averaging: Modeling Cross-Judge Dependence for LLM Evaluation without Ground-Truth Supervision</strong>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README_zh.md">简体中文</a>
</p>

## ⚡ 概述

**RankFA** 是一种面向大语言模型（LLM）多裁判评测的无真值监督聚合方法。其核心假设是：裁判间依赖关系中包含关于不同裁判相对贡献的信息。

RankFA 包含三个组成部分：

1. **裁判内秩变换**：通过经验 mid-distribution 对每个裁判的输出进行变换，在保留裁判内部排序关系与并列关系的同时获得共同的序数表示。
2. **裁判间依赖建模**：使用单因子模型估计秩变换后判断之间的共享依赖结构。
3. **裁判权重估计**：结合定向后的因子载荷与设置下界的残差方差，得到非负聚合权重。

同一聚合流程可用于连续评分、二元判断以及数值编码的成对偏好。

<div align="center">
  <img src="figures/fig_rankfa_overview.png" width="92%" alt="RankFA 方法框架">
</div>

## 📚 方法介绍

设 $x_{ij}$ 表示裁判 $j$ 对观测 $i$ 的判断，$\mathcal{E}$ 表示用于估计 RankFA 的观测集合。

### 裁判内秩变换

对于每个裁判 $j$，RankFA 使用经验 mid-distribution 函数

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

并定义

```math
u_{ij}=\widehat F^{\mathrm{mid}}_{j,\mathcal{E}}(x_{ij}).
```

该变换仅由裁判内部输出的排序关系和并列关系决定，因此相同输出会映射到相同的变换值。

### 裁判间依赖建模

在拟合单因子模型之前，RankFA 对每个裁判的秩变换值分别进行标准化，并估计

```math
\mathbf z_i=\mathbf a f_i+\boldsymbol\epsilon_i,
\qquad
\mathrm{Var}(\boldsymbol\epsilon_i)=\mathrm{diag}(\boldsymbol\psi).
```

因子模型采用最大似然估计。为解决单因子模型的符号不确定性，RankFA 选取绝对值最大的载荷作为锚点，并使该锚点载荷取正，从而确定载荷向量的方向。

### 裁判权重估计与聚合

首先对估计残差方差设置下界：

```math
\widetilde\psi_j=\max(\widehat\psi_j,10^{-6}).
```

裁判 $j$ 的归一化 RankFA 权重定义为

```math
w_j=
\frac{\max(\widehat a_j,0)/\widetilde\psi_j}
{\sum_{k=1}^{J}\max(\widehat a_k,0)/\widetilde\psi_k}.
```

最终聚合分数为

```math
s_i=\sum_{j=1}^{J}w_j u_{ij}.
```

标准化后的数值仅用于估计单因子依赖模型，最终聚合使用秩变换后的判断。

### 新观测上的应用

当 RankFA 在 $\mathcal{E}$ 上完成估计后，同一组裁判内经验变换和裁判权重可用于新的观测。真值标签不参与秩变换、因子模型或裁判权重的估计。

对于 ReIFE 成对偏好编码，数值 $0$ 和 $1$ 分别表示对原始响应对中第一和第二个响应的顺序一致偏好；$0.5$ 表示裁判在两种响应顺序下选择相同展示位置所形成的顺序不一致结果，不应被解释为显式的无差异标签。

## 📊 实验验证

### 评测设置

RankFA 采用 grouped five-fold out-of-sample 估计协议，在七个数据集上进行评测，覆盖连续评分、二元判断和成对偏好三种判断形式。

| 数据集 | 判断形式 | 评测单元 | 裁判数 |
| --- | --- | ---: | ---: |
| ASSET | 连续 | 4,485 个评分样本 | 17 |
| CivilComments | 二元 | 1,000 条评论 | 25 |
| Instrusum | 成对偏好 | 411 个响应对 | 31 |
| MT-Bench | 成对偏好 | 200 个响应对 | 30 |
| LLMBar-Natural | 成对偏好 | 100 个响应对 | 29 |
| LLMBar-Adversarial | 成对偏好 | 319 个响应对 | 30 |
| JudgeBench | 成对偏好 | 350 个响应对 | 10 |

ASSET 使用 Spearman 秩相关系数进行评测，CivilComments 使用 AUROC，其余五个偏好数据集使用 pairwise accuracy。

### 主要结果

在七个评测数据集上，RankFA 均优于无权重聚合方法；在适用于类别标注的已建立众包方法比较中保持有竞争力；并在当前评测设置下优于 CARE。

| 数据集 | 指标 | RankFA |
| --- | --- | ---: |
| ASSET | Spearman | 0.6705 |
| CivilComments | AUROC | 0.8459 |
| Instrusum | Pairwise accuracy | 0.8102 |
| MT-Bench | Pairwise accuracy | 0.8300 |
| LLMBar-Natural | Pairwise accuracy | 0.9900 |
| LLMBar-Adversarial | Pairwise accuracy | 0.9154 |
| JudgeBench | Pairwise accuracy | 0.8743 |

组件消融结果表明，将估计得到的裁判权重替换为均匀权重会使七个数据集上的性能均下降。将秩变换替换为 z-score 标准化所带来的性能变化相对较小，这与秩变换在估计裁判间依赖之前提供秩对齐的作用一致。

### 裁判权重与裁判质量的对应关系

估计得到的裁判权重与在留出数据上独立测得的裁判质量呈正向对应关系。七个数据集上的平均 Spearman 相关系数均为正，其中五个数据集超过 0.87。所有数据集中，最低质量四分位裁判获得的总权重也均低于均匀加权下对应的权重份额。

<div align="center">
  <img src="figures/fig_weight_quality.png" width="86%" alt="裁判权重与裁判质量的对应关系">
</div>

### 稳定性分析

在大幅减少估计数据的情况下，RankFA 在多数评测数据集上仍保持稳定。减少可用裁判数量的分析进一步表明，若干数据集在只使用部分裁判时仍能保持接近完整裁判设置的性能。

<div align="center">
  <img src="figures/fig_stability.png" width="96%" alt="RankFA 稳定性分析">
</div>

## 🚀 快速使用

### 环境配置

推荐使用 Python 3.10，并通过 Conda 创建独立环境：

```bash
git clone https://github.com/DYJG-research/rankfa.git
cd rankfa

conda env create -f environment.yml
conda activate rankfa
pip install -e .
```

也可以直接安装 Python 依赖：

```bash
pip install -r requirements.txt
pip install -e .
```

### Python API

最小化的 RankFA 使用流程如下：

```python
from rankfa import RankFA, load_dataset

dataset = load_dataset("asset")
model = RankFA.fit(dataset.judgments)
scores = model.score(dataset.judgments)

print(model.weight_table())
print(scores)
```

目标判断矩阵中的裁判列及其顺序必须与估计时保持一致。

RankFA 使用单因子模型并采用最大似然估计，收敛容差为 `1e-5`，最大迭代次数为 2,000，因子估计器随机状态为 `0`，残差方差下界为 `1e-6`。

### 命令行使用

可直接在仓库中的数据集上运行 RankFA：

```bash
python scripts/run_rankfa.py --dataset asset
```

拟合得到的裁判权重和聚合分数将写入 `outputs/<dataset>/`。

## 🗂️ 数据集

`datasets/` 目录包含研究中使用的七个数据集：

| 数据集 | 文件 |
| --- | --- |
| ASSET | `datasets/ASSET.csv` |
| CivilComments | `datasets/CivilComments.csv` |
| Instrusum | `datasets/Instrusum.csv` |
| MT-Bench | `datasets/MT-Bench.csv` |
| LLMBar-Natural | `datasets/LLMBar-Natural.csv` |
| LLMBar-Adversarial | `datasets/LLMBar-Adversarial.csv` |
| JudgeBench | `datasets/JudgeBench.csv` |

对于四个 ReIFE 数据集，数值将原始顺序和交换顺序下的判断组合为 $\{0,0.5,1\}$。其中 $0$ 和 $1$ 表示顺序一致偏好，$0.5$ 表示顺序不一致结果。JudgeBench 中每个响应对由两行表示，分别对应响应 A 和响应 B，RankFA 对两个候选响应分别进行聚合。

## 📖 引用

如果 RankFA 对你的研究有帮助，请引用：

```bibtex
@misc{shang2026rankfa,
  title  = {Beyond Averaging: Modeling Cross-Judge Dependence for LLM Evaluation without Ground-Truth Supervision},
  author = {Shang, Zhaoyang and Yang, Boci and Guo, Jianbin and Wang, Sen and Yu, Zhengjie and Zhao, Heng and Wang, Xiaobao and Luo, Yin and Dong, Lifeng and Zhang, Peng},
  year   = {2026},
  url    = {https://github.com/DYJG-research/rankfa}
}
```
