---
description: 用 Python 做双重机器学习（DML，double/debiased machine learning），包括交叉拟合、随机森林或 lasso 冗余模型、DML-IV 和遗漏变量敏感性分析，数字与 R DoubleML 一致。
---

# Python 做双重机器学习（DML）：交叉拟合、DML-IV 与敏感性分析

**简短回答。** `sp.dml(data=df, y="y", treat="d", covariates=X, model="plr")` 估计 `d` 对 `y` 的效应，同时用机器学习模型吸收控制变量。它对冗余（nuisance）模型做交叉拟合，并用正交得分给出标准误，做法同 Chernozhukov et al. (2018)。`model=` 可以选部分线性模型（`"plr"`）、二值处理的交互模型（`"irm"`），以及它们的 IV 版本（`"pliv"`、`"iivm"`），与 DoubleML 的四个类相同。在下面的 Card 教育回报数据上，使用相同的折（fold）和学习器时，`sp.dml` 给出的估计值和标准误与 R `DoubleML` 相同。之后可以用 `sp.dml_sensitivity` 看遗漏的混杂因素要多强才会推翻结论。

## 什么时候适用

- **估计量**。部分线性模型中的单个系数，二值处理的平均效应，或者有工具变量时的 LATE。
- **假设**。给定控制变量后，处理（或工具变量）近似随机分配。机器学习帮助处理控制变量的函数形式，但补不上缺失的混杂因素。
- **数据**。截面数据（或按聚类分折的面板），包含结果变量、处理变量和控制变量。控制变量很多或以非线性方式进入时，DML 的好处最明显。
- **不适用的情形**。单靠它估计分组的异质性效应。这类问题见 `sp.causal_forest` 和 `sp.metalearner`。

## 安装

```bash
pip install statspai
```

## 1. 固定分折的部分线性模型

数据是 Card (1995) 使用的 NLS Young Men 样本中的 3,010 名男性，包括对数工资、受教育年限和五个控制变量。固定分折加上线性冗余模型，可以让结果完全可复现，与 R 的比较就是这样做的。

```python
import numpy as np
import statspai as sp
from sklearn.linear_model import LinearRegression

df = sp.datasets.card_1995()
X = ["exper", "expersq", "black", "south", "smsa"]
folds = np.arange(len(df)) % 5

plr = sp.dml(data=df, y="lwage", treat="educ", covariates=X, model="plr",
             ml_g=LinearRegression(), ml_m=LinearRegression(), fold_indices=folds)
print(f"theta {plr.estimate:.6f}  se {plr.se:.6f}")
```
```text
theta 0.073699  se 0.003654
```

R `DoubleML::DoubleMLPLR`（1.0.2，`regr.lm` 学习器，通过 `set_sample_splitting()` 使用相同的折）在这份数据上返回 0.0736993 和 0.0036535。每多受一年教育，工资约高 7.4%，接近 OLS 系数（0.074）。冗余模型是线性的，本来就该如此。

## 2. 用机器学习做冗余模型

DML 的意义在于换上灵活的学习器。字符串简写可以选常用的 scikit-learn 模型，任何 scikit-learn 估计器也都可以直接传入。`n_rep` 用新的样本划分重复交叉拟合，并报告中位数。

```python
rf = sp.dml(data=df, y="lwage", treat="educ", covariates=X, model="plr",
            ml_g="rf", ml_m="rf", n_folds=5, n_rep=5, seed=0)
print(f"random forest: theta {rf.estimate:.3f}  se {rf.se:.3f}")
```
```text
random forest: theta 0.076 se 0.004
```

这里随机森林对估计值影响不大，因为只有五个控制变量，能找到的非线性很少。数字取决于学习器和样本划分，所以两者都要报告。

## 3. 带工具变量的 DML

受教育年限很可能与不可观测的能力相关。Card 用成长地附近是否有四年制大学（`nearc4`）作为它的工具变量。

```python
pliv = sp.dml(data=df, y="lwage", treat="educ", covariates=X, model="pliv",
              instrument="nearc4", ml_g=LinearRegression(), ml_m=LinearRegression(),
              ml_r=LinearRegression(), fold_indices=folds)
print(f"DML-IV: theta {pliv.estimate:.4f}  se {pliv.se:.4f}")
```
```text
DML-IV: theta 0.1311 se 0.0484
```

在相同的折下，R `DoubleML::DoubleMLPLIV` 给出 0.131067（0.048389）。这个估计接近 Card (1995) 表 2 中的 2SLS 系数 0.132，`sp.ivreg` 在这份数据上可以复现该系数。

## 4. 遗漏的混杂因素要多强才会推翻结论

```python
sens = sp.dml_sensitivity(plr, cf_y=0.03, cf_d=0.03)
print(f"robustness value {sens.rv_q:.1%}")
print(f"bounds if the confounder explains 3%: "
      f"[{sens.adjusted_estimate_low:.3f}, {sens.adjusted_estimate_high:.3f}]")
```
```text
robustness value 31.7%
bounds if the confounder explains 3%: [0.068, 0.080]
```

一个混杂因素要同时解释工资和受教育年限约 32% 的残差变异，才能把估计值推到零。这是 Chernozhukov、Cinelli、Newey、Sharma 和 Syrgkanis 提出的遗漏变量界，与 Python DoubleML 包中的 `sensitivity_analysis` 一致。

## 这些数字核对过什么

- `sp.parity_status("dml")` 显示，使用线性学习器和共享折时，部分线性模型与 R `DoubleML::DoubleMLPLR` 1.0.2 完全一致（估计值和标准误的相对差都为 0），见跨语言模块 `tests/r_parity/08_dml.py`。该模块用的是与 Card 数据列相同的复制品，不是真实抽样。
- 模块 `71_dml_family` 对 `"irm"`、`"pliv"` 和 `"iivm"` 做同样的比较，参照 `DoubleMLIRM`、`DoubleMLPLIV` 和 `DoubleMLIIVM`，数据为模拟数据（PLIV 在 1e-6 以内，两个使用 logistic 倾向得分的模型在 1e-4 以内）。
- 第 1 节和第 3 节引用的真实 Card 抽样上的 R 数字，是 2026-12-18 手动运行的（R 4.5.2，DoubleML 1.0.2）。它们与 `sp.dml` 的差距约为 1e-15，但不在自动化测试之内。
- 与 Python `doubleml` 包相比，使用相同的 scikit-learn 学习器和种子时，PLR 和 PLIV 一致到机器精度（`tests/external_parity/test_dml_python_parity.py`，见 [sp.dml and DoubleML](../../guides/sp_dml_vs_doubleml.md)，英文）。IRM 和 IIVM 在两边使用同一折分时也一致到机器精度。只设相同种子则不会，因为 StatsPAI 对这两个模型做分层折分，两边的折不同，估计值相差约十分之一个标准误。

## 报告前要检查

- **学习器**。报告用了哪些学习器，并至少比较两种（比如 lasso 和随机森林）。差别很大说明冗余模型的拟合在起实际作用，值得仔细检查。
- **样本划分**。用灵活的学习器时，`n_rep` 取 5 或更大。只划分一次，估计值可能移动其标准误的一个明显比例。
- **重叠**。用 `model="irm"` 时要检查倾向得分。StatsPAI 默认在 0.01 处截尾（`trimming_threshold=`），与 Python 版 DoubleML 相同，R 版用的是 1e-12。
- **聚类**。同一个体有重复观测时，传入 `cluster=`，让分折和标准误都按聚类处理。
- **混杂**。报告 `sp.dml_sensitivity`。交叉拟合防不住你没有测量的变量。

## Stata 和 R 的对应写法

| 模型 | Stata | R | StatsPAI |
| --- | --- | --- | --- |
| 部分线性 | `ddml` 加 `partial`（SSC）；`xporegress`（官方，lasso） | `DoubleML::DoubleMLPLR` | `sp.dml(model="plr")` |
| 交互模型（二值处理） | `ddml` 加 `interactive` | `DoubleML::DoubleMLIRM` | `sp.dml(model="irm")` |
| 部分线性 IV | `ddml` 加 `iv` | `DoubleML::DoubleMLPLIV` | `sp.dml(model="pliv")` |
| 交互 IV（LATE） | `ddml` 加 `interactiveiv` | `DoubleML::DoubleMLIIVM` | `sp.dml(model="iivm")` |
| 敏感性分析 | | | `sp.dml_sensitivity()` |

## 其他 Python 选择

2026-12-18 按各包的 PyPI 页面和文档核对。

| 包 | 版本（日期） | 许可证 | 文档中列出的功能 |
| --- | --- | --- | --- |
| [DoubleML](https://docs.doubleml.org/stable/) | 0.11.5 (2026-12-01) | BSD-3-Clause | 参考实现，另有基于 mlr3 的 R 版。PLR、logistic PLR、面板 PLR、PLIV、IRM、平均潜在结果、IIVM、多期 DiD、样本选择模型、用于 RD 的 `RDFlex`，以及敏感性分析。 |
| [EconML](https://www.pywhy.org/EconML/) | 0.17.1 (2026-11-18) | MIT | 异质性效应，包括 `LinearDML`、`SparseLinearDML`、`CausalForestDML`、`NonParamDML`、`KernelDML`、双重稳健学习器、元学习器、DML 和 DR IV、`DynamicDML`、策略树，以及与 DoWhy 的集成。 |
| [CausalML](https://github.com/uber/causalml) | 0.18.0 (2026-10-12) | Apache-2.0 | 增益（uplift）建模和元学习器，包括 R-learner。 |

StatsPAI 的 `sp.dml` 就是以 DoubleML 为参照核对的，DoubleML 覆盖的 DML 模型也比 `sp.dml` 多。如果目标是随协变量变化的效应，EconML 是更合适的选择。StatsPAI 的长处是 DML 与流程的其余部分（回归、IV、DiD、结果表）在同一个 API 里，并有上面的核对。五个包在同一份数据上的实测见[Python 做双重机器学习用哪个包](dml-python-packages.md)。另见[各库对比](python-econometrics-libraries.md)。

**系统学习。** 免费在线教材《用 AI 智能体做因果推断》[第 17 章](https://brycewang-stanford.github.io/statspai-book/zh/17-double-ml.html)，配有 Python、Stata 和 R 代码。

---

*本页在 StatsPAI 1.56.1 上测试（2026-12-18）。页面上的代码和数字由 `tests/test_docs_task_pages.py` 运行。
[报告问题](https://github.com/brycewang-stanford/StatsPAI/issues)。*

本页英文版见 [Double machine learning in Python](../../tasks/double-machine-learning.md)。
