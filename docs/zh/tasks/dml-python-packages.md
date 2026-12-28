---
description: Python 做双重机器学习（DML）用哪个包？我们在同一份数据上，用同样的分折和学习器实跑了 DoubleML、EconML、CausalML、Causalis 和 StatsPAI，和 R、Stata 逐项核对，再测量各包默认设置的结果会随随机分折变动多少。
---

# Python 做双重机器学习用哪个包？五个包同一份数据实测对比

**简短回答。** 分折相同、学习器相同，下面几个包给出的平均效应估计值就相同。换学习器对结果的影响，远大于换包。**DoubleML** 是参考实现，支持的 DML 模型最多，拿不准就先用它。**EconML** 适合研究效应如何随协变量变化。用它时请自己指定学习器，因为它自动挑选的学习器可能随随机种子改变。**StatsPAI** 把常用的 DML 模型和回归、IV、DID 放在同一套 API 里，数值与 Python 版 DoubleML 一致，支持的 DML 模型比它少。**Causalis** 是较新的包，主要估计二元处理的平均效应。**CausalML** 面向 uplift 建模。0.18.0 版 R-learner 给出的置信区间窄得离谱，不要用。

## 怎么比的

- **数据**。1991 年 SIPP 的 401(k) 数据（9,915 户，看参加资格对净金融资产的影响，九个控制变量），宾夕法尼亚州再就业奖金实验（5,099 份申领记录），以及效应已知的模拟数据。
- **两组比较**。第一组让每个包用同样的分折和同样的 scikit-learn 学习器。第二组用各包自己的默认设置，各跑十个种子。
- **版本**。DoubleML 0.11.5、EconML 0.17.1、CausalML 0.18.0、Causalis 1.2.0、StatsPAI 1.67.0，Python 3.11 和 3.12。参照是 R 的 DoubleML 1.0.3、R 的 ddml 1.0.0 和 Stata 的 ddml 1.4.4。全部在 2026-12-27 实跑。StatsPAI 在 2026-12-28 用 1.67.0 重跑，数字没有变化。
- **复现**。脚本、原始日志和完整报告在 [`benchmarks/dml_packages/`](https://github.com/brycewang-stanford/StatsPAI/tree/main/benchmarks/dml_packages)。

StatsPAI 由我们维护。如果下面哪一格有误或过时，请[提交 issue](https://github.com/brycewang-stanford/StatsPAI/issues)。

## 结果一：分折和学习器相同，估计值就相同

401(k) 参加资格对净金融资产的影响，单位是美元，括号里是标准误。前三列的学习器是线性回归和逻辑回归，最后一列是随机森林。

| | 部分线性模型 | 交互模型，ATE | 交互模型，ATT | 部分线性模型，随机森林 |
| --- | --- | --- | --- | --- |
| R DoubleML | 5,905.19 (1,533.20) | 1,874.45 (3,593.31) | −955.61 (8,936.97) | 不可比 |
| Stata ddml | 5,905.18 (1,533.30) | 1,874.45 (3,593.31) | −955.61 (8,936.97) | 不可比 |
| R ddml | 5,905.18 (1,533.30) | 1,874.45 (3,593.49) | −949.24 (8,931.81) | 不可比 |
| DoubleML | 5,905.19 (1,533.20) | 1,874.45 (3,593.31) | −950.51 (8,932.48) | 8,889.73 (1,337.89) |
| StatsPAI | 5,905.19 (1,533.20) | 1,874.45 (3,593.31) | −950.51 (8,932.48) | 8,889.73 (1,337.89) |
| EconML | 5,905.19 (1,533.28) | 1,874.45 (3,593.49) | — | 8,889.73 (1,337.96) |
| Causalis | — | 1,874.45 (3,593.49) | −950.51 (8,932.93) | — |
| CausalML | 报错 | — | — | 8,889.73 (**12.31**) |

R 的随机森林是另一套程序。分折可以共用，预测值没法相同。

我们跑了 34 组设定，DoubleML 和 StatsPAI 打印出的 12 位数字全部相同。这些设定还包括 IV 模型、聚类标准误、两个处理变量和两期 DID。表里的小差距都来自约定不同，每一种我们都手工复现过。

- **除数**。EconML 和 Causalis 算方差时除以 n − 1，DoubleML 和 StatsPAI 除以 n。在 EconML 里传 `cov_type="HC0"`，差距就没有了。
- **截距**。R 和 Stata 的 ddml 在部分线性模型的最后一步回归里带截距。
- **ATT**。得分函数要用到处理组占比。Python 版 DoubleML、StatsPAI 和 Causalis 用全样本的占比，R DoubleML 和 Stata ddml 用每个测试折的占比，R ddml 用训练折的占比。
- **DML1 和 DML2**。这几个包都是先合并各折再求解（DML2）。R DoubleML 还可以各折分别求解再平均（DML1），得到 5,905.37。
- **截尾**。逻辑回归得到的倾向得分都没有碰到截尾界限，所以各包界限不同，不影响这几列。

有一处差距不是约定问题。CausalML 的估计值是对的，但在两份公开数据上，它报告的区间只有其他包的 1/70 到 1/120 宽。在 200 个模拟样本里，它的 95% 区间只有 5.5% 包含真实效应。[这个问题的报告](https://github.com/uber/causalml/issues/1071)在 2026-11-25 关闭，晚于 0.18.0 的发布。第一列的报错是它主动拒绝，因为 CausalML 不接受落在 0 和 1 之外的倾向得分拟合值。

下面用真实效应为 1 的模拟数据跑 StatsPAI，本页测试会实际运行这段代码。

```python
import numpy as np
import pandas as pd
import statspai as sp
from sklearn.linear_model import LinearRegression, LogisticRegression

rng = np.random.default_rng(2027)
n = 2000
X = rng.normal(size=(n, 5))
p = 1 / (1 + np.exp(-(0.8 * X[:, 0] - 0.5 * X[:, 1])))
d = (rng.uniform(size=n) < p).astype(int)
y = 1.0 * d + X[:, 0] + 0.5 * X[:, 1] ** 2 + rng.normal(size=n)
names = [f"x{i}" for i in range(1, 6)]
df = pd.DataFrame(X, columns=names).assign(d=d, y=y)

ols = LinearRegression()
logit = LogisticRegression(C=1e10, tol=1e-10, max_iter=5000)
spec = dict(data=df, y="y", treat="d", covariates=names, ml_g=ols)
folds = np.arange(n) % 5
plr = sp.dml(**spec, model="plr", ml_m=ols, fold_indices=folds)
ate = sp.dml(**spec, model="irm", ml_m=logit, fold_indices=folds)
print(f"Partially linear {plr.estimate:.4f} (SE {plr.se:.4f})")
print(f"Interactive, ATE {ate.estimate:.4f} (SE {ate.se:.4f})")
```

```text
Partially linear 0.9901 (SE 0.0592)
Interactive, ATE 0.9739 (SE 0.0709)
```

DoubleML 和 R DoubleML 返回同样的四个数。在 DoubleML 里，分折通过 `set_sample_splitting` 传入。

```py
import doubleml as dml

splits = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(5)]
m = dml.DoubleMLPLR(dml.DoubleMLData(df, "y", "d", names), ols, ols)
m.set_sample_splitting([splits])
m.fit()
```

## 结果二：分折和学习器都会改变答案

回头看 401(k) 的结果。部分线性模型用线性学习器得到 5,905，用随机森林得到 8,890。交互模型分别是 1,874 和 7,964。换包带来的差别远没有这么大。处理是随机分配时，学习器的影响就小得多。在再就业奖金实验里，部分线性模型用线性学习器得到 −0.072，用随机森林得到 −0.078，标准误都是 0.035。

下一张表保留所有默认设置，只换随机种子，各跑十次。最后一列是最高和最低估计值之差除以平均标准误。

| 401(k)，十个种子 | 均值 | 最低到最高 | 平均标准误 | 极差 / 标准误 |
| --- | --- | --- | --- | --- |
| DoubleML，部分线性，lasso（我们指定） | 5,878 | 5,737 到 5,979 | 1,532 | 0.16 |
| DoubleML，部分线性，随机森林（我们指定） | 8,780 | 8,567 到 8,999 | 1,346 | 0.32 |
| 同上，重复十次分折 | 8,767 | 8,607 到 8,844 | 1,345 | 0.18 |
| StatsPAI，部分线性 | 8,579 | 8,362 到 8,952 | 1,418 | 0.42 |
| StatsPAI，交互模型 | 8,415 | 7,456 到 9,656 | 1,389 | 1.58 |
| Causalis，交互模型 | 9,236 | 8,323 到 10,596 | 1,550 | 1.47 |
| EconML `LinearDML` | 7,340 | 5,371 到 8,600 | 1,465 | 2.20 |
| EconML `LinearDRLearner` | 2,169 | −7,725 到 8,161 | 5,912 | 2.69 |
| CausalML `XGBRRegressor` | 7,015 | 5,537 到 8,841 | 14 | 见上文 |

DoubleML 没有默认学习器，必须自己指定，我们给了 lasso 和随机森林。用同样的随机森林和同样的种子，StatsPAI 抽到的分折和 DoubleML 相同，十个估计值也相同。

- **EconML** 默认只分两折，并用交叉验证挑选学习器。`LinearDML` 挑中的学习器会随种子改变。有四个种子给结果变量挑了 lasso，估计值在 5,371 到 7,020 之间。另外六个挑了随机森林，估计值在 7,316 到 8,600 之间。改成五折、重复五次也没有稳定下来，五个种子的结果仍在 6,692 到 9,108 之间。自己指定学习器才能解决。
- **StatsPAI** 在部分线性模型里默认把 lasso、岭回归、随机森林和提升树叠加起来。结果比较稳，但它是这张表里最慢的默认设置。交互模型默认只用提升树，变动大得多。

重复交叉拟合能减小分折带来的那部分变动。仍用上面的模拟数据，跑二十个种子，先每次分一次折，再每次分十次折。

```python
fit = dict(**spec, model="irm", ml_m=logit, n_folds=5)
one = [sp.dml(**fit, random_state=s).estimate for s in range(20)]
ten = [sp.dml(**fit, n_rep=10, random_state=s).estimate for s in range(20)]
print(f"one split   {min(one):.3f} to {max(one):.3f}")
print(f"ten splits  {min(ten):.3f} to {max(ten):.3f}")
```

```text
one split 0.947 to 0.973
ten splits 0.961 to 0.969
```

## 各包提供哪些功能

「—」表示在测试版本里没有找到。

| 功能 | StatsPAI | DoubleML | EconML | CausalML | Causalis |
| --- | --- | --- | --- | --- | --- |
| 部分线性模型 | 有 | 有 | 有 | R-learner，只能用估计值 | — |
| 交互模型，ATE | 有 | 有 | 有 | DR-learner、TMLE | 有 |
| 交互模型，ATT | 有 | 有 | 只在因果森林里 | — | 有 |
| 部分线性 IV | 一个工具变量 | 多个工具变量 | 多个工具变量 | — | — |
| 交互式 IV（LATE） | 有 | 有 | 其他估计量，`LinearDRIV` | DR-IV learner | 有 |
| 同时估计多个处理变量 | 部分线性模型 | 有，含联合置信带 | 有 | — | — |
| 多个处理组 | 不在 `sp.dml` 里，且没有交叉拟合 | 有 | 有 | 有 | 有 |
| 聚类标准误 | 单维和两维 | 单维和两维 | — | — | 单维 |
| 两期 DID 的 DML | 有 | 有 | — | — | — |
| 交错 DID 的 DML | — | 有 | — | — | — |
| 带面板固定效应的 DML | 有 | 有 | — | — | — |
| 多期处理序列 | 有 | — | 有 | — | — |
| 分位数效应的 DML | — | 有 | — | — | — |
| 自己指定分折 | 有 | 有 | 有 | — | — |
| 重复交叉拟合 | 有 | 有 | 有 | — | — |
| 学习器调参或选择 | 叠加，限部分线性模型 | 调参 | 自动选择 | — | — |
| 遗漏变量的界 | 有，不含 IV | 有 | 有 | 其他检验 | 有 |
| 效应随协变量变化 | 线性投影、分组 | 线性投影、分组 | 主要用途 | 主要用途 | 分组 |
| 因果森林 | 有 | — | 有 | 有 | — |

EconML 的 `groups` 参数只保证同一个聚类分在同一折，不改变标准误。在我们的聚类模拟里，它的标准误一直是 0.0224，聚类标准误应为 0.0303。

**敏感性分析。** 假设有一个混杂因素，在两边各能解释 3% 的残差变异。我们跑的三个包给出的部分线性模型的界都是 2,112 到 9,699。界两侧的置信限却不同，StatsPAI 是 −546 到 12,166，EconML 是 −548 到 12,164，DoubleML 0.11.5 是 −356 到 12,357。原因是 DoubleML 把上下界的两个标准误弄反了。[修复](https://github.com/DoubleML/doubleml-for-py/pull/493)已在 2026-12-18 合并，我们实跑当天还没有发布。

**异质性效应。** 用同样的分折和学习器，把效应投影到收入上，StatsPAI、DoubleML 和 EconML 给出同样的斜率。因果森林则比较平均效应，参照是 R 的 `grf`，三个种子得到 7,896 到 7,898。StatsPAI 得到 7,854 到 8,014。EconML 的 `CausalForestDML` 用自动选择的学习器，得到 2,595 到 5,381，标准误在 3,451 到 4,289 之间。

## 证据、维护和智能体支持

| | StatsPAI | DoubleML | EconML | CausalML | Causalis |
| --- | --- | --- | --- | --- | --- |
| 怎么核对数值 | 存档的 R 和 Python 结果 | 自己重写一遍对照，R 姊妹版，公开的覆盖率模拟 | 模拟数据测试，蒙特卡洛脚本 | 模拟数据测试 | 测试对照 DoubleML |
| 首次发布 | 2025-07-26 | 2020-12-04 | 2019-03-06 | 2019-08-12 | 2025-10-14 |
| 最近发布 | 2026-12-28 | 2026-12-01 | 2026-11-18 | 2026-10-12 | 2026-12-05 |
| Python 版本 | 3.10 及以上 | 3.10 及以上 | 3.9 及以上 | 3.11 及以上 | 3.10 到 3.14 |
| 智能体支持 | MCP 服务器、函数 schema、`llms.txt` | — | — | — | `llms.txt` |
| 许可证 | MIT | BSD-3 | MIT | Apache-2.0 | MIT |

DoWhy 的 DML 估计由 EconML 完成，返回同样的 5,905.19。PyPI 上名为 `ddml` 的包属于 Datadog，和 Stata 的 ddml 无关。我们没有找到 Stata ddml 的 Python 移植版。更新、更小的包列在完整报告里。

## 需要手动设置的默认值

- **学习器**。自己指定，并且再报告一个学习器的结果作对照。
- **种子和重复次数**。固定种子，并重复交叉拟合。StatsPAI 和 DoubleML 用 `n_rep`，EconML 用 `mc_iters`。
- **EconML 的折数**。默认是 `cv=2`。DoubleML 和 StatsPAI 分五折，传 `cv=5` 才和它们一致。
- **EconML 和 Causalis 的结果模型**。EconML 的 `LinearDRLearner` 和 Causalis 的 IV 模型只拟合一个结果模型，把处理变量或工具变量当作多出来的一列。DoubleML 和 StatsPAI 每个组各拟合一个。用线性学习器时，ATE 是 2,981，不是 1,874。换成一个会自己分组拟合的学习器，差距就消失，上面的表就是这样做的。
- **EconML 的截尾**。`LinearDRLearner` 默认在 1e-6 处截断倾向得分，DoubleML、StatsPAI 和 Causalis 是 0.01。
- **DoubleML 与单边不依从**。如果没有工具变量就没人能接受处理，要给交互式 IV 模型传 `subgroups={"always_takers": False, "never_takers": True}`。用逻辑回归作学习器时，默认设置会报错。StatsPAI 会自己识别这种情况。
- **CausalML 的倾向得分**。请自己传入 `p`。我们模拟了随机分配的三个组，真实效应全为 0。DR-learner 用默认倾向得分时，十个种子的估计值在 −2.03 到 4.82 之间。传入 `p` 之后，都在 −0.03 到 0.06 之间。相关[问题报告](https://github.com/uber/causalml/issues/1115)还没有关闭。
- **CausalML 与 scikit-learn**。全新安装时选中了 scikit-learn 1.10.0，结果 CausalML 0.18.0 无法导入。请把 scikit-learn 固定在 1.9.1。
- **StatsPAI 的速度**。默认设置太慢时，直接指定学习器，比如 `ml_g="lasso", ml_m="lasso"`。用交互模型时，再设置 `n_rep`。

## 怎么选

- **DML 是论文的主要方法，或者需要交错 DID、分位数效应、样本选择、多个工具变量或调参**。选 DoubleML。
- **关心谁获益最多，或者该给谁分配政策**。选 EconML，并自己指定学习器。
- **营销类实验的 uplift 打分**。选 CausalML 来打分，平均效应的标准误用别的包算。
- **一个二元处理、聚类标准误、敏感性的界**。Causalis 也能做。它不能重复交叉拟合，请多跑几个种子看看。
- **DML 和 OLS、IV、DID 在同一个流程里，习惯 Stata 或 R 的写法，或者让 AI 智能体来做**。选 StatsPAI。函数背后的证据可以用 `sp.parity_status("dml")` 查。

[DML 任务页](double-machine-learning.md)用 StatsPAI 完整走了一遍分析。[sp.dml and DoubleML](../../guides/sp_dml_vs_doubleml.md)（英文）逐项对照两者的选项，[各库对比](python-econometrics-libraries.md)覆盖 DML 以外的 Python 计量库。[IV](iv-python-packages.md) 也有一篇同样做法的对比。

**系统学习。** 免费在线教材《用 AI 智能体做因果推断》[第 17 章](https://brycewang-stanford.github.io/statspai-book/zh/17-double-ml.html)，配有 Python、Stata 和 R 代码。

---

*2026-12-27 用上面列出的版本实跑，StatsPAI 部分为 2026-12-28。各包的功能信息来自它们自己的文档，链接见[完整报告](https://github.com/brycewang-stanford/StatsPAI/blob/main/benchmarks/dml_packages/RESULTS.md)。本页的 StatsPAI 代码由 `tests/test_docs_task_pages.py` 运行。[报告错误](https://github.com/brycewang-stanford/StatsPAI/issues)。*

本页英文版见 [Double machine learning in Python: which package?](../../tasks/dml-python-packages.md)。
