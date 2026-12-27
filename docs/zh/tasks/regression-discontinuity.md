---
description: 用 Python 做断点回归（RDD），包括 rdrobust 风格的稳健偏差校正推断、密度（操纵）检验和 RD 图。
---

# Python 做断点回归（RDD）：rdrobust 稳健偏差校正、密度检验与 RD 图

**简短回答。** `sp.rdrobust(data=df, y="y", x="running", c=0)` 估计精确断点回归（sharp RD），使用 MSE 最优带宽和稳健偏差校正置信区间，做法遵循 Stata 和 R 的 `rdrobust` 包。加上 `sp.rddensity` 检验驱动变量是否被操纵，用 `sp.rdplot` 画分箱散点图。在下面的美国参议院数据上，带宽、估计值和标准误与 R 的 `rdrobust::rdrobust()` 和 Stata 的 `rdrobust` 一致（`sp.parity_status("rdrobust")`）。模糊断点（fuzzy RD）传入 `fuzzy="d"`。

## 什么时候适用

- **估计量**。断点处个体的平均效应。
- **假设**。潜在结果在断点处连续，个体无法在断点附近精确排序（检查密度和协变量平衡）。
- **数据**。驱动变量在断点两侧附近都有足够的观测。驱动变量离散时，见 [RD chooser](../../guides/choosing_rd_estimator.md)（英文）。

## 例子：美国参议院选举的在位优势

`x` 是政党在第 *t* 次选举中的得票率差距，`y` 是它在 *t*+2 年的得票率。数据随 R 的 `rdrobust` 发布。

```python
import statspai as sp

senate = sp.datasets.lee_2008_senate()
rd = sp.rdrobust(data=senate, y="y", x="x", c=0)
print(rd.summary())
```
```text
RD Effect: 7.51 ***
Std. Error: (1.74)
[95% CI]: [4.09, 10.92]
...
Conventional 7.4141 1.4587 5.0826 0.0000 4.5551 10.2732
Robust 7.5065 1.7413 4.3110 0.0000 4.0937 10.9193
```

勉强胜选使两年后的得票率提高约 7.4 个百分点（偏差校正后为 7.5）。首行报告的是稳健偏差校正的估计值和区间，这也是 `rdrobust` 推荐用于推断的结果。

## 操纵检验与 RD 图

```python
dens = sp.rddensity(data=senate, x="x", c=0)
print(dens.summary())
sp.rdplot(data=senate, y="y", x="x", c=0)
```
```text
P-value: 0.381
```

没有证据表明断点处存在聚集（Cattaneo–Jansson–Ma 密度检验，p = 0.38）。

## 报告前要检查

- 密度检验（`sp.rddensity`）和断点处的协变量平衡（`sp.rdbalance`）。
- 对带宽的敏感性（`sp.rdbwsensitivity`）和安慰剂断点（`sp.rdplacebo`）。
- `sp.rd_honest` 给出 Armstrong–Kolesár 风格的偏差感知（bias-aware）区间，局部随机化推断在 `sp.rdrandinf`。

## Stata 和 R 的对应写法

| 任务 | Stata | R | StatsPAI |
| --- | --- | --- | --- |
| 估计 | `rdrobust y x, c(0)` | `rdrobust::rdrobust(y, x, c = 0)` | `sp.rdrobust(data=df, y="y", x="x", c=0)` |
| 带宽 | `rdbwselect` | `rdbwselect()` | `sp.rdbwselect()` |
| 密度检验 | `rddensity` | `rddensity()` | `sp.rddensity()` |
| 作图 | `rdplot` | `rdplot()` | `sp.rdplot()` |

## 其他 Python 选择

同一批作者的官方 `rdrobust` Python 移植版（GPL-3.0）覆盖估计、带宽选择和作图。DoubleML 的 `RDFlex` 加入了机器学习协变量调整。九个包在同一份数据上的结果见[断点回归用哪个包](rd-python-packages.md)，其他方法见[各库对比](python-econometrics-libraries.md)。

**系统学习。** 免费在线教材《用 AI 智能体做因果推断》[第 21 章](https://brycewang-stanford.github.io/statspai-book/zh/21-regression-discontinuity.html)，配有 Python、Stata 和 R 代码。

---

*本页在 StatsPAI 1.43.1 上测试（2026-11-12）。页面上的代码和数字由 `tests/test_docs_task_pages.py` 运行。
[报告问题](https://github.com/brycewang-stanford/StatsPAI/issues)。*

本页英文版见 [Regression discontinuity in Python](../../tasks/regression-discontinuity.md)。
