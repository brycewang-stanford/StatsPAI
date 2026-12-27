---
description: Python 做断点回归（RDD）用哪个包？我们在同一份数据上实跑了 rdrobust、diff-diff、rdrobust-rust、StataFlow、StatsPAI、DoubleML RDFlex、rdhonest、CausalPy 和 rdd，并逐项与 R rdrobust 核对。
---

# Python 做断点回归（RDD）用哪个包？同一份数据实测对比

**简短回答。** 如果只要标准的稳健偏差校正估计，五个 Python 包在美国参议院数据上给出的数字都和 R `rdrobust` 一样（2026-12-27 实跑）。**rdrobust** 是官方移植版，由提出这套方法的作者自己维护，修正最先进到这里。它的姊妹包补上了密度检验、局部随机化、功效计算、多断点和边界断点。**diff-diff** 用 MIT 许可证，做精确断点、模糊断点、密度检验和 RD 图，但没有聚类标准误和拐点设计。**rdrobust-rust** 在小数据上做单次精确断点拟合，这次测下来最快。**StatsPAI** 把这些设计和诚实置信区间（honest CI）放在同一个 MIT 许可的包里，还给 AI 智能体提供 MCP 服务器，但它默认对齐的是 R `rdrobust` 4.0.0，不是最新版。想用机器学习做协变量调整，**DoubleML** 更合适。**CausalPy** 拟合贝叶斯回归，带宽要你自己定。

## 怎么比的

- **数据**。美国参议院选举（1,390 场，其中 1,297 场有结果变量，精确断点），用的是 StatsPAI 自带的版本。`rdhonest` 包自带的退休与消费数据（30,006 个意大利家庭，模糊断点，年龄按整岁记录）。另有加协变量和按州聚类两项检查，用 `rdrobust` 包自带的参议院数据。
- **设定**。局部线性拟合，二次项做偏差校正，三角核，MSE 最优带宽（`mserd`），最近邻方差，对重复取值做调整。这就是 R `rdrobust` 的默认设定。
- **版本**。rdrobust 2.1.4、rddensity 3.0.1、rdlocrand 3.0.1、rdpower 2.0.1、diff-diff 4.3.0、rdrobust-rust 0.1.1、StataFlow 1.4.0、StatsPAI 1.65.0、DoubleML 0.11.5、rdhonest 0.0.1、CausalPy 0.9.0、rdd 0.0.3、DoWhy 0.14，Python 3.12。参照是 R rdrobust 4.1.4、rddensity 3.0 和 RDHonest 1.0.3。有三个包以 R rdrobust 4.0.0 为对齐目标，所以这个版本也跑了一遍。
- **复现**。脚本、原始日志和完整报告在 [`benchmarks/rd_packages/`](https://github.com/brycewang-stanford/StatsPAI/tree/main/benchmarks/rd_packages)。先跑 `sh setup.sh`，再跑 `sh run_all.sh`，每个包和 R 都会重跑一遍。

StatsPAI 由我们维护。如果下面哪一格有误或过时，请[提交 issue](https://github.com/brycewang-stanford/StatsPAI/issues)。

## 结果：五个包数字一样

| 包 | 参议院，精确断点，估计值（标准误） | 稳健 95% 区间 | 退休，模糊断点，估计值（标准误） | 稳健 95% 区间 |
| --- | --- | --- | --- | --- |
| R `rdrobust` 4.1.4（参照） | 7.4141 (1.4587) | [4.0937, 10.9193] | −0.2270 (0.1346) | [−0.5166, 0.0385] |
| rdrobust 2.1.4 | 7.4141 (1.4587) | [4.0937, 10.9193] | −0.2270 (0.1346) | [−0.5166, 0.0385] |
| diff-diff 4.3.0 | 7.4141 (1.4587) | [4.0937, 10.9193] | −0.2270 (0.1346) | [−0.5166, 0.0385] |
| rdrobust-rust 0.1.1 | 7.4141 (1.4587) | [4.0937, 10.9193] | −0.2270 (0.1346) | [−0.5166, 0.0385] |
| StatsPAI 1.65.0 | 7.4141 (1.4587) | [4.0937, 10.9193] | −0.2270 (0.1346) | [−0.5166, 0.0385] |
| StataFlow 1.4.0 | 7.4141 (1.4587) | [4.0937, 10.9193] | 要先给定带宽 | |

表里的估计值是常规估计，区间是稳健偏差校正区间，和 `rdrobust` 打印的方式一致。参议院数据上每个包选出的带宽都是 h = 17.754、b = 28.028。

再往后看小数位，这些包分成两组。rdrobust 2.1.4 在参议院数据上与 R 4.1.4 相差约 1e-12。StatsPAI、diff-diff、rdrobust-rust 和 StataFlow 与 R 4.0.0 相差约 1e-12，与 R 4.1.4 相差约 6e-8，因为两个版本之间选带宽的规则有一处小改动。给 StatsPAI 传 `rdrobust_version="4.1.1"`，就换成新规则。

StatsPAI 这一行的代码如下，本页测试会实际运行它。

```python
import statspai as sp

senate = sp.datasets.lee_2008_senate()
rd = sp.rdrobust(senate, y="y", x="x", c=0)
conv, robust = rd.model_info["conventional"], rd.model_info["robust"]
print(f"h {rd.model_info['bandwidth_h']:.3f}  estimate {conv['estimate']:.4f}  SE {conv['se']:.4f}")
print(f"robust CI {robust['ci'][0]:.4f} to {robust['ci'][1]:.4f}")

dens = sp.rddensity(senate, x="x", c=0)
print(f"density test T {dens.estimate:.4f}  p {dens.pvalue:.4f}")
```

```text
h 17.754 estimate 7.4141 SE 1.4587
robust CI 4.0937 to 10.9193
density test T -0.8753 p 0.3814
```

rddensity、diff-diff 和 R `rddensity` 3.0 的密度检验结果与此相同。

## 哪些地方数字不一样

- **聚类标准误和 HC1 标准误**。rdrobust 在 2026-12-21 发布的版本（R 4.1.4、Python 2.1.3）修正了常规标准误。偏差带宽比主带宽宽时，`vce="hc1"` 和聚类两种情况都会受影响。参议院数据按州聚类，rdrobust 2.1.4 是 1.5347，StatsPAI 和 rdrobust-rust 是 1.5339。稳健标准误三家都是 1.7959，所以稳健区间不变。StatsPAI 在 1.65.1 之后的版本加入了修正后的规则，传 `rdrobust_version="4.1.4"` 即可。
- **StataFlow** 用 `vce="cluster"` 得到的稳健标准误是 1.7939，R 是 1.7959。加协变量时，它选的带宽从第五位数字开始与 R 不同。这些差距在它自己的文档里都有说明。
- **诚实置信区间**。R `RDHonest` 给出 8.030，95% 区间 [3.820, 12.240]，StatsPAI 的 `sp.rd_honest` 与它相同。Python 的 rdhonest 0.0.1 给出 8.026 和 [3.815, 12.236]，因为它选的带宽是 9.863，而不是 9.844。带宽相同时三家一致。rdhonest 0.0.1 做模糊断点时，默认方差会直接报错，改用 `se_method="EHW"` 可以跑通。
- **机器学习协变量调整**。1,108 场有三个协变量的参议院选举里，不加协变量的稳健标准误是 1.75，用 `rdrobust` 做线性调整是 1.66。换成随机森林，对十次样本划分取平均，DoubleML 是 1.73，StatsPAI 的 `sp.rd_flex` 是 1.98，用它默认的梯度提升则是 2.22。RDFlex 只在断点附近拟合学习器，`sp.rd_flex` 用全部数据拟合，在这份数据上反而比不调整的区间更宽。
- **CausalPy** 不设 `bandwidth=` 就用全部样本。全样本的后验均值是 6.04，限制在断点两侧 17.75 个百分点以内是 7.06。
- **rdd** 0.0.3 默认让断点两侧共用一个斜率。用它自己选的带宽 7.55，结果是 7.96 (1.99)。这个包 2019 年以后没有再发布新版本。
- **DoWhy** 0.14 的 RD 选项是在你指定的窗口里，把驱动变量当作工具变量来估计，不拟合斜率，所以是另一种估计量。参议院数据上，窗口取 17.75 个百分点时是 12.45，取 5 个百分点时是 7.21。

## 各包支持哪些设计

「有」表示测试版本里存在有文档的选项或函数。第一列是 rdpackages 整个系列，功能不在 `rdrobust` 里的写明了包名。

| | rdpackages | StatsPAI | diff-diff | rdrobust-rust | StataFlow | DoubleML | rdhonest | CausalPy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 精确断点 | 有 | 有 | 有 | 有 | 有 | 有 | 有 | 有 |
| 模糊断点 | 有 | 有 | 有 | 有 | 要给定带宽 | 有 | 有，需 `se_method="EHW"` | — |
| 拐点设计 | 有 | 有 | — | 有 | — | `deriv=1` | — | 有 |
| 自动选带宽 | 有 | 有 | 有 | 有 | 有 | 有 | 有 | — |
| 协变量 | 有 | 有 | 有 | 有 | 有 | 机器学习 | 有 | 写进公式 |
| 聚类标准误 | 有 | 有 | — | 有 | 有 | — | 有 | — |
| 重复取值或离散驱动变量 | 有 | 有 | 有 | 有 | 有 | 由 rdrobust 处理 | 有 | — |
| RD 图 | 有 | 有 | 有 | 只给数值 | 有 | — | 分箱散点图 | 有 |
| 密度检验 | `rddensity` | 有 | 有 | — | — | — | — | 直方图检查 |
| 局部随机化 | `rdlocrand` | 有 | — | — | — | — | — | — |
| 诚实置信区间 | — | 有 | — | — | — | — | 有 | — |
| 功效与样本量 | `rdpower` | 有 | — | — | — | — | — | — |
| 多个断点或多个驱动变量 | `rdmulti` | 有 | — | 每个断点各拟合一次 | — | — | — | — |
| 二维边界断点 | `rd2d` | 有 | — | — | — | — | — | — |
| 贝叶斯估计 | — | 有 | — | — | — | — | — | 有 |

局部随机化和功效计算两边都跑过。窗口取断点两侧 0.75 个百分点，`rdlocrand` 和 `sp.rdrandinf` 都得到 9.6895。要检出 5 个百分点的效应，R `rdpower`、Python `rdpower` 和 `sp.rdpower` 算出的功效都是 0.819。多断点、二维边界和贝叶斯函数这次没有比较。

另外，`lddtest` 提供 McCrary 一类的密度检验，`insurance-rdd` 是面向保险定价的 rdpackages 封装，两者都不是另一套通用的 RD 估计量。

## 速度

中位耗时，单位毫秒，跑了两轮。**测试时机器并不空闲**，这些数字只看量级。

| | 参议院，精确断点（1,297 行） | 模拟数据，精确断点（100,000 行） | 住房贷款，模糊断点（214,144 行，驱动变量只有 84 个取值） |
| --- | --- | --- | --- |
| rdrobust，装了 numba | 3–7 | 68–96 | 2,300–2,700 |
| rdrobust，没装 numba | 32–34 | 1,400–1,500 | 约 150,000 |
| rdrobust-rust | 1 | 78–82 | 3,800–4,000 |
| StatsPAI，默认调用 | 16–18 | 260–270 | 260–280 |
| StatsPAI，`manipulation_test=False` | 7 | 150–180 | 150–190 |
| diff-diff | 40–41 | 2,500 | 4,800–5,200 |
| StataFlow | 66–67 | 3,300–3,400 | — |
| R `rdrobust` 4.1.4 | 22–23 | 1,200 | 13,000 |

`pip install rdrobust` 不会装 numba，建议用 `pip install "rdrobust[speed]"`，代价是首次调用要多花约 0.1 秒编译。StatsPAI 每次默认调用 `sp.rdrobust` 都会顺带做一次密度检验，这占了一部分时间。驱动变量连续时，StatsPAI 比装了 numba 的 rdrobust 和 rdrobust-rust 慢；驱动变量有大量重复取值时，它更快。

## 对齐证据、智能体支持和许可证

| | 与 R 或 Stata 一致的证据 | 智能体支持 | 许可证 |
| --- | --- | --- | --- |
| rdpackages | 与 R、Stata 版本同一批作者，更新日志记录了三种语言的交叉核查 | — | GPL-3.0 |
| StatsPAI | 测试套件里存有冻结的 R 和 Stata 结果 | MCP 服务器、函数 schema、`llms.txt` | MIT |
| diff-diff | 存有 R `rdrobust` 4.0.0 和 `rddensity` 3.0 的结果 | LLM 指南、`llms.txt` | MIT |
| rdrobust-rust | 123 组由 R 生成的测试数据，另有与 Stata 的对比 | — | GPL-3.0 |
| StataFlow | 与 Stata 17 对比，并列出已知差距 | — | MIT |
| DoubleML | 最后一步直接调用 `rdrobust` | — | BSD-3-Clause |
| rdhonest | R `RDHonest` 的移植版 | — | GPL-3.0 |
| CausalPy | 不是移植版 | agent skills | Apache-2.0 |

## 需要手动设置的默认值

- **报告哪个估计值**。`rdrobust` 打印常规估计（7.41）加稳健区间。StatsPAI 的 `.estimate` 和 diff-diff 的 `.att` 放的是偏差校正后的估计（7.51）。两个包也都存了另一个数。
- **StatsPAI** 默认跟 R 4.0.0。要用新的带宽规则，传 `rdrobust_version="4.1.1"`。从 1.65.1 之后的版本起，传 `rdrobust_version="4.1.4"` 还会包含 2026 年 12 月对常规 HC1 和聚类标准误的修正。
- **缺失值**。rdrobust、StatsPAI、diff-diff 和 StataFlow 会删掉 93 场没有结果变量的选举，其中 StatsPAI 和 diff-diff 会发警告说明。rdrobust-rust 和 rdhonest 直接报错。
- **CausalPy** 要自己设 `bandwidth=`。想让两侧斜率不同，公式里要写 `x:treated`。
- **rdd** 要用 `equation=` 才能让两侧斜率不同。
- **局部随机化**的 p 值与随机种子有关，各包的默认种子不同。

## 怎么选

- **要参考实现，或者要最新的修正**。选 rdrobust，装上 numba，再配 rddensity。
- **要 MIT 许可证，做精确或模糊断点，不需要聚类**。选 diff-diff。还要聚类、拐点设计或诚实置信区间，选 StatsPAI。
- **要跑成千上万次小样本的精确断点拟合**。选 rdrobust-rust。
- **协变量很多，想用机器学习调整**。选 DoubleML 的 `RDFlex`。
- **想自己写贝叶斯模型**。选 CausalPy。
- **断点回归只是整个实证流程中的一步，习惯 Stata 或 R 的写法，或者让 AI 智能体来做分析**。选 StatsPAI。任何函数背后的证据都可以用 `sp.parity_status("rdrobust")` 查。

[断点回归任务页](regression-discontinuity.md)用 StatsPAI 完整走了一遍分析。[RD chooser](../../guides/choosing_rd_estimator.md)（英文）帮你挑估计量，[库对比页](python-econometrics-libraries.md)覆盖断点回归以外的 Python 计量库。

**系统学习。** 免费在线教材《用 AI 智能体做因果推断》[第 21 章](https://brycewang-stanford.github.io/statspai-book/zh/21-regression-discontinuity.html)，配有 Python、Stata 和 R 代码。

---

*2026-12-27 用上面列出的版本实跑。各包的功能信息来自它们自己的文档，链接见[完整报告](https://github.com/brycewang-stanford/StatsPAI/blob/main/benchmarks/rd_packages/RESULTS.md)。本页的 StatsPAI 代码由 `tests/test_docs_task_pages.py` 运行。[报告错误](https://github.com/brycewang-stanford/StatsPAI/issues)。*

本页英文版见 [Regression discontinuity in Python: which package?](../../tasks/rd-python-packages.md)。
