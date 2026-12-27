---
description: 用 Python 做合成控制法，数据为加州 99 号提案（Proposition 99）面板，包括安慰剂推断、差距图，以及与 R synthdid 和 Stata sdid 一致的合成双重差分（SDID）。
---

# Python 做合成控制法：从经典合成控制到合成双重差分（SDID）

**简短回答。** 只有一个个体（一个州、一个国家）受处理、另有几十个个体未受处理时，`sp.synth(df, outcome=..., unit=..., time=..., treated_unit=..., treatment_time=...)` 用未处理个体的加权平均来拟合处理个体在处理前的走势，并报告处理后的差距、空间安慰剂推断和对照池（donor）权重。`sp.sdid` 提供合成双重差分，`sp.synth` 的 `method=` 可以在大约二十种变体之间切换（augmented、penalized、conformal 等）。在下面的加州烟草数据上，`sp.sdid` 返回 −15.60，与 R `synthdid` 和 Stata `sdid` 在同一面板上打印的数字相同。

## 什么时候适用

- **估计量**。处理个体受到的效应，按处理后的每一期报告，也可以对整个处理后时期取平均。
- **假设**。未处理个体的某个加权平均，能够复现处理个体在没有处理时的走势。这需要一个较长的处理前时期，权重要在这段时期拟合得好，而且对照池里的个体没有受到处理的影响。
- **数据**。平衡面板，一个（或少数几个）处理个体，处理日期只有一个。如果很多处理个体在不同日期受处理，更适合用[双重差分](difference-in-differences.md)，或者用带 0/1 `treat=` 列的 `sp.sdid`。
- **不适用的情形**。处理个体落在对照池的范围之外（每年的结果都是最高或最低）。这时权重无法复现它，处理前的拟合也会暴露这一点。

## 安装

```bash
pip install statspai
```

## 1. 合成控制估计

数据是 Abadie、Diamond 和 Hainmueller (2010) 使用的面板，即 1970–2000 年美国 39 个州的人均卷烟销量（包）。加州的 99 号提案从 1989 年起提高了烟草税。这是真实面板，与 R `tidysynth` 中 `smoking` 数据的行完全相同。

```python
import statspai as sp

df = sp.datasets.california_prop99()

sc = sp.synth(df, outcome="cigsale", unit="state", time="year",
              treated_unit="California", treatment_time=1989)
print(f"ATT {sc.estimate:.2f}, pre-period RMSE {sc.model_info['pre_treatment_rmse']:.2f}")
print(sc.model_info["weights"].round(3).to_string(index=False))
```
```text
ATT -19.51, pre-period RMSE 1.66
unit weight
Utah 0.394
Montana 0.232
Nevada 0.205
Connecticut 0.109
...
```

1989 年以后，加州每人每年比它的合成控制少卖约 19.5 包烟。不加预测变量时，权重是在单纯形上用最小二乘去拟合 19 个处理前的结果值。这个问题只有一个解，StatsPAI 也做了检查（`model_info["weight_solution_nonunique"]` 为 `False`）。

## 2. 安慰剂推断与作图

`sp.synth` 把 38 个对照州逐个当作处理州重跑一遍，再看加州的处理后/处理前 RMSPE 之比在 39 个州中排第几。

```python
print(f"placebo p-value {sc.pvalue:.3f} = {round(sc.pvalue * 39)}/39")
lo, hi = sc.ci
print(f"95% interval from inverting the placebo test [{lo:.1f}, {hi:.1f}]")
sc.plot()
```
```text
placebo p-value 0.077 = 3/39
95% interval from inverting the placebo test [-58.6, 19.6]
```

加州排第三。有两个安慰剂州（Missouri 和 Virginia）的比值更大，因为它们处理前的拟合非常紧。所以用这种只基于结果变量的权重，安慰剂检验在 5% 水平上不拒绝原假设。这个区间是同一个秩检验不拒绝的那些常数效应的集合（Firpo 和 Possebom 2018），所以它并不以估计值为中心对称。`sc.plot()` 画出加州与其合成控制的对比。

## 3. 合成双重差分（SDID）

`sp.sdid` 同时对个体和处理前各期加权，并允许加州与其合成控制之间存在水平差异。

```python
sd = sp.sdid(df, outcome="cigsale", unit="state", time="year",
             treated_unit="California", treatment_time=1989, seed=0)
print(f"SDID {sd.estimate:.2f} (placebo SE {sd.se:.1f})")
for m in ["sc", "did"]:
    r = sp.sdid(df, outcome="cigsale", unit="state", time="year",
                treated_unit="California", treatment_time=1989, method=m, seed=0)
    print(f"{m:4s} {r.estimate:.2f}")
```
```text
SDID -15.60 (placebo SE 10.3)
sc -19.62
did -27.35
```

这三个点估计与 R `synthdid` 0.0.9 和 Stata `sdid` 在这个面板上报告的数字相同。`method="sc"` 用的是 `synthdid` 的权重求解器，所以它与上面的 `sp.synth` 接近，但不完全相同。安慰剂标准误是随机的（200 次安慰剂抽取），会随 `seed` 略有变化。

## 这些数字核对过什么

- `sp.sdid` 在这个面板上的结果是 −15.6038278727，来自 R `synthdid::synthdid_estimate`（synthdid 0.0.9，用它自带的 `california_prop99` 数据），相对误差在 1e-8 以内一致。时间安慰剂（−1.667）在 1e-6 以内一致（`tests/reference_parity/test_oct2026_fourth_pass.py`）。在一份教材日志里，Stata `sdid` 对 `method(sdid)`、`method(sc)` 和 `method(did)` 分别打印 −15.60383、−19.61966 和 −27.34911，StatsPAI 会重放这份日志（`tests/external_parity/test_clarke_microeconometrics_logs.py`）。
- `sp.synth` 使用默认（只基于结果变量）的权重时，在测试套件用到的 Basque 面板上，估计值与 R `Synth` 的差距在 1e-9 以内，16 个安慰剂效应一致到 R 求解器能达到的精度，安慰剂标准差在 1e-6 以内（`tests/reference_parity/test_synth_basque_equal_v_parity.py`）。那个面板是模拟复制品，所以这里检验的是求解器，不是某个已发表的数字。其余证据见 `sp.parity_status("synth")`。
- 加入预测变量（`special_predictors=`）时，经典估计量要在预测变量权重上搜索，这是一个非凸问题。R `Synth` 和 Stata `synth` 可能停在局部最优，所以即使数据相同，对照池权重也会不同。从 1.66 起，StatsPAI 默认寻找全局最优。在加州、巴斯克和两德统一数据上，它找到的最优拟合与 R `MSCMT` 相同（见[实测对比](synthetic-control-python-packages.md)）。1.65 及更早的版本要自己传 `v_search="global"`，它们的默认搜索在前两份数据上提前停了。另见[合成控制指南](../../guides/synth.md)（英文）。

## 报告前要检查

- **处理前拟合**。先看 `model_info["pre_treatment_rmse"]` 和图，再去解读差距。拟合差的话，处理后的差距就无法解释。
- **设定**。只基于结果变量的权重与 Abadie–Diamond–Hainmueller 的预测变量做法，在这里给出的权重不同。要报告用的是哪一种。如果用了预测变量，还要说明预测变量权重的规则（`v_method=`）。
- **拟合差的安慰剂**。自身处理前拟合很差的安慰剂州，会让秩检验偏大或偏小。`sp.synth_loo` 每次去掉一个对照个体，`sp.synth_compare` 把几种方法并排运行。
- **替代方法**。增强合成控制（`sp.augsynth`）用结果模型修正拟合。`scpi` 风格的预测区间由 `sp.scpi` 给出。

## Stata 和 R 的对应写法

| 任务 | Stata | R | StatsPAI |
| --- | --- | --- | --- |
| 经典合成控制 | `synth`（SSC） | `Synth::synth()`、`tidysynth` | `sp.synth()` |
| 安慰剂运行与 p 值 | `synth_runner`（GitHub，需要 `synth`） | `tidysynth` 的 `generate_placebos = TRUE`、`grab_significance()` | `sp.synth()`（默认） |
| 合成双重差分 | `sdid`（SSC） | `synthdid::synthdid_estimate()`（GitHub） | `sp.sdid()` |
| 增强合成控制 | | `augsynth::augsynth()`（GitHub） | `sp.augsynth()` |
| 预测区间 | `scpi`（GitHub，调用 Python） | `scpi`（CRAN） | `sp.scpi()` |

用 `sp.parity_status("sdid")` 可以查看其中任一函数的证据。

## 其他 Python 选择

2026-12-18 按各包的 PyPI 页面和 README 核对。所列方法以各包自己的文档为准。

| 包 | 版本（日期） | 许可证 | 文档中列出的功能 |
| --- | --- | --- | --- |
| [pysyncon](https://github.com/sdfordham/pysyncon) | 1.7.1 (2026-12-20) | MIT | Synth、robust、augmented 和 penalized 合成控制，安慰剂检验和置信区间。目标是与 R `Synth` 和 `augsynth` 结果一致，并有复现已发表例子的 notebook。 |
| [scpi_pkg](https://nppackages.github.io/scpi/) | 4.0.0 (2026-06-02) | GPL-3.0 | 合成控制的估计和预测区间，支持一个或多个处理个体以及交错处理，出自该方法的作者。R 和 Stata 也有同名的包。 |
| [mlsynth](https://github.com/jgreathouse9/mlsynth) | 1.0.0 (2026-06-20) | MIT | 46 个估计量类（经典合成控制、面板数据方法、因子模型、SDID、proximal SC、实验设计），通过统一的配置接口调用。README 建议从 GitHub 安装。 |
| [CausalPy](https://github.com/pymc-labs/CausalPy) | 0.9.0 (2026-07-28) | Apache-2.0 | 基于 PyMC 的贝叶斯合成控制，另有 DiD、RD 和中断时间序列。 |
| [synthdid](https://github.com/d2cml-ai/synthdid.py) | 0.10.1 (2024-06-27) | MIT（licence 字段） | SDID，提供安慰剂、bootstrap 和 jackknife 标准误，支持协变量和交错处理，沿用 R 和 Stata 的代码。 |
| [azcausal](https://github.com/amazon-science/azcausal) | 0.2.5 (2026-04-30) | Apache-2.0 | DiD 和 SDID，提供安慰剂、bootstrap 和 jackknife 误差。 |
| [SyntheticControlMethods](https://github.com/OscarEngelbrektson/SyntheticControlMethods) | 1.1.17 (2021-10-07) | Apache-2.0 | 经典和 penalized 合成控制，时间和空间安慰剂，作图。2021 年以后没有新版本。 |

scpi_pkg 出自方法作者本人。pysyncon 的算法接近 R `Synth` 和 `augsynth`，但它默认的预测变量权重搜索常常提前停下。StatsPAI 的长处是覆盖面和统一接口。合成控制、SDID、增强合成控制、预测区间等共用一个结果对象，上面的核对说明了哪些数字与 R 或 Stata 一致。各包在同一份数据上的实测见[Python 做合成控制用哪个包](synthetic-control-python-packages.md)。另见[各库对比](python-econometrics-libraries.md)。

**系统学习。** 免费在线教材《用 AI 智能体做因果推断》[第 25 章](https://brycewang-stanford.github.io/statspai-book/zh/25-synthetic-control.html)，配有 Python、Stata 和 R 代码。

---

*本页在 StatsPAI 1.56.1 上测试（2026-12-18）。页面上的代码和数字由 `tests/test_docs_task_pages.py` 运行。
[报告问题](https://github.com/brycewang-stanford/StatsPAI/issues)。*

本页英文版见 [Synthetic control in Python](../../tasks/synthetic-control.md)。
