---
description: 用 Python 做双重差分（DID），包括交错 DID 的 Callaway-Sant'Anna 估计、Goodman-Bacon 分解和事件研究，全部在真实数据上运行。
---

# Python 做双重差分（DID）：从 TWFE 到 Callaway-Sant'Anna

**简短回答。** 处理时点交错（不同个体在不同年份受处理）时，不要停在双向固定效应（TWFE）回归。在 Python 里，StatsPAI 几次调用就能走完整个流程。`sp.feols` 给出 TWFE 基准，`sp.bacon_decomposition` 看是哪些比较在驱动它，`sp.callaway_santanna` 加 `sp.aggte` 给出对异质性稳健的 ATT 和事件研究，`sp.honest_did` 检验结论对平行趋势偏离的敏感性。在下面用到的 castle doctrine 面板上，这些数字与 Stata（`reghdfe`、`bacondecomp`、`csdid`）和 R（`fixest`、`did`）一致，见[完整复现](../../guides/mixtape_castle_replication.md)（英文）。

## 什么时候适用

- **估计量**。处理组平均处理效应（ATT），可以报告总体值，也可以按队列或按处理后的时间分别报告。
- **识别假设**。受处理队列与对照组（这里是从未受处理的州）满足平行趋势，并且没有预期效应。
- **数据**。面板数据（或重复截面），包含个体 id、时间变量、结果变量，以及每个个体首次受处理的时期。
- **不适用的情形**。处理会反复开关时（见 `sp.did_multiplegt_dyn`），没有可信的对照组时（见[合成控制](../../guides/synth.md)），或者只有一个处理个体时。

## 安装

```bash
pip install statspai
```

## 1. 双向固定效应基准

数据是美国 50 个州 2000–2010 年的面板。各州在不同年份通过了 "castle doctrine" 法律（Cheng 和 Hoekstra 的研究，数据随 *Mixtape* 再分发）。结果变量是每 10 万人凶杀率的对数。

```python
import statspai as sp

df = sp.datasets.castle_doctrine(event_time=True)   # adds the cohort column `gvar`

twfe = sp.feols("l_homicide ~ post | sid + year", data=df, cluster="sid")
print(twfe.summary())
```
```text
post 0.0694 0.0559 1.2424 0.2200 -0.0429 0.1817
```

拟合时 StatsPAI 会给出警告。`post` 在五个不同日期开启，TWFE 权重里有 2.4% 落在把已受处理的州当作对照的比较上。接下来两步处理的就是这个问题。

## 2. TWFE 的数字由哪些比较驱动

```python
bacon = sp.bacon_decomposition(df, y="l_homicide", treat="post", time="year", id="sid")
print(bacon["decomposition"].groupby("type")["weight"].sum().round(3))
```
```text
Earlier vs Later Treated 0.077
Later vs Earlier Treated 0.024
Treated vs Untreated 0.899
```

## 3. 对异质性稳健的 ATT（Callaway–Sant'Anna）

```python
cs = sp.callaway_santanna(df, y="l_homicide", g="gvar", t="year", i="sid",
                          control_group="nevertreated")
att = sp.aggte(cs, type="simple")
print(att.summary())
```
```text
ATT: 0.110 ***
Std. Error: (0.039)
[95% CI]: [0.034, 0.186]
```

稳健 ATT（0.110）比 TWFE（0.069）大约 60%。这里是解析标准误和逐点置信区间。R 的 `did` 默认用乘数 bootstrap 和一致置信带，想得到这些，在 `sp.aggte` 里传入 `bstrap=True, cband=True`。

## 4. 事件研究

```python
es = sp.aggte(cs, type="dynamic")
print(es.detail[["relative_time", "att", "se"]].round(3).to_string(index=False))
es.plot()
```
```text
relative_time att se
...
0 0.097 0.040
1 0.112 0.049
```

## 报告前要检查

- **事前趋势**。看事件研究里的提前期系数。这里最早的几期（−9、−7）只靠很少几个队列支撑。用 `sp.pretrends_test` 做联合检验，并报告 `sp.honest_did` 给出的区间，而不是只给一个通过或不通过的结论。见 [sensitivity analysis](../../guides/honest_did.md)（英文）。
- **队列编码**。法律通过当年只算部分受处理。把队列编成 `effyear` 还是 `effyear + 1`，ATT 会从 0.110 变到 0.019。所以两种都要报告，或者去掉通过当年（细节见[复现指南](../../guides/mixtape_castle_replication.md)）。
- **估计量选择**。Sun–Abraham（`sp.sun_abraham`）、Borusyak–Jaravel–Spiess 插补（`sp.bjs`）和 Gardner 两阶段（`sp.gardner_did`）做的比较各不相同。[DiD chooser](../../guides/choosing_did_estimator.md)（英文）会告诉你哪个适合你的数据。

## Stata 和 R 的对应写法

| 步骤 | Stata | R | StatsPAI |
| --- | --- | --- | --- |
| TWFE | `reghdfe y post, absorb(id year) vce(cluster id)` | `fixest::feols(y ~ post \| id + year, cluster = ~id)` | `sp.feols("y ~ post \| id + year", data=df, cluster="id")` |
| 分解 | `bacondecomp` | `bacondecomp::bacon()` | `sp.bacon_decomposition()` |
| Callaway–Sant'Anna | `csdid`, `estat simple` | `did::att_gt()` + `aggte()` | `sp.callaway_santanna()` + `sp.aggte()` |
| 敏感性分析 | `honestdid` | `HonestDiD` | `sp.honest_did()` |

用 `sp.parity_status("callaway_santanna")` 可以查看任一函数的证据。

## 其他 Python 选择

`diff-diff`、`csdid`、`differences`、`moderndid` 和 `diff-stream` 都实现了 Callaway–Sant'Anna。`pyfixest` 提供 Gardner 的 `did2s`、局部投影和饱和事件研究。DoubleML 有基于 DML 的交错 DiD。我们在这份面板上把它们并排跑过，每个 Callaway–Sant'Anna 实现都得到 0.1104（0.0387），与 R `did` 相同。见[Python 做交错 DID 用哪个包](staggered-did-python-packages.md)和[各库对比](python-econometrics-libraries.md)。

**系统学习。** 免费在线教材《用 AI 智能体做因果推断》[第 23 章](https://brycewang-stanford.github.io/statspai-book/zh/23-difference-in-differences.html)和[第 24 章](https://brycewang-stanford.github.io/statspai-book/zh/24-staggered-did.html)，配有 Python、Stata 和 R 代码。

---

*本页在 StatsPAI 1.43.1 上测试（2026-11-12）。页面上的代码和数字由 `tests/test_docs_task_pages.py` 运行。
[报告问题](https://github.com/brycewang-stanford/StatsPAI/issues)。*

本页英文版见 [Difference-in-differences in Python](../../tasks/difference-in-differences.md)。
