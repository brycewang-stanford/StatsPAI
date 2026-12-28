---
description: reghdfe 在 Python 里对应什么？我们把 pyfixest、fereg、hdfe-stream、fasthdfe、linearmodels、statsmodels 和 StatsPAI 放在同一份数据上，与 R fixest 逐项对比。系数全部一致，标准误的差别来自自由度规则，速度差别很大。
---

# reghdfe 在 Python 里对应什么？固定效应回归包实测对比

**简短回答。** Python 里最接近 `fixest` 的是 **pyfixest**，公式写法和默认设置都很接近，也是专做这件事的包里最成熟的一个。习惯 `reghdfe` 的用户可以用 **StatsPAI** 的 `sp.feols` 和 `sp.hdfe_ols`，也可以直接用 `sp.from_stata("reghdfe ...")` 翻译 Stata 命令。我们在 2026-12-27 实跑了七个包，以 R `fixest` 为参照。只要能估计的模型，系数都与 R 相同。标准误方面，沿用 `fixest` 规则的包彼此一致，不沿用的最多差 9%。**fereg** 在我们的计时中最快，但它 2026 年 10 月才首次发布。**hdfe-stream** 能处理超过内存的数据。**linearmodels** 和 **statsmodels** 也能用，只是小样本调整的规则不同。StatsPAI 有几种公式写法要靠 pyfixest 来算。到 1.65.1 版为止，它自己的引擎在工人-企业数据上也明显比 pyfixest 慢，1.66.0 版补上了大部分差距。

StatsPAI 是我们自己的包，你在意的结论请用下面的脚本自行核对。

## 怎么比的

- **数据**。castle doctrine 面板（美国 50 个州，2000–2010 年），一份 7,184 行的模拟工人-企业-年份面板，另有三份一百万行的模拟面板用来计时。
- **设定**。共 21 个模型，包括一组、两组和三组固定效应，交互固定效应（`region^year`），加权，iid、HC1、单向和双向聚类标准误，单例观测，Poisson，以及 IV。
- **版本**。pyfixest 0.70.1、fereg 0.5.1、hdfe-stream 0.13.4、fasthdfe 0.2.2、linearmodels 7.1、statsmodels 0.15.0、StatsPAI 1.67.0，Python 3.12。参照是 R `fixest` 0.14.0。Stata `reghdfe` 一行引自 [castle-doctrine 复现](../../guides/mixtape_castle_replication.md)（英文）。
- **复现**。脚本、原始日志和完整报告在 [`benchmarks/fixed_effects_packages/`](https://github.com/brycewang-stanford/StatsPAI/tree/main/benchmarks/fixed_effects_packages)。

如果下面哪一格有误或过时，请[提交 issue](https://github.com/brycewang-stanford/StatsPAI/issues)。

## 结果：系数相同，标准误差在规则上

表中是系数（标准误），各包都用自己默认的小样本调整。加粗表示标准误与 R `fixest` 不同。

| 包 | castle，州和年份效应，按州聚类 | 同左，人口加权 | 三组效应，按工人和企业双向聚类 | Poisson，两组效应，按企业聚类 |
| --- | --- | --- | --- | --- |
| R `fixest` 0.14.0（参照） | 0.0694 (0.0559) | 0.0755 (0.0332) | 0.9606 (0.0189) | 0.2682 (0.0128) |
| Stata `reghdfe` | 0.0694 (0.0559) | 0.0755 (0.0332) | 未跑 | 未跑 |
| pyfixest | 0.0694 (0.0559) | 0.0755 (0.0332) | 0.9606 (0.0189) | 0.2682 (0.0128) |
| fereg | 0.0694 (0.0559) | 0.0755 (0.0332) | 0.9606 (0.0189) | 0.2682 (0.0128) |
| hdfe-stream | 0.0694 (0.0559) | 0.0755 (0.0332) | 0.9606 (0.0189) | 0.2682 (0.0128) |
| StatsPAI `sp.feols`、`sp.fepois` | 0.0694 (0.0559) | 0.0755 (0.0332) | 0.9606 (0.0189) | 0.2682 (0.0128) |
| fasthdfe | 0.0694 (0.0559) | 不支持加权 | 0.9606 (0.0189) | 0.2682 (**0.0119**) |
| linearmodels `PanelOLS` | 0.0694 (**0.0581**) | 0.0755 (**0.0345**) | 最多两组 | 没有 Poisson |
| linearmodels `AbsorbingLS` | 0.0694 (**0.0547**) | 0.0755 (**0.0325**) | 0.9606 (**0.0188**) | 没有 Poisson |
| statsmodels 加虚拟变量 | 0.0694 (**0.0586**) | 0.0755 (**0.0348**) | 0.9606 (**0.0205**) | 0.2682 (0.0128) |

21 个模型里，系数的相对差距最大是 2e-13。标准误与 R 的最大差距，`sp.feols` 和 `sp.fepois` 是 2e-8，fereg 是 2e-7，pyfixest 是 2e-6。pyfixest 的差距只出现在 Poisson 模型里，收紧收敛容差后降到 2e-8。这些差别在论文里都看不出来。

带固定效应的 IV，pyfixest、fereg、hdfe-stream 和 StatsPAI 都能跑，四个都与 R 一致。

StatsPAI 这一行，加上一个交互固定效应的例子，代码如下，本页测试会实际运行它。

```python
import statspai as sp

df = sp.load_dataset("castle_doctrine")      # 50 states x 11 years, real data
df["region"] = df["northeast"] + 2 * df["midwest"] + 3 * df["south"] + 4 * df["west"]

fits = {
    "state + year": sp.feols("l_homicide ~ post | sid + year", data=df, cluster="sid"),
    "weighted": sp.feols("l_homicide ~ post | sid + year", data=df,
                         weights="popwt", cluster="sid"),
    "state + region^year": sp.hdfe_ols("l_homicide ~ post | sid + region^year",
                                       data=df, cluster="sid"),
}
for name, fit in fits.items():
    print(f"{name}: {fit.params['post']:.4f} ({fit.std_errors['post']:.4f})")
```

```text
state + year: 0.0694 (0.0559)
weighted: 0.0755 (0.0332)
state + region^year: 0.0577 (0.0659)
```

第一个模型在其他包里这样写。

```py
pf.feols("l_homicide ~ post | sid + year", df, vcov={"CRV1": "sid"})       # pyfixest
fereg.feols("l_homicide ~ post | sid + year", df, vcov={"CRV1": "sid"})    # fereg
feols_stream("l_homicide ~ post | sid + year", "castle.parquet",           # hdfe-stream
             vcov={"CRV1": "sid"})
reghdfe(["l_homicide"], ["post"], ["sid", "year"], df,                     # fasthdfe
        setype="cluster", clustvars=["sid"])
```

## 标准误为什么不同

这些都不是 bug，而是小样本调整的规则不一样。

- **固定效应嵌套在聚类里**。州效应嵌套在州聚类中。`fixest`、`reghdfe` 和沿用它们规则的包，计算参数个数时不算这些效应。statsmodels 把每个虚拟变量都算上，与 Stata 的 `areg` 相同，所以是 0.0586 而不是 0.0559。`sp.feols(..., ssc=sp.ssc("areg"))` 和 `pf.ssc(k_fixef="full")` 也能得到 0.0586。
- **linearmodels**。`AbsorbingLS` 默认不做小样本调整，要传 `debiased=True`。`PanelOLS` 只要同时有年份效应，就会把州效应也算进去。
- **冗余的水平**。`sid + region^year` 的 94 个效应里有 4 个是冗余的。`fixest`、pyfixest、fereg 和 `sp.feols` 默认只减 1 个。hdfe-stream 和 `sp.hdfe_ols` 会找出全部 4 个，与直接放虚拟变量的回归相同。iid 标准误因此是 0.0388 或 0.0387。
- **Poisson**。`fixest` 会乘 (n−1)/(n−K)，fasthdfe 和 `sp.ppmlhdfe` 不乘。castle 数据上分别是 0.0396 和 0.0392。
- **单例观测**。linearmodels 和 statsmodels 保留只有一个观测的组，其他包会删掉，报告的样本量也就更小。

## 各包有什么功能

「有」表示在测试版本里实际跑通。「—」表示报错，或者没有找到有文档的选项。

| | StatsPAI | pyfixest | fereg | hdfe-stream | fasthdfe | linearmodels | statsmodels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 三组及以上固定效应 | 有 | 有 | 有 | 有 | 有 | `AbsorbingLS` | 虚拟变量 |
| 交互固定效应（`industry^year`） | `sp.hdfe_ols`；`sp.feols` 借助 pyfixest | 有 | 有 | 有 | 有 | 自己生成列 | 自己生成列 |
| 按组变化的斜率 | 有 | 有 | 有 | 有 | — | `AbsorbingLS` | 手工写 |
| 加权 | 有 | 有 | 有 | 有 | — | 有 | 有 |
| 带固定效应的 IV | 有 | 有 | 有 | 有 | — | — | — |
| 带固定效应的 Poisson | 有 | 有 | 有 | 有 | 有 | — | 虚拟变量 |
| 带固定效应的 logit、probit | 都有 | 都有 | logit | 都有 | — | — | 虚拟变量 |
| 一条公式估计多个模型（`csw0()`） | 有 | 有 | 有 | 有 | — | — | — |
| Wild cluster bootstrap | 有 | 需装 `wildboottest` | 有 | 只限嵌套的效应 | — | — | — |
| CR2 / CR3 聚类标准误 | 都有 | CR3 | CR3 | CR3，只限嵌套的效应 | — | — | — |
| Driscoll–Kraay / Conley | 都有 | Driscoll–Kraay | 都有 | — | — | Driscoll–Kraay | — |
| 回归表 | Word、Excel、LaTeX | `etable` | `etable` | `etable` | 文本输出 | `compare` | `summary_col` |
| GPU 或超内存 | 有 GPU 函数，未测试 | GPU，实验性 | — | 超内存 | — | — | — |

`sp.feols` 的大多数模型用 StatsPAI 自己的引擎估计。它会把 `f1^f2` 效应、`split=`、`{"CRV3": ...}` 和 Poisson 的 offset 交给 pyfixest，后者需要另外安装（`pip install "statspai[fixest]"`）。我们的 21 个模型里，两个 `region^year` 模型走的就是这条路。

## 速度

单位是秒，每次拟合都算聚类标准误，用两个线程，取三次的中位数（最后一列只跑一次）。每次只跑一个包。换一台机器，数字会不同。

| | 550 行，两组效应 | 100 万行，企业 + 年份 | 100 万行，企业 + 年份，Poisson | 100 万行，工人 + 企业 + 年份 | 同左，连通性很差 |
| --- | --- | --- | --- | --- | --- |
| R `fixest` | 0.005 | 0.15 | 0.53 | 2.2 | 23 |
| fereg | 0.001 | 0.03 | 0.13 | 0.13 | 0.12 |
| pyfixest | 0.006 | 0.11 | 0.90 | 0.65 | 0.76 |
| StatsPAI 1.65 | 0.003 | 0.11 | 0.37 | 2.7 | 22 |
| StatsPAI 1.66（计时用提交 `494613179`） | 0.003 | 0.10 | 0.37 | 0.44 | 1.2 |
| hdfe-stream（读 Parquet） | 0.025 | 0.56 | 1.4 | 0.78 | 2.5 |
| fasthdfe | 0.005 | 0.27 | 1.4 | 3.9 | 未收敛 |
| linearmodels `PanelOLS` | 0.012 | 0.96 | — | — | — |
| linearmodels `AbsorbingLS` | 0.005 | 0.94 | — | 5.1 | 69 |
| statsmodels 加虚拟变量 | 0.004 | — | — | — | — |

平衡的企业-年份面板上，前四个都够快。最后两列是雇主-雇员匹配数据，换企业的工人很少。pyfixest 用 0.65 秒，StatsPAI 1.65 的引擎要 2.7 秒。连通性很差时，两者是 0.76 秒和 22 秒。写成 `sp.feols(..., backend="pyfixest")` 就能补上这个差距。做完这次对比后，我们为这类数据换了一种解法，已随 1.66.0 版发布。当天下午用同样的办法计时，并把 R `fixest` 和 pyfixest 一起重跑，两列分别是 0.44 秒和 1.2 秒，pyfixest 是 0.71 秒和 0.80 秒。fereg 仍然比两者快得多。`AbsorbingLS` 在这两列用的是 `method="lsmr"`，它的默认方法 150 秒内没有算完。

## 对齐证据、许可证和智能体支持

| | StatsPAI | pyfixest | fereg | hdfe-stream | fasthdfe | linearmodels | statsmodels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 如何检查一致性 | 存有 R `fixest` 和 Stata 结果，CI 中检查 | CI 中直接运行 R `fixest` | 存有 `fixest` 和 pyfixest 结果 | 测试对照 pyfixest | 技术报告 | 存有 Stata 结果（`PanelOLS`） | 存有 Stata 结果 |
| PyPI 首次发布 | 2025-07 | 2023-04 | 2026-10 | 2026-10 | 2026-07 | 2017-03 | 2012-06 |
| 许可证 | MIT | MIT | MIT | MIT | GPL-3.0 或更高 | NCSA | BSD-3-Clause |
| 智能体支持 | MCP 服务器、函数 schema、`llms.txt` | `llms.txt`、agent skill | — | — | — | — | — |

**没有放进表里的包。** PyPI 上的 `pyreghdfe` 和 `reghdfe` 是 StatsPAI 作者早先写的包，`pyreghdfe` 已弃用，并指向 StatsPAI。`xhdfe` 是一个仍在开发的 C++ 项目，支持 Stata、Python 和 R，但没有发布到 PyPI，我们没有测试。`pyhdfe` 只吸收固定效应，不做回归。`duckreg` 在数据库里做压缩回归。

## 需要手动设置的默认值

- **聚类要自己写明**。`fixest` 0.14、pyfixest、fereg、hdfe-stream、`PanelOLS`、statsmodels 和 `sp.feols` 不加选项时报告的都是 iid 标准误，`reghdfe` 也是。`AbsorbingLS` 报告稳健标准误，fasthdfe 不报告标准误。
- **要对上 Stata 的数字**。`sp.hdfe_ols` 按 `reghdfe` 的规则计算自由度，`sp.ppmlhdfe` 按 `ppmlhdfe`。`sp.feols` 和 `sp.fepois` 按 `fixest`。
- **pyfixest 0.70** 的交互效应推荐写 `f1:f2`，不再推荐 `f1^f2`，也没有 `cluster=` 参数，要写 `vcov={"CRV1": "id"}`。
- **linearmodels**。`AbsorbingLS` 要传 `debiased=True`，它会保留单例观测。`PanelOLS(..., singletons=False)` 可以删除单例观测。
- **statsmodels**。用聚类标准误时加上 `use_t=True`，否则 p 值按正态分布计算。

## 怎么选

- **熟悉 `fixest`，只需要固定效应回归**。选 pyfixest，它在这几个专门的包里历史最长，开发也活跃。
- **大规模的工人-企业数据**。选 pyfixest 或 hdfe-stream。速度成为瓶颈时可以试 fereg，它还很新，结果最好再用另一个包核对。
- **数据超过内存**。选 hdfe-stream。
- **随机效应、组间估计、Fama–MacBeth**。选 linearmodels。
- **小样本，几十个虚拟变量**。statsmodels 就够了。
- **回归只是整个实证流程中的一步，习惯 Stata，或者让 AI 智能体来做分析**。选 StatsPAI。DID、IV、断点回归、合成控制和回归表都在同一套 API 里。任何函数背后的证据都可以用 `sp.parity_status("feols")` 查。

[固定效应任务页](fixed-effects.md)用 StatsPAI 完整走了一遍分析，[IV 任务页](iv-2sls.md)讲工具变量。如果各地处理开启的时间不同，跑双向固定效应之前请先看[交错 DID 对比页](staggered-did-python-packages.md)。[Stata 迁移页](stata-to-python.md)介绍怎么翻译 do 文件，[库对比页](python-econometrics-libraries.md)覆盖固定效应以外的 Python 计量库。

**系统学习。** 免费在线教材《用 AI 智能体做因果推断》[第 22 章](https://brycewang-stanford.github.io/statspai-book/zh/22-panel-data.html)，配有 Python、Stata 和 R 代码。

---

*2026-12-27 用上面列出的版本实跑，StatsPAI 部分为 2026-12-29。计时数字是 2026-12-27 测的。各包的功能信息来自它们自己的文档，链接见[完整报告](https://github.com/brycewang-stanford/StatsPAI/blob/main/benchmarks/fixed_effects_packages/RESULTS.md)。本页的 StatsPAI 代码由 `tests/test_docs_task_pages.py` 运行。[报告错误](https://github.com/brycewang-stanford/StatsPAI/issues)。*

本页英文版见 [What is reghdfe in Python? Fixed-effects packages compared](../../tasks/fixed-effects-python-packages.md)。
