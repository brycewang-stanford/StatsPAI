---
description: 用 Python 估计双向固定效应和高维固定效应回归，给出聚类标准误，结果与 Stata reghdfe 和 R fixest 一致。
---

# Python 做固定效应回归：双向固定效应、高维固定效应与聚类标准误

**简短回答。** `sp.feols("y ~ x | unit + year", data=df, cluster="unit")` 可以吸收任意多组固定效应，给出聚类标准误，并报告组内 R²。它对应 Stata 的 `reghdfe` 和 R 的 `fixest::feols`。在 StatsPAI 的跨语言测试中，它的系数和标准误与两者的差距都在 1e-6 以内（`sp.parity_status("feols")`）。经典的单向面板随机效应和 Hausman 检验，用 `sp.panel`。

## 什么时候适用

- **固定效应控制了什么**。个体内（或年份内、行业-年份内等）不变的一切因素。识别来自这些组内部的变动。
- **数据**。长面板，或任何带分组标识的数据。单例观测（singleton）按 `reghdfe` 的做法删除，共线的回归元会被删除并报告。
- **小心交错的处理虚拟变量**。处理在不同日期开启、效应又随之变化时，TWFE 系数并不是平均处理效应。见[双重差分](difference-in-differences.md)。

## 双向固定效应加聚类标准误

```python
import statspai as sp

df = sp.load_dataset("castle_doctrine")      # 50 states x 11 years, real data

twfe = sp.feols("l_homicide ~ post | sid + year", data=df, cluster="sid")
wtd = sp.feols("l_homicide ~ post | sid + year", data=df, weights="popwt",
               vcov={"CRV1": "sid"})
print(sp.regtable([twfe, wtd], model_labels=["TWFE", "population-weighted"]))
```
```text
TWFE population-weighted
post 0.069 0.076**
(0.056) (0.033)
Sid FE Yes Yes
Year FE Yes Yes
Cluster SE sid sid
N 550 550
```

同样两个设定在 Stata 18 中（`reghdfe l_homicide post, absorb(sid year) vce(cluster sid)`，分别不加和加 `[aw=popwt]`）给出完全相同的系数和标准误（0.069398 / 0.055860 和 0.075533 / 0.033194），见 [castle-doctrine 复现](../../guides/mixtape_castle_replication.md)（英文）。

拟合加权模型时，StatsPAI 还会警告权重集中在少数几个州（按权重计算的有效聚类数为 22.6，共 50 个），因此聚类稳健的置信区间可能偏窄。这类警告会写进结果的 diagnostics，而不是被吞掉。

## 三组以上固定效应，以及其他选项

```py
sp.feols("y ~ x | firm + year + industry", data=df, cluster="firm")    # three sets of FE
sp.feols("y ~ x | firm + year", data=df, vcov={"CRV1": "firm + year"})  # two-way clustering
sp.fepois("count ~ x | firm + year", df)                                # Poisson (PPML) with FE
sp.panel(df, "y ~ x", entity="firm", time="year", method="re")          # random effects
```

`industry^year` 这类交互固定效应目前要通过可选的 pyfixest 后端（`pip install "statspai[fixest]"`）。

可选的 Rust 内核（`pip install statspai-hdfe`，有对应 wheel 的平台会自动安装）能加快大面板上的去均值计算。`sp.fast.backend_info()` 会告诉你是否在用它。与 `fixest` 和 `pyfixest` 的耗时对比见 [performance guide](../../guides/performance.md)（英文）。

## Stata 和 R 的对应写法

| 任务 | Stata | R | StatsPAI |
| --- | --- | --- | --- |
| 吸收固定效应并聚类 | `reghdfe y x, absorb(id year) vce(cluster id)` | `feols(y ~ x \| id + year, cluster = ~id)` | `sp.feols("y ~ x \| id + year", data=df, cluster="id")` |
| 带固定效应的 Poisson | `ppmlhdfe` | `fepois()` | `sp.fepois()` / `sp.ppmlhdfe()` |
| FE 与 RE 比较 | `xtreg, fe` / `xtreg, re` + `hausman` | `plm` + `phtest` | `sp.panel()` |
| 翻译一条命令 | — | — | `sp.from_stata("reghdfe y x, absorb(id year)")` |

## 其他 Python 选择

`pyfixest` 紧跟 `fixest` 的设计。如果你只需要高维固定效应回归，它是很稳妥的选择。`linearmodels` 提供 `PanelOLS`（最多两组效应）、`AbsorbingLS` 和随机效应。七个包在同一份数据上的结果见[reghdfe 在 Python 里对应什么](fixed-effects-python-packages.md)，其他方法见[各库对比](python-econometrics-libraries.md)。

**系统学习。** 免费在线教材《用 AI 智能体做因果推断》[第 22 章](https://brycewang-stanford.github.io/statspai-book/zh/22-panel-data.html)，配有 Python、Stata 和 R 代码。

---

*本页在 StatsPAI 1.43.1 上测试（2026-11-12）。页面上的代码和数字由 `tests/test_docs_task_pages.py` 运行。
[报告问题](https://github.com/brycewang-stanford/StatsPAI/issues)。*

本页英文版见 [Fixed effects and high-dimensional fixed effects in Python](../../tasks/fixed-effects.md)。
