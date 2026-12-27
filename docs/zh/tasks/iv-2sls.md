---
description: 用 Python 做工具变量（2SLS）回归，给出第一阶段 F、稳健标准误和对弱工具变量稳健的 Anderson-Rubin 区间，数据为 Card (1995)。
---

# Python 做工具变量（IV / 2SLS）回归：第一阶段 F 与弱工具变量检验

**简短回答。** `sp.ivreg("y ~ (d ~ z) + controls", data=df)` 运行两阶段最小二乘，除系数外还打印第一阶段 F、偏 R² 和 Hausman 检验。第一阶段不够强时，用 `sp.anderson_rubin_ci` 补一个对弱工具变量稳健的区间。在 StatsPAI 的跨语言测试中，`sp.ivreg` 与 R 的 `AER::ivreg` 和 Stata 的 `ivregress 2sls, small` 一致（`sp.parity_status("ivreg")`）。

## 什么时候适用

- **估计量**。工具变量为二值、处理效应异质时，2SLS 识别的是依从者（complier）的局部平均处理效应（LATE），不是 ATE。
- **假设**。相关性（看第一阶段）、排他性（工具变量只通过处理变量影响结果），以及按 LATE 解读时需要的单调性。只有相关性能用数据检验。
- **不适用的情形**。工具变量很可能对结果有直接影响时，或者有很多弱工具变量时（可考虑 `sp.liml` 或 `sp.jive`）。

## 例子：教育回报（Card 1995）

工具变量是成长地附近是否有四年制大学（`nearc4`），数据是真实的 NLSYM 抽样。

```python
import statspai as sp

card = sp.datasets.card_1995()
iv = sp.ivreg("lwage ~ (educ ~ nearc4) + exper + expersq + black + south + smsa",
              data=card)
print(iv.summary())
```
```text
educ 0.1323 0.0492 2.6870 0.0072 0.0358 0.2288
...
First-stage F (educ) : 16.7176
...
Hausman p-value : 0.2149
```

IV 估计（0.132）比 OLS（0.074）大，精度也低得多。第一阶段 F 为 16.7，高于过去常用的经验门槛 10，但余量不大。所以应当报告一个在弱工具变量下依然有效的区间。

```python
ar = sp.anderson_rubin_ci(y="lwage", endog="educ", instruments=["nearc4"],
                          exog=["exper", "expersq", "black", "south", "smsa"],
                          data=card)
print(ar.summary())
```

## OLS 与 IV 并排，稳健标准误

```python
ols = sp.regress("lwage ~ educ + exper + expersq + black + south + smsa",
                 data=card, vce="robust")
iv_r = sp.ivreg("lwage ~ (educ ~ nearc4) + exper + expersq + black + south + smsa",
                data=card, robust="hc1")
print(sp.regtable([ols, iv_r], model_labels=["OLS", "2SLS"], keep=["educ"]))
```
```text
OLS 2SLS
educ 0.0740*** 0.1323***
(0.0036) (0.0486)
First-stage F 17.51
N 3,010 3,010
```

使用 `robust="hc1"` 时，第一阶段 F 也用同一个稳健方差，和 Stata 在 `vce(robust)` 之后运行 `estat firststage` 的做法相同。

## 报告前要检查

- 第一阶段强度（F，以及用 `sp.effective_f_test` 算的有效 F），和一个对弱工具变量稳健的区间（`sp.anderson_rubin_ci`）。
- 排他性的论证。它无法检验，只能靠论证。
- `sp.iv_diag` 一次调用汇总 2022 年以后的报告清单（第一阶段、有效 F、AR 检验、与 OLS 的比较）。[IV chooser](../../guides/choosing_iv_estimator.md)（英文）涵盖 LIML、JIVE、shift-share 和 judge 设计。

## Stata 和 R 的对应写法

| 任务 | Stata | R | StatsPAI |
| --- | --- | --- | --- |
| 2SLS | `ivregress 2sls lwage (educ = nearc4) exper ..., small` | `AER::ivreg(lwage ~ educ + exper ... \| nearc4 + exper ...)` | `sp.ivreg("lwage ~ (educ ~ nearc4) + exper ...", data=df)` |
| 稳健标准误 | `, vce(robust)` | `sandwich::vcovHC(fit, "HC1")` | `robust="hc1"` |
| 第一阶段 | `estat firststage` | `summary(fit, diagnostics = TRUE)` | 由 `.summary()` 打印 |
| AR 区间 | `weakiv` | `ivmodel::AR.test()` | `sp.anderson_rubin_ci()` |

## 其他 Python 选择

除 StatsPAI 之外，`linearmodels` 是 Python 生态里 IV 估计量和第一阶段诊断最全的（2SLS、LIML、GMM、CUE、Kleibergen–Paap）。`pyfixest` 支持带固定效应的 IV，但 0.70.1 版在既有控制变量又有多个工具变量时有效 F 算错（[已登记的 bug](https://github.com/py-econometrics/pyfixest/issues/1963)）。`hdfe-stream` 会打印整套弱工具变量统计量。七个包在同一份数据上的结果见[工具变量用哪个包](iv-python-packages.md)，其他方法见[各库对比](python-econometrics-libraries.md)。

**系统学习。** 免费在线教材《用 AI 智能体做因果推断》[第 20 章](https://brycewang-stanford.github.io/statspai-book/zh/20-instrumental-variables.html)，配有 Python、Stata 和 R 代码。

---

*本页在 StatsPAI 1.43.1 上测试（2026-11-12）。页面上的代码和数字由 `tests/test_docs_task_pages.py` 运行。
[报告问题](https://github.com/brycewang-stanford/StatsPAI/issues)。*

本页英文版见 [Instrumental variables and 2SLS in Python](../../tasks/iv-2sls.md)。
