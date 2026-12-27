---
description: 公平对比 Python 计量经济学与因果推断库，包括 statsmodels、linearmodels、pyfixest、DoubleML、EconML、DoWhy、CausalML、rdrobust、csdid 和 StatsPAI，每一项都按各库自己的文档核对。
---

# Python 计量经济学与因果推断用什么包：各库对比

**简短回答。** 没有一个包能包办一切。要 fixest 风格的固定效应流程，**pyfixest** 快且成熟。面板模型和最全的 IV 诊断，选 **linearmodels**。一般统计模型和时间序列，选 **statsmodels**。用机器学习估计因果效应，选 **DoubleML** 和 **EconML**；以因果图为先的流程，选 **DoWhy**。只做一种方法，用专门的包（**diff-diff**、**rdrobust**、**csdid**、**differences**、**pysyncon**）。**StatsPAI** 的目标是用一套 API 覆盖整个应用计量流程（从回归到交错 DiD、断点回归、合成控制和 DML），对每个函数报告其数字是否已与 Stata 或 R 核对，并通过 schema 和 MCP 服务器把全部功能开放给 AI 智能体。它的覆盖面比那些专注型库的积累时间短，所以请对你依赖的函数查一下 `sp.parity_status(...)`。

## 本页是怎么做的

其他库的每个单元格都来自该库自己的文档、README 或 PyPI 页面，核对日期为 **2026-11-12**（版本见下表）。“—” 表示我们没有找到该功能的文档，不代表做不到。对单一用途的包，它只是说明该功能不在其范围内。如果某个单元格有误或已过时，请[提交 issue](https://github.com/brycewang-stanford/StatsPAI/issues)，我们会更正。

## 功能对照表

| | OLS 稳健 / 聚类标准误 | 吸收高维固定效应 | IV / 2SLS 及弱工具变量诊断 | 面板 FE / RE | 交错 DiD（稳健估计） | RD 偏差校正 | 合成控制 | DML | 表格（LaTeX / Word） | MCP 服务器 / 智能体文件 |
|---|---|---|---|---|---|---|---|---|---|---|
| [statsmodels](https://www.statsmodels.org/stable/api.html) | 支持 | — | 部分（IV 在 `sandbox` 中） | 部分（混合模型） | — | — | — | — | 部分（LaTeX / HTML） | — |
| [linearmodels](https://bashtage.github.io/linearmodels/) | 支持 | 支持（`AbsorbingLS`） | 支持（2SLS、LIML、GMM、CUE、JIVE；第一阶段 F、Shea R²、Kleibergen–Paap） | 支持（FE、RE、组间、一阶差分；Hausman） | — | — | — | — | 部分 | — |
| [pyfixest](https://pyfixest.org/) | 支持（含多维聚类、wild bootstrap） | 支持 | 支持（第一阶段 F、有效 F） | 仅 FE | 支持（Gardner `did2s`、局部投影、饱和事件研究） | — | — | — | 支持（`etable`） | 智能体 skill + `llms.txt` |
| [DoubleML](https://docs.doubleml.org/stable/) | — | — | DML-IV（PLIV、IIVM） | DML 面板模型 | 支持，基于 DML 的 Callaway–Sant'Anna | 支持，通过 rdrobust 的 `RDFlex` | — | 支持 | — | — |
| [EconML](https://www.pywhy.org/EconML/) | — | — | ML / DML IV | `DynamicDML` | — | — | — | 支持 | 部分 | — |
| [DoWhy](https://www.pywhy.org/dowhy/) | — | — | 部分（Wald） | — | — | 部分（手动带宽） | — | 通过 EconML | — | — |
| [CausalML](https://causalml.readthedocs.io/) | — | — | 部分（`IVRegressor`、DRIV） | — | — | — | — | R-learner | — | — |
| [rdrobust](https://github.com/rdpackages/rdrobust) | — | — | — | — | — | 支持 | — | — | — | — |
| [diff-diff](https://diff-diff.readthedocs.io/) | — | — | — | — | 支持（Callaway–Sant'Anna、Sun–Abraham、BJS 插补、Gardner、dCDH、堆叠 DID、HonestDiD） | — | 合成 DID | — | — | LLM 指南 + `llms.txt` |
| [csdid](https://github.com/d2cml-ai/csdid) / [differences](https://bernardodionisi.github.io/differences/latest/) | — | — | — | — | 支持（Callaway–Sant'Anna） | — | — | — | — | — |
| [pysyncon](https://sdfordham.github.io/pysyncon/) | — | — | — | — | — | — | 支持（Synth、robust、augmented、penalized） | — | — | — |
| **StatsPAI** | 支持 | 支持 | 支持（第一阶段 F、有效 F、Anderson–Rubin） | 支持（FE、RE、Hausman） | 支持（Callaway–Sant'Anna、Sun–Abraham、BJS 插补、Gardner、dCDH） | 支持 | 支持（20 种方法） | 支持 | 支持（Word、Excel、LaTeX、Markdown） | MCP 服务器 + schema + `llms.txt` |

核对的版本为 diff-diff 4.1.0（2026-12-18 补入，见[交错 DID 各包对比](staggered-did-python-packages.md)）、statsmodels 0.15.0、linearmodels 7.1、pyfixest 0.70.0、doubleml 0.11.4、econml 0.17.0、dowhy 0.14、causalml 0.18.0、rdrobust 2.1.1、csdid 0.4.5、differences 0.3.0、pysyncon 1.7.0、StatsPAI 1.43.1。许可证方面，rdrobust、differences 和 Python 版 `marginaleffects` 是 GPL-3.0，表中其他库是 MIT、BSD、Apache-2.0 或 NCSA。

2026-12-27 又用更新的版本在同一份数据上实跑了五个主题，见[固定效应](fixed-effects-python-packages.md)、[工具变量](iv-python-packages.md)、[断点回归](rd-python-packages.md)、[合成控制](synthetic-control-python-packages.md)和[双重机器学习](dml-python-packages.md)。

## StatsPAI 一栏的依据

StatsPAI 的单元格以它的跨语言测试为依据。例如，下面每个函数在相同数据上与其 R 参考实现相比，估计值和标准误的相对误差都在 1e-6 以内。

```python
import statspai as sp

for name in ["feols", "ivreg", "panel", "callaway_santanna", "sun_abraham",
             "bjs", "rdrobust", "synth", "dml"]:
    s = sp.parity_status(name)
    print(f"{name:18s} {s['status']:10s} {s['reference']}")
```
```text
feols bit-exact fixest::feols
ivreg bit-exact AER::ivreg
callaway_santanna bit-exact did::att_gt + aggte
rdrobust bit-exact rdrobust::rdrobust
dml bit-exact DoubleML::DoubleMLPLR
```

并非每个 StatsPAI 函数都有这样的证据。`sp.parity_summary()` 给出如实的总数（截至 1.43.1，576 个函数与 R 或 Stata 比较过，452 个与已知真值或已发表结果核对过，652 个尚无数值证据）。[Evidence scorecard](../../scorecard.md)（英文）报告区间覆盖率和速度，失败的情况也列在里面。

## 怎么选

- **只需要固定效应回归，要快**。pyfixest；如果还需要流程的其余部分，用 StatsPAI 的 `sp.feols`。
- **面板计量和 IV 诊断**。linearmodels 或 StatsPAI。
- **用机器学习估计异质性效应**。EconML、DoubleML，或 StatsPAI 的 `sp.dml` / `sp.causal_forest` / `sp.metalearner`。
- **以因果图为先的识别流程**。DoWhy。
- **只做一种方法，要参考实现**。rdrobust、csdid / differences、pysyncon。
- **把一篇论文的整套实证流程放进一个 API、沿用 Stata/R 的约定，或者让 AI 智能体来做分析**。StatsPAI。

这些库也可以一起用。StatsPAI 的面板模块有一部分在内部使用 linearmodels，可以把 pyfixest 作为可选后端调用，`sp.cross_validate` 还能在 pyfixest、linearmodels 或 DoubleML 中重跑同一个模型来比较数字。

**系统学习。** 免费在线教材《用 AI 智能体做因果推断》[第 3 章](https://brycewang-stanford.github.io/statspai-book/zh/03-first-analysis.html)，配有 Python、Stata 和 R 代码。

---

*2026-11-12 按各库文档核对。本页的 StatsPAI 代码由 `tests/test_docs_task_pages.py` 运行。
[报告更正](https://github.com/brycewang-stanford/StatsPAI/issues)。*

本页英文版见 [Choosing a Python library for econometrics and causal inference](../../tasks/python-econometrics-libraries.md)。
