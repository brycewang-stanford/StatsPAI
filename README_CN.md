[English](https://github.com/brycewang-stanford/statspai/blob/main/README.md) | 简体中文

<p align="center">
  <img src="https://raw.githubusercontent.com/brycewang-stanford/StatsPAI/main/docs/logo/readme-1.png" alt="StatsPAI - Agent 原生的 Python 计量与因果推断工具包" width="780">
</p>

# StatsPAI：Agent 原生，让 AI 做实证，每一步都有规范、可修改、能查账

[![PyPI version](https://img.shields.io/pypi/v/StatsPAI.svg)](https://pypi.org/project/StatsPAI/)
[![Python versions](https://img.shields.io/pypi/pyversions/StatsPAI.svg)](https://pypi.org/project/StatsPAI/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/brycewang-stanford/statspai/blob/main/LICENSE)
[![Tests](https://github.com/brycewang-stanford/statspai/workflows/CI%2FCD%20Pipeline/badge.svg)](https://github.com/brycewang-stanford/statspai/actions)
[![Docs](https://img.shields.io/badge/docs-mkdocs--material-blue.svg)](https://brycewang-stanford.github.io/StatsPAI/)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/statspai?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/statspai)
[![JOSS](https://joss.theoj.org/papers/10.21105/joss.10604/status.svg)](https://doi.org/10.21105/joss.10604)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.19933900-blue.svg)](https://doi.org/10.5281/zenodo.19933900)

<p align="center">
  <img src="https://raw.githubusercontent.com/brycewang-stanford/StatsPAI/main/docs/logo/stanford-reap-logo.png" alt="Stanford Rural Education Action Program (REAP) - Center on China's Economy &amp; Institutions" height="94">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://doi.org/10.21105/joss.10604"><img src="https://raw.githubusercontent.com/brycewang-stanford/StatsPAI/main/docs/logo/joss-logo.png" alt="JOSS - The Journal of Open Source Software" height="72"></a>
  <br>
  由 <strong>Stanford REAP</strong> 团队开发和维护
  <br>
  论文已发表于 <strong><em>Journal of Open Source Software</em>（JOSS）</strong>：Wang &amp; Rozelle (2026), 11(125), 10604 · <a href="https://doi.org/10.21105/joss.10604">doi:10.21105/joss.10604</a>
</p>

StatsPAI 是写给实证研究者、面向 Agent 设计的 Python 工具包。一次 `import statspai as sp`，就能完成日常的 Stata / R 工作，从回归到双重差分、工具变量、断点回归、合成控制和双重机器学习。人和 AI Agent 调用同一套函数，得到同样的数字：每个函数都用机器可读的 schema 说明自己，随包的 MCP 服务让 Agent 直接调用。

**StatsPAI 2.0：全量对齐 Stata / R，由 StatsPAI 和斯坦福 REAP 团队开启 Python 实证新时代。** 凡是 R 或 Stata 有可比实现的估计量，都与它们实跑对照过；每一处超过百万分之一的差异都有解释。用 `sp.parity_status("<函数名>")` 可以查你所用函数的证据。2.0 改了四处默认值，[迁移说明](https://github.com/brycewang-stanford/statspai/blob/main/MIGRATION.md)写明了怎样保留旧数字。

<sub>“全量对齐”指应对齐的已对齐：2.0.0 的 1,355 个估计量中，1,212 个与 R 或 Stata 实跑对照过，其余 143 个逐个写明原因。对照覆盖的是所跑的数据和选项，不是所有可能的输入。</sub>

## 一分钟试用

`pip install statspai`，然后在真实数据上跑一个交错 DID：

```python
import statspai as sp

df = sp.datasets.castle_doctrine(event_time=True)      # 美国 50 个州，2000-2010 年
cs = sp.callaway_santanna(df, y="l_homicide", g="gvar", t="year", i="sid",
                          control_group="nevertreated", base_period="varying")
att = sp.aggte(cs, type="simple")
print(f"ATT {att.estimate:.4f}  SE {att.se:.4f}")
print(sp.parity_status("callaway_santanna")["reference"])
```

```text
ATT 0.1104  SE 0.0387
did::att_gt + aggte
```

R 的 `did` 包在这份数据上给出同样的估计值和标准误。最后一行写的是这个函数对照的参考实现。

**不想装环境？** 下面的中文教程可以在 Google Colab 里直接打开，第一个代码格会自动安装。

[5 分钟上手（Stata 用户）](https://colab.research.google.com/github/brycewang-stanford/StatsPAI/blob/main/examples/notebooks/01-statspai_vs_stata_5min.ipynb) ·
[回归与标准误](https://colab.research.google.com/github/brycewang-stanford/StatsPAI/blob/main/examples/notebooks/02-tutorial_regression_se.ipynb) ·
[匹配与加权](https://colab.research.google.com/github/brycewang-stanford/StatsPAI/blob/main/examples/notebooks/04-tutorial_matching_lalonde.ipynb) ·
[工具变量](https://colab.research.google.com/github/brycewang-stanford/StatsPAI/blob/main/examples/notebooks/05-tutorial_iv_card.ipynb) ·
[断点回归](https://colab.research.google.com/github/brycewang-stanford/StatsPAI/blob/main/examples/notebooks/06-tutorial_rd_senate.ipynb) ·
[固定效应](https://colab.research.google.com/github/brycewang-stanford/StatsPAI/blob/main/examples/notebooks/07-tutorial_panel_fe.ipynb) ·
[交错 DID](https://colab.research.google.com/github/brycewang-stanford/StatsPAI/blob/main/examples/notebooks/08-tutorial_did_staggered.ipynb) ·
[合成控制](https://colab.research.google.com/github/brycewang-stanford/StatsPAI/blob/main/examples/notebooks/09-tutorial_synth_prop99.ipynb) ·
[因果森林](https://colab.research.google.com/github/brycewang-stanford/StatsPAI/blob/main/examples/notebooks/11-tutorial_hte_causal_forest.ipynb)

每个常见任务另有[一页可运行的例子](https://brycewang-stanford.github.io/StatsPAI/zh/tasks/)。

**想系统学方法？** 可以读免费在线教材[《用 AI 智能体做因果推断》](https://brycewang-stanford.github.io/statspai-book/zh/)，中英双语，方法配有 Python、Stata 和 R 代码。

## 让 Agent 做实证，也能查它做了什么

Agent 可以跑一百个回归，只给你看其中一个。StatsPAI 在估计之前先把研究写成一个文件，再把实际跑过的每个估计都记下来。

```bash
statspai protocol init study --design did --y lemp --id countyreal \
    --time year --cohort first_treat --data counties.csv --checkpoint
statspai protocol run study --data counties.csv     # 停下来问你
statspai protocol approve study main --by "PI" --note "对照县面对同样的全国周期"
statspai protocol run study                         # 每个估计都留下记录
statspai protocol verify study                      # 任何人都能运行这一条
```

- **有规范。** DiD、IV、RD 和回归都有模板，写明唯一的主分析、要一起报告的变化、每项检查的阈值和出处。
- **能修改。** 整个流程是一个文本文件。步骤、阈值、样本、哪里要人点头，都可以改。
- **可检验。** 一条命令就能确认记录完整、重跑得到同样的数字。没有事先声明的估计会被单独计数。

我们模拟了 1,000 份真实效应为零的数据。事先声明的那个分析，有 5.3% 在 5% 水平上显著。把 72 个都说得过去的回归跑完再挑一个，比例是 39.8%（[脚本](examples/protocol_vs_search.py)）。搜索只要发生在记录之内，就会被看见。记录之外跑过什么、识别假设是否成立，它证明不了。[研究协议指南](docs/guides/study_protocol.md)逐条列出了检查能说明什么、不能说明什么。

研究协议需要 StatsPAI 1.56.0 或更高版本。

在 Claude Code 里，[StatsPAI 插件](docs/guides/claude_code_plugin.md)还会在 agent 的脚本运行时检查每一次估计器调用。拟合之前用 `sp.preflight` 查数据，拟合之后用 `sp.audit` 查结果。检查没过，agent 在写答案之前就会收到提醒。估计值不会被改动。这项检查本身是 `sp.guard`，需要 StatsPAI 1.57.0 或更高版本，不装插件也能用。

```text
/plugin marketplace add brycewang-stanford/statspai-plugin
/plugin install statspai@statspai
```

## 数字凭什么可信

凡是有参考实现的方法，我们都在同一份数据上与 Stata 和 R 对照，每个函数也标明证据到哪一步。你可以把它当作新项目的 Stata/R 平替入口：

- Stata 风格：`regress`、`ivregress`、`reghdfe`、`csdid`、`rdrobust`、`synth`、`psmatch2`、`esttab` / `outreg2`。
- R 风格：`lm`、`fixest`、`did`、`rdrobust`、`Synth`、`DoubleML`、`MatchIt`、`modelsummary`、`broom`。
- 关键处遵循 Stata 约定：`regress`、`ivreg` 和各类似然估计器都接受 `vce="robust"` / `vce="cluster firm"`，稳健 / 聚类标准误采用 Stata 的小样本修正和 z / t 参考分布；任何拟合结果之后都可以做 `test` / `lincom` / `margins, dydx()`；已有的 Stata 命令行可直接用 `sp.stata("...", data=df)` 运行。
- Python 输出：在支持的结果对象上直接用 `.summary()`、`.tidy()`、`.plot()`、`.to_latex()`、`.to_docx()`、`.to_agent_summary()`。
- Agent 原生：每个公开函数都在注册表里带机器可读 schema（`sp.list_functions()`、`sp.describe_function()`、`sp.function_schema()`），随包附带的 `statspai-mcp` 服务把估计器暴露给 Claude Code、Claude Desktop、Codex、Cursor、Gemini CLI、WorkBuddy 等 MCP 客户端。
- Stata Agent 协同：我们自己开发的 [`stata-code`](https://github.com/brycewang-stanford/stata-code/)
  可以和 StatsPAI 配合，让 agent 更顺畅地理解既有 Stata 工作流、迁移到 Python，并做结果对照。
- Skills repo 协同：[`Auto-Empirical-Research-Skills`](https://github.com/brycewang-stanford/Auto-Empirical-Research-Skills)、
  [`AER-Skills`](https://github.com/brycewang-stanford/AER-Skills)、
  [`Awesome-Journal-Skills`](https://github.com/brycewang-stanford/Awesome-Journal-Skills)
  和 [`Paper-WorkFlow`](https://github.com/brycewang-stanford/Paper-WorkFlow)
  可以和 StatsPAI 以及 agent 一起使用，作为方法选择、期刊要求、论文流程和可复现检查的技能层。
- 教材配套：[`awesome-econometric-books-with-code`](https://github.com/brycewang-stanford/awesome-econometric-books-with-code)
  收录配有 Python、R 或 Stata 代码的计量经济学教材，目前为其中 12 本（包括 Wooldridge、*The Mixtape*、*Mostly Harmless Econometrics*、Stock & Watson、Hansen）提供 StatsPAI 版，与 Stata 18 逐个数字核对，并列出差异。

这不是说每个 Stata/R 命令都已经逐字节复现。API 覆盖面很广，但背后的数值证据并不均匀：有的估计器在同一份数据上与 R/Stata 逐一对照过，有的只用已知真值的模拟验证过，还有很多目前只承诺接口稳定、没有数值对齐声明。每个函数都带有 `validation_status` 标明属于哪种情况（certified / validated / api_stable）：certified / validated 两档有数值证据，api_stable 只表示接口稳定。论文要用某个数字之前，请先看[验证状态](#验证状态哪些核验过哪些还没有)。

---

## 安装

### 让编程 Agent 帮你装

现在多数人让编程 Agent 来配置环境。在 Claude Code、Codex、WorkBuddy、豆包、Cursor 或任何能运行命令的 Agent 里，粘贴下面这段：

```
请帮我安装 StatsPAI（开源的 Python 因果推断与计量经济学工具包）：
1. 在这个项目使用的 Python 环境里（Python 3.10-3.13；没有就先建一个虚拟环境）运行：pip install -U statspai
2. 运行 statspai doctor，告诉我它找到的 StatsPAI 版本和 Python 路径。
3. 如果你能用 MCP 服务：运行 statspai mcp config --client <客户端>，从 claude-code、codex、workbuddy、cursor、vscode、windsurf、gemini、claude-desktop 里选最接近你的一个，按它的输出完成配置。不在列表里的客户端，用 statspai mcp config --client cursor 输出的 mcpServers 配置。然后运行 statspai mcp doctor。
4. 如果你能加载 skills：运行 statspai skill install；你不是 Claude Code 的话，加 --target <你的 skills 目录>（WorkBuddy：~/.workbuddy/skills，Gemini CLI：~/.gemini/skills）。
5. 验证安装：python -c "import statspai as sp; print(sp.__version__)"
Agent 配置指南：https://brycewang-stanford.github.io/StatsPAI/tasks/ai-agents-mcp/
```

Agent 会把包装进正确的 Python 环境，在客户端支持时接好 MCP 服务和 `statspai-analysis` skill，并告诉你装上的版本。不支持 MCP 或 skills 的 Agent 会跳过第 3、4 步，包本身照样能在 Python 里用。

### 或者自己安装

```bash
pip install statspai
```

支持 Python 3.10 – 3.13（Linux 与 macOS）。核心安装已包含估计、诊断、内置数据集、`.xlsx` / `.docx` / LaTeX 导出，以及 matplotlib 图形（`.plot()`、`sp.ggdid()` 等）。seaborn / plotly 样式和较重的后端是可选 extras：

| Extra | 增加 | 用途 |
| --- | --- | --- |
| `statspai[plotting]` | seaborn、plotly（matplotlib 已是核心依赖） | seaborn 样式与 plotly 交互图形 |
| `statspai[fixest]` | pyfixest（Python ≥ 3.10） | `sp.fixest.*` 封装，以及交叉验证中的 pyfixest 引擎 |
| `statspai[bayes]` | PyMC、ArviZ | 贝叶斯估计器 |
| `statspai[neural]` / `statspai[deepiv]` | PyTorch | 神经网络因果模型、DeepIV |
| `statspai[performance]` | JAX | 加速后端 |
| `statspai[rust]`（有 `statspai-hdfe` wheel 的平台默认已安装；其他平台用这个 extra 从源码编译） | [statspai-hdfe](https://pypi.org/project/statspai-hdfe/) | `sp.fast.*`、`sp.hdfe_ols`、`sp.ppmlhdfe`、`sp.regress(cluster=)` 的 HDFE demean、Poisson IRLS 与聚类标准误的 Rust 内核；`sp.fast.backend_info()` 报告是否在用（[指南](docs/guides/rust_kernels.md)） |
| `statspai[spatial]` | geopandas、libpysal、shapely | shapefile / 几何空间权重 |

交互式图表编辑器在 Jupyter 里还需要 `ipywidgets`。

```python
import statspai as sp

print(sp.datasets.list_datasets()[["name", "design", "source"]])
```

`sp` 是本文档统一使用的约定写法，别名可以自己定。如果你的代码里 `sp` 已经被占用（比如 `import scipy as sp`），写 `import statspai as si` 也完全可以。

StatsPAI 随包内置 15 个可离线加载的数据集，另有 5 个较大的真实数据集在首次使用时下载（校验固定的 SHA-256 后缓存在本地）。内置的大部分是真实的已发表数据（`source == "bundled CSV"`）：Card (1995) NLSYM 教育回报数据、带 PSID 对照组的 LaLonde/NSW、R `rdrobust` 附带的美国参议院 RD 数据、California Proposition 99、castle-doctrine 面板、NHEFS 等。少数是按已发表设计校准的**确定性模拟复刻**（`source == "simulated"`），包括下面用到的 Callaway–Sant'Anna `mpdta` 面板——它们的数字不是原始数据上的数字。

一眼概览：2,278 个注册函数，分布在 98 个子模块；1156k 行核心代码 + 827k 行测试。运行 `python scripts/registry_stats.py` 可复现这些数字。

---

## 如果你原来用 Stata 或 R

| 原来的工作流 | Stata / R 写法 | StatsPAI 入口 |
| --- | --- | --- |
| OLS / 稳健标准误 | `reg y x, vce(robust)` / `lm()` + `sandwich` | `sp.regress("y ~ x", data=df, vce="robust")` |
| 聚类标准误 | `vce(cluster firm)` / `sandwich::vcovCL()`、`feols(..., cluster = ~firm)` | `vce="cluster firm"`（或 `cluster="firm"`）；`sp.feols(..., cluster="firm")` |
| Logit / probit / 计数模型 | `logit`、`probit`、`poisson`、`nbreg` / `glm()`、`MASS::glm.nb()` | `sp.logit()`、`sp.probit()`、`sp.poisson()`、`sp.nbreg()`、`sp.glm()` |
| IV / 2SLS | `ivregress 2sls` / `AER::ivreg()` | `sp.ivreg("y ~ (d ~ z) + x", data=df)` |
| 高维固定效应 | `reghdfe` / `fixest::feols()` | `sp.feols("y ~ x \| firm + year", data=df)` |
| 交错 DiD | `csdid` / `did::att_gt()` | `sp.callaway_santanna()` + `sp.aggte()` |
| 断点回归 | `rdrobust` / `rdrobust::rdrobust()` | `sp.rdrobust()` |
| 合成控制 | `synth` / `Synth::synth()` | `sp.synth()` |
| 匹配 / PSM | `psmatch2` / `MatchIt` | `sp.psmatch2()`、`sp.match()` |
| 双重机器学习 | `ddml` / `DoubleML` | `sp.dml()` |
| 估计后检验 | `test`、`lincom`、`margins, dydx()` | `fit.test()`、`fit.lincom()`、`sp.margins(fit)` |
| 论文表格 | `esttab`、`outreg2` / `modelsummary` | `sp.regtable()` |
| 直接运行 Stata 命令行 | 一段 `.do` 代码 | `sp.stata("logit y x, vce(cluster id)\nmargins, dydx(x)", data=df)` |
| 翻译命令 | — | `sp.from_stata("reghdfe y x, absorb(id year)")`、`sp.from_r("feols(...)")` |

在 `regress`、`ivreg`、`glm`、`logit`、`probit`、`poisson`、`nbreg`、有序 / 多项 / 条件 logit、零膨胀与 hurdle 模型、`liml` 等估计器上，`vce=` / `robust=` 遵循 Stata 的 `vce()` 语法（`sp.feols` 保留 fixest 的 `vcov=` / `cluster=`）：`True`、`"robust"`、`"vce(robust)"`、`"oim"`、`"hc0"`–`"hc3"`，以及直接写出聚类变量（`"cluster firm"`、`"vce(cluster firm)"`、`"cl firm"`）。估计器不支持的写法会直接报错，而不是悄悄换成另一种标准误。稳健和聚类标准误采用 Stata 的小样本因子，聚类的 OLS / IV 用 t(G-1)，基于似然的估计报告 z。29 个估计器的 oim / robust / cluster 标准误以 1e-6 的对齐预算钉在 Stata 18 上（另有三处有文档的例外：两边优化器停在略微不同的点）。详见[统一参数语法](docs/guides/grammar.md)。

因果估计入口在各自原生参数名之外，还接受一套统一的参数名：面板个体用 `id=`，时间用 `time=`，处理批次用 `first_treat=`，协变量用 `covariates=`，RD 用 `running=` / `cutoff=`。`sp.callaway_santanna(data=mp, y="lemp", time="year", id="countyreal", first_treat="first_treat")` 与下文 `t=` / `i=` / `g=` 的写法完全等价；拼错的参数会提示最接近的名字（`runing=` → "did you mean 'running'?"），`sp.describe_function(name)["aliases"]` 列出所有可用写法。

`sp.esttab()`、`sp.outreg2()`、`sp.modelsummary()` 仍然可用，但已是 `sp.regtable()` 的弃用薄封装，调用时会发出 `DeprecationWarning`。

---

## 和其他 Python 包的对比

StatsPAI 想做的是一个覆盖面广的 Stata/R 风格实证工作台。下面这些专注型 Python 包各自做好其中一部分，而且往往历史更长；如果你只需要那一部分，它们都是很好的选择。

| 包 | 专注于什么 | 与 StatsPAI 的关系 |
| --- | --- | --- |
| [`pyfixest`](https://github.com/py-econometrics/pyfixest) | fixest 风格的高维固定效应 OLS / IV / GLM、事件研究 DiD、wild bootstrap、表格 | StatsPAI 有自己的 `sp.feols`（与 R `fixest` 对照过），并把 pyfixest 作为可选封装和交叉验证引擎。工人-企业数据上 pyfixest 比 StatsPAI 1.65 快几倍，1.66 版补上了大部分差距。见[并排实测](https://brycewang-stanford.github.io/StatsPAI/zh/tasks/fixed-effects-python-packages/)。 |
| [`linearmodels`](https://github.com/bashtage/linearmodels) | 面板模型、IV / GMM、系统估计 | StatsPAI 面板模块的部分功能依赖它（核心依赖），也是 `sp.cross_validate` 的独立引擎之一。见[工具变量并排实测](https://brycewang-stanford.github.io/StatsPAI/zh/tasks/iv-python-packages/)。 |
| [`DoubleML`](https://github.com/DoubleML/doubleml-for-py) | 双重/去偏机器学习（PLR、PLIV、IRM、IIVM），有 R 孪生包 | `sp.dml` 在相同学习器和折分下与 DoubleML 对照过。见[并排实测](https://brycewang-stanford.github.io/StatsPAI/zh/tasks/dml-python-packages/)。 |
| [`EconML`](https://github.com/py-why/EconML) | 异质处理效应：DML、因果森林、DR learner、IV、策略学习 | `sp.metalearner` 与 EconML 的 S/T/X learner 对照过。 |
| [`DoWhy`](https://github.com/py-why/dowhy) | 基于因果图的 建模 → 识别 → 估计 → 反驳 流程；图因果模型 | StatsPAI 也有 DAG 和因果发现工具，但以估计器为中心，而非以因果图为中心。 |
| [`CausalPy`](https://github.com/pymc-labs/CausalPy) | 以 PyMC 贝叶斯为主（也支持 scikit-learn OLS）的准实验分析：DiD、合成控制、RD、ITS、IV | StatsPAI 以频率学派计量惯例为中心（聚类 / 稳健标准误、偏差校正 RD、CS-DiD 聚合），并提供跨语言对齐证据。 |
| [`diff-diff`](https://github.com/igerber/diff-diff)、[`csdid`](https://github.com/d2cml-ai/csdid)、[`differences`](https://github.com/bernardodionisi/differences)、[`moderndid`](https://github.com/jordandeklerk/moderndid) | 交错 DiD：Callaway–Sant'Anna 及更新的估计量 | 在同一份数据上，包括 StatsPAI 在内的每个 Callaway–Sant'Anna 实现都得到与 R `did` 相同的数；小面板上 diff-diff 更快。见[并排实测](https://brycewang-stanford.github.io/StatsPAI/zh/tasks/staggered-did-python-packages/)。 |
| [`rdrobust`](https://github.com/rdpackages/rdrobust) 及其姊妹包 | 断点回归，由方法作者自己维护 | StatsPAI 默认与 R `rdrobust` 4.1.4 的数字相同，新的修正最先出现在 rdrobust。见[并排实测](https://brycewang-stanford.github.io/StatsPAI/zh/tasks/rd-python-packages/)。 |
| [`causallib`](https://github.com/BiomedSciAI/causallib) | scikit-learn 风格的 IPW、标准化、双重稳健估计和因果评估 | StatsPAI 在同一个 API 里同时覆盖这些方法以及回归、面板、DiD、RD、合成控制工作流。 |

如果你想要一个包、一个函数注册表、一个 Agent 接口来覆盖日常 Stata/R 实证工作流，StatsPAI 更贴近这个目标。

---

## 新手案例：代码和结果一起看

下面的输出由当前发行版在内置数据集上实际运行得到。较长的 summary 做了节选（`...` 表示省略的行）。这些数字由 `tests/test_readme_examples.py` 和 `tests/test_synth_placebo_pvalue.py` 钉住，不会悄悄与代码脱节。

### 1. OLS：替代第一条 `regress` / `lm`

问题：在 Card (1995) NLSYM 数据中，多上一年学和 log wage 的关系有多大？

```python
import statspai as sp

card = sp.datasets.card_1995()
ols = sp.regress(
    "lwage ~ educ + exper + expersq + black + south + smsa",
    data=card,
    robust="hc1",
)
print(ols.summary())
```

结果：

```text
Model: OLS
Method: Least Squares
Dependent Variable: lwage
...
           Coefficient  Std. Error  t-statistic  P>|t|  [0.025  0.975]
Intercept       4.7337      0.0702      67.4718 0.0000  4.5961  4.8712
educ            0.0740      0.0036      20.3208 0.0000  0.0669  0.0812
exper           0.0836      0.0067      12.4165 0.0000  0.0704  0.0968
expersq        -0.0022      0.0003      -7.0443 0.0000 -0.0029 -0.0016
black          -0.1896      0.0174     -10.8781 0.0000 -0.2238 -0.1555
south          -0.1249      0.0154      -8.1339 0.0000 -0.1550 -0.0948
smsa            0.1614      0.0152      10.6374 0.0000  0.1317  0.1912

Model Diagnostics:
--------------------
R-squared           : 0.2905
...
```

像读 Stata/R 回归表一样读：控制经验、种族、地区和 SMSA 之后，多上一年学与 log wage 高约 `0.074`（约 7.4%）相关。这还只是相关，不是因果回报：受教育年限很可能与不可观测的能力相关，这正是例 2 用 IV 的原因。HC1 标准误与 Stata `vce(robust)` / `sandwich::vcovHC(type = "HC1")` 的约定一致。

### 2. IV / 2SLS：替代 `ivregress 2sls` 或 `AER::ivreg`

问题：用成长地附近是否有四年制大学（`nearc4`）作为受教育年限的工具变量。

```python
import statspai as sp

card = sp.datasets.card_1995()
iv = sp.ivreg(
    "lwage ~ (educ ~ nearc4) + exper + expersq + black + south + smsa",
    data=card,
)
print(iv.summary())
```

结果：

```text
Model: IV-2SLS
Method: Two-Stage Least Squares
Dependent Variable: lwage
...
           Coefficient  Std. Error  t-statistic  P>|t|  [0.025  0.975]
...
educ            0.1323      0.0492       2.6870 0.0072  0.0358  0.2288

Model Diagnostics:
...
First-stage F (educ)        : 16.7176
...
Partial R² (educ)           : 0.0055
Hausman F-stat              : 1.5390
Hausman p-value             : 0.2149
```

IV 估计（`0.132`）比 OLS 大，但精度低了约 13 倍。工具变量并不强——`nearc4` 只解释受教育年限 0.55% 的残差变异（一阶段 F ≈ 16.7）——而且 Hausman 检验不拒绝 `educ` 外生（p = 0.21）。默认标准误是非稳健标准误，带 `AER::ivreg` 的小样本自由度修正（对应 Stata `ivregress 2sls ..., small`）；需要异方差稳健标准误时传 `robust="hc1"`，此时一阶段 F 也改用同一个方差估计量，与 Stata `estat firststage` 一致。

一阶段这么弱时，应同时报告对弱工具稳健的置信区间：

```python
ar = sp.anderson_rubin_ci(
    y="lwage", endog="educ", instruments=["nearc4"],
    exog=["exper", "expersq", "black", "south", "smsa"], data=card,
)
print(ar.summary())
```

```text
Anderson-Rubin (AR) — weak-IV-robust confidence set
------------------------------------------------------------
  level                : 95%
  grid                 : 401 points on [-0.359, 0.624]
  confidence set       : [0.0384, 0.2612]
```

### 3. 交错 DiD：替代 `csdid` 或 R `did`

问题：在 Callaway–Sant'Anna `mpdta` 设计里，最低工资上调对青少年就业的平均影响是多少？

```python
import statspai as sp

mp = sp.datasets.mpdta()   # R did 包 mpdta 的模拟复刻
gt = sp.callaway_santanna(
    data=mp,
    y="lemp",
    t="year",
    i="countyreal",
    g="first_treat",
)
overall = sp.aggte(gt, type="simple", bstrap=False)
print(overall.summary())
```

结果：

```text
==============================================================================
  Callaway and Sant'Anna (2021) — aggte[simple]
==============================================================================

  ATT:      -0.0330 ***
  Std. Error:  (0.0078)
  [95% CI]:    [-0.0482,  -0.0178]
  P-value:     <0.001
...
  Observations:    2,500
...
```

聚合后的 ATT 约为 `-0.033` 个对数点，估计很精确。内置的 `mpdta` 是校准过的模拟复刻，所以这不是 R 在原始 `mpdta` 数据上报告的数字。**核验过的是**：同一份 CSV 交给 R `did::att_gt()` + `aggte()` 和 Stata `csdid`，得到相同的 ATT 和标准误（Track A 对齐模块 `04_csdid`）。

其他交错 DID（staggered DiD）估计量也按同样的方式核验：同一份 CSV 在 Python、R、Stata 里各跑一遍，主估计值与下表所列 R 包的相对误差不超过 1e-6（`sp.parity_status("<函数名>")` 打印这条记录）。

| 估计量 | StatsPAI | 对照 |
| --- | --- | --- |
| Callaway–Sant'Anna | `sp.callaway_santanna` + `sp.aggte` | R `did`、Stata `csdid` |
| Sun–Abraham | `sp.sun_abraham` | R `fixest::sunab` |
| Borusyak–Jaravel–Spiess 插补 | `sp.did_imputation` | R `didimputation` |
| 扩展 TWFE（Wooldridge） | `sp.etwfe` | R `etwfe` |
| de Chaisemartin–D'Haultfœuille | `sp.did_multiplegt_dyn` | R `DIDmultiplegtDYN` |
| 堆叠 DID | `sp.stacked_did` | 手写堆叠 + `fixest::feols` |
| 合成 DID | `sp.sdid` | R `synthdid` |
| 双重稳健 2×2 | `sp.drdid` | R `DRDID` |
| Goodman-Bacon 分解 | `sp.bacon_decomposition` | R `bacondecomp` |
| HonestDiD 敏感性分析 | `sp.honest_did` | R `HonestDiD` |

从 Stata `csdid` 迁过来时，`method="dripw"` 可以原样写；完整的选项对照见 [Callaway–Sant'Anna 指南](https://brycewang-stanford.github.io/StatsPAI/guides/callaway_santanna/)。

### 4. RD：替代 `rdrobust`

问题：美国参议院选举中，在胜负差为 0 的断点处是否存在政党在位优势？

```python
import statspai as sp

senate = sp.datasets.lee_2008_senate()  # rdrobust 的参议院数据：x = 胜负差，y = 得票率
rd = sp.rdrobust(data=senate, y="y", x="x", c=0)
print(rd.summary())
```

结果：

```text
==============================================================================
  Sharp RD Estimation
==============================================================================

  RD Effect:       7.51 ***
  Std. Error:  (1.74)
  [95% CI]:    [4.09,  10.92]
  P-value:     <0.001

------------------------------------------------------------------------------
  Inference
------------------------------------------------------------------------------
      method  estimate     se      z  pvalue  ci_lower  ci_upper
Conventional    7.4141 1.4587 5.0826  0.0000    4.5551   10.2732
      Robust    7.5065 1.7413 4.3110  0.0000    4.0937   10.9193

------------------------------------------------------------------------------
  Observations:    1,297
...
  Bandwidth H:    17.7544
  Bandwidth B:    28.0281
...
  N Effective Left:    360
  N Effective Right:    323
...
```

数据是 Cattaneo, Frandsen & Titiunik (2015, [doi:10.1515/jci-2013-0010](https://doi.org/10.1515/jci-2013-0010)) 构建、随 R `rdrobust` 发布的节选（加载函数沿用了历史名称）：按 `rdrobust` 自带示例的定义，`x` 是政党在第 t 次选举中的得票差，`y` 是其在第 t+2 次选举中的得票率（0–100）。在 t 期险胜使 t+2 期得票率提高约 7.4 个百分点（常规估计），稳健偏差校正后为 7.5；首行报告的是稳健偏差校正的估计和置信区间。在这份数据上，默认 MSE 最优带宽、估计值和标准误与 R `rdrobust::rdrobust()` 及 Stata `rdrobust` 一致（Track A 对齐模块 `06_rd`）。样本量是 1,297，因为有 93 行结果变量缺失。

### 5. 合成控制：替代 Stata/R `synth`

问题：California Proposition 99 对香烟销量有什么影响？

```python
import statspai as sp

prop99 = sp.datasets.california_prop99()
sc = sp.synth(
    data=prop99,
    outcome="cigsale",
    unit="state",
    time="year",
    treated_unit="California",
    treatment_time=1989,
)
print(sc.summary())
```

结果：

```text
==============================================================================
  Synthetic Control Method
==============================================================================

  ATT:      -19.5 *
  Std. Error:  (10.8)
  [95% CI]:    [-58.6,  19.6]
  P-value:     0.077

------------------------------------------------------------------------------
  Detailed Estimates
------------------------------------------------------------------------------
         unit  weight
         Utah  0.3939
      Montana  0.2318
       Nevada  0.2049
  Connecticut  0.1091
New Hampshire  0.0454
     Colorado  0.0148
...
```

干预后 California 的人均香烟销量每年大约少了 20 包。p 值是 in-space placebo 排序：
California 的 post/pre RMSPE 比值在 39 个州里排第 3，所以 p = 3/39 ≈ 0.077。
这个默认设定只用干预前的结果变量做匹配；如需 ADH 风格的预测变量设定，可传入
`covariates=`（例如 `["lnincome", "retprice", "age15to24", "beer"]`）。
这条路径会对每个 placebo 州重新求解嵌套 V-W 问题，明显更慢：可传 `n_jobs=-1` 并行拟合 placebo（结果逐位一致），调试设定时也可先用 `placebo=False`。

读这个数字时要带上它的前提（完整 summary 里也会打印）：在真实数据上，经典 SCM 的权重往往不是唯一识别的，不同的正确求解器可能落在不同的 donor 权重上。StatsPAI 的原生求解器在唯一识别的设计上经过认证，其他情形标注为"依赖识别"。在这个设定上，R `Synth` 得到的 ATT 约为 `-19.59` 而不是 `-19.51`；需要 R 的精确数字时，传 `backend="synth"`（需要本机装有 R 和 `Synth` 包，只支持结果滞后项设定）。

### 6. Logit、聚类标准误与估计后命令：替代 Stata 的 `logit` + `margins`

问题：在 Thornton 的马拉维实验里，随机提供的现金激励让人们去领取 HIV 检测结果的概率提高了多少？以村为聚类。

```python
import statspai as sp

hiv = sp.datasets.thornton_hiv(complete_case=True)
fit = sp.logit("got ~ C(any) + distvct + male + age", data=hiv,
               vce="cluster villnum")
print(fit.summary())
print(sp.margins(fit, data=hiv, variables=["any"]).round(4))   # margins, dydx(any)
```

结果：

```text
Model: Logit
Method: Maximum Likelihood (Newton-Raphson)
Dependent Variable: got
...
               Coefficient  Std. Error  z-statistic  P>|z|  [0.025  0.975]
Intercept          -0.6370      0.2010      -3.1691 0.0015 -1.0310 -0.2431
C(any)[T.1.0]       2.0178      0.0994      20.3029 0.0000  1.8230  2.2126
distvct            -0.1696      0.0408      -4.1610 0.0000 -0.2496 -0.0897
male               -0.0530      0.1051      -0.5046 0.6139 -0.2590  0.1529
age                 0.0100      0.0034       2.9046 0.0037  0.0032  0.0167
...
```

```text
  variable  dy/dx      se        z  pvalue  ci_lower  ci_upper
0    1.any   0.45  0.0217  20.7367     0.0    0.4075    0.4926
```

和 Stata 一样，`age` 或村编号缺失的 9 行不进入估计样本（N = 2,825，119 个村）；其中因聚类变量缺失而剔除的 4 行会以 `StatsPAIWarning` 提示，并记录在 `fit.model_info["n_missing_cluster_dropped"]`。

logit 系数在对数几率尺度上；`sp.margins` 报告的是概率上的效应，配 delta 方法标准误。`any` 是 0/1 处理变量，所以写成 `C(any)`（即 Stata 的 `i.any`），边际效应就是从 0 到 1 的离散变化。获得任意激励使领取结果的概率提高约 45 个百分点，与均值之差 45.1 个百分点接近。不写 `C()` 时该列按连续变量处理（与 Stata 不写 `i.` 相同），`margins` 给出的是平均斜率 0.3558，它不是激励的效应。系数、按村聚类的标准误和边际效应都与 Stata 18 的 `logit got i.any distvct male age, vce(cluster villnum)` 加 `margins, dydx(any)` 一致（0.4500223，SE 0.0217017）。

检验和线性组合使用完整协方差矩阵以及该拟合自己的参考分布（这里是 χ² / z，OLS 之后是 F / t）：

```python
fit.test("distvct = 0")    # chi2(1) = 17.31, p < 0.001  （Stata: test distvct）
fit.lincom("1.any + male") # 1.9648, SE 0.1412           （Stata: lincom 1.any + male）
```

如果手上已经有 Stata 命令，可以原样运行：

```python
ame = sp.stata("""
logit got i.any distvct male age, vce(cluster villnum)
margins, dydx(any)
""", data=hiv)
```

`sp.stata` 返回最后一行的输出——这里就是同一张边际效应表。无法忠实翻译的命令（例如缺少 `xtset` 所提供面板 id 的 `xtreg, fe`）会直接报错，而不是跑一个不同的模型；只想看对应的 Python 调用而不运行，用 `sp.from_stata(line)`。

---

## 导出结果

`sp.regtable()` 是所有导出格式背后唯一的表格构建器。表格建一次，再输出成合作者需要的任何格式：

```python
import statspai as sp

card = sp.datasets.card_1995()
m1 = sp.regress("lwage ~ educ", data=card, robust="hc1")
m2 = sp.regress("lwage ~ educ + exper + expersq", data=card, robust="hc1")
m3 = sp.regress("lwage ~ educ + exper + expersq + black + south + smsa",
                data=card, robust="hc1")
m4 = sp.ivreg("lwage ~ (educ ~ nearc4) + exper + expersq + black + south + smsa",
              data=card, robust="hc1")

tbl = sp.regtable(
    m1, m2, m3, m4,
    model_labels=["OLS (1)", "OLS (2)", "OLS (3)", "2SLS (4)"],
    coef_labels={"educ": "Years of schooling", "exper": "Experience",
                 "expersq": "Experience squared", "black": "Black",
                 "south": "South", "smsa": "SMSA"},
    drop=["Intercept"],
    title="Returns to Schooling (Card 1995)",
    notes=["HC1 robust SE. Column (4) instruments schooling with nearc4."],
)
print(tbl)                    # 终端
tbl.to_excel("table1.xlsx")   # Excel
tbl.to_word("table1.docx")    # Word
tbl.to_latex()                # LaTeX 源码；另有 .to_markdown()、.to_html()
```

<p align="center">
  <img src="https://raw.githubusercontent.com/brycewang-stanford/StatsPAI/main/docs/assets/export-card-xlsx.png" alt="sp.regtable 导出 — Card 1995 OLS + IV 表" width="820">
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/brycewang-stanford/StatsPAI/main/docs/assets/export-lalonde-xlsx.png" alt="sp.regtable 导出 — LaLonde/NSW 收入回归表" width="720">
</p>

两张图是 `tbl.to_excel()` 写出的 `.xlsx` 文件经 LibreOffice 渲染的结果：上面是 Card (1995) 表；下面是 LaLonde/NSW 表，用带 PSID 对照组的数据把 1978 年收入回归到 NSW 培训处理上。LaLonde 表同时也是对观测数据比较的一个提醒：控制干预前收入和人口特征后，处理系数从 `-635` 变成 `+1,551`。期刊模板、标准误格式和单模型导出见[导出指南](docs/guides/exporting-regression-tables.md)。

---

## 交互式图表编辑

如果你怀念 Stata 的 Graph Editor，可以对 StatsPAI 返回的任意 matplotlib 图使用
`sp.interactive(fig)`。它会在 Jupyter 里打开一个带实时预览的编辑面板，新手不用先记住
matplotlib 的所有参数，也能把图调到适合论文或汇报的样子。需要 `pip install ipywidgets`。

它适合做这些事：

- 修改标题、坐标轴标签、字体、颜色、点线样式、网格、图例（包括条目名称）、坐标范围、图尺寸和导出 DPI；
- 给一个系列改色时，点、误差线和置信带一起变；也可以一键套用 `okabe_ito`（色盲友好）、`grayscale` 等配色；
- 在 StatsPAI 自带的论文主题（`academic`、`aea`、`minimal`、`cn_journal`）与 matplotlib、seaborn 内置样式之间切换，只作用于这张图；
- 锁定数据图层（默认 `protect_data=True`）。坐标范围不会遮住任何点、误差线或置信带，数据也不能被调成看不见；
- 导出可复现的 Python 代码。测试逐像素核对这段代码能还原编辑后的图，撤销能回到原图；
- 保存嵌入 TrueType 字体的 PDF（期刊投稿系统常拒收 Type 3 字体），`editor.check()` 会指出过小的字号和黑白打印下分不清的系列。

在 notebook 之外（脚本、服务器、agent）可以把编辑写成列表：
`sp.interactive(fig, actions=[{"action": "apply_theme", "theme": "aea"}])`。
详见[图形编辑指南](docs/guides/figure_editor.md)。

```python
import statspai as sp

mp = sp.datasets.mpdta()
gt = sp.callaway_santanna(data=mp, y="lemp", t="year",
                          i="countyreal", g="first_treat")
agg = sp.aggte(gt, type="dynamic", bstrap=False)
fig, ax = sp.ggdid(agg)

editor = sp.interactive(fig)   # 在 Jupyter 里编辑图表
print(editor.generate_code())  # 复制可复现的 matplotlib 编辑代码
```

<p align="center">
  <img src="https://raw.githubusercontent.com/brycewang-stanford/StatsPAI/main/docs/assets/StatsPAI-interactive.png" alt="StatsPAI 交互式图表编辑器截图" width="820">
</p>

上面的截图展示了典型使用方式：一边预览图，一边调参数，最后导出可复现代码。

---

## 日常工作流

```python
import statspai as sp

card = sp.datasets.card_1995()
r1 = sp.regress(
    "lwage ~ educ + exper + expersq + black + south + smsa",
    data=card,
    robust="hc1",
)
r2 = sp.ivreg("lwage ~ (educ ~ nearc4) + exper + expersq + black + south + smsa", data=card)

print(r1.summary())                          # 人类可读表格
print(r1.tidy().head())                      # broom 风格 dataframe
print(r1.test("black = south"))              # Wald 检验，对应 Stata 的 `test`
print(r1.lincom("black - south"))            # 对应 Stata 的 `lincom`
tbl = sp.regtable(r1, r2, model_labels=["OLS", "2SLS"])
tbl.to_word("table.docx")                    # Word 表
tbl.to_excel("results.xlsx")                 # Excel 表
```

常用文档：

- [Getting started](docs/getting-started.md) 与 [Cookbook](docs/cookbook.md)
- 选择估计器：[DiD](docs/guides/choosing_did_estimator.md)、
  [IV](docs/guides/choosing_iv_estimator.md)、
  [RD](docs/guides/choosing_rd_estimator.md)、
  [匹配](docs/guides/choosing_matching_estimator.md)、
  [合成控制](docs/guides/synth.md)
- 迁移：[从 R 迁移](docs/guides/migration-from-r.md)、
  [Stata/R 命令翻译器](docs/guides/translator.md)、
  [统一参数语法](docs/guides/grammar.md)
- [导出回归表](docs/guides/exporting-regression-tables.md)
- Agent：[agent API](docs/guides/agent_api.md)、
  [经济学者的 MCP 工作流](docs/guides/economist_mcp_workflow_zh.md)
- 证据：[稳定性与验证分级](docs/guides/stability.md)、
  [对齐矩阵](https://brycewang-stanford.github.io/StatsPAI/parity/)、
  [分级普查](docs/jss_source_audit_dossier.md)

---

## 在 Agent 中使用 StatsPAI

想让 Agent 一次装好并接上 StatsPAI，把[让编程 Agent 帮你装](#让编程-agent-帮你装)里的那段话交给它。

驱动 `sp.help()` 的同一个注册表，有三种使用方式。

**在 Python 里**——不读源码也能发现函数及其 schema：

```python
import statspai as sp

sp.list_functions(core=True)                   # 约 30 个日常动词，按使用顺序
sp.list_functions(category="causal")[:5]      # 函数名
sp.describe_function("rdrobust")               # 参数、别名、验证状态
sp.function_schema("rdrobust")                 # 供工具调用的 JSON schema
sp.from_stata("reghdfe y x, absorb(id year) vce(cluster id)")
# {'tool': 'feols', 'python_code': "sp.feols('y ~ x | id + year', data=df, cluster='id')", ...}
sp.stata("regress y x, vce(cluster id)", data=df)   # 翻译并运行
```

**在命令行里**——`statspai list`、`statspai describe rdrobust`、`statspai search "synthetic control"`。

**通过 MCP**——安装包时会附带 `statspai-mcp` stdio 服务（纯 Python，无额外依赖）。默认列出手工整理的估计器、工作流与流水线工具，外加三个发现类元工具（`search_functions` → `describe_function` → `call_function`），通过它们可以调用全部已注册函数；`statspai-mcp --profile full` 则把全部自动生成的工具逐个列出（数百个、约 2 MB，超出任何客户端的上下文窗口，只用于导出 schema 和调试）。需要通过 URL 连接的客户端用 `statspai-mcp --transport http`（默认只监听 `127.0.0.1:8765/mcp`，对外监听必须设置 `STATSPAI_MCP_HTTP_TOKEN`）。另有工作流 prompts（例如 `audit_did_result`、`stata_command_workflow`）和 `statspai://catalog` 等 resources。工具接收 `data_path`（CSV、Stata `.dta` 以及 pandas 能读取的其他格式），返回带数据来源信息、运行期警告和未被接受参数清单的结构化 JSON。Claude Code 中：

```bash
claude mcp add statspai -- statspai-mcp
```

也可以把服务、`statspai-analysis` skill 和 `sp.guard` 的估计器检查作为一个 Claude Code 插件一起安装。插件在 [statspai-plugin](https://github.com/brycewang-stanford/statspai-plugin) 仓库里，随每次发版自动同步：

```text
/plugin marketplace add brycewang-stanford/statspai-plugin
/plugin install statspai@statspai
```

其他客户端用 `statspai mcp config --client <名称>` 生成配置（加 `--write` 直接合并进配置文件），支持 `claude-desktop`、`cursor`、`windsurf`、`vscode`、`codex`、`gemini`、`workbuddy`，用绝对路径指向当前解释器。WorkBuddy 写入后要在 MCP 设置里点「信任」。Trae、Cherry Studio、Cline 等接受 `mcpServers` 配置块的客户端可以直接填：

```json
{
  "mcpServers": {
    "statspai": { "command": "statspai-mcp", "args": [] }
  }
}
```

数据交接、结果句柄以及推荐的 识别设计 → 估计 → 审计 流程见 [MCP 工作流指南](docs/guides/economist_mcp_workflow_zh.md)。

服务器的工具和 schema 也可以在 Glama 的收录页上浏览：

[![brycewang-stanford/StatsPAI MCP server](https://glama.ai/mcp/servers/brycewang-stanford/StatsPAI/badges/score.svg)](https://glama.ai/mcp/servers/brycewang-stanford/StatsPAI)

**作为 Claude Code skill**——`statspai skill install` 把随包附带的 `statspai-analysis` skill（应用经济学、流行病学、因果机器学习三条流程，表格同时导出 Word / Excel / LaTeX）复制到 `~/.claude/skills`。`statspai skill validate` 对照当前安装的版本逐条核对其中的 API 写法，加 `--run` 还会把流程里的代码在合成数据上实际跑一遍。已安装的 skill 只是一份拷贝，升级 StatsPAI 后不会自动更新，用 `statspai skill status` 检查，过期了就 `statspai skill install --force`。使用本库的 agent 从 [`AGENTS.md`](AGENTS.md) 和 [`llms.txt`](llms.txt) 读起。

---

## 验证状态：哪些核验过，哪些还没有

StatsPAI 的 API 面很大，所以一定要看 validation status。

```python
import statspai as sp

print(sp.describe_function("ivreg")["validation_status"])   # 'certified'
print(sp.list_functions(validation_status="certified")[:5])
```

每个注册函数都属于以下一档（数量对应最近一次发版；`sp.list_functions(validation_status=...)` 给出实时数字）：

| `validation_status` | 含义 | 函数数 |
| --- | --- | ---: |
| `certified` | 在相同输入上与指定的外部参考实现（R、Stata，或方法作者维护的 Python 包）对照，落在预注册容差之内 | 1234 |
| `validated` | 有已知真值模拟、已发表数字、覆盖率或有文档的约定差异等证据，但不在 R/Stata 主对齐 harness 中 | 154 |
| `api_stable` | 公开接口稳定；有单元测试，但**不声明数值验证** | 886 |
| `experimental` | 方法或 API 仍可能变化 | 4 |

也就是说，2,278 个注册函数中有 1,388 个带有数值证据。覆盖面不等于验证，请检查你依赖的那些函数属于哪一档。

### 跨语言对齐，可查询

上面的分级由一套可审计的 **parity 索引**派生而来：每个通过验证的函数都记录了*它对齐的参考实现是什么、容差是多少、由哪个测试守护、实际匹配到什么程度*。每一行都能追溯到一个已提交的测试工件（版本锁定的 StatsPAI ↔ R ↔ Stata 对齐 harness，通过 `renv.lock` 加逐次运行的 provenance 固定）——没有任何结论是"凭记忆"断言的。

```python
import statspai as sp

s = sp.parity_status("feols")
print(s)
# feols: bit-exact vs fixest::feols [py/R/Stata] (headline rel_est 5.2e-15 within rel_est<=1e-06, rel_se<=1e-06)
s["reference_versions"]          # {'R': 'R version 4.5.2 (2025-10-31)', 'fixest': '0.14.0'}

sp.parity_summary()              # 覆盖统计，包括尚未验证的缺口
sp.parity_matrix(status="bit-exact")
```

等级：`bit-exact`（相对指定 R/Stata 参考实现的主指标相对误差 ≤ 1e-6）、`aligned`（有文档、预注册的较宽容差）、`analytical-only`（还原已知 DGP 真值或闭式恒等式）、`external-replication`（复现已发表论文数字）、`unverified`（已注册但**尚**无 parity 证据——诚实标注的缺口）。完整的自动生成矩阵发布在 [docs/parity.md](https://brycewang-stanford.github.io/StatsPAI/parity/)。

对你自己的数据，`sp.cross_validate` 会把同一个估计量交给本机已安装的每个独立引擎重跑，并报告它们是否一致：

```python
card = sp.datasets.card_1995()
cv = sp.cross_validate(card, "iv", y="lwage", endog=["educ"], instruments=["nearc4"],
                       covariates=["exper", "expersq", "black", "south", "smsa"])
print(cv.summary())
```

```text
Engine              Estimate     Std.Err                95% CI    status
------------------------------------------------------------------------
statspai             0.13229     0.04923      [0.0358, 0.2288]        ok
pyfixest             0.13229     0.04923      [0.0358, 0.2288]        ok
linearmodels         0.13229     0.04923      [0.0358, 0.2288]        ok
R::fixest            0.13229     0.04923      [0.0358, 0.2288]        ok
------------------------------------------------------------------------
VERDICT: ✓ AGREE   (4/4 engines ran)
```

未安装的引擎（pyfixest，或带 `fixest` 的 R）会被跳过。每个引擎都按同一个方差估计量（包括 `cluster=` 与 `vcov=`）和同一套小样本修正来计算，所以比较的不只是点估计，还有标准误。

除了点估计对齐，Track-B 覆盖研究对每个估计量跑 `B=1000` 次蒙特卡洛重复，检查 95% 置信区间在已知真值 DGP 上是否达到名义覆盖率，接受带为 99% Wilson 区间 `[0.935, 0.967]`。15 个已物化 nominal 行（12 个已知真值 DGP）——RCT 上的 OLS (0.952)、2×2 DiD (0.955)、强工具 IV (0.962)、Callaway–Sant'Anna 交错 ATT (0.947)、Sun–Abraham 总体 ATT（当前默认与 1.41 前的默认均为 0.950）、双向固定效应面板（`sp.panel` 0.948，`sp.fast.feols` 0.955）、熵平衡 (0.945)、2,000 棵树的 causal-forest AIPW ATE (0.959)、DML IRM ATE (0.968)、SDID 安慰剂 SE (0.928)、sharp RD robust CI (0.934)、DML PLR（默认 short stacking 0.949，1.45 前的默认梯度提升 0.883）——每行同时记录偏差、Monte Carlo 标准差和 SE 校准比。SDID 与 RD 的不足伴随校准良好的 SE（RD 的区间与 R `rdrobust` 逐次抽样一致）；梯度提升下 PLR 的不足来自干扰函数的正则化偏差（用真实干扰函数时为 0.95），详见 `tests/coverage_monte_carlo/FINDINGS.md`。已提交的工件在 `tests/coverage_monte_carlo/results_b1000/`。

---

## 生命周期

StatsPAI 仍在积极开发中（PyPI 状态为 "Beta"），版本号遵循语义化版本。新版本可以新增函数和带默认值的参数，但稳定函数不会不打招呼就改：旧行为先发出警告（`DeprecationWarning`，默认值变化用 `FutureWarning`），至少保留一个小版本，每一项都登记在 [MIGRATION.md](MIGRATION.md)。会改变返回数值的修复，在 MIGRATION 和 CHANGELOG 里标为正确性修复。32 个核心入口（`sp.list_functions(core=True)`）的签名有快照测试守着。标为 `experimental` 的函数在任何小版本都可能变化，也不作数值验证承诺；每个函数的数值核验到什么程度，看上面的验证等级。这些术语的定义见[术语表](https://brycewang-stanford.github.io/StatsPAI/guides/glossary/)。

---

## Changelog

版本历史已经独立到 README 之外：

- [CHANGELOG.md](CHANGELOG.md)：完整版本记录。
- [MIGRATION.md](MIGRATION.md)：弃用说明，以及会改变数值的正确性修复。
- [Docs changelog page](https://brycewang-stanford.github.io/StatsPAI/changelog/)：文档站渲染版。

README 首页只保留新手上路所需信息。

---

## 论文

StatsPAI 的同行评审论文已发表于 *Journal of Open Source Software*（2026, 11(125), 10604）：<https://doi.org/10.21105/joss.10604>。
当时为审稿准备的材料仍是审视这个包最快的入口：

- [JOSS reviewer guide](docs/joss_reviewer_guide.md)
- [JOSS validation dossier](docs/joss_validation_dossier.md)
- [Design rationale and FAQ](docs/joss_reviewer_qa.md)
- [Examples](examples/)
- [Contributing](CONTRIBUTING.md)
- [Support](SUPPORT.md)

---

## 引用

如果在研究中使用 StatsPAI，请优先引用 JOSS 论文，并同时引用具体估计器背后的方法论文。`sp.citation()` 返回论文引用，`sp.citation(which="software")` 返回带有你所装版本号的软件引用，许多结果对象也提供 estimator-level citation helpers。

<p align="center">
  <a href="https://doi.org/10.21105/joss.10604"><img src="https://raw.githubusercontent.com/brycewang-stanford/StatsPAI/main/docs/logo/joss-paper-page.jpg" alt="StatsPAI 论文在 Journal of Open Source Software 的发表页面" width="720"></a>
  <br>
  <sub>JOSS 论文页面，2026 年 9 月 3 日发表</sub>
</p>

```bibtex
@article{wang2026statspaijoss,
  author  = {Wang, Biaoyue and Rozelle, Scott},
  title   = {StatsPAI: A Unified, Agent-Native Python Toolkit for
             Causal Inference and Applied Econometrics},
  journal = {Journal of Open Source Software},
  year    = {2026},
  volume  = {11},
  number  = {125},
  pages   = {10604},
  doi     = {10.21105/joss.10604},
  url     = {https://doi.org/10.21105/joss.10604}
}

@software{wang2026statspai,
  author  = {Wang, Biaoyue and Rozelle, Scott},
  title   = {StatsPAI: A Unified, Agent-Native Python Toolkit for
             Causal Inference and Applied Econometrics},
  year    = {2026},
  doi     = {10.5281/zenodo.19933900},
  url     = {https://doi.org/10.5281/zenodo.19933900},
  license = {MIT}
}
```

<p align="center">
  <a href="https://github.com/brycewang-stanford/StatsPAI"><img src="https://raw.githubusercontent.com/brycewang-stanford/StatsPAI/main/docs/logo/readme-footer.png" alt="StatsPAI - 面向 Agent 的 Python 因果推断工具包，扫码在 GitHub 上关注本仓库" width="640"></a>
</p>

<!-- BEGIN statspai-ecosystem (generated from brycewang-stanford/ecosystem.json) -->

## StatsPAI ecosystem

- **Library.** [StatsPAI](https://github.com/brycewang-stanford/StatsPAI) (causal inference and econometrics in Python, checked against R and Stata)
- **Tools and evidence.** [stata-code](https://github.com/brycewang-stanford/stata-code) (lets coding agents, Jupyter and VS Code drive Stata) · [statspai-book](https://github.com/brycewang-stanford/statspai-book) (Causal Inference with AI Agents, a free online book in English and Chinese) · [awesome-econometric-books-with-code](https://github.com/brycewang-stanford/awesome-econometric-books-with-code) (econometrics textbooks redone in Python and checked against Stata, number by number) · [p-hacking-lab](https://github.com/brycewang-stanford/p-hacking-lab) (measures specification search by coding agents)
- **Skills and workflows.** [Auto-Empirical-Research-Skills](https://github.com/brycewang-stanford/Auto-Empirical-Research-Skills) (agent skills for empirical research) · [Awesome-Journal-Skills](https://github.com/brycewang-stanford/Awesome-Journal-Skills) (journal-specific skill packs) · [Free-Research-Crew](https://github.com/brycewang-stanford/Free-Research-Crew) (a crew of RA agents, you stay the PI) · [Paper-WorkFlow](https://github.com/brycewang-stanford/Paper-WorkFlow) (staged workflow from idea to draft)

<!-- END statspai-ecosystem -->

---

## 许可证

MIT。见 [LICENSE](LICENSE)。
