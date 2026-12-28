---
description: Python 做交错 DID 用哪个包？我们在同一份数据上实跑了 diff-diff、csdid、differences、moderndid、diff-stream 和 StatsPAI 的 Callaway-Sant'Anna 估计。六个包都与 R did 一致，区别在覆盖面、速度和对 AI 智能体的支持。
---

# Python 做交错 DID 用哪个包？六个包同一份数据实测对比

**简短回答。** Python 里有六个包实现了 Callaway–Sant'Anna 估计量。我们在 2026-12-18 把它们放在同一份数据上实跑，结果都与 R `did` 相同，差距在机器精度以内。所以选哪个，看你还需要什么。**diff-diff** 在这次测试里最快，覆盖了大多数新的 DID 估计量。**pyfixest** 适合 fixest 风格的流程，有 Gardner 的 `did2s`、饱和事件研究和局部投影，但没有 Callaway–Sant'Anna。**csdid** 最贴近 R `did` 和 Stata `csdid` 的写法。**moderndid** 支持 GPU 和 Spark。**diff-stream** 能读超过内存的 Parquet 数据。**StatsPAI** 把 DID 估计量和 IV、断点回归、合成控制、DML 放在同一套 API 里，每个估计量都存有 R 和 Stata 的对照结果，还给 AI 智能体提供 MCP 服务器。它在小面板上比 diff-diff 慢。

## 怎么比的

- **数据**。castle doctrine 面板（美国 50 个州，2000–2010 年，交错采纳），以及 R `did` 自带的原始 `mpdta` 面板（500 个县，2003–2007 年）。
- **设定**。ATT(g,t) 用从未处理组作对照，不加协变量，双重稳健估计，varying 基期，然后做 simple 汇总，标准误用解析（影响函数）方法。和 R 默认不同的设置都显式写明了，见下文「需要手动设置的默认值」。
- **版本**。diff-diff 4.1.0、csdid 0.4.5、differences 0.3.0、moderndid 0.4.1、diff-stream 0.3.0、pyfixest 0.70.1、StatsPAI 1.56.1、R did 2.5.1，Python 3.12（moderndid 0.4.1 要求 3.12 及以上）。
- **复现**。脚本、原始日志和完整报告在 [`benchmarks/staggered_did_packages/`](https://github.com/brycewang-stanford/StatsPAI/tree/main/benchmarks/staggered_did_packages)。先跑 `sh setup.sh`，再跑 `sh run_all.sh`，每个包和 R 都会重跑一遍。

如果下面哪一格有误或过时，请[提交 issue](https://github.com/brycewang-stanford/StatsPAI/issues)。

## 结果：各家数字一样

| 包 | castle ATT（SE） | mpdta ATT（SE） |
| --- | --- | --- |
| R `did` 2.5.1（参照） | 0.1104 (0.0387) | −0.0400 (0.0120) |
| diff-diff 4.1.0 | 0.1104 (0.0387) | −0.0400 (0.0120) |
| csdid 0.4.5 | 0.1104 (0.0387) | −0.0400 (0.0120) |
| differences 0.3.0 | 0.1104 (0.0387) | −0.0400 (0.0120) |
| moderndid 0.4.1 | 0.1104 (0.0387) | −0.0400 (0.0120) |
| diff-stream 0.3.0 | 0.1104 (0.0387) | −0.0400 (0.0120) |
| StatsPAI 1.56.1 | 0.1104 (0.0387) | −0.0400 (0.0120) |
| pyfixest 0.70.1 | 没有 Callaway–Sant'Anna 估计量 | |

六个 Python 包之间相差约 1e-15，与 R 打印出的 10 位小数完全一致。在这个设定下，没有哪个包比别的更准。

StatsPAI 这一行的代码如下，本页测试会实际运行它。

```python
import statspai as sp

df = sp.datasets.castle_doctrine(event_time=True)
cs = sp.callaway_santanna(df, y="l_homicide", g="gvar", t="year", i="sid",
                          control_group="nevertreated", base_period="varying")
att = sp.aggte(cs, type="simple")
print(f"ATT {att.estimate:.4f}  SE {att.se:.4f}")
```

```text
ATT 0.1104 SE 0.0387
```

castle 数据上的其他估计量，报告总体 ATT（SE），并与 R 参照对比。

| 估计量 | R 参照 | StatsPAI | diff-diff | diff-stream | pyfixest |
| --- | --- | --- | --- | --- | --- |
| Borusyak–Jaravel–Spiess 插补 | `didimputation` 0.0798 (0.0609) | 0.0798 (0.0609) | 0.0798 (0.0609) | 0.0798 (0.0609) | 未提供 |
| Gardner 两步法 | `did2s` 0.0798 (0.0610) | 0.0798 (0.0610) | 0.0798 (0.0610) | 0.0798 (0.0610) | 0.0798 (0.0610) |
| Sun–Abraham | `fixest::sunab` 0.1104 (0.0413) | 0.1104 (0.0413) | 0.1104 (0.0413) | 0.1104 (0.0386) | 只给分期效应 |

diff-stream 的 Sun–Abraham 标准误默认用 CRV0 聚类（换成 CRV1 是 0.0390），fixest 还另加了一项小样本调整。pyfixest 的 `did2s` 点估计与 R 在小数点后第七位不同。

## 各包提供哪些估计量

「有」表示测试版本里存在有文档的公开函数。

| 估计量 | StatsPAI | diff-diff | csdid | differences | moderndid | diff-stream | pyfixest |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Callaway–Sant'Anna | 有 | 有 | 有 | 有 | 有 | 有 | — |
| Sun–Abraham | 有 | 有 | — | — | — | 有 | 饱和事件研究 |
| Borusyak–Jaravel–Spiess 插补 | 有 | 有 | — | — | — | 有 | — |
| Gardner 两步法 | 有 | 有 | — | — | — | 有 | 有 |
| de Chaisemartin–D'Haultfœuille | 有 | 有 | — | — | 有 | 有 | — |
| 合成 DID | 有 | 有 | — | — | — | — | — |
| 扩展 TWFE（Wooldridge） | 有 | 有 | — | — | 有 | 有 | — |
| 堆叠 DID | 有 | 有 | — | — | — | 有 | — |
| 局部投影 DID | 有 | 有 | — | — | — | — | 有 |
| 连续处理 | 有 | 有 | — | 多值处理 | 有 | 有 | — |
| 三重差分 | 有 | 有 | — | 有 | 有 | — | — |
| Goodman-Bacon 分解 | 有 | 有 | — | — | — | 有 | — |
| HonestDiD 敏感性分析 | 有 | 有 | — | — | 有 | 有 | — |

## 速度、对齐证据和智能体支持

| | StatsPAI | diff-diff | csdid | differences | moderndid | diff-stream | pyfixest |
| --- | --- | --- | --- | --- | --- | --- | --- |
| castle 上 CS 拟合加汇总，中位耗时（毫秒） | 23–35 | 4–5 | 36–45 | 91–101 | 54–66 | 5–8（首次调用约 0.5 秒，JIT 编译） | — |
| 与 R 一致的证据 | 冻结的 R 和 Stata 结果，CI 中检查 | R 脚本和 golden 文件，公布的门槛是 ATT 1e-4 或 1%、SE 10% | 对照 R `did` 的 CI 工作流 | 测试里没有参照数值 | 与 R 对比，没装 R 时跳过 | 冻结的 R 和 Stata 参照 | `did2s` 对照 R 数值测试 |
| 智能体支持 | MCP 服务器、函数 schema、`llms.txt` | LLM 指南、`llms.txt` | — | — | — | — | `llms.txt`、agent skill |
| 其他范围 | 回归、IV、断点回归、合成控制、DML 等 | DID 及相关设计 | DID | DID | DID，可用 CPU、GPU 或 Spark | DID，超内存 Parquet | 固定效应回归 |
| 许可证 | MIT | MIT | MIT | GPL-3.0 | MIT | MIT | MIT |

同一拟合 R `did` 用时 19–24 毫秒。castle 只有 550 行，这些时间反映的是每次调用的固定开销，不是大样本下的表现。StatsPAI 的时间主要花在逐格的 pandas 运算上。1.58.0 之后的开发版已去掉这部分开销：2026-12-19 在同一台机器上重测，StatsPAI 约 11 毫秒，diff-diff 约 4 毫秒，估计值不变。表里仍是 12-18 测的 1.56.1。

## 需要手动设置的默认值

以下默认值与 R `did` 不同，跨包对比时会影响结果。

- **StatsPAI** 默认 `base_period="universal"`，R 和其他包默认 `"varying"`。处理后效应和 simple ATT 不受影响，处理前的 ATT(g,t) 会不同。要和 R 对齐，传 `base_period="varying"`。
- **csdid** 默认报告乘数 bootstrap 标准误，要解析标准误需传 `bstrap=False`。
- **differences** 要求从未处理组编码为缺失值（不是 0），而且 `fit()` 的默认估计方法与它的 docstring 不一致，建议显式设置 `est_method`。
- **diff-stream** 只接受 polars 数据框或 Parquet 路径，不接受 pandas。
- **R `did`** 本身默认用乘数 bootstrap 和一致置信带。

## 怎么选

- **只做交错 DID，要快，估计量要全**。选 diff-diff。
- **回归本来就在 pyfixest 里做**。用 pyfixest 的 `did2s` 或饱和事件研究，Callaway–Sant'Anna 另用一个包。
- **要逐行对应 R `did` 或 Stata `csdid`**。选 csdid。
- **数据超过内存，或者要用 GPU、Spark 集群**。选 diff-stream 或 moderndid。
- **DID 只是整个实证流程中的一步，习惯 Stata 或 R 的写法，或者让 AI 智能体来做分析**。选 StatsPAI。任何函数背后的证据都可以用 `sp.parity_status("callaway_santanna")` 查。

[DID 任务页](difference-in-differences.md)用 StatsPAI 完整走了一遍交错采纳的分析。[库对比页](python-econometrics-libraries.md)覆盖 DID 以外的 Python 计量库。

**系统学习。** 免费在线教材《用 AI 智能体做因果推断》[第 24 章](https://brycewang-stanford.github.io/statspai-book/zh/24-staggered-did.html)，配有 Python、Stata 和 R 代码。

---

*2026-12-18 用上面列出的版本实跑。2026-12-29 用 StatsPAI 1.67.0 重跑，估计值和标准误相同。各包的功能信息来自它们自己的文档，链接见[完整报告](https://github.com/brycewang-stanford/StatsPAI/blob/main/benchmarks/staggered_did_packages/RESULTS.md)。本页的 StatsPAI 代码由 `tests/test_docs_task_pages.py` 运行。[报告错误](https://github.com/brycewang-stanford/StatsPAI/issues)。*

本页英文版见 [Staggered DiD in Python: which package?](../../tasks/staggered-did-python-packages.md)。
