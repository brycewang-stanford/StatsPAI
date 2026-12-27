---
description: 按要做的分析找页面，包括双重差分、固定效应、工具变量、断点回归、合成控制、双重机器学习、回归结果表、从 Stata 迁移和 AI 智能体。每页都附有经过测试的 Python 代码。
---

# 用 Python 做实证分析：按任务查找

每页第一段先回答一个问题。接着给出在真实数据上跑通的完整代码和它打印的结果，然后是报告前要做的检查，以及 Stata 和 R 的对应写法。每页代码都由测试套件运行，所以页面上的数字就是你会得到的数字。

| 我想… | 页面 |
| --- | --- |
| 做交错 DID 和事件研究 | [Python 做双重差分（DID）](difference-in-differences.md) |
| 比较 Python 里做交错 DID 的几个包（diff-diff、csdid、differences 等） | [Python 做交错 DID 用哪个包](staggered-did-python-packages.md) |
| 吸收个体和年份固定效应，并用聚类标准误（`reghdfe`、`fixest`） | [固定效应与高维固定效应](fixed-effects.md) |
| 比较 Python 里做固定效应回归的几个包（pyfixest、fereg、linearmodels 等） | [reghdfe 在 Python 里对应什么](fixed-effects-python-packages.md) |
| 跑 2SLS 并检查工具变量强度 | [工具变量与 2SLS](iv-2sls.md) |
| 比较 Python 里做工具变量和弱工具变量诊断的几个包（linearmodels、pyfixest、ivmodels 等） | [Python 做工具变量用哪个包](iv-python-packages.md) |
| 用稳健偏差校正推断做断点回归 | [断点回归](regression-discontinuity.md) |
| 比较 Python 里做断点回归的几个包（rdrobust、diff-diff、DoubleML 等） | [Python 做断点回归用哪个包](rd-python-packages.md) |
| 只有一个处理个体时，用合成控制或合成双重差分估计效应 | [Python 做合成控制法](synthetic-control.md) |
| 比较 Python 里做合成控制的几个包（pysyncon、scpi_pkg、mlsynth 等） | [Python 做合成控制用哪个包](synthetic-control-python-packages.md) |
| 用机器学习处理控制变量来估计处理效应（DML） | [Python 做双重机器学习（DML）](double-machine-learning.md) |
| 比较 Python 里做双重机器学习的几个包（DoubleML、EconML 等） | [Python 做双重机器学习用哪个包](dml-python-packages.md) |
| 把回归结果表导出到 Word、Excel 或 LaTeX（`esttab`、`outreg2`） | [回归结果表](regression-tables.md) |
| 把 Stata do 文件的流程搬到 Python | [从 Stata 转到 Python](stata-to-python.md) |
| 为自己的分析挑选合适的 Python 库 | [Python 计量库怎么选](python-econometrics-libraries.md) |
| 让 Claude Code、Cursor 或其他智能体来跑分析 | [AI 智能体与 MCP](ai-agents-mcp.md) |

想从头系统学习这些方法，可以读免费在线教材[《用 AI 智能体做因果推断》](https://brycewang-stanford.github.io/statspai-book/zh/)。

研究任务与函数之间更完整的对照，见 [Research tasks: where to start](../../guides/research_tasks.md)（英文）。每个数字核对过什么，见 [Evidence scorecard](../../scorecard.md) 和 [Claims and evidence](../../claims-and-evidence.md)（英文）。

本页英文版见 [Start from a task](../../tasks/index.md)。
