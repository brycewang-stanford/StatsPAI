---
description: 把 Stata do 文件的工作流程搬到 Python。读取带标签的 .dta 文件，把 Stata 命令对应到 Python 调用，直接运行现有的 Stata 命令，并得到相同的数字。
---

# 从 Stata 转到 Python：命令对照与迁移指南

**简短回答。** 用 `sp.read_data` 读 `.dta` 文件，估计量换成 Python 名字照常使用（`regress` → `sp.regress`，`reghdfe` → `sp.feols`，`ivregress 2sls` → `sp.ivreg`，`csdid` → `sp.callaway_santanna`，`rdrobust` → `sp.rdrobust`，`esttab` → `sp.regtable`），边做边和 Stata 日志核对数字。凡是会改变结果的地方，StatsPAI 都遵循 Stata 的约定，包括 `vce(robust)` 和 `vce(cluster id)` 的小样本调整因子、用 t 分布还是 z 分布作参照，以及单例观测和共线变量的删除。现有 do 文件里的命令可以用 `sp.stata(...)` 原样运行，也可以用 `sp.from_stata(...)` 翻译成 Python 代码。

## 1. 翻译一条命令

```python
import statspai as sp

t = sp.from_stata("reghdfe l_homicide post, absorb(sid year) vce(cluster sid)")
print(t["python_code"])
```
```text
sp.hdfe_ols('l_homicide ~ post | sid + year', data=df, cluster='sid')
```

翻译结果还会报告无法转换的选项（`untranslated_options`），而不是悄悄丢掉。

## 2. 在 DataFrame 上运行 Stata 命令

```python
df = sp.load_dataset("castle_doctrine")
fit = sp.stata("reghdfe l_homicide post, absorb(sid year) vce(cluster sid)", data=df)
print(fit.summary())
```
```text
post 0.0694 0.0559 1.24 0.2200
```

在这个面板上，Stata 18 报告的系数和聚类标准误相同（0.069398、0.055860）。`sp.stata` 能接收整段代码，包括注释、`///` 续行、`global` / `local` 宏、`xtset`、循环和 `if` 代码块。只有 Stata 才能求值的内容会被拒绝并给出提示，不会靠猜。见 [live translators](../../guides/translator.md)（英文）。

## 3. 命令对照表

| Stata | StatsPAI |
| --- | --- |
| `use file.dta` | `df = sp.read_data("file.dta")`（保留变量标签和值标签） |
| `reg y x, vce(robust)` | `sp.regress("y ~ x", data=df, vce="robust")` |
| `reg y x, vce(cluster firm)` | `sp.regress("y ~ x", data=df, vce="cluster firm")` |
| `reghdfe y x, absorb(id year) vce(cluster id)` | `sp.feols("y ~ x \| id + year", data=df, cluster="id")` |
| `ivregress 2sls y (d = z) x, small` | `sp.ivreg("y ~ (d ~ z) + x", data=df)` |
| `xtreg y x, fe` / `, re` | `sp.panel(df, "y ~ x", entity="id", time="t", method="fe")` / `method="re"` |
| `logit y x` + `margins, dydx(x)` | `fit = sp.logit("y ~ x", data=df)` + `sp.margins(fit)` |
| `csdid y, ivar(id) time(t) gvar(g)` | `sp.callaway_santanna(df, y="y", i="id", t="t", g="g")` |
| `rdrobust y x, c(0)` | `sp.rdrobust(data=df, y="y", x="x", c=0)` |
| `synth` | `sp.synth()` |
| `psmatch2` | `sp.psmatch2()` |
| `test x = 0`, `lincom` | `fit.test(...)`, `fit.lincom(...)` |
| `esttab` / `outreg2` | `sp.regtable([...]).save("table.docx")` |

## 4. 核对数字是否一致

- Stata 与其他 Python 库默认设置不同的地方（自由度、小样本调整因子、删除哪些变量），列在 [reproducing Stata defaults](../../guides/stata_defaults.md)（英文）。
- `sp.parity_status("feols")` 显示一个函数和哪些 Stata、R 参考实现比较过，以及容差和测试文件。只有标为 `bit-exact` 或 `aligned` 的行才算一致的声明。
- 数据准备（`xtset`、有间隔的滞后、`reshape`、`collapse`、`egen`）见 [preparing data the Stata way](../../guides/data_layer.md)（英文）。

## 哪些不能直接搬过来

Mata、自己写的 `ml` 程序，以及在 StatsPAI 中没有对应的用户自编命令，都需要重写。`sp.from_stata` 会指出一行里哪部分没能翻译。有 Stata 许可证时，配套的 [stata-code](https://github.com/brycewang-stanford/stata-code/) MCP 服务器可以把原 do 文件和 Python 版本放在一起运行。

**系统学习。** 免费在线教材《用 AI 智能体做因果推断》[附录 A](https://brycewang-stanford.github.io/statspai-book/zh/A-translation-table.html)，配有 Python、Stata 和 R 代码。

---

*本页在 StatsPAI 1.43.1 上测试（2026-11-12）。页面上的代码和数字由 `tests/test_docs_task_pages.py` 运行。
[报告问题](https://github.com/brycewang-stanford/StatsPAI/issues)。*

本页英文版见 [From Stata to Python: a migration guide](../../tasks/stata-to-python.md)。
