---
description: 用 Python 做可直接放进论文的回归结果表，导出到 Word、Excel、LaTeX 和 Markdown，对应 Stata 的 esttab / outreg2 和 R 的 modelsummary。
---

# Python 导出回归结果表（三线表）：Word、Excel、LaTeX，对应 esttab / outreg2

**简短回答。** 把拟合好的模型列表传给 `sp.regtable`，再保存结果。文件扩展名决定格式（`.docx`、`.xlsx`、`.tex`、`.md`、`.html`）。它的角色相当于 Stata 的 `esttab` / `outreg2` 和 R 的 `modelsummary`。OLS、IV、固定效应、GLM 和 StatsPAI 的大多数因果估计量都能放进同一张表。标准误沿用每个模型拟合时的设定，所以稳健标准误或聚类标准误会原样带过来。

## 例子

```python
import statspai as sp

card = sp.datasets.card_1995()
controls = "exper + expersq + black + south + smsa"
m1 = sp.regress("lwage ~ educ", data=card, vce="robust")
m2 = sp.regress(f"lwage ~ educ + {controls}", data=card, vce="robust")
m3 = sp.ivreg(f"lwage ~ (educ ~ nearc4) + {controls}", data=card, robust="hc1")

tab = sp.regtable([m1, m2, m3], model_labels=["OLS", "OLS + controls", "2SLS"],
                  keep=["educ"])
print(tab.to_latex())
```
```text
& OLS & OLS + controls & 2SLS \\
educ & 0.0521*** & 0.0740*** & 0.1323*** \\
& (0.0029) & (0.0036) & (0.0486) \\
First-stage F & & & 17.51 \\
N & 3,010 & 3,010 & 3,010 \\
```

## 保存到 Word、Excel、LaTeX

```python
tab.save("table1.docx")   # journal-style Word table
tab.save("table1.xlsx")   # styled Excel sheet
tab.save("table1.tex")    # LaTeX float
```

Word 版是期刊风格的三线表。同一个对象还有 `.to_markdown()`、`.to_html()`、`.to_dataframe()` 和 `.to_json()`。变量标签、注释、显著性星号的阈值、显示哪些统计量、列分组，都是关键字参数。[Export guide](../../guides/exporting-regression-tables.md)（英文）逐个列出这些参数，并对应到 `esttab` 和 `modelsummary` 里的选项。

## 单个结果

每个结果对象也能单独导出。对于版式自成一体的因果估计量，这很方便。

```py
fit.to_word("main.docx")
fit.to_latex(caption="Main results", label="tab:main")
cs_result.to_excel("event_study.xlsx")
```

## Stata 和 R 的对应写法

| 任务 | Stata | R | StatsPAI |
| --- | --- | --- | --- |
| 多个模型并排 | `esttab m1 m2 m3` / `outreg2` | `modelsummary(list(m1, m2, m3))` | `sp.regtable([m1, m2, m3])` |
| Word | `esttab using t.rtf` / `outreg2 using t.doc` | `modelsummary(..., output = "t.docx")` | `tab.save("t.docx")` |
| LaTeX | `esttab using t.tex, booktabs` | `modelsummary(..., output = "t.tex")` | `tab.save("t.tex", booktabs=True)` |

`tab.save("t.tex")` 写出的是普通的 `\hline` 横线，不需要额外的 LaTeX 宏包。要得到 `esttab, booktabs` 那样的 `\toprule` / `\midrule` / `\bottomrule`，传 `booktabs=True`。

`sp.esttab`、`sp.outreg2` 和 `sp.modelsummary` 仍然保留，是 `sp.regtable` 之上已弃用的薄封装。

## 其他 Python 选择

`pyfixest.etable` 为 pyfixest 模型生成表格（0.70.0 版起支持 Word 输出）。statsmodels 有 `summary_col`，以及单个模型的 LaTeX / HTML 摘要。见[各库对比](python-econometrics-libraries.md)。

**系统学习。** 免费在线教材《用 AI 智能体做因果推断》[第 32 章](https://brycewang-stanford.github.io/statspai-book/zh/32-tables-replication.html)，配有 Python、Stata 和 R 代码。

---

*本页在 StatsPAI 1.43.1 上测试（2026-11-12）。页面上的代码和数字由 `tests/test_docs_task_pages.py` 运行。
[报告问题](https://github.com/brycewang-stanford/StatsPAI/issues)。*

本页英文版见 [Publication-ready regression tables in Python](../../tasks/regression-tables.md)。
