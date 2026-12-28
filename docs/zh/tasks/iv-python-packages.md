---
description: Python 做工具变量（IV / 2SLS）和弱工具变量诊断用哪个包？我们在同一份数据上实跑了 linearmodels、pyfixest、hdfe-stream、ivmodels、statsmodels、spreg 和 StatsPAI，并逐项和 R 核对。
---

# Python 做工具变量（IV / 2SLS）用哪个包？七个包同一份数据实测对比

**简短回答。** 只要 2SLS 系数和经典标准误，下面七个包用哪个都行，结果都和 R 一样。差别在系数之后的部分。**linearmodels** 是传统工具最全的老牌选择，有 2SLS、LIML、GMM、CUE、刀切法 IV 和过度识别检验。**pyfixest** 适合 fixest 风格、带固定效应的流程，但 0.70.1 版在既有控制变量又有多个工具变量时，有效 F 算错了。**hdfe-stream** 会打印整套弱工具变量统计量，还能处理超过内存的数据。**ivmodels** 专攻对弱工具变量稳健的检验。**StatsPAI** 把 2SLS、LIML、有效 F、Anderson–Rubin 区间和 CLR 区间放在同一套 API 里，也支持固定效应。它在没有固定效应时比 pyfixest 慢，CUE 也不能一行写完。statsmodels 的 `sandbox` 里那个 `IV2SLS`，不要用来算聚类标准误。

## 怎么比的

- **数据**。Card（1995）教育回报样本，3,010 名男性，分别用一个工具变量（`nearc4`）和两个工具变量（`nearc2`、`nearc4`）。固定效应的例子用 Autor、Dorn 和 Hanson（2013）的中国冲击面板，722 个通勤区、两个时期，标准误按 48 个州聚类。
- **设定**。每个包都跑同一个模型，用同一种小样本修正。各包默认值不同，见下文「需要手动设置的默认值」。
- **版本**。linearmodels 7.1、pyfixest 0.70.1、hdfe-stream 0.13.4、ivmodels 0.10.0、statsmodels 0.15.0、spreg 1.9.2、StatsPAI 1.67.0，Python 3.12。参照是 R 的 ivreg 0.6.7、fixest 0.14.0、ivmodel 1.9.1 和 ivDiag 1.0.9。全部在 2026-12-27 实跑，StatsPAI 在 2026-12-29 用 1.67.0 重跑。
- **复现**。脚本、原始日志和完整报告在 [`benchmarks/iv_packages/`](https://github.com/brycewang-stanford/StatsPAI/tree/main/benchmarks/iv_packages)。

StatsPAI 由我们维护。如果下面哪一格有误或过时，请[提交 issue](https://github.com/brycewang-stanford/StatsPAI/issues)。

## 结果：估计值都一样，只有两处例外

Card 数据，两个工具变量，教育年限对对数工资的影响。

| | 2SLS（经典标准误） | HC1 标准误 | LIML（标准误） | 第一阶段 F（HC1） | 有效 F |
| --- | --- | --- | --- | --- | --- |
| R（参照） | 0.1608 (0.0486) | 0.0486 | 0.1746 (0.0538) | 9.72 | 9.64 |
| linearmodels | 0.1608 (0.0486) | 0.0486 | 0.1746 (0.0538) | 9.72 | — |
| pyfixest | 0.1608 (0.0486) | 0.0486 | — | 9.72 | **15.49** |
| hdfe-stream | 0.1608 (0.0486) | 0.0486 | — | 9.72 | 9.64 |
| ivmodels | 0.1608 (0.0486) | — | 0.1746 (0.0538) | — | — |
| statsmodels | 0.1608 (0.0486) | 报错 | — | — | — |
| spreg | 0.1608 (0.0486) | 0.0486 | — | — | — |
| StatsPAI | 0.1608 (0.0486) | 0.0486 | 0.1746 (0.0538) | 9.72 | 9.64 |

中国冲击数据，进口冲击对制造业就业的影响，控制普查分区和时期固定效应，不加权。

| | 2SLS | 聚类标准误 | 第一阶段 F（聚类） |
| --- | --- | --- | --- |
| R `fixest`（参照） | −0.3239 | 0.1181 | 17.10 |
| linearmodels（虚拟变量） | −0.3239 | 0.1181 | 17.10 |
| pyfixest | −0.3239 | 0.1181 | 17.10 |
| hdfe-stream | −0.3239 | 0.1181 | 17.10 |
| statsmodels（虚拟变量） | −0.3239 | **0.3391** | — |
| StatsPAI | −0.3239 | 0.1181 | 17.10 |

除了加粗的两格，其余数字与 R 的相对差距都在 1e-9 上下或更小。支持权重的四个包，在按人口加权的版本上也和 R 一致。

- **pyfixest 的有效 F**。正确值是 9.64，R 的 ivDiag 1.0.9、Stata 的 `weakivtest`、hdfe-stream 和 StatsPAI 都给出这个数。pyfixest 没有先把控制变量从工具变量里剔除。只有一个工具变量时，这个错误不影响结果。维护者已经登记了[这个 bug](https://github.com/py-econometrics/pyfixest/issues/1963)，目前还没修好。旧版 ivDiag 1.0.6 也有同样的问题。
- **statsmodels 的聚类标准误**。sandbox 里的类直接返回 0.3391，没有任何警告。2SLS 这一步该用处理变量的第一阶段拟合值，它用了原始值。要 HC1 标准误则会报错。

StatsPAI 这一行的代码如下，本页测试会实际运行它。

```python
import statspai as sp

card = sp.datasets.card_1995()
fml = "lwage ~ (educ ~ nearc2 + nearc4) + exper + expersq + black + south + smsa"
iv = sp.ivreg(fml, data=card, robust="hc1")
liml = sp.liml(fml, data=card)
print(f"2SLS {iv.params['educ']:.4f} (HC1 SE {iv.std_errors['educ']:.4f})")
print(f"LIML {liml.params['educ']:.4f} (SE {liml.std_errors['educ']:.4f})")
```

```text
2SLS 0.1608 (HC1 SE 0.0486)
LIML 0.1746 (SE 0.0538)
```

两个工具变量、有效 F 只有 9.64，属于偏弱，这时区间比星号更重要。下面两个区间在工具变量弱的时候仍然有效。

```python
weak = sp.weakrobust(card, y="lwage", endog="educ",
                     instruments=["nearc2", "nearc4"],
                     exog=["exper", "expersq", "black", "south", "smsa"])
print(f"Effective F {weak['effective_F']:.2f}")
print("AR 95% interval  [{:.4f}, {:.4f}]".format(*weak["ar_ci"]))
print("CLR 95% interval [{:.4f}, {:.4f}]".format(*weak["clr_ci"]))
```

```text
Effective F 9.64
AR 95% interval [0.0863, 0.3166]
CLR 95% interval [0.0789, 0.3368]
```

R 的 `ivmodel` 给出同样的两个区间，Python 的 ivmodels 按下文「需要手动设置的默认值」设好后也一样。hdfe-stream 的 Anderson–Rubin 区间是 [0.0866, 0.3159]，因为它用的大样本形式略有不同。

## 各包提供哪些功能

「—」表示在测试版本里没有找到。

| 功能 | StatsPAI | linearmodels | pyfixest | hdfe-stream | ivmodels | statsmodels | spreg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LIML、Fuller | 有 | 有 | — | — | 有 | — | — |
| 线性 IV 的 GMM | 有，CUE 要自己写矩条件 | 有，含 CUE | — | — | — | 有 | 空间模型 |
| 刀切法 IV | 有 | 有 | — | — | — | — | — |
| 吸收固定效应 | 有 | —（用虚拟变量） | 有 | 有 | — | — | — |
| 多个内生变量 | 有 | 有 | — | — | 有 | 有 | 有 |
| 单维和两维聚类标准误 | 有 | 有 | 有 | 有 | — | 结果有误，见上 | — |
| CR2、CR3 或 wild 聚类 bootstrap | 有 | — | — | — | — | — | — |
| HAC 标准误 | 有 | 有 | 有 | — | — | — | 空间 HAC |
| 有效 F | 有 | — | 部分模型有误，见上 | 有 | — | — | — |
| Kleibergen–Paap 统计量 | 有 | 有 | — | 有 | — | — | — |
| Anderson–Rubin 区间 | 有，含稳健版 | — | — | 有，含稳健版 | 有 | — | — |
| CLR 区间 | 有 | — | — | — | 有 | — | — |
| 过度识别检验 | 有 | 有 | — | 有 | 有 | 只在 GMM 类里 | — |
| 内生性检验 | 有 | 有 | — | 有 | — | 有 | 有 |
| 超过内存的数据 | — | — | — | 有 | — | — | — |

linearmodels 结果里的 `anderson_rubin` 是 LIML 的过度识别检验，不是对弱工具变量稳健的区间，名字容易误会。

**DoubleML** 和 **EconML** 回答的是另一个问题。它们先用机器学习处理控制变量，再估计部分线性或交互式的 IV 模型。在单工具变量的 Card 模型上，学习器换成普通 OLS，DoubleML 得到 0.1318，EconML 得到 0.1321，2SLS 是 0.1323。见[双重机器学习](double-machine-learning.md)。

## 速度、对齐证据和智能体支持

| | StatsPAI | linearmodels | pyfixest | hdfe-stream | ivmodels | statsmodels | spreg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Card，3,010 行（毫秒） | 5 | 6 | 7 | 138 | 1 | 1 | 3 |
| 50 万行（毫秒） | 171 | 387 | 90 | 539 | 51 | 95 | 未测 |
| 50 万行加两组固定效应（毫秒） | 394（`sp.feols` 为 160） | — | 391 | 738 | — | — | — |
| 与参照一致的证据 | 存档的 R 和 Stata 结果 | 测试里有 Stata 和 R 的数值 | 测试直接调用 R 的 `fixest` 和 `ivDiag` | 测试对照 pyfixest 和逐式手算 | 测试对照 linearmodels | GMM 测试对照 Stata `ivreg2` | 测试对照存档数值 |
| 智能体支持 | MCP 服务器、函数 schema、`llms.txt` | — | `llms.txt`、agent skill | — | — | — | — |
| 许可证 | MIT | NCSA | MIT | MIT | BSD-3 | BSD-3 | BSD-3 |

时间是两线程下的中位数，每次只跑一个包。换一台机器，数字会不同。各包做的事也不一样多。StatsPAI 和 hdfe-stream 在拟合时就算好了弱工具变量统计量，ivmodels 只算了系数，statsmodels 只算了经典标准误。pyfixest 和 hdfe-stream 每次启动后的第一次调用要将近一秒。50 万行的数据是模拟的。

## 需要手动设置的默认值

- **标准误**。linearmodels 默认报告不带小样本修正的稳健标准误（HC0），要 HC1 需传 `debiased=True`。spreg 默认除以 n，传 `sig2n_k=True` 才除以 n − k。StatsPAI、pyfixest、hdfe-stream 和 statsmodels 默认是除以 n − k 的经典标准误。Stata 的 `ivregress` 要加 `small` 选项才和它们一致，或者在 StatsPAI 里传 `small=False` 去对 Stata 的默认结果。
- **第一阶段 F**。用稳健标准误时，linearmodels 报告的是卡方统计量，这里是 19.49。要先除以工具变量个数，才能和 F 的临界值比较。ivmodels 打印的 18.91 也是同样的道理。
- **Anderson–Rubin 临界值**。ivmodels 默认用卡方分布，传 `critical_values="f"` 才和 R `ivmodel` 一致。
- **ivmodels 与 NumPy 版本**。在 NumPy 2.5.5 下，两个工具变量的 CLR 区间会报错。换成 NumPy 2.3.5 就能运行，结果和 R 一致。
- **StatsPAI 的 `absorb=`**。请看「KP rk Wald F」和「Olea-Pflueger effective F」两行，它们和 `fixest` 一致。1.65.0 的「First-stage F」一行没有扣除被吸收的固定效应，数值略高，这里是 17.22，应为 17.10。这个问题是做本页时发现的，1.66.0 版已修复。
- **StatsPAI 的 Kleibergen K 区间**。需要它时，给 `sp.weakrobust` 传 `test_vcov="classic"` 或 `"robust"`。1.65.0 的默认调用会让 K 区间在搜索网格的边界处被截断。1.66.0 版起会在整条实数轴上搜索，并在 `k_set` 里列出每一段。本页的 AR 和 CLR 区间不受影响。

## 怎么选

- **传统的 IV 分析，要 LIML、GMM 或 CUE，看重多年积累**。选 linearmodels。
- **回归本来就在 pyfixest 里做，一个工具变量，带固定效应**。继续用 pyfixest。有多个工具变量和控制变量时，在 bug 修好之前，有效 F 用别的包算。
- **带固定效应，数据又放不进内存**。选 hdfe-stream。
- **弱工具变量检验本身就是重点，或者有多个内生变量**。选 ivmodels，它的检验也能只针对其中一个系数。
- **带内生变量的空间模型**。选 spreg。
- **控制变量很多，第一阶段想用灵活的模型**。选 DoubleML 或 EconML。
- **IV 只是整个实证流程中的一步，希望弱工具变量稳健区间就在估计值旁边，习惯 Stata 或 R 的写法，或者让 AI 智能体来做**。选 StatsPAI。函数背后的证据可以用 `sp.parity_status("ivreg")` 查。

[IV 任务页](iv-2sls.md)用 StatsPAI 完整走了一遍单工具变量的 Card 例子。[IV chooser](../../guides/choosing_iv_estimator.md)（英文）涵盖更多设计，[各库对比](python-econometrics-libraries.md)覆盖 IV 以外的 Python 计量库。[交错 DID](staggered-did-python-packages.md) 也有一篇同样做法的对比。

**系统学习。** 免费在线教材《用 AI 智能体做因果推断》[第 20 章](https://brycewang-stanford.github.io/statspai-book/zh/20-instrumental-variables.html)，配有 Python、Stata 和 R 代码。

---

*2026-12-27 用上面列出的版本实跑，StatsPAI 部分为 2026-12-29。各包的功能信息来自它们自己的文档，链接见[完整报告](https://github.com/brycewang-stanford/StatsPAI/blob/main/benchmarks/iv_packages/RESULTS.md)。本页的 StatsPAI 代码由 `tests/test_docs_task_pages.py` 运行。[报告错误](https://github.com/brycewang-stanford/StatsPAI/issues)。*

本页英文版见 [IV and 2SLS in Python: which package?](../../tasks/iv-python-packages.md)。
