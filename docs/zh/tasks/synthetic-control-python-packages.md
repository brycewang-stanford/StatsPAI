---
description: Python 做合成控制用哪个包？我们在加州控烟、巴斯克和两德统一数据上实跑了 pysyncon、scpi_pkg、mlsynth、diff-diff、CausalPy、augsynth-py、StatsPAI 和几个 SDID 包，并与 R 核对。
---

# Python 做合成控制用哪个包？同一份数据实测对比

**简短回答。** 如果只用处理前的结果变量来拟合权重，选哪个包差别不大。2026-12-27 实跑，八个 Python 包在加州控烟数据上给出同一个效应。加了预测变量就不一样了，因为各包搜索预测变量权重的办法不同，有的会提前停下。**mlsynth** 用默认设置就在三份数据上都找到了最好的拟合，估计量也最多。**StatsPAI** 用 `v_search="global"` 能找到同样的拟合。因为这次对比，1.66 版起它成了默认设置。1.65 版的默认搜索在三份数据里有两份停在了局部最优。**diff-diff** 的经典合成控制文档清楚，带安慰剂检验和共形检验。**pysyncon** 小而易读，做法接近 R `Synth`，但不要依赖它的默认搜索。**scpi_pkg** 出自预测区间方法的作者之手。**CausalPy** 拟合贝叶斯模型。做合成双重差分（SDID）时，如果只有一个处理单位，**sdid** 的标准误最干净。

## 怎么比的

- **数据**。加州烟草税（39 个州，1970–2000）、巴斯克地区（17 个地区，1955–1997）和两德统一（17 个国家，1960–2003）。每个包读的都是同一批文件。加州数据由 StatsPAI 自带，是真实数据。StatsPAI 自带的巴斯克和德国面板是模拟数据，所以这次比较用的是真实数据，分别取自 R `Synth` 和 R `scpi`。
- **衡量办法**。我们取出每个包报告的供体权重，自己计算平均效应和处理前的拟合误差（RMSPE）。搜索预测变量权重，目标就是让 RMSPE 尽量小。所以 RMSPE 低的解更好，不管是哪个程序找到的。
- **版本**。pysyncon 1.7.1、scpi_pkg 4.0.0、mlsynth 1.0.0、diff-diff 4.3.0、StatsPAI 1.65.1、CausalPy 0.9.0、augsynth-py 0.6.0、causaltensor 0.2.0、SyntheticControlMethods 1.1.17、SparseSC 0.2.0、synthdid-py 0.1.0、synthdid 0.10.1、azcausal 0.2.5、sdid 0.5.1。R 一侧是 Synth 1.1-10、MSCMT 1.4.4、synthdid 0.0.9、augsynth 0.2.0、scpi 4.0.1 和 gsynth 1.4.0。
- **复现**。脚本、原始日志和完整报告在 [`benchmarks/synth_packages/`](https://github.com/brycewang-stanford/StatsPAI/tree/main/benchmarks/synth_packages)。先跑 `sh setup.sh`，再跑 `sh run_all.sh`，每个包和 R 都会重跑一遍。

StatsPAI 由我们维护。如果下面哪一格有误或过时，请[提交 issue](https://github.com/brycewang-stanford/StatsPAI/issues)。

## 只用结果变量：各包一致

让处理前每一年的结果变量权重相等，这就是一个最小二乘问题，只有一个解。处理后的平均效应如下。

| 包 | 加州（人均包数） | 巴斯克（千美元，1986 年价） | 西德（千美元） |
| --- | --- | --- | --- |
| StatsPAI、mlsynth、scpi_pkg、causaltensor、等权重的 diff-diff | −19.514 | −0.895 | −1.668 |
| pysyncon，用 `custom_V` | −19.514 | −0.895 | −1.668 |
| augsynth-py，用 `fixedeff=False` | −19.514 | −0.895 | −1.669 |
| CausalPy，最小二乘 | −19.514 | −0.894 | −1.664 |
| R `Synth`，等权重 | −19.514 | −0.895 | −1.663 |

西德一列的小差别来自求解器的容差。那里的拟合误差在最优点附近几乎是平的。

有两个包的默认设置回答的是另一个问题。augsynth-py 默认加单位截距，不传 `fixedeff=False` 的话，加州的结果是 −11.11。CausalPy 默认拟合贝叶斯模型，先验会把权重分散到所有供体上，加州的后验均值是 −26.26，处理前的拟合误差大约是原来的三倍。

本页 StatsPAI 的结果由下面的代码得到，测试会实际运行它。

```python
import statspai as sp

df = sp.datasets.california_prop99()
panel = dict(outcome="cigsale", unit="state", time="year",
             treated_unit="California", treatment_time=1989)

sc = sp.synth(df, **panel)
print(f"outcomes only          ATT {sc.estimate:.3f}  RMSPE {sc.model_info['pre_treatment_rmse']:.3f}  placebo p {sc.pvalue:.3f}")

years = list(range(1980, 1989))
recipe = [("lnincome", years, "mean"), ("age15to24", years, "mean"), ("retprice", years, "mean"),
          ("beer", list(range(1984, 1989)), "mean"),
          ("cigsale", 1975, "mean"), ("cigsale", 1980, "mean"), ("cigsale", 1988, "mean")]
for search in ["multistart", "global"]:
    r = sp.synth(df, **panel, special_predictors=recipe, v_search=search, placebo=False)
    print(f"predictors, {search:10s} ATT {r.estimate:.3f}  RMSPE {r.model_info['pre_treatment_rmse']:.4f}")

sd = sp.sdid(df, **panel, seed=0)
print(f"SDID                   ATT {sd.estimate:.3f}")
```

```text
outcomes only          ATT -19.514  RMSPE 1.656  placebo p 0.077
predictors, multistart ATT -18.947  RMSPE 1.7562
predictors, global     ATT -18.982  RMSPE 1.7540
SDID                   ATT -15.604
```

mlsynth、diff-diff、pysyncon、augsynth-py 和 causaltensor 给出的安慰剂 p 值也是 3/39。

## 加预测变量：看看谁停早了

用收入、受教育程度这类预测变量时，包还要决定每个变量占多大比重。这个搜索有很多局部最优。每格是平均效应，括号里是处理前的 RMSPE。

| 包和设置 | 加州 | 巴斯克 | 西德 |
| --- | --- | --- | --- |
| R `MSCMT`，全局搜索（参照） | −18.98 (1.7540) | −0.876 (0.0759) | −1.535 (0.1041) |
| mlsynth，默认 | −18.98 (1.7540) | −0.876 (0.0759) | −1.535 (0.1041) |
| StatsPAI，`v_search="global"`（1.66 起为默认） | −18.98 (1.7540) | −0.876 (0.0759) | −1.535 (0.1041) |
| StatsPAI 1.65，默认（`v_search="multistart"`） | −18.95 (1.7562) | −0.745 (0.0816) | −1.535 (0.1041) |
| diff-diff，`n_starts=20` | −18.92 (1.7613) | −0.861 (0.0766) | −1.535 (0.1041) |
| diff-diff，默认 | −18.92 (1.7613) | −0.584 (0.0888) | −1.535 (0.1041) |
| R `Synth`，默认 | −18.72 (1.7914) | −0.585 (0.0888) | −1.470 (0.0998)，见下文 |
| pysyncon，`optim_initial="ols"` | −17.77 (1.9659) | −0.544 (0.1791) | −1.605 (0.1021)，见下文 |
| pysyncon，默认 | −20.00 (4.6547) | −0.032 (0.3315) | −1.561 (0.1055) |

- **StatsPAI 原来的默认搜索不够好**。巴斯克数据上，1.65 版的默认搜索停在局部最优，效应是 −0.745，RMSPE 是 0.0816，而最好的拟合是 −0.876 和 0.0759，并且没有任何警告。我们因此在 1.66 版改了默认值。用 1.65 及更早的版本时，只要传了预测变量，就加上 `v_search="global"`。
- **R 的结果不一定就对**。R `Synth` 在巴斯克数据上停在局部最优。三个互相独立的程序（MSCMT、mlsynth 和 StatsPAI 的全局搜索）都找到了更好的拟合，效应大了 50%。
- **RMSPE 更低，也可能是没算对**。标了「见下文」的两格，供体权重并不是包自己报告的那组预测变量权重所对应的解。误差虽低，却不是更好的解。
- **pysyncon** 只从一个起点搜索一次。它自带的巴斯克 notebook 在这里能复现。但从供体里去掉一个在 notebook 中权重为零的单位，处理前误差就翻了一倍。换 numpy 和 scipy 版本，终点也会变，它的 README 对此有提醒。
- **不要把预测变量权重当成重要性**。加州数据上，MSCMT 给 1980 年销量的权重几乎是零，R `Synth` 给了 39%，但两者的供体权重最多只差 0.02。
- **scpi_pkg、CausalPy 和 augsynth-py** 不搜索预测变量权重。scpi_pkg 可以同时匹配多个特征，我们没有跑这一项。

## 合成双重差分

仍然是加州数据。标准误是安慰剂标准误，用了五个随机种子。

| 包 | 效应 | 安慰剂标准误 |
| --- | --- | --- |
| R `synthdid`（参照） | −15.6038 | 9.4 到 10.1 |
| StatsPAI、diff-diff、synthdid-py | −15.6038 | 9.7 到 10.9 |
| azcausal | −15.6038 | 9.03 |
| synthdid | −15.6038 | 7.0 到 12.6 |
| sdid | −15.6054 | 9.37 |
| mlsynth | −15.6054 | 7.58 |
| causaltensor | −15.6143 | 无 |
| CausalPy，贝叶斯 SDID | −14.68（后验均值） | 2.19（后验标准差） |

- **效应**。R 包搜索权重时到了容差就停。把同一个问题解到很高的精度，结果是 −15.6054，sdid 和 mlsynth 就是这个数。给出 −15.6038 的几个包跟的是 R。这点差距远小于标准误。
- **标准误**。只有一个处理州、38 个供体，所以一共只有 38 种安慰剂，它们的离散程度是 9.37。sdid 正好把这 38 种各跑一次。StatsPAI 的 `sp.sdid` 明明只有 38 种，却随机抽 200 次，标准误会随种子变动。R、diff-diff 和 synthdid-py 也是这样。
- **synthdid** 0.10.1 不理会你指定的抽样次数，固定用 50 次。**mlsynth** 1.0.0 把安慰剂州留在它自己的供体池里，标准误因此偏小。**azcausal** 换了五个种子，给出的都是同一个值。
- **CausalPy** 解的是另一个问题，即贝叶斯版本。它的后验标准差不是安慰剂标准误，而且在默认设置下采样器报告了 54 次发散。

## 增广版本、区间和因子模型

- **岭增广合成控制**，加州数据，惩罚系数用交叉验证选。R `augsynth`、StatsPAI、pysyncon 和 mlsynth 都是 −15.953。augsynth-py 是 −12.375，因为它取交叉验证误差最小的那个惩罚，没有用 R 的一倍标准误规则。惩罚系数固定成一样的，五家一致。加入四个协变量后，mlsynth 是 −11.60，R、StatsPAI 和 pysyncon 是 −12.44。原因是 mlsynth 只在所有协变量都有观测的年份上求平均。
- **预测区间**，西德 2003 年，名义水平 90%。R `scpi` 是 −5.34 到 −1.15，StatsPAI 是 −5.31 到 −1.27，mlsynth 是 −5.84 到 −0.67，scpi_pkg 是 −5.92 到 −0.68。对各年和三个种子取平均，区间宽度在 R 是 3.35，StatsPAI 是 3.22，mlsynth 是 3.64，scpi_pkg 是 3.82。这些差别的原因我们没有找到。
- **因子模型**。取一个、两个、三个因子时，`sp.gsynth` 与 R `gsynth` 六位小数都一致。从一个因子换到两个，效应就从 −13.9 变成 −0.4，所以报告时要写明因子个数是怎么选的。

## 各包支持哪些方法

「有」表示测试版本里存在有文档的选项。横线表示「在它的文档和函数签名里没有找到」，并不证明这个包做不到。

| | pysyncon | scpi_pkg | mlsynth | diff-diff | StatsPAI | CausalPy | augsynth-py | causaltensor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 搜索预测变量权重 | 单一起点 | — | 全局 | 多个起点 | 多个起点或全局 | — | — | — |
| 空间安慰剂检验 | 有 | — | 有 | 有 | 有 | 有 | 有 | 有 |
| 共形推断 | 有 | — | 有 | 有 | 有 | — | 有 | — |
| scpi 式预测区间 | — | 有 | 有 | — | 有 | — | — | — |
| 岭增广合成控制 | 有 | — | 有 | — | 有 | — | 有 | — |
| 惩罚或稳健合成控制 | 有 | lasso、ridge、L1-L2 | 有 | — | 有 | — | — | 稳健 |
| 贝叶斯合成控制 | — | — | 有 | — | 有 | 有 | — | — |
| 合成双重差分 | — | — | 有 | 有 | 有 | 贝叶斯 | — | 有 |
| 因子模型或矩阵补全 | — | — | 有 | 有（TROP） | 有 | — | — | 有 |
| 多个处理单位 | — | 可分批处理 | 可分批处理 | SDID，同一时点 | 可分批处理 | 同一时点 | 取平均，同一时点 | 可分批处理 |

只做 SDID 的还有 synthdid-py 和 synthdid（三种标准误、协变量、分批处理）、azcausal（三种标准误）以及 sdid（安慰剂标准误、事件研究图）。

两个老一些的包要留意。**SyntheticControlMethods** 2021 年以后没有发布新版本，在当前的 SciPy 上会报错。换成旧版 SciPy 能跑，但它按单位做标准化，没有按预测变量做，所以结果会随预测变量的计量单位改变。**SparseSC** 不在 PyPI 上，需要 1.2 以下的 scikit-learn。

## 证据、智能体支持、发布日期和许可证

| | 怎么证明数字正确 | 智能体支持 | 首次发布 | 最近发布 | 许可证 |
| --- | --- | --- | --- | --- | --- |
| pysyncon | 用 notebook 复现已发表论文，固定在一套环境里 | — | 2023-01 | 2026-12-20 | MIT |
| scpi_pkg | 方法的作者同时维护 Python、R 和 Stata 版 | — | 2022-02 | 2026-06-02 | GPL-3.0 |
| mlsynth | 与已发表数字和参考代码对照的基准案例 | `llms.txt` | 2026-06 | 2026-06-20 | MIT |
| diff-diff | 方法审查文档，SDID 以 R `synthdid` 为对齐目标 | LLM 指南、`llms.txt` | 2026-01 | 2026-12-25 | MIT |
| StatsPAI | 测试里存有 R 和 Stata 的结果 | MCP 服务器、函数 schema、`llms.txt` | 2025-07 | 2026-12-27 | MIT |
| CausalPy | 不是移植版 | 智能体 skill | 2022-11 | 2026-07-28 | Apache-2.0 |
| augsynth-py | 会调用 R 的验证测试，自称 alpha 阶段 | — | 2026-08 | 2026-10-12 | MIT |
| causaltensor | 自己的测试和教程 | — | 2023-01 | 2026-12-19 | Apache-2.0 |
| synthdid-py | README 里与 R 对照 | — | 2026-07 | 2026-07-26 | BSD-3-Clause |
| synthdid | 自述跟随 R 代码 | — | 2023-04 | 2024-06-27 | MIT |
| azcausal | 自述跟随 R 代码 | — | 2023-08 | 2026-04-30 | Apache-2.0 |
| sdid | README 里与 R 对照 | — | 2025-12 | 2026-11-25 | MIT |

## 需要自己设的默认值

- **StatsPAI 加预测变量时**，1.66 版起不用设。1.65 及更早的版本要传 `v_search="global"`，它们的默认搜索可能停在局部最优，而且不警告。`v_method="regression"` 完全不搜索。
- **diff-diff 加预测变量时**，调大 `n_starts`，默认是 4。
- **pysyncon 加预测变量时**，试试 `optim_initial="ols"`，多换几个 `optim_method`，保留处理前误差最低的那次。
- **augsynth-py**。想清楚要不要单位截距（`fixedeff=`），并看一眼选出的 `lambda_`。这次它落在了网格边缘。
- **CausalPy**。想要经典权重，就传 `WeightedProportion()`。
- **只有一个处理单位的 SDID**。用 StatsPAI、R、diff-diff 和 synthdid-py 时，要报告随机种子。sdid 不需要。
- **不管用哪个包**，都要把处理前的 RMSPE 和效应一起报告。

## 怎么选

- **带预测变量的经典合成控制**：mlsynth，或者 StatsPAI（1.66 及以后，或加上 `v_search="global"`）。再用另一个包跑一遍，比较 RMSPE。
- **一个处理单位，想从同一个结果对象里做安慰剂、逐个剔除供体和共形检验**：diff-diff。
- **参照的论文用了 R `Synth` 或 `augsynth`，又想要简短易读的代码**：pysyncon。
- **要方法作者自己的预测区间，而且有多个处理单位**：scpi_pkg，前提是能接受 GPL 许可证。
- **贝叶斯模型**：CausalPy。
- **只做 SDID**：一个处理单位用 sdid。想和 R 的数字一致，或者需要协变量，用 synthdid-py、diff-diff 或 StatsPAI。
- **合成控制只是整套实证流程中的一步，或者习惯 Stata、R 的写法，或者由 AI 智能体来做分析**：StatsPAI。任何函数的证据都可以用 `sp.parity_status("synth")` 查。

[合成控制任务页](synthetic-control.md)用 StatsPAI 完整走了一遍分析，[合成控制指南](../../guides/synth.md)（英文）介绍其他变体。如果很多单位在不同时间受处理，看[交错 DiD 的包对比](staggered-did-python-packages.md)。[库对比页](python-econometrics-libraries.md)覆盖合成控制以外的 Python 计量库。

**系统学习。** 免费在线教材《用 AI 智能体做因果推断》[第 25 章](https://brycewang-stanford.github.io/statspai-book/zh/25-synthetic-control.html)，配有 Python、Stata 和 R 代码。

---

*2026-12-27 用上面列出的版本实跑。没有比较速度，也没有跑 Stata。各包的功能信息来自它们自己的文档，链接见[完整报告](https://github.com/brycewang-stanford/StatsPAI/blob/main/benchmarks/synth_packages/RESULTS.md)。本页的 StatsPAI 代码由 `tests/test_docs_task_pages.py` 运行。[报告错误](https://github.com/brycewang-stanford/StatsPAI/issues)。*

本页英文版见 [Synthetic control in Python: which package?](../../tasks/synthetic-control-python-packages.md)。
