# 非参数与半参数方法

> 2026-12-15 新建（第七批问题汇总）。改 `nonparametric/` 的代码前先读完本文件；新的约定直接写在这里，CLAUDE.md §11 只留索引。核密度与局部多项式的早期约定仍在 [`timeseries.md`](timeseries.md)「风险与非参数平滑第三批」。

## 1.51.1 复测批次（2026-12-15，第七批问题汇总）

### Nonparametric estimation A: kernels, densities, smoothers

- 多元核的公共核心在 `nonparametric/_np_kernels.py`、`_np_mixed.py`、`_np_locfit.py`、`_np_search.py`、`_np_inference.py`，不要另写一套核或带宽搜索。
- `kernel="epan"` 是方差为 1 的 Epanechnikov（Stata 默认、np 的 `epanechnikov`）；`"epanechnikov"` 的支撑是 [-1, 1]。
- 有序变量的距离是数值之差，不是位次之差（与 np 一致）；标签才用位次。
- np 的 LS-CV 对 li-racine / wang-van-ryzin 在全部整数上求和；racine-li-yan 按观测归一化。np 对 racineliyan 报告的准则值与它报告的带宽对不上，不要去凑。
- np 的 `npcdensbw(cv.ls)` 在平方项里保留第 i 个观测，我们按发表的公式去掉；`ConditionalCriterion(square_loo=False)` 复现 np。
- `npregress` 的平均效应用 HC0 型影响函数，单点用 HC3 型。换成同一种会差 10% 到 75%（模拟）。
- 带宽搜索的 `ftol` 不要放宽。某个带宽趋于无穷时准则下降很慢，1e-8 会停在平台上（2026-12-14 实测变差）。
- R `smooth.spline` 的惩罚用 0.333 代替 1/3；`convention="r"` 复现，默认用精确值。权重会缩放到和为 n，所以 `lam` 随之变化。
- R `loess` 在 span > 1 时带宽乘 sqrt(span)，帮助页写的是 span^(1/p)。
- `dpik` 默认 `truncate=TRUE` 会丢掉最大的观测；`dpill` 的先导核在 4 个带宽处截断。两者都会让带宽和我们的不同。
- Stata 18.0 的 `makespline bspline, uniformknots` 自己报错，没有参考值。

### Nonparametric estimation B: tests, semiparametrics, shape constraints

- 检验的公共部分在 `_np_semi_common.py`，核与带宽用 P17 的 `_np_*`，不要另写。
- `npspec_test` 的 Li-Wang 统计量除以 n(n-1)，np 除以 n^2，差因子 (n-1)/n；p 值一律用自助法，正态近似在 5% 水平只拒绝 1%。
- `npsig_test` 默认 `pivot=True`。`pivot=False` 才等于 np 的 `In`，但真零假设下拒绝 22%，不要改成默认。
- `npadditive`、`smooth_coef` 的标准误用留一残差，普通残差会低估。
- `single_index` 的方差等于 np `npindex`；Stata `sls` 报告 Hessian 方差，是另一个量。小样本覆盖偏低已试过 HC3 与自助法，无改善。
- `npshape` 的检验在约束边界（常数函数）上拒绝 19%，是零假设复合造成的，已写入文档。
- `nppanel(method="fe")` 直接解线性方程组，不迭代；书作者的 `npfe` 停得早、`wang` 结果不合理，不要去凑。
- **单位（2026-12-20）**：scipy 的 L-BFGS-B（`ftol` 在 |f| < 1 时是绝对量，`gtol` 总是）和 Nelder-Mead（`fatol`）都按绝对量停。`_np_search.search_bandwidths` 在缩放后的带宽与准则上搜索，新准则要传 `size=`（准则的量级，如 `y` 的方差）。对数型准则（`aicc`、`cv_ml`）只平移，不用传。
- `lpoly(bandwidth="rot")` 与 `semipar(bandwidth="stata")` 随 `x` 单位的 4/5 次方变，Stata 18 的 `lpoly` 也是，不改。
- **带宽搜索用梯度收尾（2026-12-26，⚠️，`_np_search._newton_finish`）**：最优点附近准则的变化小于舍入误差，带宽却还能在第六位动，L-BFGS-B 停在哪里随 scipy 版本变（3.7e-6）。收尾对梯度走牛顿步，放在「带宽取无穷」的判断**之后**，因为一个带宽趋于无穷会带动其他带宽。只用于无界支撑的核。

## 选项对照（2026-12-27，`test_opt27_np_R_parity.py`、`test_opt27_post_R_parity.py`）

- **均匀核没有斜率**：估计曲线是阶梯函数，`npshape(kernel="uniform")` 带形状约束时约束只落在台阶内部，返回的曲线并不单调（最多回落 0.09）；`single_index(kernel="uniform")` 的方差要用连接函数的斜率。两者现在都拒绝，不要改回去；只给 `lower=` / `upper=` 时均匀核照常可用。
- **有界支撑核的单指数搜索**：带宽小到某个观测没有邻居时准则无穷大，旧代码在那里返回梯度为零的「墙」，L-BFGS 的一步跨进去就当作收敛，起点作废（一份 90 行的普通样本给出系数 (-60915, 40903)）。现在：起始带宽按核的标准差缩放；跨进墙的起点退回原处；多一个起点，来自高斯核的解。三角核与 Epanechnikov 核的准则另有折点（每对观测进入支撑处斜率跳一下），`_past_the_kinks` 对每个起点都走到底，单纯形大小交替取 0.02 和 0.2；斜率连续的核（biweight 等）只对最优的一个收尾。np 也停在折点上，准则比到 1e-8，参数 1e-4；连接函数的斜率在折点处跳，参数动 1e-11 方差就能变 1%，所以方差在 np 自己的点上比（1e-9）。
- `npspec_test(cluster=)` 丢掉没有聚类标签的行；null 是拟合好的模型时直接报错，因为残差的行已经定了。
- `npregbw` 停得早，生成脚本从它自己的结果反复重启直到不动；混合数据局部线性那一例它停在高 1.5% 的局部极小值，那里只在 np 的带宽上比统计量。
- np 把无序变量的核归一化到和为 1，`In` 因此差一个常数倍，`Jn` 不变。
- `isotone::gpava(ties = "secondary")` 带权重时达不到自己准则的最小值；参考值取它对加权单元均值的结果，quadprog 印证。
- **没有邻居的观测（2026-12-28）**：`npindex` 对带宽内没有邻居的行预测 0，所以它的最优点可以靠孤立一条接近 0 的观测得到更小的带宽，而且给 `y` 加一个常数答案就变。我们要求每一行都有邻居。`opt27_index_gap.csv` 上 np 用 `s` 得到带宽 0.231，用 `s + 10` 得到 0.572，后者与我们一致（准则 1e-8）。
- 搜索的起点数是有限的：`npregress` 约 120 次里有 2 次（不到 0.4%）停在较高的局部极小值，这时加大 `nstart=`。
- **Klein-Spady 的全局搜索（2026-12-29，⚠️，`nonparametric/_index_screen.py`）**：高斯核的 `single_index(method="klein-spady")` 先在半球面上均匀取方向（2 / 3 / 更多个回归元各 256 / 1024 / 2048 个），每个方向算 14 档带宽的分箱似然（FFT，O(n)），再按带宽档各留 12 个做随机细化，最后在 `c = (1, θ)/h` 坐标里做精确的局部搜索。**按带宽档分别保留候选不能省**，否则小带宽处的窄谷会被挤掉。旧搜索（4 个起点）在 30 份模拟样本里有 12 份停在较高的极小值，现在 30 份都到已知最低点；R `npindexbw` 自己的搜索没有一份更低。2–3 个回归元 77 份里没有漏；4 个以上回归元且 n ≤ 400 时仍可能漏（对 300–600 个随机起点 14 份里 1 份，对大得多的搜索 20 份里 8 份），加大 `n_starts=`（大的那次包含小的那次的全部候选，所以不会更差）。**旧搜索的起点必须留在候选里各自精搜**：否则 4 个以上回归元时偶尔会停在比 1.67 还高的地方。**最低点不等于更好的估计**：n = 100 / 300 时它常是跟着噪声走的小带宽，与真方向的夹角 RMS 是 18 / 19 度，旧搜索停下的点是 14 / 8 度；n ≥ 1000 时两者相同。**95% 区间的覆盖率随之崩掉**（n = 150 / 3 个回归元 52%，n = 200 / 4 个 16%），判据是带宽与经验法则 `1.06 s n^(-1/5)` 之比：低于 0.5 的拟合覆盖 24%，其余 89%，所以低于 0.5 时告警并给出可直接传的 `bandwidth=`（照做后覆盖率 86% 到 95%，角度误差从约 21 度降到 14 度）。**厚尾回归元**：离所有其他行都超过 37 个带宽的行，高斯核下溢；似然本身仍有定义（比值），按最近的一行归一计算，不能当成无穷大，更不能把内部失败值 1000 当最优值返回。**带宽趋于 0 的平坦极大值**：信号强或回归元多、样本小的时候，每一行都可能与最近的一行结果相同，似然在带宽 0 处达到 1，连接函数处处无斜率，系数不识别；`_search` 跳过它，取有斜率的最好极大值并告警，全都没有斜率时标准误给 NaN。np 自己的搜索在厚尾样本上停得更高（0.450 对 0.433，0.371 对 0.309）。`start=` 配 `n_starts=1` 只从给定点搜一次。紧支撑核与 Ichimura 的搜索没有改。
- `npsig_test(bandwidth_null=)` 只属于 `"lavergne-vuong"`，`npadditive(bandwidth_first=)` 只属于 `"integration"` 和 `"two-step"`，其他方法下以前悄悄忽略，现在拒绝。
