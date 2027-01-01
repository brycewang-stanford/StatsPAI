# 跨领域约定

> 从 CLAUDE.md §11 原样迁来（2026-10-30）。CLAUDE.md 只留硬约束和指向本文件的链接；新增回归入口、`predict(newdata)`、staggered 估计器、采样器或排序类统计量之前先读完本文件。新的细则直接写在这里。

跨领域的通用约定留在这里：

- **2026-10 月度审查留下的约定**（第三轮选项扫描 + 对本月约 210 个新函数的边界探测；清单与未决项在 CHANGELOG 该节）：
  - **权重的读法**：`weights_as=`（`core/_agent_summary.resolve_weights_as`）加在 13 个回归入口上。`'sampling'` 只在用户没另选方差时换成稳健方差，与手动指定逐位一致；每个入口只接受自己原生的那一种基于模型的读法。新增回归入口接受 `weights=` 时接上它，不要另起参数名。
  - **预测时没见过的因子水平必须拒绝**：检查在 `core/results.py::_prediction_design`（`postestimation/_design.reject_unseen_levels`），它读 `data_info['factor_levels']`。参照水平没有哑变量，所以只能靠拟合时记录（`fitted_factor_levels`）。已接 regress / logit / probit / glm / poisson / nbreg；**新增支持 `predict(newdata)` 的公式型估计器要在拟合时写这一项**，否则拼错的水平静默得到参照水平的预测。
  - **整数时间有间隔**：`sun_abraham` / `stacked_did` 的参照期是相对时间 −1，间隔面板上它不存在；两者经 `calendar_time_aware(numeric_gaps=True)` 按观测期的秩编号。新增以"相对时间 −1"为参照的估计器照此办理，并加"间隔编码等于连续编码"的测试。
  - **默认先验是否够 vague 的事后检查只有一份**：`mcmc/_core.note_default_prior`，所有带固定默认先验的采样器都要调用（1.39 时只有 `bayes_regress` 调了，IV 系数被压到真值的六分之一而无告警）。告警不得消耗随机数。
  - **并列**：凡是"按得分排序后取前若干"或"取 k 近邻"的统计量，并列的单位必须一起进入（`cate_gain_curve`、`factor_importance`），否则结果随行序变。`sp.match(ties='all')` 的**标准误**（2026-10-15 起）同臂邻居也全取并列者，即 Stata `psmatch2 , ai(1) ties`：Lalonde 1178.209472851439、NSW 640.4053566440037，任意行序都逐位一致（`test_psm_ties_se_parity.py`；Stata 要 `set type double`，默认 float 存条件方差时差 1e-8）。`ties='first'` 仍是不带 `ties` 的 psmatch2（随行序变，Stata 本身也如此）。此前记的 1186.871 是 J/(J+1) 换成 K/(K+1) 的错误候选。
  - **`.loc[y_df.index]` 是 bug**：索引标签重复时（`pd.concat` 不带 `ignore_index`）按标签取行会把行数翻倍。按位置取行；这一轮在 gam / gee / threshold / series / xthtaylor / abnormal_returns / dlm / mcmc 各入口都修过一遍。
  - **`sp.ljungbox(lags ≤ model_df)` 的 p 值缺失是约定**（R `Box.test(fitdf=)`、statsmodels 相同），只告警、不拒绝。
  - **探测代理的简报里要写明**：zsh 下未加引号的 `$(grep -rl ...)` 会作为**一个**参数传给 pytest，跑 0 条测试而不报错；用 `files=("${(@f)$(...)}")`，并核对报告里的测试条数。

- **输入卫生（2026-11-05，rOpenSci 统计软件标准审计的第一组缺口）**：
  - **`inf` 一律拒绝，NaN 照各估计器的缺失规则**。共享入口是 `_input_validation.require_finite`（`DataInsufficient`，诊断里有 `infinite_by_column`，提示文本是 `INFINITE_VALUES_HINT`）。已接入的层：`core/utils.create_design_matrices`（所有走它的公式估计器，按设计矩阵列名报，`np.log(0)` 这类派生的 `inf` 也拦）、`did/_core.drop_unusable_rows`（DiD 家族；队列列不在检查范围内，`g = inf` 仍是从未处理）、`rdrobust` 的 `_parse_data`、DML 基类 `_validate`、`fixest/_input_checks.check_fixest_input`、`clean_frame`、合成控制的结果面板。**不要**把 `inf` 当缺失值悄悄删掉，也不要放进求解器。新估计器读列时调用 `require_finite`。
  - **`sp.feols` / `fepois` / `feglm` 在分发到任何后端之前先查输入**（`fixest/_input_checks.py`）：零行、没有完整行、`inf`、无固定效应的裸列公式 `nobs <= k`，报文与 `sp.regress` 相同；pyfixest 的 `ZeroDivisionError` / `LinAlgError` / "All variables are collinear" 由 `translate_backend_failure` 转成带入口名的类型化异常。
  - **存储类型**：公式读作数值的 object 列若全是数（`Decimal`、Python int）按 float64 读并告警，`C(col)` 保持因子（`core/_formula_dtypes.coerce_formula_value_columns`，`create_design_matrices` 与 fixest 包装共用）；int64 超过 2**53 的列告警并给出 float64 后剩几个不同值。
  - **有序结果变量**：顺序未声明的文本标签（字符串 / object 列、无序 `Categorical` 的文本类别）一律拒绝，入口是 `regression/multinomial.require_ordered_outcome`（ologit / oprobit / gologit / meologit / `bayes_regress` 的有序模型共用）。`mlogit` 的基准类别按 `Categorical` 声明的顺序取首个水平。
  - **`missing=` 与共享入口检查（2026-11-06，审计缺口 4 / 16）**：25 个核心估计器（`regress` … `aipw`，清单见 `docs/guides/missing_values.md`）都挂 `_input_validation.checks_input` 装饰器，签名里写 `missing: MissingPolicy = "drop"`（`_input_validation.MissingPolicy`），函数体不看它。装饰器在拟合前依次拒绝：零行、被用到的列全缺、文本结果变量、`inf`、单一聚类、`missing="raise"` 下的缺失值（`DataInsufficient`，诊断 `missing_by_column`）。用到的列从调用参数里读（列名、列名列表、公式记号、`cluster=` / `vce="cluster v"` / `vcov={"CRV1": v}`）；带字符串默认值或 `Literal` 注解的参数、`_OPTION_PARAMS` 里的名字是选项，不扫。缺失有含义的列用 `nan_ok=` / `inf_ok=` 豁免（staggered 的 cohort 列，`heckman` 的结果变量）。装饰器放在 `accepts_aliases` / `accepts_vce` 之下、`markout_clusters` / `_expands_categorical` / `_calendar_time_aware` 之上。2026-11-07 起（RE2.2）`missing=` 也收按角色的字典 `{"response": ..., "predictors": ...}`：`response` 是装饰器 `outcome=` 参数指的列（公式左边），其余用到的列（含权重、聚类、单位与时间列、权重数组）都是 `predictors`，字典里没写的角色按 `"drop"`；拒绝时诊断多 `missing_by_role` / `missing_roles`，拟合后在 `result.diagnostics["missing_by_role"]` 记下按 `"drop"` 处理的角色有哪些缺失。字符串形式不变、什么都不记。registry 对所有被装饰的函数（`__statspai_checks_input__`）统一换成 `_MISSING_PARAM` 一张卡，schema 导出为字符串或按角色的字典（`_enum_or_role_mapping`）。新核心估计器照此接入，并把它加进 `tests/test_edge_case_contract.py` 的 `SPECS`。DiD 家族的完全共线协变量走 `did._core.independent_covariates`（省略后者并告警）。
  - **导出文件名**：写文件的 `to_excel` / `to_word` / `to_docx` / `to_latex` 都套 `_export_path.checks_export_path`：无后缀补上，后缀是别的格式就拒绝，缓冲区和 `None` 原样通过。新的导出方法也要套上它。

## 聚类自助法：每次抽到的聚类都是新聚类（2026-12-09）

重抽聚类之后如果还要在这次抽样里算聚类稳健标准误（studentised bootstrap），或者按单位做组内变换，被抽中 k 次的聚类必须是 k 个聚类，给每份拷贝一个新 id。沿用原标签会把拷贝并成一个聚类，t* 分布过窄。`sp.romano_wolf(cluster=)` 和 `sp.rdrobust(cluster=, bootstrap="rbc")` 曾因此出错（FWER 0.11、覆盖率 0.913）。`did/_core.py` 的 `cluster_bootstrap_draw`、`inference/bootstrap.py` 的 `idcluster=` 是正确写法。新写聚类自助法时照它们做，并用手写的重标号自助法对拍（`tests/test_cluster_bootstrap_relabel.py`）。

## scikit-learn 的 logistic 一律走 `core/_sklearn_compat.py`（2026-12-13）

scikit-learn 1.10 删掉了 `LogisticRegression(penalty=)`（1.8 起弃用），改用 `C` 与 `l1_ratio`。库内和测试都用 `logistic_regression`（要交叉验证选惩罚时用 `core/_logit_cv.py::DevianceLogitCV`），不要直接写 `penalty=`。`liblinear` 在 1.12 删除，而且它惩罚截距。包内已不再使用它（DML 从 1.67.0 起，HAL 从 1.67.0 之后），L1 logit 一律用不惩罚截距的精确解（`tmle/_l1_fits.py::l1_logit`、`core/_logit_cv.py`）。新数据对照拟合时的水平用 `core/_levels.py::level_codes`，不要用 `pd.Categorical(values, categories=levels)`（pandas 3.1 起对未见过的水平弃用）。

## 种子要跨平台复现，凸问题要解到最优（2026-12-20，随 1.61.0）

- **多元正态抽样用 `core/_mvn.py`，不要直接写 `rng.multivariate_normal`。** NumPy 默认走 SVD，奇异向量的符号由 BLAS 决定，同一个种子在 macOS 和 Linux 上给出两组抽样。`_mvn` 用对角非负的下三角 Cholesky 因子，它是唯一的；奇异矩阵里没有方差的方向给零列。以前为此写过「只在 macOS 上比对」的测试跳过，现在没有理由再写。例外是 `did/functional_form.py`（见下）和 `mcmc/` 里链的起点，后者写明 `method="svd"`，只影响起点，不影响目标分布。
- **加惩罚的似然要解到最优，不要停在 scikit-learn 的默认容差。** `sp.lasso_select`、`sp.hal_tmle`、`sp.focal_cate`、`sp.pate` 以前与 `glmnet` 的差距都来自求解器提前停止。L1 问题用 `tmle/_l1_fits.py` 的精确解法（先找支撑集，再解支撑集上的一阶条件，并校验其余列的 KKT 条件），盲点参数用 `dtr/_stacked.solve_blip`。新的 lasso 入口先看这两处。
- 和 R 对不上时，先把两边的目标函数值算出来。目标值更低的一边才是对的，差距才有资格叫「约定差异」。
- `sp.honest_did` 的 C-LF 临界值用 10,000 次抽样。函数形式检验（`did/functional_form.py`）仍是原来的抽样，因为它的 p 值在 JSS 冻结产物里。

## 参数要么起作用，要么报错（2026-12-25，未发布）

三类静默失效一次查完，各有一条契约测试：

- **置信水平。** `alpha=` / `level=` 必须传到区间，标签必须写实际水平。临界值用 `core/_critical.py` 的 `normal_crit(alpha)`，不要写 1.96；标签用 `level_label(alpha)`，不要写死 "95% CI"。只有参考实现自己用 1.96 时才保留 1.96，就地注明。每晚由 `tests/test_level_contract.py` 检查，单个函数用 `python -m tests._level_scan <名字>` 查。检查的内容是三个水平（90%、95%、99%）的界限都等于同一个中心加正态或 t 分位数乘同一个标准误（常用变换尺度也算），或者是分位数区间；别的区间要在 `tests/_level_exceptions.py` 写明是什么，并在 `tests/test_level_identities.py` 或对 R / Stata 的测试里验证定义。例子里没有区间的函数，在 `tests/_level_calls.py` 补一个调用。标签不能取整：97.5% 写成 97% 或 98% 会被测试拦下。结果类要记住自己的水平（字段 `alpha`、`level`，或 `_result_tidy.with_level(结果, alpha)`），否则 `tidy(conf_level=)` 会把别的水平的界限当成 95%。拟合之后换水平时，不是「估计值加减临界值乘标准误」的区间只能给警告（`warn_wald_instead`）或拒绝（`check_stored_level`），不能悄悄返回原来的界限。
- **选项取值。** 只有两个分支的字符串选项最容易出事：`if x == "logit": ... else: ...` 会把 `"Logit"` 算成 probit。入口用 `_input_validation.py::require_choice(value, choices, argument=, function=)`。原来接受大写的，先 `.lower()` 再查，别把旧写法挡住。`tests/test_unknown_choice_contract.py` 检查。
- **没读的参数。** 函数体里从未用到的参数由 `tests/test_unread_arguments.py` 用语法树找出来。为兼容保留的，说明里写明「不使用」，并登记在那个文件里。

## 结果不能随数据框的摆法变（2026-12-23，随 1.62.0）

索引标签、重复的标签、没用到的列、列序、行序都不含信息，也不能改动用户传进来的表。`tests/test_frame_contract.py` 每晚把每个函数卡片上的例子换一种摆法重跑，再挖三个空值重跑。单个函数用 `python -m tests._frame_scan <名字>` 查。写估计器时：

- **按行号选行，不按标签选行。** `data.index.isin(...)`、`data.loc[X.index]`、`a.index.intersection(b.index)`、`reindex(data.index)` 遇到 `pd.concat` 之后的重复标签，不是报错就是静默选错行。最简单的写法是开头 `data.reset_index(drop=True)`，返回逐行结果时再用 `.set_axis(原标签)` 放回去。
- **拟合之后再读数据的函数用 `core/_fit_rows.py::fit_rows`。** 只比长度不够：用户在两次调用之间 `sort_values`，长度不变，每个残差却配上了别人的聚类。`fit_rows` 用拟合时存下的结果变量核对，能按标签放回就放回，放不回就拒绝。
- **`dropna()` 要带 `subset=`**，否则没用到的列里有空值也会删行。
- **缺失值分两种处理。** 横截面里删行，用 `did/_core.py::drop_unusable_rows`，它会提示删了几行、哪一列缺。同一个人的各期、同一次选择的各个备选项、合成控制的单位乘时期表，删一行就改变了问题，用 `_input_validation.py` 的 `require_complete` / `require_complete_panel` 拒绝，它会写明列名和个数。
- **不要用 `nansum` / `nanmean` 汇总效应。** 权重不会跟着重新归一，缺的那格等于按 0 计入。`ddd_heterogeneous` 就这样把 4.06 报成 1.38。
- 例外写在 `test_frame_contract.py::EXEMPT`，例如时间序列按行序读、把整张表当变量用、`psmatch2` 按标签打破并列。

## 观测权重只有一条规则（2026-12-28，1.68.0）

权重缺失的行退出样本并警告；权重为零的行也退出，结果（`N` 和自由度在内）与删掉这些行完全一样，并警告；负权重、无穷权重、没有一个正权重时拒绝。Stata 除 `svy` 外的加权命令和 R `lm` / `glm` / `fixest` 都是这样。`tests/test_weights_contract.py` 对每个带权重的函数逐一检查，单个函数用 `python -m tests._weights_scan <名字>` 查。

- **写法。** 不挂 `checks_input` 的函数在 `def` 正上方加 `@weight_rule("函数名")`（`_input_validation.py`）。`weights=` 写权重参数名，`rows=` 写其他逐行参数，`bad="refuse"` 表示函数自己不查负值和无穷。函数把所有列拼成一张表再统一删缺失时，用 `without_zero_weights`。按索引标签和数据对齐的参数（`bartik` 的 `shares`）写进 `by_label=`，不写 `rows=`，后者按位置删。
- **面板按单位删。** 长差分里一行同时是别人的基期，删一行会悄悄改变样本。`unit="<单位参数名>"` 只删整个权重都不为正的单位，个别行缺权重只警告。
- **逐行返回结果的函数不删行。** `demean`、`orthog`、`rake` 等返回值和输入一样长：零权重行留着，不进任何求和。
- **参考软件另有数法的照参考软件。** R `rdrobust`、`density`、`loess`、`grf` 和 `survey` 都把零权重行算进带宽、跨度、抽样或自由度；`interflex` 用全部行定切点，`didFF` 用全部单位定分箱，`tmle` / `ltmle` 把这些行算进 `sd(IC) / sqrt(n)` 的 `n`，`DasGuptR` 保留零人口单元格的比率。**给函数加规则之前，先把带零权重行的同一份数据喂给参考软件**，看它的数是「删掉这些行」还是「没删」，两边都跑一遍再决定。这些函数写在契约测试的 `EXCEPTIONS` 里，每条有理由；例外不再成立时测试也会失败。
- **新函数必须登记。** 任何名字里带 weight / wts 的参数，要么在 `tests/_weights_calls.py` 的 `CALLS` 里有一次调用，要么在 `NOT_ROW_WEIGHTS` 里写明它是什么。

## offset / exposure 缺失：删行并警告（2026-12-29，1.68.0）

`offset=` 或 `exposure=` 缺失的行退出样本并给一条 `AssumptionWarning`，与 Stata 的 `marksample` 和 R 的 model frame 相同。exposure 为零或负、offset 无穷时拒绝，Stata 也报错（r(459)）。

- **写法。** 不挂 `checks_input` 的函数加 `@offset_rule("函数名")`，放在 `records_provenance` 外层，否则通用的删行提示会再说一遍。函数自己已经删行的写 `drop=False`，只补警告。一个 offset 一个值的数组参数也认，其他逐行参数写进 `rows=`。
- **时间序列不删。** `sp.glarma`、`sp.bayes_changepoint` 遇到缺失照旧拒绝，删行会把间隔接上。
- 测试在 `tests/test_missing_offset.py` 和 `tests/reference_parity/test_missing_offset_stata_parity.py`。

## 结果不能随数据的单位变（2026-12-21，随 1.62.0）

结果变量或协变量乘以一个常数，估计值只能按同一常数缩放。`tests/test_units_contract.py` 每晚把每个函数卡片上的例子乘以 2^10 和 2^-10 重跑一遍。单个函数用 `python -m tests._units_scan <名字>` 查。写估计器时：

- **迭代搜索不要在原始单位上设初值、步长、界或停止容差。** 用 `core/_units.py` 的 `column_scales` / `unit_scale` 除以 2 的幂，再用 `unscale_matrix` 精确换回。2 的幂只改指数，不产生舍入。尺度为 1 的列不要复制或相除，内存布局一变，结果会动 1e-9。
- **退化、共线、方差为零的判断用相对阈值**，和该列自己的大小比，不和 `1e-10`、`1e-12` 比。不要往方差上加固定的小数。
- **默认惩罚不能是一个固定的数。** 岭和 lasso 的默认值要乘以数据的方差，或者先标准化。用户传进来的惩罚按字面用。
- **内置的最小二乘学习器用 `core/_unit_learners.py::ols_learner()`，不要直接写 `LinearRegression()`（2026-12-29）。** scikit-learn 1.9 起把 `tol=1e-6` 当作 `lstsq` 的奇异值截断，两列量纲差一百万倍时会不声不响丢掉小的那一列。用户自己传进来的学习器照原样用。
- **协变量均值远大于标准差时，先用 `core/_projection.py::recentre(X, far=...)` 居中再拟合，最后用返回的矩阵换回常数项。** 最小二乘用默认的 1000 倍；带数值导数的似然用 1 到 10 倍（`glarma`、`slogit`、ERM 族）。写进这一步之前，`glarma` 的标准误在 1 万倍处悄悄错 20%。其余似然模型由 `inverse_information` 在有效数字将尽时警告。
- **自带的学习器走 `core/_unit_learners.py`**：带惩罚的、神经网络、近邻用 `standardized(est)`，树用 `tree_units(est)`（scikit-learn 把小于 1e-7 的差看成相等，节点不纯度低于 2.2e-16 就停），不带惩罚的倾向得分用 `logit_learner()`。用户传的学习器原样拟合。`standardized` 剔除不变的列（2026-12-22）：scikit-learn 1.8 之前的 `RidgeCV` 遇到全零列会给出另一个解，tmle 的筛选器要读 `standardized_coef_`（按输入列展开），不要读内层 `estimator_.coef_`。
- **SEM 缩放参数，不缩放数据**，否则跨方程的相等约束会被破坏。
- **采样器的步长和默认先验也有单位**，步长按后验标准差的粗估来定。
- 结果乘以 100（不是 2 的幂）时，带树的估计器仍会动一点。那是舍入在同样好的两个分割之间做选择，scikit-learn 本来如此，没有改。
- **原点也是单位（2026-12-29）。** 均值远大于标准差的控制变量（Unix 时间戳，均值 1.7e9）和常数项放在一起时，`X'X` 会丢掉全部有效位，`np.linalg.inv` 不报错，只给出错的数。凡是自己写正规方程的地方，先用 `core/_projection.py::recentre(X)`：它返回 `(X·T, T)`，拟合后用 `b = T c`、`V = T V T'` 换回。只检验某个斜率时用 `recentre_unless`。均值不到标准差 1000 倍的设计原样返回，结果逐位不变。「系数是不是这个设计的最小二乘解」用 `is_least_squares_fit` 判断，它比拟合值，不比系数。Stata 的 `regress` 保留这一列，`poisson` / `logit` / `qreg` 等丢掉并提示，我们各自照做。
- **吸收固定效应之前也要看原点（2027-01-01，⚠️）。** 迭代投影在 `tol * max|x|` 处停止，时间戳（均值 1.7e9，标准差 5）的 `1e-8 * max|x|` 是 17 秒，比变量自己的波动还大。`sp.hdfe_ols` 因此错到 49% 且不警告，`sp.panel(method="fe")` 拒绝或给错数。凡是自己做组内变换的地方，先用 `core/_projection.py::origin_shift(X)`：均值不到标准差 1000 倍时返回 `None`，结果逐位不变；否则返回每列该减的数。固定效应会吸收这个平移，斜率和残差不用换回，但**常数项、个体效应、拟合值要换回**（`panel_reg.py::_fit_linearmodels` 与 `_note_fe_constant`）。变化斜率 `g[x]` 的 `x` 也要平移，前提是同一组或更细一组的截距同时被吸收（`hdfe.py::_level_effects_absorbed`），`g[[x]]` 单独出现时不能平移，那是另一个模型。证据 `tests/reference_parity/test_fixed_effects_far_regressor_parity.py`。参考软件自己也会错：fixest 0.14.0 的 `unit[stamp]` 和 Stata 18 的 `xtreg, fe vce(cluster)` 在原始时间戳上丢精度，把时间戳减去 1.7e9 后都与我们一致。**有常数项或做差分的面板方法**（`re` / `be` / `pooled` / `fd` / `mle` / `mundlak` / `chamberlain`）在分派入口统一平移，再用 `panel_reg.py::_restore_origin` 换回常数项、协方差、各期截距和 `fd` 的拟合值；新增方法要加进 `_ORIGIN_METHODS`。结果对象自带的检验（`panel_diagnostics.py`）用 `_near_origin`。动态面板 GMM 只平移严格外生变量和标准工具变量，而且水平方程里要有常数项；`predetermined` / `endogenous` 变量的滞后水平本身是工具变量，改原点就是改模型，所以只警告。证据 `tests/reference_parity/test_panel_far_regressor_parity.py`：Stata 18 的 `xtreg, re` / `mle` 和 plm 在原始时间戳上把它当共线丢掉，`regress, vce(cluster)` 的标准误大 10 倍，`xtabond2` 给出 2e-10，所以参考值都用减去 1.7e9 的时间戳。
- **不要直接用 `np.linalg.lstsq` / `pinv` / `matrix_rank` 的默认容差（2026-12-29）。** 它们拿最小奇异值和最大奇异值比，设计里有一列上亿时，常数项会被当成共线列悄悄丢掉。改用 `core/_linalg.py` 的同名函数：numpy 判对的情况逐位返回 numpy 的结果，只有单位误导了它才换算后重算。自己写了容差的调用不用改。
- **自己写似然或 Newton 搜索时用 `core/_reframe.py::reframe(X, intercept=...)`。** 它把尺度或原点极端的列换成普通大小，拟合后用 `.coef()` / `.vcov()` 换回；普通数据原样返回。标准误不要加下限，算出负方差就返回 NaN 并告警。
- **offset 的水平也是原点（2026-12-29，⚠️）。** 牛顿或 IRLS 从零出发时，均值 18 以上的 offset 就能把搜索带到很远的地方，泊松还不报警。`year = 0.02` 这样的约束会变成均值 40 的 offset，所以日历年就能碰到。写法有两种：初值取 `eta = link(mu)`，不加 offset（R `glm.fit`）；或者把 offset 的均值拿出来，拟合后从常数项里减掉。带约束的拟合一律用 `centred(X, far=0.0)`，约束改写到居中后的列上（`_glm_extras.restrict`、`cnsreg`）。多方程系统用 `regression/sur.py::_centre_system` 和 `_uncentre`（`sureg`、`three_sls`、`gmm_system`、`panel_system`），受约束的 VAR / VEC 在 `fit_constrained` 里做：跨方程的相等约束会把日历年和各方程的常数项混在一起，不居中时均值 3,000 个标准差就差千分之一。`gmm_system` 的权重矩阵按用户给的工具变量报告，`first_step="identity"` 也指原来的工具变量。测试在 `tests/test_far_regressor_covariance.py` 和 `tests/reference_parity/test_far_offset_Stata_parity.py`。
- 例外要在 `test_units_contract.py::EXEMPT` 里写明理由，例如例子里写死了带宽、断点、`M`、先验，或数字本身是对数似然。

## 约束的协方差奇异时，联合检验只检验秩那么多条（2026-12-29，⚠️）

聚类数少于约束数时 `R V R'` 奇异。照样求逆会给出 -2e16 或 9e18 这样的统计量，用广义逆再配满自由度也不是检验。**手写联合检验不要自己 `solve` 或 `pinv`，用 `core/_joint_wald.py`**。参考软件有三种做法，按各自的参考挑一个：

- **剔除（`wald_or_drop`）**。Stata 的 `test`，以及 `ivregress`、`xtivreg`、`xthtaylor`、`stcox`、`ivprobit`、`cnsreg`、`estat granger`、`did_imputation`、`xtoverid` 用的都是它：每次留下剩余方差最大的约束，其余剔除并警告，自由度按留下的条数。没有参考实现的检验（收割 DiD、多臂 TMLE、GATE）也用这条。
- **不报（`wald_or_nan`）**。`regress`、`xtreg`、`slogit`、`hetregress`、`mestreg` 的表头是空的；`ivreg2` 的第一阶段 F、AR、SW、J 和 C 统计量也是空的。`ivreg2` 的 LM 形式（rk LM、冗余检验）照报，单向聚类下数值恰好等于聚类数，自由度不减。
- **`ivreg2` 的 rk Wald F 不是空的**。一个内生变量时，它把工具变量（剔除外生变量之后）缩放到同样长度，在矩条件 `Z'D` 上按剩余方差从大到小留下秩那么多条，再除以全部工具变量的个数。结果与工具变量的顺序和单位无关，`sp.iv.kleibergen_paap_rk` 用 `moment_wald` 逐位复现并警告（不能拿去和弱工具变量的临界值比）。双向聚类的协方差不定时，rk Wald 和 rk LM 都要走这条路，换成系数形式会差到 6%。两个及以上内生变量时 `ivreg2` 的值随工具变量顺序变（同一数据 14.8、14.1、29.1），我们报缺失。
- **有效 GMM 权重（`efficient_weight`）**。Stata 的 `gmm` 和 `ivpoisson gmm` 只给秩那么多条矩条件加权，过度识别的自由度按留下的矩条件算，点估计也随之变化。`ivregress gmm` 直接拒绝，`sp.ivreg(method='gmm')` 照它。逐步更新权重的方法（`iterative`、`cue`、`igmm`）拒绝，因为每一步留下的矩条件可能不同，Stata 自己也不收敛。

需要逆矩阵本身的方法（最小距离 `emd`、HTZ、预趋势功效与等价检验）在奇异时拒绝。`sp.xtevent_smpath` 照 Stata 的 `xteventplot` 用广义逆配满自由度，并警告。方差相等时留下排在前面的一条（`x1 + x2 = 1` 会让两个方差相等，不能由舍入决定）。阈值是约束自身方差的 5e-12：真实聚类方差里的舍入噪声最大 1e-12，日历年份三次项最小 2e-11，两边都量过。满秩时就是一次 `np.linalg.solve`，数字不变。Stata 自己的阈值是 1e-9，它拟合时已先删掉年份的高次项；两者之间的情形我们保留、Stata 剔除（例如 `ivprobit` 以聚类的虚拟变量作外生变量）。对照在 `tests/reference_parity/test_singular_joint_tests_Stata_parity.py` 和 `test_few_cluster_joint_test_Stata_parity.py`，规则本身在 `tests/test_singular_joint_tests.py`。

**方差等于零时，浮点数给的是 1e-30，不是 0**。聚类自己的虚拟变量（法官工具变量、只有一个聚类的队列的事件时间）就是这样，照用会得到 1e30 的 F 和满自由度。`core/_joint_wald.py` 拿方差和约束自身的大小比（`size=`，默认是系数的绝对值；约束是几个大数之差时传 `|R||b| + |r|`），低于其平方的 1e-19 就当作零。Stata 用同一个数，但用的是绝对值，会随单位变。矩条件没有估计值可比，`efficient_weight` 和 `is_singular` 传每条矩的均方根。各期事件效应单位相同，DiD 的检验再传 `same_unit=True`，把舍入和最大的方差比，因为协方差里的误差跟着最大的元素走。估计值和标准误同时是舍入误差的情形（效应恰好为零）从这两个数看不出来，没有处理。对照在 `tests/reference_parity/test_zero_variance_tests_Stata_parity.py`。

`sp.callaway_santanna` 的预检验是例外：同一基期的各个 ATT(g,t) 本来就线性相关，那里用谱广义逆，自由度等于秩。
