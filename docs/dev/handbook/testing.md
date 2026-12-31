# 测试：新代码要求的来由

> 从 CLAUDE.md §5 原样迁来（2026-10-30）。CLAUDE.md 只留硬约束和指向本文件的链接；补覆盖率或写断言之前先读完本文件。新的细则直接写在这里。

### 什么时候跑什么（2026-12-20）

| 时机 | 内容 | 用时 |
| --- | --- | --- |
| 提交、推送前（本机 hook） | 格式；注册表、schema、复现清单、parity 台账等漂移检查 | 推送约 3 分钟 |
| 推送到 main（自动） | `ci-cd.yml` 快检：约 4,500 条契约与核心估计器测试、mypy、漂移检查、打包；改到文档或 bib 时另跑文档站和引用核验 | 约 7 分钟 |
| 每晚（自动） | `ci-cd.yml` 全量：三个平台组合、两个重测试任务、覆盖率棘轮、全部文档示例；含全部 `reference_parity`，以及 `tests/test_units_contract.py`（结果不随数据单位变）和 `tests/test_frame_contract.py`（结果不随索引、列序、行序变）、`tests/test_level_contract.py`（区间随置信水平变，标签写对水平）、`tests/test_unknown_choice_contract.py`（写错的选项值要报错） | 约 70 分钟 |
| 每晚（自动，全量之后一小时） | `slow-tests.yml`（`slow` 标记：蒙特卡洛覆盖率、慢的 parity 与种子研究） | 约 15 分钟 |
| 每周一（自动） | `r-parity.yml`、`windows.yml`（Windows 3.10 与 3.13 闸门） | |
| 用户说「跑全套」、发版前 | 手动触发下面两条 | 约 70 分钟 |

```bash
gh workflow run ci-cd.yml --ref main -f publish_target=none -f test_scope=full
gh workflow run windows.yml --ref main      # 夜间没有的 Windows 3.10
```

- **推送后不用等 CI，也不用每批测试都做 Linux 抽查。** 要马上验证某个只在 Linux 上出现的失败是否修好，才用 `linux-spot-check.yml`。
- **代价要记得**：数值对齐问题最多晚一天才在 CI 上现形。所以改了估计器，推送前在本地跑相关的 `reference_parity`。想马上看全部分片：`gh workflow run parity-guards.yml --ref main`。
- **`slow` 测试也每晚跑（2026-12-21 起）。** 以前每周一次，1.61.0 把 C-LF 临界值改成 10,000 次抽样后，`test_honest_breakdown_rm_clf_R.py` 的夹具过期了好几天才被看到。改了带 `slow` 测试的估计器，推送前本地跑 `pytest -m slow <相关文件> -o addopts=''`。
- **夜间全量不能取消。** 2026-10-04 之前全量只靠手动触发，有一次隔了五天才跑，冒出约二十个失败，两个是包本身的缺陷。它红了就当天处理：连续红几晚，新的失败会混在旧的里看不出来。
- 来由：原来每次推送还跑六个 `reference_parity` 分片、全部文档示例和 Windows 闸门，约 110 分钟机时，77 次推送里有 40 次没跑完就被下一次推送取消。

### 新代码要求

- 每个对外函数：**正确性测试 + 边界测试**各至少一个。
- 新估计器：**有参考实现走对齐，没有走解析/仿真**，容差 `atol` / `rtol` 就地标注并说明理由。
- 核心估计器（`did iv rd synth dml panel`）目标覆盖率 **≥ 95%**；整仓目标 **≥ 85%**。
- **Windows CI 注意**：`Path.read_text()` 必须传 `encoding="utf-8"`（cp1252 默认会挂，见 commit `8755996`）。
- **核心覆盖率棘轮只在 nightly 全量里跑**（`scripts/coverage_campaign.py report --check --min 95`），push 触发的 CI 不跑。2026-09-27 到 10-09 它连续失败而无人察觉（did 93.1 / rd 92.0 / synth 93.6 / dml 93.7）。给核心模块加代码后看一眼次日的 nightly；缺口用 nightly 日志里的逐文件 missing 行号定位，`python scripts/coverage_campaign.py gaps <模块>` 亦可。
- **未覆盖的分支就是 bug 藏身的地方。** 2026-10-10 给上述四个模块的 734 行未覆盖代码补测试，查出约二十个缺陷，其中七个静默返回错数或零标准误（`sp.fect(force='none')` 返回处理格原始均值、`Period` + `NaT` 的 cohort 列分错队列、`sp.drdid(id=, weights=)` 忽略权重、`did_multiplegt` 把不可估的安慰剂报成 0 / p=1 等，见 CHANGELOG）。补覆盖率时每条测试要断言一个真命题（已知真值、恒等式、参考实现的数），不要为了行数写冒烟测试。
- **「与另一个数不同」不是断言。** `test_cs_rcs_parity.py` 里一条测试只断言聚类标准误「不等于」不聚类的，而它的聚类标准误一直是 1e-16。能写恒等式就写恒等式（那条测试现在断言：平衡面板上按行求聚类和等于面板估计量的同一聚类标准误）。
- **判断退化不要和 0 比。** 精确拟合留下的标准误是「舍入意义上的零」：同一个设计，这个估计器给 0.0，那个给 1e-17，macOS 与 Linux 的 BLAS 也不同。`se <= 0` 这类判据在一个平台上拦得住、另一个平台上放行（2026-10-10 nightly 在 ubuntu / 3.13 上因此红了三条，macOS 全绿）。用相对阈值，如 `se <= 1e-10 * max|y|`。
- **收紧容差前先扰动数据。** 只在 Mac 上量出来的「观测差距」不能直接当门槛：把传给估计器的浮点数据乘以 `1 + 3e-16 z`（z 标准正态）跑五六个种子，差距的最大值才是平台之间的真实幅度，门槛至少留 3 倍余量。2026-12-24 上午按 Mac 的数收紧了一批自检，当天的全套 CI 在 Linux / Windows 上红了 12 条，这个办法在本机几分钟就重现了大半。含并列值的数据排序必须写 `kind="stable"`：numpy 的默认排序在 x86 与 ARM 上次序不同。
- **改了行为之后，按「谁会调用它」找测试，不要按文件名挑。** `grep -rlE '<参数名>|<函数名>' tests` 得到的清单才是该跑的；2026-10-10 给 `callaway_santanna` 加聚类检查后跑了凭文件名挑的 188 个 DiD 文件，漏掉 `tests/reference_parity/test_cs_rcs_parity.py`，CI 的 Parity guards 红了一轮。现在全部 `reference_parity` 只在夜间跑，漏掉的测试第二天才会红。

### 提速之前先比新旧数字（2027-01-01）

改动只为省时间时，结果不能动。`python scripts/compare_numbers.py --base origin/main` 随机生成几百个拟合（九个家族：OLS、二元、PPML、固定效应、计数、有序、IV、交错 DiD、断点），在旧版本和当前代码上各跑一遍，逐项比较系数、标准误、p 值、诊断量、警告和报错。约一分钟，`--only ppml fixed_effects` 可只跑相关的家族。

- 报 `different` 就先查清楚：`--case 17 --only binary --seed 0` 打印两边的数。理论上为零的统计量没有有效数字可比，系数有。
- `--against threads`：一个线程对四个线程，要求逐位相同。改了并行代码必须跑。
- `--against rust`：有无 Rust 内核，两个求解器各自按容差停止，默认门槛 1e-6。
- 它只说两个版本一致，不说哪个对，不能代替 parity 测试。写它的当天就查出 `sp.hdfe_ols` 在时间戳回归元上最多错 49%。

### 常用命令（原 §5）

```bash
pytest                                        # 全量
pytest tests/test_did.py -q                   # 单文件
pytest -k bayes_iv                            # 关键字筛选
pytest --cov=statspai --cov-report=term-missing
pytest tests/reference_parity/ -q             # 纯 Python 已知真值 / 解析 DGP 回收
pytest tests/external_parity/ -q              # 论文数字对齐
python tests/r_parity/compare.py              # Track A：R / Stata 同字节 parity 汇总表
python tests/r_parity/verify_reproduce.py     # R 侧 golden 重推导（需 R）
python tests/stata_parity/verify_reproduce_stata.py   # Stata 侧 golden 重推导（需 Stata 许可）
```

## 新的对照测试先过两关再推送（2026-12-26 起）

推送只跑快检，新写的 `reference_parity` 测试第一次在 Linux 和旧 SciPy 上运行是在夜间或发版前的全量里。1.64.0 发版前的全量因此红了 7 项，全部是前一天新加的测试。推送前在本地做两件事，几分钟：

- **旧版本依赖**：`uv venv --python 3.10`，装 CI 日志里 3.10 那条腿的版本（numpy 2.2、scipy 1.15、pandas 2.3），只跑新测试。SciPy 1.15 的 t 分位数只准到 4e-12，多元正态概率每次调用在第八位有变化。
- **舍入级扰动**：把数据乘以 `1 + k·1.1e-16`（k 取 -2 到 2 的随机整数）跑十几次。结果变动超过容差，说明算法停在不确定的位置，换一台机器就会红。先查是我们没收敛，还是参考软件自己也这样（对它做同样的扰动）。
