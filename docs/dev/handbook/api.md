# 对外 API 的细则

> 从 CLAUDE.md §4 原样迁来（2026-10-30）。CLAUDE.md 只留硬约束和指向本文件的链接；给已注册函数加参数、改 agent 卡片、改核心层签名或 `_frame_input.py` 之前先读完本文件。新的细则直接写在这里。

- 给已注册函数**加参数也要登记**：在它的 `params=[...]` 里补一条 `ParamSpec`（描述就是 agent 看到的文档），再 `python scripts/dump_schemas.py`。漏了的话 `sp.function_schema()` 里没有这个参数，agent 不知道它存在；pre-push hook `registry-params`（2026-10-05 起）会拦。
- **agent 卡片里能从代码读出来的内容不要手写（2026-10-14 起）。** 三处各有一个来源和一道闸门：(1) 选择型参数的 `enum`：注解是 `Literal`、或 docstring 里的列表被模块源码印证时自动得到；只由代码陈述的（函数体里的校验、模块常量、原样转交给另一个函数）登记在 `src/statspai/_enum_seeds.py`，`tests/test_enum_seeds.py` 会回到那个位置重新核对，**不要**把记忆里的取值写进去，语法型参数（`vce='cluster firm'`、lavaan 模型串）不给枚举。(2) 没有任何失败模式的函数，取自它自己抛出的带 `recovery_hint` 的类型化异常：改了这类 `raise` 之后跑 `python scripts/gen_source_failure_modes.py`（`tests/test_source_failure_modes.py` 查漂移），所以**新函数用 taxonomy 异常并写 `recovery_hint`，卡片就自动有内容**。(3) `sp.search_functions` 的中文词表在 `src/statspai/_discovery_zh.py`，条目写成 `\uXXXX` 转义、上一行注释写汉字（JSS 归档会把源码里的非 ASCII 转写掉），加词时两处都要写，测试会比对。工具层（MCP / `execute_tool`）对未传的 `seed=None` 类参数注入默认种子并在返回里写 `seed_injected`（`agent/_default_seed.py`）；库函数自己的默认值不动。
- **核心层签名冻结（2026-10-17 起）。** `CORE_FUNCTIONS`（`sp.list_functions(core=True)` 的 32 个）的签名记在 `tests/core_api_snapshot.json`，删参、改默认值、可选变必选、调换位置参数、新增无默认值的参数都会被 `tests/test_core_api_freeze.py`（pre-push hook `core-api-freeze`）拦住。新增带默认值的参数不算破坏。有意的破坏先走弃用流程，再 `python scripts/core_api_snapshot.py --write --ack "fn.param=<MIGRATION.md 里的原文>"`。
- **`sp.*` 统一接受 polars / Arrow（2026-10-17 起）。** `statspai/__init__.py` 末尾用 `_frame_input.install` 包装每个公开函数（惰性导出在 `__getattr__` 里包装），并在定义模块里同名换绑，所以 `模块.函数 is sp.函数`、pickle 按引用可用、`__module__` 不变。polars / pyarrow / `__arrow_c_stream__` / `__dataframe__` 对象在调用时转成 pandas；pandas 参数**以同一对象**直通（`tests/test_frame_input.py` 守着）。正因为直通，`_frame_input.py` 被两个 provenance tracer 排除在估计路径之外；**改这个文件时不得让 pandas 输入走任何计算**，否则排除就不成立。新函数不用做任何事；不要在估计器里再写 polars 分支。结果对象的 `predict*` 方法不经过 `install`，用 `@accepts_frames`（`_frame_input.accepts_frames`，同一个 shim）装饰（2026-11-21，GitHub #49）；**新增接收新数据的 `predict` 方法要加这个装饰器**，`tests/test_issues_48_49_51_52.py` 守着 pandas 直通。**返回数据本身的函数**（输入的 frame 加列或改列后交回，目前只有 `sp.winsor`）用 `@returns_input_frame` 装饰（2026-11-21）：polars `DataFrame` / `LazyFrame` 进、同类型出，没动过的列直接取调用者原来的列（`Date` 经 pandas 往返会变成 `Datetime`），新增和改过的列从 pandas 结果建、NaN 记为 null；pandas 输入仍以同一对象直通，警告仍指向调用者（同一个 shim）。估计器不用它，结果对象一律基于 pandas。**输出方向**（2026-12-18，GitHub #61）：`sp.set_frame_output("polars")` 之后，用户代码拿到的表是 polars。实现在 `_frame_output.py`：shim 的返回步 `shim_out`、`tidy()` / `glance()` 上的 `boundary_method`（`ResultProtocolMixin`、`attach_result_protocol`、`EconometricResults`、`CausalResult` 的 `__init_subclass__` 自动套上，子类不用管）、`matched_data` 的 `BoundaryFrame` 描述符。只在调用方代码文件不在包目录里时转换，所以包内部互相调用永远拿到 pandas，**内部代码不要为 polars 写分支**。默认 pandas 模式下一次比较后原样返回同一对象，两个 tracer 因此把 `_frame_output.py` 也排除在估计路径外。新增「存在实例上、给用户看的表」时用 `BoundaryFrame`，新增返回表的结果方法时用 `boundary_method`。新增这类数据整理函数时加这个装饰器，`tests/test_era_statpai_round.py` 守着。可选的 `needs=`（2026-11-23）是一个函数，从绑定后的调用参数返回本次调用要读的列名（说不清就返回 `None`）。有了它，polars 输入只把这些列送进 pandas，其余列留在调用者的 frame 里，宽表的峰值内存从约 3 倍降到约 1.3 倍。用 `needs=` 的函数必须保持行数和行序。**只读大表一小部分的函数**用 `@reads_part(part)`（2026-11-25，`sp.abnormal_returns` 是第一个）：`part` 从绑定后的参数返回 `(列名, 行筛选)`，行筛选是 `None` 或 `(data 的列, 另一个 frame, 它的列)`，意思是只读 `data` 里该列取值出现在另一个 frame 那一列的行。polars 输入在 polars 里先 `filter` + `select` 再转 pandas（`_cut`）；键类型对不上时跳过行筛选，列名不存在时不切，留给函数自己报错。条件是函数在切过的表上给出与整表相同的结果（函数自己也按同样的键筛行）。pandas 输入只做类型判断，不调用 `part`。

### 模块内部

- 共享基元放模块级 `_core.py` / `_common.py`（参考 `rd/_core.py`、`decomposition/_common.py`）。**不要**在多个文件重复实现 kernel / WLS / sandwich / 影响函数。
- 私有函数 `_` 前缀。
- 单文件 ~800 行以内，按关注点拆（estimator / inference / diagnostics / plots），不是单纯按行数拆。

### 依赖

- 核心依赖精简（见 `pyproject.toml`）。重依赖归入 extras：`dev` / `performance` (jax) / `bayes` (pymc) / `neural` `deepiv` (torch) / `fixest` (pyfixest) / `plotting`。
- `torch` / `jax` / `pymc` 必须**惰性 import**，用户没装 extra 不应触发 `ImportError`。
- 禁止引入 GPL / AGPL 依赖（和 MIT 冲突）。
