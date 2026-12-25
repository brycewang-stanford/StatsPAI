# 新增函数和新增选项的验收标准

2026-12-24 起生效。**能和 R 或 Stata 对齐的新函数、以及老函数的新选项，必须在加进来的那一次提交里对齐，否则不能推送。**

执行者是 `scripts/parity_acceptance.py`。推送前闸门 `parity-acceptance` 和推送后的 CI 快检都跑它，夜间再把每张卡的证据重新实测一遍。生效前已注册的 2,278 个名字列在 `scripts/parity_cards/_predates_standard.txt`，它们仍由原来的台账管。这份名单有哈希锁，**不许加名字**。老函数当时的参数和取值列在同目录的 `_predates_standard_options.txt`，同样有锁。

## 什么算通过

每个新函数一张验收卡 `scripts/parity_cards/<函数名>.json`。R 和 Stata **各自**都要有结论：

| `status` | 含义 | 必须给出 |
| --- | --- | --- |
| `compared` | 两边算的是同一个量 | 参考命令、版本、生成脚本（`.R` / `.do`）、参考输出文件、测试；实测相对误差 **≤ 1e-6** |
| `reference_numerics` | 差异来自参考软件自身 | 同上，外加原因和证明它的测试 |
| `stochastic` | 随机方法，没有确定性的部分可比 | 同上，用多种子等价检验（T3）；函数必须真的有 `seed` 一类参数 |
| `not_comparable` | 有命令，但算的是另一个量 | 命令名、差别、查过哪里 |
| `no_reference` | 没有实现 | 查过哪里、返回什么。R 要写明 CRAN 和 GitHub，Stata 要写明 ssc 和 search |
| `waived` | 其他特殊情况 | 原因、批准人、批准日期。**只有 Bryce 在当次会话里明确同意才能写** |

没有「以后再做」这一档。`blocked` 不在表里。

还要满足：

1. **四个量都有交代**（`quantities`）：点估计、标准误、区间、p 值。各写一个测试 id，或 `none: 为什么没有`。
2. **每个参数都比过**。选择型参数的每个取值、布尔参数的两个值、其他可选参数至少一个非默认值，都要在有数字比较的测试里用到。确实不影响数字的，在 `options_not_compared` 里逐个写原因。
3. **部分对不上时**写进 `exceptions`，`kind` 只有三种：
   - `convention`：默认口径不同。`switch` 必须写出能切到对方口径的参数，切换后 ≤ 1e-6。没有参数就加参数。
   - `reference_numerics`：对方的数值误差或错误，有测试证明。
   - `stochastic`：这一部分是随机的。
4. **两边都没有实现时**，`known_truth` 必须指向一个对照已知答案的测试。
5. **选择型参数用 `Literal` 注解**，这样取值才会进 schema，闸门才能逐个检查。

## 老函数新增选项

给 2026-12-24 之前就有的估计器加参数、或给选择型参数加取值，也要建卡。卡的格式相同，区别有三点：

- 只需覆盖**新增的**参数和取值，`--new <函数名>` 会列出是哪些。
- 函数原来的对照仍在四本台账里，索引不读这张卡。
- 新选项全都不影响数字时，只写 `options_not_compared` 和原因即可，不用填 `programs`。

`programs` 里两边的结论说的是新选项：Stata 没有这个选项，就写 `no_reference` 和查过哪里。两边都没有时，`known_truth` 的测试必须用到这个选项。以后再加选项，在同一张卡里补。

**闸门从三处读取值**：schema 的 `enum`、参数说明里加引号的词、函数源码里与该参数比较的字符串。宽度这类既能填数字又能填规则名的参数，以及 `vce='cluster firm'` 这类写法，都靠后两处。快照里 13,780 个参数共 9,104 个取值。因此：

- 新取值要写进参数说明，用引号括起来。
- 只在内部函数里检查取值、说明里又没写的，登记到 `src/statspai/_enum_seeds.py::ACCEPTS`，它会补进 agent 看到的说明，`tests/test_enum_seeds.py` 会回到代码核对。
- 说明里新引用了一个词、但不是取值时，也会被拦。在 `options_not_compared` 里写一句「不是取值」即可。

**仍然看不见的**：在内部函数里加了取值，说明和登记表都没写。这靠审查。

### 更早的选项缺哪些对照

2026-12-24 之前就有的选项只按函数评级。`python scripts/option_coverage.py --run <目录>` 跑全部提到 R 或 Stata 的测试（约两小时），`--report <目录>` 列出从没被这些测试用过的参数和取值。名单会多报：通过 `sp.did(method=...)` 这类入口调用的只记给入口，Track A 脚本里比过的看不见。补对照时按族做，一族一个 R 脚本、一个 do 文件。

## 误差不能手填

卡里的 `measured` 由工具写。`--measure` 实跑卡里列的测试，记录每一处比较的真实相对误差、函数每次被调用时的参数、实际读过的参考文件，并存下这些文件的哈希。测试或参考文件一改，卡就过期，要重新实测。

所以测试里要用 `np.testing.assert_allclose` 或 `pytest.approx`。`abs(a - b) < 1e-3`、`np.isclose` 这类写法量不出误差，出现在 `compared` 的测试里会被拒绝。

绝对差 ≤ 1e-10 的不计相对误差，那是零附近的舍入。

## 步骤

1. **先查参考，再写代码。** 查清 R 和 Stata 有没有、哪个是原作者维护的、默认口径是什么。默认值跟随原作者的实现。
2. 写生成脚本，实跑 R / Stata，得到参考输出。GPL 包只看输出和文档，不读源码。
3. 写函数和对照测试。对不上时先假定是我们错了，按 [`parity.md`](parity.md) 的决策树走。
4. 建卡、填卡、实测：

   ```bash
   python scripts/parity_acceptance.py --new my_estimator
   python scripts/parity_acceptance.py --measure my_estimator
   ```

   没通过会逐条列出还缺什么。
5. `python scripts/build_parity_index.py`，再 `python scripts/dump_schemas.py`。索引直接读卡，**不用**再去 `parity_promotions` / `parity_ceiling` / `parity_residuals` / `parity_second_side` 登记，重复登记会报错。

以后改了对照测试或参考文件，跑 `python scripts/parity_acceptance.py --stale`。给有卡的函数加新参数，也要补上对照，否则闸门红。

纯工具函数（画图、导出、读数据）只需 `{"not_numeric": "原因"}`。注册表把它算作估计器时，这样写会被拒绝。

## 一张填好的卡

`sp.cohen_kappa` 早于本标准，不需要卡，这里拿它举例。`tests/test_parity_acceptance.py` 用的就是它。

```json
{
  "programs": {
    "R": {
      "status": "compared",
      "reference": "vcd::Kappa",
      "version": "vcd 1.4-13",
      "evidence": ["tests/reference_parity/test_x.py::test_matches_vcd"],
      "fixtures": ["tests/reference_parity/_fixtures/x_R.json"],
      "generator": "tests/reference_parity/_fixtures/_generate_x.R"
    },
    "Stata": {
      "status": "compared",
      "reference": "kap",
      "version": "18 MP",
      "evidence": ["tests/reference_parity/test_x.py::test_matches_kap"],
      "fixtures": ["tests/reference_parity/_fixtures/x_Stata.csv"],
      "generator": "tests/reference_parity/_fixtures/_generate_x.do"
    }
  },
  "quantities": {
    "estimate": "tests/reference_parity/test_x.py::test_matches_vcd",
    "std_error": "tests/reference_parity/test_x.py::test_matches_vcd",
    "interval": "tests/reference_parity/test_x.py::test_matches_vcd",
    "p_value": "none: the tests compare z, of which it is a fixed function"
  },
  "options_not_compared": {
    "alpha": "only scales the interval compared at 0.05"
  }
}
```

## 闸门查不了的，靠审查

- 参考命令算的是不是同一个估计量。
- `none:`、`options_not_compared`、`searched` 里写的理由是不是真的。
- 测试名对应的量是不是真的比了（工具知道比了几个数，不知道哪个是标准误）。
- 数据有没有代表性。至少一份有权重、缺失、并列或不平衡的数据。

新增函数的总结里把这几项逐条写给 Bryce。
