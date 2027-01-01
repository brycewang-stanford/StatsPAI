# Migrating Stata / R commands automatically

StatsPAI ships **live translators** that turn a Stata command or an R call into
the equivalent `sp.*` invocation — so moving an existing `.do` file or R script
across is mechanical, not a rewrite. The translators are available three ways:

- `sp.from_stata("...")` / `sp.from_r("...")` — directly from Python;
- as MCP tools (`from_stata` / `from_r`) an agent can call on a user's snippet;
- and their coverage is itself queryable via `sp.translation_coverage()`.

```python
import statspai as sp

sp.from_stata("reghdfe y x, absorb(id year) vce(cluster id)")
# → {'tool': 'hdfe_ols',
#    'python_code': "sp.hdfe_ols('y ~ x | id + year', data=df, cluster='id')",
#    'notes': [], 'untranslated_options': [], 'unapplied_sample': None, 'ok': True}

sp.from_r("feols(y ~ x | id, data = df)")
# → {'tool': 'feols', 'python_code': "sp.feols('y ~ x | id', data=df)", ...}
```

Each call returns one ready-to-run `python_code` string plus a `notes` list. The
design is deliberate:

- **Hand-curated, never a guess.** `vce(cluster id)` and `cluster(id)` mean
  different things in different Stata commands, so every command is mapped by
  hand to preserve its exact semantics.
- **No silent option loss.** Every option is either carried into the call,
  listed in `untranslated_options` (with a note), or listed in
  `ignored_display_options` when it only changes what Stata prints. An
  `if` / `in` qualifier is returned in `unapplied_sample`. A translation
  with an empty `untranslated_options` and no `unapplied_sample` is the
  same model; anything else is a partial translation that says so.
- **One command per call.** Multi-command `.do` files and multi-line R scripts
  must be split by the caller first.
- **Failure is non-fatal.** An unrecognized command returns
  `{"ok": False, "error": ..., "suggestions": [...]}` rather than raising.

## Stata grammar handled for every command

Real do-files rarely spell commands out in full. The following is handled
once, for all translated commands, before any command-specific mapping:

| Written as | Treated as |
| --- | --- |
| `reg y x, r` · `vce(r)` | `robust` |
| `cl(id)` · `vce(cl id)` | `cluster(id)` |
| `reghdfe ..., a(id year)` (also `ivreghdfe`, `ppmlhdfe`) | `absorb(id year)` |
| `nocons` | `noconstant` |
| `qui` / `cap` / `noi`, `eststo m1:`, `xi:` | peeled: they only change what is printed or stored |
| `level(90)` | `alpha=0.1` where the function takes `alpha`; otherwise `sp.stata` sets the level on the returned fit (and warns when the result cannot rescale its intervals), and `sp.from_stata` records it as `report_alpha` |

Three things are refused instead of guessed at:

- **Prefixes that change the estimate**: `by` / `bysort`, `bootstrap`,
  `jackknife`, `permute`, `svy`, `rolling`, `statsby`. Dropping them would
  translate a different model.
- **Macros** (`$controls`, `` `x' ``). Their contents are defined on another
  line of the do-file; write the variable list out.
- **`xtreg` without `fe`**. That is Stata's random-effects estimator; use
  `sp.panel(method='re')`.

### A do-file snippet, not just one line

`sp.stata(...)` takes the lines as they stand in a do-file. It resolves what
can be resolved by reading:

```python
sp.stata("""
    * baseline specification
    global ctrl "age educ"
    local fe id year
    xtset id year
    reghdfe y x $ctrl ///
        , a(`fe') cl(id)        // main
    xtreg y x $ctrl, fe r
""", data=df)
```

- `//`, `*` and `/* */` comments, `///` continuations and `#delimit ;`;
- `global` / `local` macros whose value is written out (`global ctrl "age
  educ"`, `local k = 3`), including macros defined from other macros;
- the panel declared by `xtset id year`, which supplies the `<panel_id>` of
  a later `xtreg, fe` or `xtabond`.

What only Stata can evaluate is refused: a macro set by an extended function
(`local k : word count ...`), a macro that is never defined (Stata would
expand it to nothing and run another model), `syntax` and `mata`.

### Loops, branches and programs

`forvalues`, `foreach` (`in`, `of varlist`, `of numlist`, `of local`),
`while`, `if { } else { }` and `continue` are run the way Stata runs them.
The body of a block is collected up to its closing brace, the loop macro is
set, and the lines are run one by one, so every command inside is still
translated and checked on its own.

```python
sp.stata("""
    matrix taus = J(1000, 1, .)
    forvalues i = 1/1000 {
        quietly {
            preserve
            bsample
            reg y treatment
            matrix taus[`i', 1] = _b[treatment]
            restore
        }
    }
    clear
    svmat taus, names(tau)
    _pctile tau1, percentiles(2.5 97.5)
""", data=df)
```

The macros a loop needs are evaluated: `local m = r(mean)`, `local ++i`,
`` `=2 * `k'' ``, `` `r(N)' ``, and `tempvar` / `tempfile` names. A program
defined with `program name ... end` can be called with arguments (`args a
b`); the local macros it sets do not outlive the call. Matrices are held as
tables of results (`J()`, `e(b)`, `e(V)`, a cell at a time, `svmat`,
`mkmat`), and the right-hand side may be a matrix expression with sums,
products, a transpose and `inv()` (`matrix ve = d * V * d'`). Other matrix
functions (`cholesky`, `det` ...) are refused.

Random numbers (`rnormal()`, `runiform()`, `bsample`) are numpy's, so a
simulation has Stata's design and other draws.

### More than one dataset

Nothing is read from or written to disk. `save name` keeps a copy of the
data in the session, and `use`, `append using`, `merge ... using` and frames
work on those copies. Datasets from elsewhere are passed in:

```python
sp.stata("""
    merge m:1 county using rates, keep(match master) nogenerate
    reshape long wage, i(id) j(year)
    regress wage rate i.year, vce(cluster county)
""", data=workers, files={"rates": county_rates})
```

`merge` (1:1, m:1, 1:m, on `_n`) follows Stata on what it keeps (`_merge`,
the master's values for a shared variable) and on the order it leaves the
rows in. `frame create / copy / change / put /
post`, `frlink` and `frget` are run. `merge m:m` is refused.

`sp.stata(...)` runs a translation only when nothing was lost: an entry in
`untranslated_options` raises `MethodIncompatibility` with the call to run
by hand.

### Qualifiers and data steps

`sp.stata` applies `if` and `in`, and runs the data steps a do-file usually
has between its estimation lines:

```python
sp.stata("""
    gen lwage = ln(wage)
    gen exp2 = exper^2
    keep if !missing(union)
    reg lwage educ exper exp2 if year >= 1985, r
    test exper exp2
""", data=df)
```

The caller's DataFrame is never modified. What is run:

| Stata | Note |
| --- | --- |
| `if exp`, `in f/l` | on estimation and descriptive commands; `tin(01jan1980, 31dec1989)` after `tsset` |
| `generate`, `replace` | `x[_n-1]`, `_n`, `_N`; stores single precision unless `double`, as Stata |
| `keep` / `drop` (`if`, `in` or a variable list), `sort`, `preserve` / `restore` | the list may use ranges (`drop y00-did`) and wildcards (`drop temp_*`) |
| `collapse (stat) ..., by()` | `first` / `last` take the row whatever it holds; `firstnm` / `lastnm` skip missing values |
| `reshape wide stubs, i() j()`, `reshape long stubs, i() j()` | numeric `j`; column order and rows as Stata's |
| `` `r(mean)' ``, `local m = r(mean)`, `local k = 2010 + 5` | the macro holds the number in Stata's 16-digit text |
| `mvdecode v, mv(#)`, `encode s, gen(v)` | |
| `predict v [, xb \| residuals]` | after `regress` / `ivreg` on plain columns |
| `scalar s = exp`, `display exp` | may use `_b[x]`, `_se[x]`, `e(N)`, `e(r2)`, `e(r2_a)`, and `r()` after `summarize`, `test`, `ttest` |

Expressions follow Stata's rules for missing values, which is where a
hand-written pandas filter goes wrong:

| Stata | Value where `x` is missing | pandas `df.x > 0` |
| --- | --- | --- |
| `x > 0` | true (missing is larger than any number) | false |
| `x < .` | false: the idiom for "x is observed" | |
| `x == .` | true | `NaN == NaN` is false |
| `if x` | true (missing is not zero) | |
| `x + 1`, `x / 0`, `ln(-1)` | missing | |

The functions available are `ln` `log` `log10` `exp` `sqrt` `abs` `floor`
`ceil` `int` `round` `mod` `min` `max` `sign` `cond` `missing` `mi`
`inlist` `inrange` `normal` `normalden` `invnormal` `chi2` `chi2tail`
`ttail` `invttail` `F` `Ftail`. Anything else is refused with the reason:
`e(sample)`, string functions, extended missing values (`.a`), `expand`.

`egen` covers `count` `mean` `median` `sd` `min` `max` `total` `pctile`
`iqr` `skew` `kurt` `mad` `mdev` `mode` `std` `rank` `seq` `group` `tag`
`cut` (with `at()`), `anycount` `anymatch` and the `row*` functions, with
`if`, `in`, `by()` and behind `by g:`. Each follows the missing-value rule
of its entry in `[D] egen` (`total` counts missing as zero, `tag` is never
missing). `by g:` and `bysort g (t):` also work in front of `generate` and
`replace`, where `_n`, `_N` and `x[_n-1]` count within the group. Settings
and output-only lines (`set more off`, `log using`, `label`, `describe`) are
skipped, and graph or export commands are skipped with a warning.

### Time-series operators

After `tsset time` or `xtset id time`, `L.x`, `L2.x`, `F.x`, `D.x`, `D2.x`,
`LD.x` and lag lists such as `L(1/4).x` are resolved against the time
variable, inside each panel, as Stata does:

```python
sp.stata("""
    tsset quarter
    newey growth L(1/2).growth L(1/2).spread, lag(4)
    test L.spread L2.spread
""", data=df)
```

A lag is missing where the earlier period is absent, which `shift(1)` on
the rows does not give you when a quarter is missing or the data are a
panel. The term `L2.spread` enters the model as a column named `spread_L2`,
and `test` / `lincom` accept either spelling. The time variable has to be a
count of periods or a pandas `Period`; a datetime column has no unit step
and is refused.

## What's covered — and how to check

The coverage is **introspectable**, so it can never drift from what the
translators actually do:

```python
cov = sp.translation_coverage()
cov["summary"]      # {'n_stata_commands': 51, 'n_r_functions': 16, ...}
cov["stata"]        # [{'command': 'reghdfe', 'targets': ['sp.hdfe_ols'], ...}, ...]
cov["limitations"]  # the documented gaps (see below)

print(sp.translation_coverage(fmt="markdown"))   # a ready-to-read table
```

Flagship Stata mappings (run `sp.translation_coverage()` for the authoritative,
always-current list):

| Stata | → StatsPAI |
| --- | --- |
| `regress` / `reg` | `sp.regress` |
| `reghdfe`, `ivreghdfe` | `sp.hdfe_ols` (reghdfe's singleton / dof / `t(G-1)` rules; `a#b` becomes `a^b`) |
| `xtreg, fe` | `sp.feols` |
| `summarize`, `tabstat`, `sum2docx` | `sp.sumstats` (`, detail` and percentile statistics use `percentile_method='stata'`, Stata's own rule) |
| `correlate`, `pwcorr` | `sp.pwcorr` (casewise for `correlate`, pairwise for `pwcorr`) |
| `ttest` | `sp.ttest` |
| `ivreg2` / `ivregress` / `ivreg` | `sp.ivreg` (`robust` without `small` is `robust='hc0'`; the legacy `ivreg` is small-sample) |
| `probit`, `logit`, `poisson`, `nbreg`, `tobit` | `sp.probit` ... ; `vce(robust)` is `robust='robust'`, Stata's `N/(N-1)` |
| `etpoisson` | `sp.etpoisson` |
| `frontier`, `xtfrontier` | `sp.frontier`, `sp.xtfrontier` (Stata's `lnsig2u` is twice our `ln_sigma_u`) |
| `xtgls`, `xtpcse`, `xtivreg` | `sp.panel_fgls`, `sp.xtpcse`, `sp.xtivreg` |
| `oaxaca y x, by(g)` | `sp.oaxaca` (`weight(1)`, `weight(0)`, `weight(.5)`, `omega`, `fixed`, `suest`, `vce(robust)`; the threefold parts are in `result.overall`; `pooled` and `swap` are refused) |
| `xtunitroot llc`, `ips`, `fisher, dfuller`, `hadri` | `sp.panel_unitroot` (`ips` needs `lags(#)`; `ht`, `breitung`, `demean`, `kernel()` are refused) |
| `sqreg y x, quantiles() reps()` | `sp.sqreg` (same coefficients; the bootstrap draws are numpy's) |
| `mprobit y x, baseoutcome()` | `sp.mprobit(df, y, case_vars=[...])`, one row per person |
| `hausman a b` | `sp.hausman`, in one `sp.stata` call that also has the two `estimates store` lines |
| `stset t, failure(d)` then `streg, dist() time` | `sp.survreg` (accelerated failure-time metric only; `frailty(gamma)` carried, `shared()` refused) |
| `ivprobit`, `ivtobit`, `ivpoisson gmm` | `sp.ivprobit` / `sp.ivtobit` / `sp.ivpoisson` (`twostep` is `method='twostep'`; `ivtobit` without `ll()` is written as `ll=None`; `ivpoisson cfunction` is refused) |
| `newey y x, lag(m)` | `sp.regress(robust='hac', hac_lags=m, hac_small=True)` |
| `dfuller` | `sp.unitroot(test='adf')` |
| `csdid`, `didregress`, `did_imputation` | `sp.callaway_santanna` / `sp.did` / `sp.did_imputation` |
| `csdid2 y x, ivar() time() gvar() [short notyet method() cluster() agg()]` | `sp.callaway_santanna(parity='csdid2')`, and `sp.estat` with `agg()` |
| `stackedev y leads_lags, cohort() time() never_treat() unit_fe() clust_unit()` | `sp.hdfe_ols` on the stacked rows |
| `xtevent y x, policyvar() window() [norm() static trend() proxy() proxyiv() reghdfe addabsorb()]` | `sp.xtevent`; `if` and `in` become `subset=` |
| `drdid` (`drimp`, `dripw`, `reg`, `stdipw`, `ipw` or `all`; panel or repeated cross-sections) | `sp.drdid` |
| `did2s y, first_stage() second_stage() treatment() cluster() [unit()]` | `sp.gardner_did(treat=, fe=, second_stage=)` |
| `jwdid` | `sp.jwdid` |
| `csdid_estat` / `estat` `simple`, `group`, `calendar`, `event` after `csdid` or `jwdid` | `sp.estat(result, ...)`, which calls `sp.aggte` or `sp.etwfe_emfx` with the command's conventions |
| `estat pretrend`, `estat attgt`, with or without `window()`, after `csdid` or `csdid2` | `sp.estat(result, 'pretrend')`, `sp.estat(result, 'attgt')` |
| `rdrobust`, `rdplot`, `rddensity` | `sp.rdrobust` / `sp.rdplot` / `sp.rddensity` |
| `synth` | `sp.synth` |
| `teffects` | `sp.ipw` / `sp.match` / `sp.aipw`; `ra` and `ipwra` are `sp.g_computation(by_arm=True, se_method='analytic')` |
| `psmatch2`, `ppmlhdfe`, `heckman`, `boottest` | `sp.psmatch2` / `sp.ppmlhdfe` / `sp.heckman` / `sp.wild_cluster_bootstrap` |

Flagship R mappings:

| R | → StatsPAI |
| --- | --- |
| `feols` / `felm` (fixest / lfe) | `sp.feols` |
| `fepois`, `feglm` (fixest) | `sp.fepois`, `sp.feglm` |
| `lm` / `glm` | `sp.regress` / `sp.logit`, `sp.probit`, `sp.poisson`, `sp.glm` (expected information for non-canonical links, `scale='x2'` for the `quasi` families) |
| `lm_robust`, `iv_robust` (estimatr) | `sp.regress`, `sp.iv` with `robust='hc2'` or `vce='CR2'` |
| `ivreg` (AER) | `sp.iv` |
| `plm` | `sp.panel`; `effect = "twoways"` is `method='twoway'` |
| `lmer` / `glmer` (lme4) | `sp.mixed` / `sp.melogit`, `sp.meprobit`, `sp.mepoisson`, with the lme4 formula as written |
| `geeglm` (geepack) | `sp.gee`; `corstr = "ar1"` is refused (another estimator of the correlation) |
| `glm.nb`, `polr` (MASS), `multinom` (nnet) | `sp.nbreg`, `sp.ologit` / `sp.oprobit`, `sp.mlogit` |
| `zeroinfl`, `hurdle` (pscl), `betareg` | `sp.zip_model` / `sp.zinb`, `sp.hurdle`, `sp.betareg` |
| `tobit` (AER), `censReg`, `truncreg` | `sp.tobit`, `sp.truncreg` |
| `heckit`, `selection` (sampleSelection) | `sp.heckman` |
| `coxph`, `survreg`, `clogit` (survival) | `sp.cox`, `sp.survreg`, `sp.clogit` |
| `rq` (quantreg) | `sp.qreg(vce='nid')` |
| `did2s`, `did_imputation`, `drdid`, `bacon` | `sp.gardner_did`, `sp.did_imputation(parity='r')`, `sp.drdid`, `sp.bacon_decomposition` |
| `gsynth` with `force = "two-way"` | `sp.gsynth` |
| `rdrobust`, `rddensity` | `sp.rdrobust`, `sp.rddensity` |
| `t.test`, `wilcox.test`, `kruskal.test`, `oneway.test`, `shapiro.test`, `cor.test`, `var.test`, `prop.test`, `binom.test` | `sp.ttest`, `sp.ranksum` / `sp.signrank`, `sp.kwallis`, `sp.oneway`, `sp.swilk`, `sp.cor_test`, `sp.sdtest`, `sp.prtest`, `sp.bitest` |
| `aov`, `anova(lm(...))`, `Anova(lm(...), type = )` (car) | `sp.anova` with `typ=1`, `2` or `3` |
| `anova(m1, m2)`, `lrtest(m1, m2)` (lmtest), `phtest` (plm) | `sp.anova`, `sp.lrtest`, `sp.hausman` |
| `bptest`, `bgtest`, `resettest`, `dwtest` (lmtest), `vif` (car) | `sp.estat(fit, 'hettest')`, `'bgodfrey'`, `'reset'`, `sp.dwtest`, `'vif'` |
| `TukeyHSD(aov(y ~ g))`, `pairwise.t.test`, `p.adjust` | `sp.pwcompare`, `sp.adjust_pvalues` |
| `survfit`, `survdiff` (survival) | `sp.kaplan_meier(conf_type='log')`, `sp.logrank_test` |
| `fisher.test`, `ks.test` | `sp.fisher_test`, `sp.ksmirnov` |
| `nls`, `loess` | `sp.nls`, `sp.loess` |
| `glmnet`, `cv.glmnet` | `sp.glmnet` |
| `rma` (metafor), `sensemakr`, `rdbwselect` | `sp.meta_analysis(method='REML')`, `sp.sensemakr`, `sp.rdbwselect` |
| `coeftest(fit, vcov = )` (lmtest, sandwich), `summary(fit)`, `df %>% lm(...)` | the call that fits the model |
| `att_gt` / `did` | `sp.callaway_santanna` |
| `matchit` (MatchIt) | `sp.match` |

**Expressions inside an R formula** are read with R's grammar and rewritten:
`I(x^2)`, `log(x, 2)`, `ifelse()`, `%in%`, `&`, `|`, `!`, `cut()` with break points,
`bs()`, `ns()`, `relevel()`, `factor(levels = )`, `C(g, contr.sum)`, `df$x`,
`offset()`. One without a counterpart is
refused with the reason. A `data =` that chooses rows (`subset(df, g == 1)`,
`df[df$g == 1, ]`, `na.omit(df)`) comes back in `dropped`, and the note gives the
filter to run first.

## Known limitations

These are part of the queryable contract — `sp.translation_coverage()["limitations"]`:

- **Panel id/time.** `xtreg` / `xtabond` / `xtnbreg` emit a `<panel_id>`
  placeholder when the `xtset` / `tsset` declaration is on a different line; pass
  `id=` / `time=` explicitly to the resulting `sp.*` call.
- **Time series.** `arima` / `var` / `vec` / `granger` are not translated — call
  `sp.arima` / `sp.var` / `sp.johansen` directly. `dfgls` is answered with
  the matching `sp.unitroot` call. The seasonal operator `S.` is refused.
- **Estimation tables.** `esttab` / `eststo` / `outreg2` are not translated; use
  `sp.regtable` on the fitted results.
- **Dropped qualifiers are surfaced, not lost.** From `sp.from_stata`, which
  translates one line without data, a Stata `if`/`in` qualifier comes back
  in `unapplied_sample` and an unrecognized option in
  `untranslated_options`, each with a note. `sp.stata` applies the
  qualifier.
- **`xtreg, fe` has no `_cons`.** Stata prints the average fixed effect;
  `sp.feols` absorbs it.
- **Macros and loops.** `sp.from_stata` translates one command and refuses a
  macro. `sp.stata` runs loops and `if` blocks and evaluates the macros
  they use; extended macro functions, `syntax` and `mata` are refused.
- **Files.** `sp.stata` never reads or writes a file. `use name` works for a
  dataset saved earlier in the snippet or passed in `files=`.
- **`regress, vce(bootstrap)`.** Not translated: `sp.regress` has no
  bootstrap variance. `sp.bootstrap` resamples any statistic.
- **User-written DiD commands.** `honestdid`, `allsynth` and the old
  `did_multiplegt` are not translated. Call `sp.honest_did`, `sp.augsynth`
  and `sp.did_multiplegt` directly.
- **`stackedev`.** The translation stacks the rows and runs `sp.hdfe_ols`, and
  the data in memory become the stacked rows, as in Stata. `stackedev`
  accepts `if`, `in`, weights and `interact_cov()` but ignores them; the
  translation does the same and says so.
- **`xtevent`.** `if` and `in` choose the rows of the regression, and the leads
  and lags of the policy are still read from every row, as in Stata. Filtering
  the data first gives another sample. `impute()`, `sunabraham`, `cohort()`,
  `repeatedcs`, `nofe` and `note` are reported, and `sp.stata` does not run
  a line that has them.
- **`did2s`.** A first stage with a continuous-by-factor interaction
  (`c.x#i.year`) is refused.
- **`reghdfe` factor variables.** `i.x` and `ib<k>.x` are translated; a
  factor inside an interaction (`i.x#c.z` among the regressors) is refused.
- **Macros.** `` `r(mean)' `` and `local m = r(mean)` are expanded from
  the results the session holds, in the 16-digit text Stata writes into a
  macro. A macro that reads the data (`local n = _N`, `local v = x[1]`) or
  comes from an extended function is refused. `did_imputation, allhorizons` needs the list of
  horizons, which is in the data, so it is reported in
  `untranslated_options`.
- **`psmatch2` without `logit`.** Stata then fits a probit propensity score,
  and the translation passes `ps_model='probit'`.

For the hand-written equivalence reference, see also
[Migrating from R to StatsPAI](migration-from-r.md).

## Checking a set of do-files

`python scripts/stata_corpus_scan.py <folder> [--csv out.csv]` runs every
estimation command of the do-files under a folder through the translator and
reports how many translate faithfully, how many say what they lost, and which
commands and options account for the rest, ranked by the number of projects
they appear in. It is the detector behind the grammar rules above; fixes go
into the translator against Stata's documented syntax, with synthetic tests.

That scan asks whether a command is translated. When the logs are at hand,
`python scripts/stata_log_replay.py <logs> --data <folder with the .dta files>`
asks whether it gives Stata's numbers: it runs every logged command through
one `sp.stata` session and compares each coefficient, standard error, test
statistic, p-value and displayed scalar with what Stata printed, to the
precision it printed. A translation that fits the right model with the wrong
small-sample factor passes the scan and fails the replay.
