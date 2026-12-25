# Published reference values — external parity anchors

Each simulated replica in `sp.datasets` is calibrated so that the
canonical estimator recovers output in the neighbourhood of the
**published numbers on the ORIGINAL data**.  This document is the
primary-source index for every such claim.

Several loaders now return the **real extract by default** and keep the
replica behind `simulated=True`: `card_1995`, `lee_2008_senate`,
`california_prop99` (see the `source` column of
`sp.datasets.list_datasets()`).  The "replica target" lines below describe
the `simulated=True` branch only.

## Callaway-Sant'Anna mpdta

| Statistic | Value | Source |
| --- | --- | --- |
| Simple ATT | -0.0454 (SE 0.0113) | `did` R package vignette, aggte type="simple" |
| Group 2004 ATT | -0.0727 (SE 0.0292) | Callaway-Sant'Anna (2021), Table 5 |
| Group 2006 ATT | -0.0029 (SE 0.0207) | Callaway-Sant'Anna (2021), Table 5 |
| Group 2007 ATT | -0.0310 (SE 0.0124) | Callaway-Sant'Anna (2021), Table 5 |

Citation: Callaway, B. & Sant'Anna, P.H.C. (2021). Difference-in-Differences
with Multiple Time Periods. *Journal of Econometrics*, 225(2), 200-230.

`sp.datasets.mpdta()` replica target: simple ATT ≈ -0.04 (sign and
order of magnitude match; exact numerical R parity not claimed
because the data is simulated).

**Checked 2026-10-21 (R `did` 2.5.1 run as a black box on the original
`mpdta`, DR, never-treated, varying base, analytic SEs):** simple
-0.03995 (0.01203), group -0.03102 (0.01245), calendar -0.04170
(0.01597), dynamic -0.07724 (0.01996); the group effects are 2004
-0.0797, 2006 -0.0229, 2007 -0.0261. These do not match the first table
above (-0.0454, and group ATTs attributed to a "Table 5"), whose source
could not be confirmed; treat those rows as unverified. The original
data is `sp.datasets.mpdta(simulated=False)` (fetched), and
`tests/external_parity/test_did_paper_gallery.py` checks the verified
numbers against R and Stata `csdid`.

## Card (1995) returns to schooling

| Statistic | Value | Source |
| --- | --- | --- |
| OLS β(educ) | 0.075 | Card (1995) Table 2, col 2 |
| IV β(educ), nearc4 | 0.132 | Card (1995) Table 2, col 5 |
| IV β(educ), nearc2 | 0.097 | Card (1995) Table 2, col 6 |

Citation: Card, D. (1995). Using Geographic Variation in College Proximity
to Estimate the Return to Schooling. In Christofides et al. (eds.),
*Aspects of Labour Market Behaviour*.

`sp.datasets.card_1995(simulated=True)` replica target: OLS ≈ 0.11,
IV ≈ 0.142 (IV > OLS, the "Card puzzle").  Exact numerical values differ
because the DGP is simulated.  The default `card_1995()` is the real NLSYM
extract (n = 3,010); with `exper expersq black south smsa` as controls it
gives OLS 0.0740 and 2SLS 0.1323.  The table above is a neighbourhood
anchor for these numbers, not an exact target.

## LaLonde (1986) / Dehejia-Wahba (1999) NSW

| Statistic | Value | Source |
| --- | --- | --- |
| Experimental ATT on re78 (NSW only) | $1,794 (SE $633) | Dehejia-Wahba (1999) Table 2 |
| Naive OLS on NSW+PSID-1 | -$8,498 | Dehejia-Wahba (1999) Table 3 |
| PSM ATT on NSW+PSID-1 | $1,794 | Dehejia-Wahba (1999) Table 4 |
| Covariate-adj OLS on NSW+PSID-1 | $218 (bias remains) | Dehejia-Wahba (1999) Table 3 |

Citations:

- LaLonde, R. (1986). Evaluating the Econometric Evaluations of Training
  Programs with Experimental Data. *AER* 76(4), 604-620.
- Dehejia, R. & Wahba, S. (1999). Causal Effects in Nonexperimental
  Studies: Reevaluating the Evaluation of Training Programs. *JASA*
  94(448), 1053-1062.

`sp.datasets.nsw_lalonde()` and `nsw_dw()` replica targets: match
published numbers within $500 on the experimental subset; the
naive-OLS bias on the NSW+PSID combination matches within $500.

## Lee (2008) close-election RD (U.S. House)

| Statistic | Value | Source |
| --- | --- | --- |
| RD jump at margin = 0 | 0.080 (SE 0.008) | Lee (2008) Table 2, col 1 |

Citation: Lee, D. (2008). Randomized experiments from non-random
selection in U.S. House elections. *Journal of Econometrics* 142,
675-697.

`sp.datasets.lee_2008_senate(simulated=True)` replica target: 0.08.
The default `lee_2008_senate()` is **not** Lee's House data: it is the
U.S. Senate extract of Cattaneo, Frandsen & Titiunik (2015,
`cattaneo2015randomization`) distributed with R `rdrobust` (vote share in
percentage points), whose reference is R / Stata `rdrobust` itself
(Track A module `06_rd`: conventional 7.414, robust 7.507), not the table
above.

## Angrist-Krueger (1991) quarter-of-birth

| Statistic | Value | Source |
| --- | --- | --- |
| OLS β(educ), cohort 1930-1939 | 0.063 (SE 0.00035) | Angrist-Krueger (1991) Table V |
| 2SLS β(educ), QOB×YOB | 0.089 (SE 0.016) | Angrist-Krueger (1991) Table V |
| 2SLS β(educ), cohort 1920-1929 | 0.102 (SE 0.018) | Angrist-Krueger (1991) Table IV |

Citation: Angrist, J. & Krueger, A. (1991). Does Compulsory School
Attendance Affect Schooling and Earnings? *QJE* 106(4), 979-1014.

`sp.datasets.angrist_krueger_1991()` replica target: IV ≈ 0.10 by
construction.  The original NBER public data is needed for exact
numerical replication.

## California Prop 99 (Abadie-Diamond-Hainmueller 2010)

| Statistic | Value | Source |
| --- | --- | --- |
| Average post-1988 gap (packs/capita) | -14.4 to -24.5 | Abadie-Diamond-Hainmueller (2010), Table 2 |

Citation: Abadie, A., Diamond, A. & Hainmueller, J. (2010). Synthetic
Control Methods for Comparative Case Studies: Estimating the Effect of
California's Tobacco Control Program. *JASA* 105(490), 493-505.

`sp.datasets.california_prop99(simulated=True)` replica target: ATT ≈ -15
packs/capita.  The default `california_prop99()` is the real ADH panel.

## Basque Country Terrorism (Abadie-Gardeazabal 2003)

| Statistic | Value | Source |
| --- | --- | --- |
| Avg GDPpc gap 1975-1997 | -0.855 (10%) | Abadie-Gardeazabal (2003) Figure 2 |

Citation: Abadie, A. & Gardeazabal, J. (2003). The Economic Costs of
Conflict: A Case Study of the Basque Country. *AER* 93(1), 113-132.

`sp.datasets.basque_terrorism()` replica target: gap ≈ -0.855.

## German Reunification (Abadie-Diamond-Hainmueller 2015)

| Statistic | Value | Source |
| --- | --- | --- |
| Avg GDPpc gap 1990-2003 | ≈ -1,600 (USD 2002) | Abadie-Diamond-Hainmueller (2015) Figure 4 |

Citation: Abadie, A., Diamond, A. & Hainmueller, J. (2015). Comparative
Politics and the Synthetic Control Method. *American Journal of
Political Science* 59(2), 495-510.

`sp.datasets.german_reunification()` replica target: gap ≈ -1,500.

---

## Hernán & Robins, *Causal Inference: What If* — NHEFS (REAL data)

Unlike every anchor above, `sp.datasets.nhefs()` ships the **real,
public-domain** NHEFS extract that Hernán & Robins use throughout Part II
of the textbook (NHANES I follow-up; re-packaged from the MIT-licensed
`causaldata`). Because the data are genuine, StatsPAI is held to the
book's **actual published figures**, not merely their neighbourhood, and
each statistic carries a same-bytes R gold reference (paired scripts
`tests/orig_parity/06–11_nhefs_*.{py,R}`). Effect of quitting smoking
(`qsmk`) on 10-year weight change (`wt82_71`, kg) and mortality (`death`).

| Ch | Statistic | Book value | StatsPAI | R gold | Source |
| --- | --- | ---: | ---: | ---: | --- |
| 12 | Crude weight-change diff (confounded) | 2.54 | 2.54 | 2.54 | §12.2 |
| 12 | IP-weighted ATE (MSM) | 3.4 (CI 2.4–4.5) | 3.44 | 3.44 | Program 12.4 |
| 13 | Standardization / parametric g-formula | 3.5 | 3.46 | 3.46 | Program 13.3 |
| 14 | G-estimation of SNMM (ψ) | 3.4 | 3.46 | 3.46 | Program 14.2 |
| 15 | Outcome-reg `qsmk` main coef | 2.56 | 2.56 | 2.56 | Program 15.1 |
| 15 | Outcome-reg `qsmk × smokeintensity` | 0.0467 | 0.0467 | 0.0467 | Program 15.1 |
| 15 | Effect at smokeintensity = 5 | 2.79 | 2.79 | 2.79 | Program 15.1 |
| 15 | Effect at smokeintensity = 40 | 4.43 | 4.43 | 4.43 | Program 15.1 |
| 15 | Propensity-score-adjusted ATE | ≈ 3.5 | 3.45 | 3.45 | Program 15.3 |
| 17 | Conditional (unweighted) hazard ratio | ≈ 1.4 | 1.39 | 1.39 | §17 |
| 17 | IP-weighted hazard ratio | ≈ 1.0 | 1.00 | 1.00 | Program 17.4 |
| 17 | IP-weighted 120-mo survival difference | ≈ 0 | 0.002 | 0.002 | Program 17.4 |
| — | E-value, crude qsmk→death RR (=1.33) | 1.98 | 1.98 | 1.98 | VanderWeele-Ding (2017) |

Citation: Hernán, M.A. & Robins, J.M. (2020). *Causal Inference: What If*.
Boca Raton: Chapman & Hall/CRC.

Headline: across the textbook's g-methods, **StatsPAI reproduces the book
to the printed precision** (the Chapter 15 regression coefficients match
to four decimals), and **StatsPAI agrees with an independent base-R /
`survival` / `EValue` reference on the same CSV bytes** — usually to 3–4
decimals. The Chapter 15 closed-form regressions are an exact match; the
IP-weighted, g-formula, g-estimation, and survival quantities embed minor
documented convention choices (normalized weights; additive encoding) that
keep them within ~2% of the book and the R gold. This is
the first epidemiology-stack (vs econometrics-stack) parity certification
in the repository. Pinned regression tests live in
`tests/external_parity/test_whatif_nhefs.py`.

---

## How to add a new parity anchor

1. Add a DGP to `src/statspai/datasets/_canonical.py` that calibrates
   the canonical estimator's output to the published value ± 50%.
2. Expose via `sp.datasets.<name>()` and register in `list_datasets()`.
3. Add a pinned test in `tests/external_parity/test_published_replications.py`:
   - One test pinning the output to 4 decimals (drift guard).
   - One test asserting the output is in a reasonable neighbourhood
     of the published value on the original data (calibration check).
4. Document the primary-source citation in this file.

## Cengiz, Dube, Lindner & Zipperer (2019) minimum-wage bunching

| Statistic | Value | Source |
| --- | --- | --- |
| Missing jobs below new MW (Delta b) | -0.018 (SE 0.004) | QJE 2019, Table 1, col 1 |
| Excess jobs above new MW (Delta a) | 0.021 (SE 0.003) | QJE 2019, Table 1, col 1 |
| % change affected wages | 0.068 (SE 0.010) | QJE 2019, Table 1, col 1 |
| % change affected employment | 0.028 (SE 0.029) | QJE 2019, Table 1, col 1 |
| Employment elasticity w.r.t. MW | 0.024 (SE 0.025) | QJE 2019, Table 1, col 1 |
| Employment elasticity w.r.t. affected wage | 0.411 (SE 0.430) | QJE 2019, Table 1, col 1 |

Test: `test_cdlz_bunching_table1.py`, from the column's regression
coefficients (`data/cdlz_table1_col1.json`).

## Rust (1987) bus engine replacement (REAL data, fetched)

`sp.datasets.rust_bus()` (Zenodo record 3385050, the files of Rust's
`nfxp.zip`), discretised as Rust's `stordat.gpr`; `sp.ddc` on the
`rust_sample` rows with `transition=` the frequencies of the `increment`
column and `vce='opg'`.

| Statistic (groups 1-4, beta = .9999, 90 bins) | Published | StatsPAI | Source |
| --- | --- | --- | --- |
| RC | 9.7558 (1.227) | 9.7557 (1.2265) | Econometrica 55(5), Table IX |
| theta_11 | 2.6275 (0.618) | 2.6276 (0.6173) | Table IX |
| theta_30, theta_31 | .3489, .6394 | .3488, .6394 | Table IX |
| Partial log-likelihood | -300.250 | -300.2502 | Table VIII, model 19 |
| Full log-likelihood | -6055.250 | -6055.250 | Table IX |

Also reproduced: Table V (all eight groups), Table VI (seven poolings),
Table VIII (linear and quadratic, three samples, both discount factors),
Tables IX and X (three samples, both discount factors, parameters, BHHH
standard errors, log-likelihoods, myopia and heterogeneity statistics),
and ruspy's group 4 replication to 1e-9 in the log-likelihood. Three
printed values disagree with the data and are recorded in the test:
Table X group 4 `RC` (printed 10.896, data 10.0896), Table IX groups 1-3
`beta = 0` log-likelihood (printed -2710.746, 0.02 below the sum of the
paper's own Tables VI and VIII), and Table VI pooled 1-4 `theta_31`
(printed .348 for .34882). Second sources: Ferrall's replication page
(Tables IX, X) and ruspy (group 4).

Citation: Rust, J. (1987). Optimal Replacement of GMC Bus Engines: An
Empirical Model of Harold Zurcher. *Econometrica*, 55(5), 999-1033.
`paper.bib` key `rust1987optimal`.

Test: `test_rust1987_bus.py`.

With `stage='full'` (Rust's third stage, the joint likelihood of choices
and increments) every BHHH standard error and log-likelihood of Tables IX
and X at beta = .9999 matches the printed digit, and the parameters do in
five of six cells. Two further misprints are recorded in the test: the
pooled 90-bin `theta_30` standard error (printed .0052 for .00528) and the
Table X pooled `theta_33` standard error at beta = 0 (printed .0143, which
repeats the estimate; the data give .0013).

## Einav, Finkelstein and Cullen (2010) Online Appendix Table A2

`sp.efc_welfare` solver with the published Panel B demand and cost
coefficients (rows 1-5: linear, probit, linear through (1, $0), linear
through (0, $800), quadratic through both).

| Statistic | Published | StatsPAI | Source |
| --- | --- | --- | --- |
| Q_eq, P_eq, Q_eff, P_eff, DWL (rows 1-5) | Panel A, 25 numbers | all within the range implied by the rounding of the Panel B coefficients | QJE 125(3), Online Appendix Table A2 |

Citation: `paper.bib` key `einav2010estimating`.

Test: `test_efc2010_appendix_table_a2.py`.

## Six textbook examples: survival, pooled studies, stratified tables, FDR

Data short enough to type in, and the defaults of each function. A value
agrees when it rounds to the printed one.

| Statistic | Published | StatsPAI | Source |
| --- | --- | --- | --- |
| Kaplan-Meier at week 23, 6-MP arm | 0.4482 (0.1346) | 0.44818 (0.13459) | [Rodríguez](https://grodri.github.io/demography/kaplanmeier) (Stata), and the other six times |
| Log-rank, 6-MP against placebo | 16.7929, p = 0.0000417 | 16.79294, 0.00004169 | [O'Brien](https://webpages.math.luc.edu/~tobrien/courses/newab/SurviveHO1.pdf) (SAS), [Reid](https://www.utstat.toronto.edu/reid/sta410/survivalR.pdf) (R) |
| Cox regression, ties as Efron | -1.572125 (0.4124) | -1.572125 (0.412397) | [Rodríguez](https://grodri.github.io/survival/cox) (Stata and R) |
| DerSimonian-Laird mean, tau2, Q, I2 | 0.3582 (0.1052), 0.0373, 12.0033, 58.34% | 0.358229 (0.105244), 0.037311, 12.00325, 58.3446% | [Viechtbauer](https://wviechtb.github.io/meta_analysis_books/borenstein2009.html) (R), on Borenstein et al. (2009), chapter 14 |
| Mantel-Haenszel odds ratio, Berkeley | 0.9046968 (0.7719074, 1.0603298) | 0.9046968 (0.7719074, 1.0603298) | [`mantelhaen.test`](https://www.datanovia.com/learn/biostatistics/categorical/cochran-mantel-haenszel-test-in-r) (R) |
| Benjamini-Hochberg, rejected at q = 0.05 | 4 of 15 | 4 of 15 | Benjamini and Hochberg (1995), section 3.2 |

The trial of 6-MP is that of Freireich et al. (1963), which Cox (1972) used.

Test: `test_published_textbook_examples.py`.
