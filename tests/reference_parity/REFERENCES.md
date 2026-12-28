# Reference Parity — sources and tolerances

This suite does not execute R or Stata in CI (dependency friction) but
validates every StatsPAI estimator against published identification
theory: every DGP is deterministic with a known population parameter,
and estimates must recover truth within a bounded number of standard
errors.

## Tolerance convention

- **4-sigma (`n_sigma=4.0`)**: default for recovery tests.  P(false
  failure under a valid estimator) = 6.3e-5, so flakes are negligible.
  True implementation bias typically exceeds 10 sigma, so the test
  retains full power.
- **Absolute tolerance (`tol=X`)**: used for synth where SEs are
  noisy / not well-defined at the unit-effect level.  Absolute
  tolerance is set by the DGP noise scale.
- **Cross-estimator parity (combined SE)**: for two estimators with
  independent sampling noise, we test `|A - B| <= 4 * sqrt(SE_A^2 + SE_B^2)`.

## DGPs and their population parameters

| DGP fixture | True parameter | Source / derivation |
| --- | --- | --- |
| `did_2x2_data` | ATT = 2.0 | `y = 1 + 0.3t + 0.5T + 2.0*T*t + u + e`; interaction coefficient = 2.0 (Angrist-Pischke MHE Ch. 5). |
| `did_staggered_homogeneous` | ATT = 1.5 | Homogeneous effect; TWFE, CS, SA, Wooldridge target post-period interaction = 1.5. |
| `did_staggered_heterogeneous` | Cohort-specific | Cohort effects 1.0 / 1.5 / 2.0; TWFE biased (de Chaisemartin-D'Haultfoeuille 2020); CS simple-ATT ≈ 1.5. |
| `rd_sharp_data` | ATE@c = 1.0 | Sharp RD with `m_1 - m_0 = 1.0` at `x=0` (Hahn-Todd-van der Klaauw 2001). |
| `rd_fuzzy_data` | LATE = 0.8 | Fuzzy RD, complier share 0.7, outcome jump 0.56, ratio 0.8 (Imbens-Lemieux 2008). |
| `iv_strong_data` | LATE = 1.5 | Binary-Z IV, strong first stage, homogeneous complier effect = 1.5 (Imbens-Angrist 1994). |
| `synth_factor_model_data` | ATT = -5.0 | 2-factor DGP, treated loadings in convex hull of donors; SCM exactly unbiased (Abadie-Diamond-Hainmueller 2010 §3). |
| `matching_cia_data` | ATT = 2.0 | CIA with homogeneous effect; matching / IPW / CBPS / ebalance target ATT = 2.0 (Imbens-Wooldridge 2009). |
| `saturated_data` (`test_ipw_parity.py`, module-scoped) | Closed-form stratified means (sample identity, not a population recovery) | One binary covariate ⇒ logit propensity is saturated, fitted ps = exact cell shares; Hajek/HT ATE/ATT/ATC reduce to stratified-mean identities, tol 1e-9 (Horvitz-Thompson 1952; Hirano-Imbens-Ridder 2003). |
| `randomized_data` (`test_ipw_parity.py`, module-scoped) | ATE = 1.2 | T ⫫ X by construction ⇒ constant population propensity; IPW must collapse to difference-in-means within 4 × combined SE. |
| `overlap_good_data` / `overlap_poor_data` (`test_ipw_parity.py`, module-scoped) | Invariance anchors (no recovery target) | `trim` winsorizes ps via clip: bitwise no-op when all ps ∈ (trim, 1−trim); under poor overlap it caps the max 1/ps weight at exactly 1/trim (trimming motivation: Crump-Hotz-Imbens-Mitnik 2009). |
| `gformula_data` (CSV fixture, `test_gformula_parity.py`) | ATE = 1.2 | Point-exposure linear-additive DGP (`y = 0.5 + 1.2d + 0.8x1 − 0.5x2 + 0.3x3 + e`, logistic confounded D); the default single additive OLS Q is correctly specified, so the g-formula contrast collapses exactly to the OLS treatment coefficient, tol 1e-8 (Robins 1986 g-formula; Hernán-Robins 2020 Ch. 13). |
| `saturated_cell_data` (`test_gformula_parity.py`, module-scoped) | Closed-form standardization (sample identity, not a population recovery) | One binary covariate, saturated Q (cell means): g-formula ATE = `Σ_x (ȳ₁ₓ − ȳ₀ₓ) P̂(X=x)`, ATT uses `P̂(X=x \| D=1)` — hand-computed via groupby, tol 1e-10; additive-OLS value differs by ~0.25, so the anchor is non-tautological (Robins 1986; Snowden-Rose-Mortimer 2011). |
| `saturated_binary_data` (`test_tmle_parity.py`, module-scoped) | TMLE = hand-stratified ATE (sample algebraic identity, not a population recovery) | One binary covariate ⇒ unpenalised-logistic propensity is saturated (fitted g = exact cell shares); the AIPW functional then collapses cell-by-cell to the stratified estimator for *any* within-cell-constant Q, and the targeting step makes the TMLE plug-in equal AIPW — so TMLE = AIPW = g-formula plug-in = stratified ATE (van der Laan-Rubin 2006, doi:10.2202/1557-4679.1043, bib `vanderlaan2006targeted`). Tol 1e-9; worst observed 7.1e-13 over 5 calibration seeds (no cross-fitting: SuperLearner predicts from full-data refits). |
| `tmle_data.csv` (`_fixtures/`, seed 7321, `test_tmle_parity.py`) | SATE (risk difference) ≈ 0.1643 | Binary-outcome confounded DGP (`_generate_tmle_data.py`); truth recomputed in-test from the DGP's potential-outcome probabilities using only the CSV columns. Naive risk difference is ≈ 6 sigma biased; TMLE with the correctly-specified logistic Q recovers within 4 sigma. The same CSV drives the EIF-zero anchor: mean of the efficient influence curve at the TMLE estimate ≤ 1e-8 (bound derived from the Newton stopping rule \|delta\| < 1e-8; observed ≈ 2e-17), with nuisances reconstructed independently via deterministic sklearn refits. |
| TMLE SE-sanity MC DGP (`test_tmle_parity.py`, seeds 9000–9029) | ATE = 1.0 | 30 replications × n=500, linear outcome + logistic propensity; the influence-curve SE must lie within 3x of the Monte-Carlo SD (observed ratio 0.95) and the MC mean must recover 1.0 within 4·SD/√30. |
| forest CATE DGP (`test_forest_rate_honest_parity.py`) | `honest_variance` identity + constant ATE = 3.0; `rate` AUTOC sign | `sp.honest_variance`: point `ate == mean(forest.effect(X))` exactly (1e-12); on a homogeneous τ=3.0 DGP the mean CATE recovers 3.0 within ±0.3. `sp.rate` (Yadlowsky et al. 2023): under strong heterogeneity `τ(x)=1+2x0` AUTOC>0 with CI excluding 0 (correct prioritisation); under a constant effect AUTOC~0 with CI containing 0. RATE/TOC not bit-portable ⇒ sign/null anchor. |
| geo-lift synthetic-control DGP (`test_geolift_parity.py`) | ATT = 4.0 (and 0.0) | Treated market = `0.5·A + 0.5·B` exactly in the pre-period, so a perfect synthetic control exists; a known additive post-period lift of 4.0 is recovered to 1e-6, and a no-lift panel returns ATT ≈ 0 (Abadie-Diamond-Hainmueller 2010). |
| BCF factor-exposure DGP (`test_bcf_factor_exposure_parity.py`) | total ATE = 3.0 (F1=2.0, F2=1.0) | With one-hot supplied loadings selecting two exposures carrying known median-split binary effects (2.0, 1.0): exact adding-up identities `total_mixture_ate == Σ per-factor ate` and `total_se == √(Σ se²)` (1e-9), plus per-factor and total recovery of the planted effects within a BCF band (±0.3 / ±0.4). |
| Bayesian synthetic-control DGP (`test_bayes_synth_parity.py`, PyMC) | ATT = −5.0 | Treated unit = `0.5·A + 0.5·B` (+ small noise) in the pre-period; the Dirichlet-simplex posterior recovers the injected −5.0 post-period ATT within the sampler band (±0.6), donor weights sum to 1, and the HDI brackets the posterior mean. Skips when the optional PyMC extra is absent. |
| BLP calibration DGP (`test_calibration_test_parity.py`) | HTE detection (β₂ > 0) | On a strong-heterogeneity DGP `τ(x)=1+2x0`, the Chernozhukov-Demirer-Duflo-Fernández-Val-Newey best-linear-predictor test's differential-forest-prediction slope β₂ is significantly positive (p<0.01) — the forest ranking captures the real HTE — and the calibration slope β₁ (mean-forest-prediction) is a positive O(1) quantity; `sp.test_calibration` returns a bit-identical frame. The null (constant-effect) case is *not* pinned: the differential-prediction test has finite-forest size distortion, so only positive detection is a reliable anchor. |
| Gavrilova-Langorgen-Zoutman simulation (`test_panel_forest_recovery.py`, seed 4321) | CATT = 10 (`x1 = 1`), 1 (`x1 = 0`) | Workers in 120 firms, firm-level treatment, two periods; the design of [gavrilova2025difference], Appendix C. `sp.did_forest` group mean CATEs within 0.5; overall ATT within 3.5 cluster SE of `1 + 9 share(x1 = 1 | treated)`. |
| FE-selection staggered panel (`test_panel_forest_recovery.py`, seed 2) | tau = 1.5 | Adoption cohort determined by the unit effect `alpha_i`; `sp.causal_forest(fe="twoway")` mean OOB CATE on treated rows within 0.15, pooled forest off by > 0.5 [kattenberg2023causal]. |
| FE-forest imputation inference (`test_fe_forest_imputation_recovery.py`, seeds 0-59, `-m slow`) | mean true effect over treated cells (overall and by `x1 > 0`) | Staggered adoption selected on the unit effect, effects `(1 + x1)(1 + 0.2 e)` or constant: imputation ATT unbiased (|mean error| < 0.03) while the mean forest prediction is shrunk (< -0.1); ATT and group-ATT 95% intervals cover >= 88%; the imputation calibration test rejects a constant effect <= 15% and detects heterogeneity >= 90% [borusyak2024revisiting; chernozhukov2025generic]. |
| Constant-effect RCT (`test_panel_forest_recovery.py`, seed 12) | tau = 1 (no heterogeneity) | `sp.calibrate_cate`: OOB calibration slope not significant (one-sided p > 0.05), calibrated predictions less dispersed than raw ones, mean within 0.15 [chernozhukov2025generic]. |
| Clustered GRF operators (`test_grf_cluster_operator_parity.py`) | grf 2.6.1 / sandwich 3.1.1 outputs given fixed forest outputs | StatsPAI OOB predictions and nuisances injected into a grf object; `test_calibration`, `average_treatment_effect` (all/treated/control/overlap), `best_linear_projection` with clusters and equalized cluster weights, and `vcovCL` HC0-HC3 match to rtol 1e-9 (observed <= 8.5e-15). Operator parity only: the forest itself is graded T3 in `test_grf_engine_statistical_parity.py`. |
| Not-yet-treated control sets (`test_cs_notyet_cutoff_parity.py`) | R `did` 2.3.0 `att_gt` | `sp.callaway_santanna(control_group="notyettreated")` ATT(g,t) and SE, panel and repeated cross-section, universal/varying base, anticipation 0/1, with and without covariates: rtol 1e-8 (observed 3.6e-12 / 8.9e-11). |
| Response-type IV models (`test_oct2026_correctness_fixes.py`, 40 + 20 Dirichlet draws) | sharp ATE bounds = optimum of the linear program over the 16 (compliance type) x (outcome response type) cells | `sp.balke_pearl` `lower` / `upper` equal the LP solved with `scipy.optimize.linprog` on the same cell shares, tol 1e-9 (observed 1e-16), and contain the true ATE; with the defier cells set to zero the `*_monotone` fields equal the LP under the no-defier constraint. The reference shares no code with the closed form. A hand-computed one-sided-noncompliance case gives [0.26, 0.46]. |
| Two-score RD, treated when both scores cross (`test_oct2026_correctness_fixes.py`) | jump = 0.8 (and 0.0) | `y = 0.8*1{x1>=0, x2>=0} + 0.5 x1 + 0.3 x2 + e`; `sp.rd_multi_score` and its alias `sp.multi_score_rd` within 4 sigma, and equal to each other exactly. |
| Staggered panel, exposure longer than the window (`test_oct2026_correctness_fixes.py`) | ATT = 2.0, no pre-trend | Cohorts at t = 4, 6 and a never-treated third over 8 periods; `sp.design_robust_event_study` recovers 2.0 within 4 sigma for `lags` = 2, 3, 4 and the lead is zero. The rows beyond `lags` (200 at `lags=2`) are counted in `diagnostics`. |
| Two-cohort cluster rollout (`test_oct2026_correctness_fixes.py`, seeds 0-29) | ATT = 1.5 at every event time | `sp.cluster_staggered_rollout` event-time ATTs equal the never-treated 2x2 contrasts computed by pivot (1e-12); each post event time within 4 bootstrap SE of 1.5; mean of `overall_att` over 30 seeds within 4 MC SE. |
| Angrist-Rokkanen style extrapolation (`test_oct2026_correctness_fixes.py`, seeds 0-29) | effect = 3.0; SE calibration | `Y = 1 + 2Z + 3D + e`, `X = Z + v`, `D = 1{X >= 0}`: `sp.rd_extrapolate` mean within 4 MC SE of 3.0, mean reported SE within [0.6, 1.6] of the MC SD (it was 0.2), coverage >= 0.8. |
| Binary-IV validity (`test_oct2026_correctness_fixes.py`, seeds 0-23) | size <= alpha, power > 0 | Valid instrument against `y + 2z` (exclusion violated): `sp.kitagawa_test` rejects at most 3 of 24 valid samples and at least 40% of the violated ones (observed 0 and 72%). |
| Closed-form identities (`test_closed_form_identities.py`) | sample identities, not population recoveries | Hand formulas or statsmodels / scipy reference fits on the same data, tol 1e-8 to 1e-12: `diversity_index` (Shannon, Simpson family, Hill numbers), `optimal_design` (two-sample z-test n, design effect `1 + (m-1) ICC`), `randomize` (within-stratum balance), `policy_targeting`, `rwd_rct_concordance`, `copula_sensitivity`, `partial_corr_pvalue` (Fisher z), `propensity_score` (logit MLE), `trimming`, `partial_identification` (Manski), `cluster_matched_pair`, `negative_control_outcome` / `_exposure` (OLS with HC1), `rdplacebo` and `rdbwsensitivity` (rows equal `sp.rdrobust`), `cate_by_group`, `te_rank` / `te_summary`, `yun_nonlinear` and `disparity_decompose` (adding-up), `ppi_mean` (untuned estimator and SE). |
| Ibragimov-Mueller group t-test (`test_ibragimov_mueller_closed_form.py`, committed `ivreport_fx.csv`, 12 regions) | sample identity, not a population recovery | No package implements the test, so there is no cross-package reference: `sp.ibragimov_mueller` equals numpy least squares / 2SLS in each region followed by `scipy.stats.ttest_1samp` on the 12 estimates (estimate, SE, t, p, interval, 1e-10), OLS and IV, two nulls and two levels; group standard-error options do not change it. |
| Frontier recoveries (`test_frontier_known_truth_recovery.py`) | planted parameter per test, 4 sigma | One simulated design per estimator with its assumptions holding: `did_misclassified`, `cohort_anchored_event_study`, `overlap_weighted_did`, `cs_jackknife`, `dnc_gnn_did`, `double_negative_control`, `proximal_regression`, `zero_first_stage`, `inward_outward_spillover`, `network_hte`, `rd_lasso`, `rd_flex`, `rdit`, `kink_unified`, `ppi_mean`, `ppi_ols`, `a_learning`, `snmm`, `q_learning`, `opreg` / `levpet` / `acf` (elasticities 0.6, 0.3 on a scalar-unobservable panel where OLS is off by more than 0.1), `mr_clust`, `causal_bandit`. Where no SE is reported the band is 4x the across-seed SD, quoted in the test. Coverage anchors for `conformal_counterfactual`, `conformal_continuous`, `conformal_debiased_ml`, `conformal_density_ite` (>= 0.87 at nominal 0.90 on fresh draws); graph recovery for `icp`, `pcmci`, `lpcmci`, `dynotears`; familywise error for `westfall_young` (<= 9 of 80 under the global null). |
| CUPED design (`test_cuped_known_truth.py`, seeds 100-499) | effect = 0.3; variance ratio 1 - rho^2 = 0.36 | `sp.cuped` equals the adjusted difference in means with the pooled slope (1e-12) and `sp.difference_in_means` on the adjusted outcome; over 400 draws the mean is within 4 MC SE of 0.3, the variance ratio within 0.02 of 0.36, and 0.95 lies inside the 99% Wilson interval of the 95% CI coverage. No reference implementation exists. |
| Normal-mixture SPRT (`test_msprt_known_truth.py`) | closed-form mixture likelihood ratio; always-valid level | `sp.msprt_lambda` equals the defining integral over the N(theta0, tau^2) mixing density (quadrature, rel 1e-9); with known sigma the continuously monitored `sp.msprt` rejects a true null at most alpha + 3 MC SE (400 draws) and its confidence sequence covers the truth at every look at least 1 - alpha - 3 MC SE. S-level Monte Carlo, not parity. |
| Simulated method of moments (`test_smm_known_truth.py`) | sample mean and SD; N(0.5, 1.5^2); AR(1) MLE | With standardised draws `sp.smm` returns the method-of-moments estimate (1e-10) and `sp.gmm`'s SE times sqrt(1 + 1/S) (1e-6); with iid draws the ratio holds to 2%; an AR(1) by SMM agrees with its MLE within one SE; at S = 1 the corrected 95% intervals cover at a rate whose 99% Wilson interval contains 0.95 (1,000 draws) while the uncorrected ones exclude it. |
| Expected instrument (`test_expected_instrument_known_truth.py`) | closed-form mu_i and Var(z_i) | Bernoulli share instrument: the simulated `mu` converges at the 1/sqrt(S) rate (chi-square screen on independent rows) and the reported MC SE is within 15% of sqrt(Var/S); fair coins give mu = 0.5; within-stratum permutation gives the stratum mean exactly per draw. |
| Two-stage randomisation (`test_two_stage_interference_enumeration.py`) | Hudgens-Halloran estimands by exact enumeration | Every assignment of a six-group design whose potential outcomes violate stratified interference: `sp.two_stage_interference` estimates are unbiased (1e-12), the expected variance estimate exceeds the randomisation variance by exactly S^2 / N (1e-12) and equals it for constant group effects; the public function equals the enumerated transcription (1e-12). |
| Pooled price ratio (`test_pooled_price_ratio_closed_forms.py`) | hand-worked discrete case; uniform and Beta(2, 30) conditional means | `sp.pooled_price_ratio` curve and t80 exact on the discrete case (1e-12), against E[P \| P >= r] = (r + b) / 2 for the uniform (1e-4) and the incomplete-beta closed form for t80 (2e-3, grid discretisation); weights equal duplicated rows (1e-12). |
| Risk-class selection (`test_risk_class_selection_known_truth.py`) | DGP satisfying the model's Assumptions 1-5 with closed-form risks | `sp.risk_class_selection` recovers the DGP parameters and the population t80 of every scenario at n = 1e5 (about 4 sampling SE); Scenario 1 equals `sp.pooled_price_ratio` on the class, Scenario 2 equals `sp.probit` predictions (1e-9), r2_future = R2c reproduces Scenario 2 (1e-12). |
| Placebo event dates (`test_placebo_dates_known_truth.py`) | treated-date distribution; zero effect | `sp.assign_placebo_dates`: the proportional allocation reproduces the treated frequencies exactly, independent draws are within 4 binomial SE of them, and an event study of treated against placebo-dated units on a no-effect panel with convex calendar effects is within 4 SE of zero at every event time (dates from a different distribution give \|z\| > 10). |
| TVP-VAR with stochastic volatility (`test_tvp_var_sv_parity.py`, `_fixtures/tvp_var_sv.csv`) | own-lag coefficient drifting 0.2 to 0.8; first shock SD doubling halfway | `sp.tvp_var_sv` posterior bands cover the true coefficient and volatility paths (>= 0.85 / 0.9 of periods) and the medians track them; the default prior shrinks the drift away. The comparison with `bvarsv::bvar.sv.tvp` 1.1 on the same file is a stochastic screen (S), not parity. |
| Text-borne confounding (`test_oct2026_third_pass.py`, seeds 0-11) | effect = 1.0 (raw contrast 1.8) | `sp.text_treatment_effect` with 256 hash buckets is within 4 SE of 1.0 on each of 4 seeds and within 0.08 on average; with 20 buckets the documented collision bias remains (mean > 1.03). |

> **Published certified-value fixtures** (NIST StRD linear regression) live in
> `tests/numerical_accuracy/`, not here — they certify numerical accuracy
> against multiple-precision certified values rather than recover a DGP or align
> with R/Stata, and are deliberately kept out of the JSS reference-parity count.

## Frozen R-value fixtures (true cross-package parity)

Some estimators are pinned to *exact* R numbers (not just DGP recovery).
Each ships a deterministic data CSV, a `_generate_*.R` script that
produces the reference JSON, and a frozen `*_R.json` with the R output.
The test asserts coefficient/SE equality to a tight tolerance.

| Fixture | sp entry point | R reference | Tolerance |
| --- | --- | --- | --- |
| `marginaleffects_R.json` / `marginaleffects_data.csv` | `sp.predictions` / `sp.avg_predictions` / `sp.comparisons` / `sp.avg_comparisons` / `sp.slopes` / `sp.avg_slopes` / `sp.hypotheses` | `marginaleffects` 0.32.0 (GPL-3, run as a black box; written by `_generate_marginaleffects_R.R` on the data of `_generate_marginaleffects_data.py`) | estimates 1e-8, standard errors 2e-5 (slopes 1e-6 / 2e-4): the reference differentiates numerically. GLMs fitted at `epsilon = 1e-14`; probit compared with `information='expected'` (R `glm`'s covariance) |
| `hdfe_*` | `sp.hdfe_ols` | `fixest::feols` two-way FE + cluster | coef 1e-4, cluster SE 5% |
| `rdlocrand_R.json` / `rdsenate.csv` | `sp.rdrandinf` / `sp.rdwinselect` / `sp.rdpower` / `sp.rdsampsi` | `rdlocrand::rdrandinf` and `rdlocrand::rdwinselect` 2.0 (regenerated unchanged under 3.0, 2026-10-05), `rdpower::rdpower` 3.0 (Cattaneo, Titiunik & Vazquez-Bare) | `rdrandinf` observed statistic + asymptotic p-value 1e-8 (observed 2.3e-15); `rdwinselect` window grid 1e-12 (observed 0) and per-window counts `Nl`/`Nr` exact; `rdpower` robust bias-corrected SE + power 1e-8 (observed 4.2e-14); `rdsampsi` required sample sizes are integers and asserted as **exact** equality. Randomization p-values are **not** pinned — they are draws from R's Mersenne stream — and are checked by sampling behaviour instead |
| `rdpower_R.json` / `rdsenate.csv` | `sp.rdpower(data=)` / `sp.rdsampsi(data=)` | `rdpower::rdpower` and `rdpower::rdsampsi` 3.0 (GPL-3, run as a black box; written by `_generate_rdpower_R.R`) | robust bias-corrected SE and power 1e-9 (observed ~1e-12) on 10 cells (p = 2, uniform/HC1, cutoff, alpha, msetwo, user h); window sample sizes `M-`/`M+`/`M` **exact** on 14 cells. One cell records that R's solver does not return (`tau = 0.5`); clean-room spec `docs/dev/cleanroom/rdpower.md` |
| `rdhte_R.json` / `rd_iv_hte.csv` + `rdhte_extra.csv` | `sp.rdhte` / `sp.rdbwhte` / `sp.rdhte_lincom` | `rdhte` 0.2.0 (GPL-3, run as a black box; written by `_generate_rdhte_R.R`) | coefficients, bias-corrected coefficients, robust SEs and covariance 1e-9 (observed <= 3e-12) on 29 cells: HC0-HC3 and CR1, asymmetric windows, `p = 2`, `q = 3`, three kernels, a non-zero cutoff, continuous / 0-1 / three-level categorical moderators, fixed and selected bandwidths; bandwidths 1e-8 (observed <= 1e-11); `rdhte_lincom` estimates, z, CI and joint Wald 1e-9. Clean-room spec `docs/dev/cleanroom/rdhte.md` |
| `rd2d_floor_R.json` / `rd2d_floor.csv` | `sp.rd2d` (location and distance) | `rd2d` 1.0.0 (GPL-3, run as a black box; written by `_generate_rd2d_floor_R.R`) | n = 600 so that the `bwcheck` floors bind in selection and estimation: every `$main` column (estimates and SEs of orders p and q 1e-9, bandwidths 1e-8, effective sample sizes exact) and the covariance of the bias-corrected estimates, on 17 cells (location default / msetwo / imserd / certwo / user h below the floor / radial (SEs excluded: R's documented radial variance scaling) / fuzzy / clusters / unstandardised p = 2; distance default / fuzzy / unknown and known kinks / imserd / certwo / clusters). Clean-room spec `docs/dev/cleanroom/rd2d.md` |
| `yuksel_aydede_causal_ml_R.json` / `yuksel_aydede_{selection,dml,meta,gsynth}.csv` | `sp.regress(robust='hc2')` / `sp.lm_lin` / `sp.match` / `sp.full_match` / `sp.ipw` / `sp.aipw(trim=0)` / `sp.dml` / `sp.iv` / `sp.shrinkage` / `sp.metalearner` / `sp.gsynth(treat=)` / forest `average_treatment_effect(subset=)` | `estimatr` 2.0.0, `MatchIt` 4.7.2 + `optmatch` 0.10.8, `sandwich` 3.1.1, `hdm` 0.3.2, `glmnet` 4.1.10, `AER` 1.2.16, `gsynth` 1.4.0 (`fect` 2.4.1), `grf` 2.6.1 | HC2 / Lin / subclassification / nearest, Mahalanobis and caliper matching / PLR and PLIV with `rlasso` / `gsynth` without covariates / subset averages on grf's own forest outputs 1e-9; Hajek IPW, unclipped AIPW, `gsynth` with covariates (0 to 3 factors, staggered) 1e-8; `glmnet` lasso and ridge predictions 1e-8 absolute under the stated penalty mapping. **Not pinned:** the full-matching estimate from StatsPAI's own sets (optmatch rounds distances; total distance is asserted `<=` and the estimate screened at 5%), and the bootstrap SE of `gsynth` (random on both sides, screened within a factor 0.6 to 1.6) |
| `glmnet_R.json` / `glmnet_{tall,wide,binomial,low,low_binomial}.csv` | `sp.glmnet` | `glmnet::glmnet` and `cv.glmnet` 4.1-10 at `thresh = 1e-14` (written by `_generate_glmnet.R`) | penalty path 1e-10 and equal length (including where it stops); coefficients 1e-6 absolute, 5e-5 on the design with more predictors than rows; deviance explained 1e-7; `cvm` / `cvsd` 1e-4 relative; `lambda.min` / `lambda.1se` 1e-10 (the same grid point). **Not pinned at parity:** the lasso at a penalty of 0.001 on the 40 x 60 design, where `glmnet` is 1e-3 from the minimiser (compared at 5e-3; the StatsPAI fit is checked against the subgradient conditions) |
| `ctree_R.json` / `ctree_{reg,multi,small}.csv` | `sp.ctree` | `partykit::ctree` 1.3.0 (written by `_generate_ctree.R` on the data of `_generate_ctree_data.py`) | tree shape, split variables, cut points, level sets, terminal node and prediction of every row exact; test statistics 1e-9 relative; adjusted p-values 1e-7 relative. **Not implemented:** the maximum-type test statistic, Monte Carlo p-values, surrogate splits, case weights |
| `panel_match_R.json` / `panel_match_{data,gaps}.csv` | `sp.panel_match` | `PanelMatch` 3.1.5 (written by `_generate_panel_match_R.R` on the data of `_generate_panel_match_data.py`; GPL-3, used as a black box) | matched sets, refinement weights (none / Mahalanobis / diagonal / propensity weighting and matching), point estimates at every lead for ATT / ATC / ART / ATE, conditional and unconditional analytic SEs, covariate balance and placebo estimates 1e-10 absolute. **Documented departures:** sets whose controls violate `forbid_treatment_reversal` (R keeps their original controls when all violate, and in one grid case even when some do not), the placebo estimate for treated observations near the panel end (R drops the `t-1` outcome), ATC propensity weighting (R uses the reciprocal odds, which worsens balance; `atc_ps`), `ps_match` controls whose score ties the treated one (R drops them; `psm_ties`), CBPS refinement (sp.cbps's ATT fit); bootstrap SEs screened only. `sp.panel_match` is a clean-room implementation (2026-10-20): written from the paper, the PanelMatch documentation and these outputs, without reading PanelMatch source |
| `bacon_controls_R.json` / `bacon_controls.csv` | `sp.bacon_decomposition(covariates=)` | `bacondecomp` 0.1.1 (MIT; written by `_generate_bacon_controls_R.R` on the data of `_generate_bacon_controls_data.py`) | Omega, the within estimate, TWFE with controls 1e-12; every pair's weight 1e-12 and estimate 1e-10, types exact; identity TWFE = Omega beta_w + (1 - Omega) sum(weight x estimate) |
| `xtevent_extensions_Stata.json` / `xtevent_binary.csv` | `sp.xtevent(trend=, proxy=)` | Stata `xtevent` 3.1.0 (SSC; `_generate_xtevent_extensions_Stata.do`, data from `_generate_xtevent_binary_data.py` and the base xtevent fixture) | every event-time and proxy coefficient, SE, N and the normalised event times 1e-9 for trend (GMM, OLS) and proxy IV (selected lead, given leads, two proxies, external instrument, cluster). **Documented departure:** Stata's trend covariance when the trend starts after the window start (reproduced exactly by its misplaced weights) |
| `gsbounds_Stata.json` | `sp.group_sequential` | Stata 18 `gsbounds` (`_generate_gsbounds_Stata.do`, run with `intpointsscale(60) infotol(1e-12)`) | every efficacy and futility critical value and the information ratio 1e-6 relative (observed 3e-7) on 117 designs: classical O'Brien-Fleming / Pocock / Wang-Tsiatis and Lan-DeMets error-spending (OBF-, Pocock-type, Kim-DeMets, Hwang-Shih-DeCani) bounds, efficacy only, futility only, nonbinding and binding futility, two-sided / upper / lower. **Documented departure:** the far-tail first look of error-spending OBF with information fractions (0.1, 0.3, 0.4, 1), where Stata's numerical root (6.9913410) misses the closed form (6.9913517); compared on the probability scale (2e-16). At Stata's default `infotol(1e-6)` its futility bounds are up to 3e-5 from the exact solution |
| `gsdesign_ess_Stata.json` | `sp.group_sequential` (`expected_info_h0/h1` × `n_fixed`) | Stata 18 `gsdesign onemean ..., nfractional` (`_generate_gsdesign_ess_Stata.do`, `intpointsscale(60) infotol(1e-12)`) | `r(ESS0)` / `r(ESS1)` 1e-7 relative on the efficacy-only and binding designs of 16. **Documented departure:** nonbinding futility designs, where Stata adds efficacy crossings with futility ignored to futility crossings with futility followed (the weights sum to more than one; its futility-only ESS1 exceeds `N_max`); ours follows the futility rule. The test rebuilds Stata's figure from our crossing probabilities to 1e-7 and checks ours by an identity and a simulation |
| `wyoung_Stata.json` / `wyoung_strata.csv` / `wyoung_cluster.csv` | `sp.westfall_young` | Stata `wyoung` (Reif, SSC 2025-01-10; licence not stated, used as a black box; `_generate_wyoung_Stata.do`, `permute(treat)`, `reps(20000)`, data from `_generate_wyoung_data.py`) | coefficients, HC1 / CR1 t-statistics and analytic p-values 1e-12 on a stratified (`i.stratum`, robust) and a cluster-randomized (`cluster()`) design; the Westfall-Young adjusted p-values, exact here (all 4,900 / 924 assignments enumerated) and a 20,000-draw Monte Carlo estimate in wyoung, within 4 Monte Carlo SEs (S-level screen; observed within 1 SE) |
| `dml_did_doubleml.json` / `dml_did_doubleml.csv` | `sp.dml_did` | Python `doubleml` 0.11.3 `DoubleMLDID` and `DoubleMLDIDCS` (written by `_generate_dml_did_doubleml.py`, not R) | estimate and standard error 1e-8 with a shared fold column and linear / unpenalised-logit learners, panel and repeated cross-sections, both scores, with and without in-sample normalisation (observed 2e-15) |
| `eivreg_stata.txt` / `eivreg_data.csv` | `sp.eivreg` | Stata 18 `eivreg` (StataNow 18 MP; `_generate_eivreg_Stata.do`, data from `_generate_eivreg_data.py`) | coefficients, SEs, F, R-squared and root MSE 1e-6 relative (observed 5e-15) on unweighted, `[aw=]`, `[fw=]` and zero-weight designs |
| `positive_correlation_ordered_Stata.json` / `positive_correlation_ordered_data.csv` | `sp.positive_correlation_test(method='residuals')` with ordered outcomes | Stata 18 `oprobit` / `probit` + generalized residuals built from `e(b)` (`_generate_positive_correlation_ordered_Stata.do`, data from `_generate_positive_correlation_ordered_data.py`; tight ML tolerances) | score, variance, W and correlation within 4e-10 (1.3e-15 with a binary claim; `oprobit` fit 2e-16) |
| `private_info_bound_Stata.txt` / `private_info_bound_Stata_rows.csv` / `private_info_bound_data.csv` | `sp.private_info_bound` | Hendren's own `makem.do` loop body (Econometrica supplement 10931) in Stata 18 (`_generate_private_info_bound_Stata.do`, data from `_generate_private_info_bound_data.py`; tight probit ML tolerances) | bound 2e-11, Wald statistic 1e-11, per-row m_Z 1e-10, probit and linear |
| `positive_correlation_test_Stata.json` / `positive_correlation_test_data.csv` | `sp.positive_correlation_test(method='biprobit')` | Stata 18 `biprobit` (`_generate_positive_correlation_test_Stata.do`, data from `_generate_positive_correlation_test_data.py`) | log likelihood and LR 1e-12; rho and athrho 1e-8 (observed 1.6e-9); athrho SE and clustered Wald 1e-8 (observed 2e-10) |
| `spatial_treatment_R.json` / `spatial_treatment_{units,locations}.csv` | `sp.spatial_treatment` | Pollmann's spatialTreat-example (R + Rcpp, MIT, commit a73bca9; the method author's own code, downloaded by `_generate_spatial_treatment_R.R`, data from `_generate_spatial_treatment_data.py`) | estimate, both means, SE and variance components 1e-9 relative on two designs |
| `simex_R.txt` / `simex_data.csv` | `sp.simex` | R `simex` 1.8 (GPL, run as a black box; `_generate_simex_R.R`) | stochastic screen (S), not parity: every coefficient and jackknife SE within 5 SD of the simulation difference, from an 8-seed study |
| `regcmd_Stata.json` / `regcmd_R.json` / `regcmd_{cs,wild}.csv` (+ committed `textbook_{cs,ts}.csv`, `ivreport_fx.csv`) | `sp.intreg` / `sp.heckprobit` / `sp.gologit` / `sp.prais` / `sp.nls` / `sp.mprobit` / `sp.standardize_coefs(scale_y=False)` / `sp.iv_wild_bootstrap` | Stata 18 MP `intreg`, `heckprobit`, `gologit2` 3.2.8 (SSC, private ado tree, black box), `prais`, `nl`, `mprobit`, `regress` / `ivreg2` 4.1.12 on x-only z-scores, `boottest` 4.5.3 after `ivregress 2sls, small` (`_generate_regcmd_Stata.do`, ML fits at `nrtolerance(1e-12)`, `prais` at `tolerance(1e-14)`); R `survival` 3.8.3 `survreg`, `sampleSelection` 1.2.14, `VGAM` 1.1.14, `nls` with `deriv()` + `sandwich` 3.1.1 (`_generate_regcmd_R.R`; data from `_generate_regcmd_data.py`) | intreg / heckprobit (oim, robust, cluster, `[pw=]`, `[pw=]` + cluster) 1e-9 vs Stata (observed 5e-11), survreg observed information 1e-9, sampleSelection Newton-Raphson 1e-8, its BHHH covariance rebuilt from our OIM and robust fits 1e-7; gologit2 / VGAM 1e-6 (observed 4.4e-7: both references stop at a score of ~3e-5, ours at 6e-8, asserted); prais 30 cells 1e-9 (observed 2.5e-15); nls vs R 1e-8 at `tol=1e-12`, vs Stata `nl` SE 1e-6 (forward differences); mprobit coefficients 1e-8, SE 1e-6 (observed 2.8e-7); WRE p-values exact over 4,096 enumerated sign vectors, t 1e-9, confidence bounds 0.02 SE. **Documented departures:** survreg's dfbeta-based robust variance does not reproduce the score sandwich on interval-censored rows (not used); boottest's confidence bounds are not the exact edges of {p > alpha}; its default grid cuts the second piece of the weak-IV d1 set at 1.664 where its own p is 0.063 (with a wide grid, `wre_disjoint_Stata.json`, both pieces within 0.02 SE of `ci_set`, and its p crosses alpha within 1e-6 of each of our edges) |
| `simex_det_R.txt` / `simex_det_data.csv` / `simex_det_{draws,mc}.csv.gz` / `simex_det_factor_{data.csv,mc.csv.gz}` | `sp.simex(variance='asymptotic')`, `sp.simex(misclassification=)`, jackknife | R `simex` 1.8 `simex(asymptotic=TRUE)` / `mcsimex` (GPL, run as a black box on shared draws; `_generate_simex_det_R.R`, inputs from `_generate_simex_det_data.py`) | T2 deterministic: estimates and asymptotic SEs 1e-12 relative (observed 8e-15), jackknife SEs 1e-8 (observed 1.7e-9; R glm covariance at the pre-update weights), rational extrapolant 1e-6 (observed 2.9e-7; R nls stop rule); MC-SIMEX for a 3-level factor (observed 1.6e-14) |
| `noisy_covariates_adh_R.json` (+ fetched Zenodo zip) | `sp.noisy_covariates(estimand='partially_linear_iv', weights=...)` (weighted fit is the default with weights; data from `sp.datasets.china_shock`) | Agarwal-Singh replication code `rrr_iv` (Zenodo 10.5281/zenodo.19866751, CC-BY-4.0; `_generate_noisy_covariates_adh_R.R`, inputs from `_generate_noisy_covariates_adh_data.py`) | estimate and SE 1e-12 relative on standardised covariates (observed 1e-15), 1e-8 on raw covariates (observed 5e-12 to 2.6e-10; the R reference itself moves 1.8e-11 across platforms); the published noisy rows are an S screen |
| `rdhonest_R.json` | `sp.rd_honest` | `RDHonest::RDHonest` 1.0.1.9000 (Armstrong & Kolesar) | estimate / std.error / maximum.bias / conf.low / conf.high 1e-9 at fixed bandwidth; 1e-6 when bandwidth and curvature bound `M` are selected (optimisation path differs across implementations) |
| `rdmulti_R.json` | `sp.rdmc` | `rdmulti::rdmc` 2.0.0 (Cattaneo, Titiunik, Vazquez-Bare & Keele) | per-cutoff coefficients, robust coefficients, robust SEs and the pooled weighted estimate 1e-9; selected bandwidths 1e-5 |
| `linear_model_extensions_R.json` / `linear_model_extensions_Stata.csv` / `linear_model_extensions.csv` | `sp.gee` / `sp.ridge` / `sp.boxcox` / `sp.best_subset` / `sp.gam`; `sp.stepwise(start=)`, `sp.regress(robust='hc4')`, `sp.glm(link='cauchit')`, `sp.qreg(weights=, vce='ker')`, `sp.cox(robust=, cluster=, strata=)` under tied times, `sp.kaplan_meier(conf_type=)`, `sp.estat(..., 'leverage')` | R 4.5.2: `gee::gee` 4.13.30, `MASS::lm.ridge` / `MASS::boxcox` 7.3.65, `leaps::regsubsets` 3.2, `mgcv::gam` 1.9.3 with `bs = "ps"`, `"tp"`, `"re"` and `te()`, and `summary.gam` for the term tests, `stats::step`, `sandwich::vcovHC` 3.1.1, `quantreg::rq` 6.1, `survival::coxph` / `survfit` 3.8.3. Stata 18: `xtgee`, `boxcox`, `stcox`, `sts` | 1e-9 against R on closed forms and convex problems (1e-8 on weighted quantile fits, 1e-6 on the cauchit GLM, which R iterates to its own tolerance); 1e-6 against Stata, its convergence tolerance. `sp.gee(corstr='ar1')` is checked against `xtgee, corr(ar 1)` and `sp.gee(corstr='ar-m')` against `gee`'s `AR-M` (two different moment estimators of the AR(1) parameter) |
| `linear_model_extensions_R.json` / `linear_model_extensions_Stata.csv` / `linear_model_extensions.csv` | `sp.gee` / `sp.ridge` / `sp.boxcox` / `sp.best_subset`; `sp.regress(robust='hc4')`, `sp.glm(link='cauchit')`, `sp.qreg(weights=, vce='ker')`, `sp.cox(robust=, cluster=, strata=)` under tied times, `sp.kaplan_meier(conf_type=)`, `sp.estat(..., 'leverage')` | R 4.5.2: `gee::gee` 4.13.30, `MASS::lm.ridge` / `MASS::boxcox` 7.3.65, `leaps::regsubsets` 3.2, `sandwich::vcovHC` 3.1.1, `quantreg::rq` 6.1, `survival::coxph` / `survfit` 3.8.3. Stata 18: `xtgee`, `boxcox`, `stcox`, `sts` | 1e-9 against R on closed forms and convex problems (1e-8 on weighted quantile fits, 1e-6 on the cauchit GLM, which R iterates to its own tolerance); 1e-6 against Stata, its convergence tolerance. `sp.gee(corstr='ar1')` is checked against `xtgee, corr(ar 1)` and `sp.gee(corstr='ar-m')` against `gee`'s `AR-M` (two different moment estimators of the AR(1) parameter) |
| `ness_causal_ai_R.json` / `ness_categorical.csv` / `ness_gaussian.csv` / `ness_three_causes.csv` / `ness_latent.csv` | `sp.dag(...).implied_independencies` / `.test_implications` / `.adjustment_sets`; `sp.bayes_net`; `sp.identify` and `.estimate`; `sp.identify_counterfactual`; `sp.pc_algorithm`; `sp.fci` | R 4.5.2: `dagitty` 0.3.4 (`impliedConditionalIndependencies`, `localTests(type = "cis.chisq")`, `adjustmentSets`, `instrumentalVariables`), `bnlearn` 5.2.1 (`ci.test` with `x2-adf` and `mi-adf`, `bn.fit`), `pcalg` 2.7.12 (`pc` and `fci`, `skel.method = "stable"`), `causaleffect` 1.3.15 (`causal.effect`), `cfid` 0.1.8 (`identifiable`) | 1e-10 on chi-square and G statistics, p-values, table cells and probabilities; degrees of freedom, sets of independencies, adjustment sets, instruments, identification verdicts (interventional on seven graphs, counterfactual on eight queries), skeletons, separating sets, the Gaussian CPDAG and three partial ancestral graphs (every edge mark) compared for equality. The orientation of the categorical file is not compared: two colliders claim one edge there and implementations resolve the clash differently |
| `panel_*` | `sp.panel(method='fe'/'re'/'between')` | `plm` within / Swamy-Arora RE / between (Croissant & Millo 2008, *JSS* 27(2), doi:10.18637/jss.v027.i02) | coef 1e-5, classical SE 1e-5, cluster SE 2e-4 |
| `count_quantile_*` | `sp.poisson` / `sp.nbreg` / `sp.qreg` / `sp.tobit` | `glm(poisson)` / `MASS::glm.nb` / `quantreg::rq` / `AER::tobit` | coef 1e-5, model SE 1e-4, qreg coef 1e-4 (SE not pinned) |
| `zeroinfl_*` | `sp.zip_model` / `sp.zinb` | `pscl::zeroinfl` (Zeileis-Kleiber-Jackman 2008, *JSS* 27(8), doi:10.18637/jss.v027.i08) | ZIP coef+SE 1e-4, ZINB coef+theta 1e-3 |
| `sdid_*` | `sp.sdid` | `synthdid` R package (Arkhangelsky et al. 2021, *AER* 111(12):4088-4118, doi:10.1257/aer.20190159) on `sp.california_prop99()` | estimate 1e-6 (SE not pinned — placebo randomisation) |
| `ipw_*` | `sp.ipw` | base R `stats::glm(t ~ x1 + x2, binomial)` + hand-rolled Hajek weighted means (no CRAN packages; valid because `sp.ipw`'s propensity is the unpenalized logit MLE with intercept) | Hajek ATE/ATT estimate 1e-9 (observed ≤ 2e-15; SE not pinned — bootstrap) |
| `gformula_*` | `sp.g_computation` | base R `stats::lm(y ~ d + x1 + x2 + x3)` standardization: `psi = mean(predict(fit, d=1)) − mean(predict(fit, d=0))` (Robins 1986 g-formula; no CRAN packages — model form mirrors the implementation's single additive OLS Q) | psi 1e-8 (observed ≤ 7e-16); bootstrap SE pinned only loosely, ±25% vs R classical OLS SE of `coef d` — bootstrap RNG streams differ across languages, and on this homoskedastic DGP the bootstrap SE targets the same sandwich≈classical quantity |
| `qte_panel_qtet_nocov_R.json` | `sp.panel_qtet` | `qte::panel.qtet` 1.3.1 (Callaway & Li 2019, *Quantitative Economics* 10(4):1579-1618, doi:10.3982/QE935) on `qte::lalonde.psid.panel` | all 19 quantiles abs 1e-8 (observed 6.8e-12); ATT abs 1e-6 |
| `qte_lalonde_panel.csv` | `sp.qdid` | `qte::QDiD` 1.3.1 on `qte::lalonde.psid.panel`, post 1978 / pre 1975 | max deviation / scale < 0.08, sign agreement on large effects, correlation > 0.999 — R's `BMisc::weighted_quantile` optimises a piecewise-linear check function with plateaus |
| `qte21_ddid_R.json` / `qte131_R.json` | `sp.qdid(method='ddid2')` / `sp.qdid(method='mdid', quantile_type=7)` | `qte::ddid` 2.1.0 and `qte::ddid2` 1.3.1 (Callaway, Li & Oka 2018, *Journal of Econometrics* 206(2):395-413, doi:10.1016/j.jeconom.2018.06.008); `qte::MDiD` 1.3.1 with a covariate whose OLS coefficient is zero by construction (1.3.1 MDiD fails without covariates). LaLonde panel 1975 to 1978 and `qte21_synth_panel.csv`; GPL, black boxes | point estimates 1e-10 relative to the curve scale (observed 1e-15; mdid on LaLonde 3.8e-13 from the zero-coefficient residue); bootstrap SEs not compared |
| `qte_firpo_R.json` | `sp.qte(method='firpo_qte'/'firpo_qtt')` | `qte::ci.qte` / `qte::ci.qtet` 1.3.1 (Firpo 2007, *Econometrica* 75(1):259-276, doi:10.1111/j.1468-0262.2007.00738.x) on `lalonde.exp` / `lalonde.psid` | max relative deviation < 0.01 — same optimiser-plateau caveat |
| `matching_lalonde.csv` / `matching_R.json` | `sp.cbps` / `sp.ebalance` / `sp.match` / `sp.optimal_match` / `sp.sbw` / `sp.genmatch` | `CBPS::CBPS` 0.24 (Imai & Ratkovic 2014, *JRSS-B* 76(1):243-263, doi:10.1111/rssb.12027), `ebal::ebalance` 0.2.1 (Hainmueller 2012, *Political Analysis* 20(1):25-46, doi:10.1093/pan/mpr025), `MatchIt::matchit` 4.7.2, `optmatch::pairmatch` 0.10.8, on `MatchIt::lalonde` (614 obs / 185 treated) | `sp.ebalance` ATT rel 1e-5 (observed 3.2e-7); `sp.match` 1:1 and 2:1 PS NN without replacement rel 1e-9; Mahalanobis metric vs `MatchIt:::mahalanobis_dist` rel 1e-10; greedy `m_order='data'`/`'closest'` rel 1e-9; `sp.cbps` ATE (both variants) and ATT/exact rel 5e-3; `sp.match` with replacement (`ties='all'`, `tie_tolerance=1e-5`) vs `Matching::Match` 4.10-15 ATT rel 1e-9 and Abadie-Imbens population SE rel 1e-8 at M = 1 and M = 3; `sp.sbw` vs `sbw::sbw` 1.2 rel 1e-8 under both `bal_std` conventions; `sp.genmatch` kernel agrees with `Matching::Match(Weight = 3)` on all 163 uniquely matched treated units |
| `matching_balance_R.json` / `matching_balance_data.csv` | `sp.propensity_score` / `sp.trimming` / `sp.ps_weights` / `sp.ess` / `sp.energy_distance` / `sp.implied_weights` / `sp.balance_diagnostics` / `sp.ps_balance` / `sp.bal_tab` (s.d.denom and continuous options) / `sp.l1_imbalance`; logit SEs for `sp.pscore` | R 4.5.2: `stats::glm` (`epsilon = 1e-14`), `propensity` 0.1.0 (`wt_*`, `ps_trim`, `ps_trunc`), `halfmoon` 0.2.0 (`ess`, `bal_energy`), `WeightIt` 1.7.0 (`ESS`, continuous `glm` weights), `cobalt` 4.6.2 (`bal.tab`, `col_w_*`), `lmw` 0.0.2, `cem` 1.1.31 (`imbalance(breaks =)`; private library, tcltk removed from its manifest because it does not load without X11). All GPL, run as black boxes; written by `_generate_matching_balance_R.R` | 1e-9 relative (observed 1e-14 to 1e-12); L1 1e-12; probit scores 1e-8 (glm stops at a score of 1e-7; ours is the maximum, asserted). **Documented departures, each asserted:** Crump trimming when the sample equation has several roots (each side returns a root; ours minimises the sample variance objective over all roots, smallest root on a tie; propensity and PSweight pick one by no recoverable rule); continuous-exposure weights (propensity and `WeightIt` glm, equal to 7e-15, use standard normal densities of standardized values on ML scales, i.e. our density ratio times `sd_ML(A) / sigma_ML`, and propensity ignores `.sigma`; both rebuilt from ours to 1e-9); a 0/1 covariate in `balance_diagnostics` / `ps_balance` keeps the sample variance (equal to cobalt with `bin.vars = FALSE`; `bal.tab`'s `p(1 - p)` row rebuilt) |
| `pscore_Stata.json` / `matching_lalonde.csv` | `sp.pscore` | Stata 18 `pscore` (Becker and Ichino, st0026_2, private ado dir `_ado_pscore/`), five specifications (logit / probit, `comsup`, `numblo` 3 / 5 / 8, `level` 0.01 / 0.05 / 0.1); written by `_generate_pscore_Stata.do` | blocks, common-support flags and the list of unbalanced (covariate, block) pairs exact; scores and coefficients 1e-8; `ttest` p-values 1e-10; standard errors 5e-5 (pscore's logit / probit stop at Stata's default convergence; R `glm` at 1e-14 gives our logit SEs to 1e-10) |
| `weightit_cobalt_R.json` / `weightit_cobalt_data.csv`; `weightit_energy_R.json` | `sp.weightit` / `sp.bal_tab` | `WeightIt` 1.7.0 (glm, cbps, ebal, energy) and `cobalt` 4.6.2 (GPL, black boxes; `_generate_weightit_cobalt_R.R`, `_generate_weightit_energy_R.R`) | weights 1e-9 (multinomial glm 2e-7: WeightIt's optimiser stops at a score of 1e-6; CBPS ATT 1e-8); balance statistics and effective sample sizes 1e-9; one flat energy setting compares objective values, not weights |
| `barrett_causal_inference_in_r_R.json` / `barrett_ps_workflow.csv` | `sp.propensity_score` / `sp.ps_weights` / `sp.ess` / `sp.trimming` / `sp.balance_diagnostics` / `sp.energy_distance` / `sp.implied_weights` (and `sp.ipw`, `sp.auc`, the tipr and dagitty rows) | `propensity` 0.1.0, `halfmoon` 0.2.0, `tipr` 1.0.2, `cobalt`, `lmw`, `marginaleffects`, `dagitty`, `pROC` (`_generate_barrett_causal_inference_in_r.R`; versions of the last five not recorded in the fixture) | 1e-9 relative; conventions listed in the test module |
| `residual_balance_balancehd.json` / `residual_balance_data.csv` | `sp.residual_balance` | `balanceHD` 1.0 (`optimizer = "quadprog"`, `fit.method = "none"`; GPL, black box) | weights and pure-weighting estimates 2e-5: balanceHD's quadprog stops short of the optimum (its objective is 1e-10 to 1e-8 above ours, asserted) |
| `rosenbaum_itos_R.json` / `rosenbaum_itos_*.csv` | `sp.two_criteria_match` / `sp.tighten_blocks` / `sp.balance_vs_randomization` (and the weighted-rank family) | `iTOS` 1.0.3 (`makematch`, `evalBal`), `tightenBlock` 0.1.7 (versions from the generator header) | match and tightening objectives exactly equal on costs truncated to integers (makematch truncates them); on the costs as given ours is lower and equals an LP optimum; `evalBal` p-values of the matched sample 1e-8, simulated shares a Monte Carlo screen only |
| `event_study_vcov_R.json` / `did_imputation_vcov_Stata.json` | `sp.event_study_vcov` / `sp.uniform_bands` | `did::aggte(type="dynamic")` 2.3.0 influence-function covariance; `fixest::sunab` 0.14.0 (A V A', cohort shares fixed); `fixest::feols(i(rel, ref=-1))` 0.14.0; `did2s::did2s` 1.2.1 (fixest `fixef.tol` tightened to 1e-11); `etwfe::emfx(type="event")` 0.6.2 (marginaleffects Jacobian by Richardson extrapolation); Stata 18 `did_imputation` (`tol(1e-12) maxit(100000)`, plus a dense `regress` exact imputation); sup-t critical value by `mvtnorm::qmvnorm` 1.3.7 (`abseps` 1e-6) | full joint covariance, every off-diagonal entry: 1e-9 (observed 3.4e-15 cs / 5.1e-13 twfe / 8.9e-11 sunab / 6.7e-11 did2s), 1e-8 did_imputation (observed 1.2e-9), 1e-6 etwfe (observed 3.4e-9 / 8.1e-8); coefficients 1e-9 (observed at most 3.3e-10), except `did_imputation`'s own `e(b)` at 1e-6 (observed 3.6e-7, reghdfe's solver tolerance; the Stata exact imputation matches to 1.0e-11). The Monte Carlo sup-t critical value is **not** pinned: it passes an equivalence test against `qmvnorm` (20 seeds, 90% interval of the mean inside +/-0.005) |
| `did_imputation_pretrend_vcov_Stata.json` | `sp.did_imputation(pretrends=)` / `sp.event_study_vcov` | Stata 18 `did_imputation` (Borusyak, November 22, 2023), `horizons(0/3) pretrends(3) autosample tol(1e-12) maxit(100000)` on Track A module 05's mpdta: full `e(V)` including the lead-horizon cross block (matrix accum of both blocks' cluster scores) | lead block 1e-12 (observed 9e-14; pins reghdfe's singleton-dropping dof count), horizon block 1e-8 (observed 7e-10), cross block 1e-7 (observed 2.2e-8, reghdfe's 1e-8 solver tolerance in Stata's residuals) |
| `honest_restrictions_R.json` | `sp.honest_did(bias_direction=, monotonicity_direction=, method='smoothness_relative_magnitude')` | R `HonestDiD` 0.2.8: `computeConditionalCS_DeltaSD` / `SDB` / `SDM` (Conditional, C-F with the exact and the shipped folded-normal quantile, C-LF) and `createSensitivityResults_relativeMagnitudes` (DeltaRMPB/NB/I/D, DeltaSDRM and its sign / shape variants), one short R run per entry (`_generate_honest_restrictions_R.sh`) | Conditional: same accepted grid points and grid ends, 1e-12; C-F: grid ends 1e-4 of the span, bounds one grid step (two vs the shipped quantile); C-LF: HonestDiD's bound inside the native ten-seed spread plus one grid step (S) |
| `binned_kde_blackbox_R.json` | `statspai.core._binned_kde` (density inside `sp.interflex(estimator='kernel')` and the `dineq` / `rifreg` quantile RIF) | R 4.5.2 `bw.nrd0` / `density()` and `dineq::rif` 0.1.0 (GPL, run as black boxes; written by `_generate_binned_kde_blackbox_R.R`, data generated inside the script) | bandwidth 1e-13, density 1e-12 relative to the peak (observed 1e-14), `dineq` RIF 1e-12. Clean-room implementation (2026-10-20), spec `docs/dev/cleanroom/binned_kde.md`. **Documented departure:** zero-weight observations are dropped before the bandwidth (`dineq` keeps them) |
| `akm_ci_shapes_R.json` / `akm_ci_shapes_{loc,shares}.csv` | `bartik._akm._akm_fit` (`sp.ssaggregate`, `sp.shift_share_se`, `sp.shift_share_political`) | `ShiftShareSE` 1.1.0 `ivreg_ss.fit` / `reg_ss.fit` (GPL-3, run as a black box; written by `_generate_akm_ci_shapes_R.R` on the data of `_generate_akm_ci_shapes_data.py`) | every row (Homoscedastic, EHW, region cluster, AKM, AKM0) 1e-9 relative, p-values with a 1e-15 absolute floor, infinite AKM0 endpoints exact; six designs cover bounded, two-half-line and whole-line AKM0 sets, weights and a duplicated share column. Clean-room implementation (2026-10-20), spec `docs/dev/cleanroom/akm.md` |
| `gwr_golden_search_R.json` / `gwr_golden_search_points.csv` | `sp.gwr_bandwidth` (and its search, `spatial.gwr.bandwidth._golden_section_search`) | `GWmodel` 2.4-1 (GPL >= 2, exported functions run as black boxes; written by `_generate_gwr_golden_search_R.R` on the data of `_generate_gwr_golden_search_data.py` and the Georgia CSV): `gold` on 64 instrumented objectives, `bw.gwr` for 3 kernels x adaptive / fixed x AICc / CV on two data sets | every evaluated point and the result of each search identical (bitwise); selected bandwidths exact (adaptive) or 1e-10 (fixed). Clean-room implementation (2026-10-20), spec `docs/dev/cleanroom/gwr_bandwidth.md` |
| `htz_blackbox_R.json` / `htz_blackbox_{designs.csv,tests.json}` | `sp.fast.cluster_wald_htz` / `sp.fast.cluster_dof_wald_htz` | `clubSandwich` 0.6.2 `vcovCR(type='CR2')` + `Wald_test(test='HTZ', null_constant=)` (GPL-3, public API run as a black box; written by `_generate_htz_blackbox_R.R` on the data of `_generate_htz_blackbox_data.py`) | `eta` (= `df_denom + q - 1`), F and `V_R` 1e-8, p 1e-7 relative (observed 3.4e-14) on five designs incl. a two-way dummy panel (singular `I - H_gg`), q = 1 to 4, non-zero nulls. Clean-room implementation (2026-10-20), spec `docs/dev/cleanroom/htz.md` |
| `joseph_doe_R.json` (promoted 2026-11-06) | `sp.design_criteria` / `sp.design_augment` / `sp.factorial_design` / `sp.design_aberration` / `sp.factorial_effects` / `sp.doe_optimal` / `sp.sobol_indices` / `sp.morris_screening` / `sp.factor_importance` / `sp.split_data` / `sp.gp_regress` | R 4.5.2: `SFDesign` 0.1.5, `MaxPro` 4.1-2, `FrF2` 2.3-5, `DoE.base` 1.2-5, `unrepx` 1.0-2, `AlgDesign` 1.2.1.2, `sensitivity` 1.31.0, `first` 2.1, `twinning` 1.1, `SPlit` 1.3, `rkriging` 1.0.2 (GPL / LGPL, black boxes; `_generate_joseph_doe.R`) | deterministic quantities 1e-10 to 1e-14 (criteria, augmentation, GWLP, Lenth effects and PSE, Morris, FIRST, twinning rows identical); `factorial_design` by word length pattern (designs unique up to isomorphism); `doe_optimal` by criterion value (two optimizers, 1e-9); `sobol_indices` after the `2n - 1` divisor rescaling; `gp_regress` 1e-10 at given hyperparameters, 1e-4 fitted. Stochastic searches (`space_filling`, `support_points`, the SPlit mode of `split_data`, Lenth's simulated margins) are a screen only |
| `grf_family_R.json` / `grf_scores_R.json` / `grf_cluster_operator_R.json` (promoted 2026-11-06) | `sp.get_scores` / `sp.variable_importance` / `sp.best_linear_projection` | `grf` 2.6.1 (`get_scores`, `variable_importance`, `best_linear_projection`), `sandwich` 3.1.1; written by `_generate_grf_family.R`, `_generate_grf_scores.R`, `_generate_grf_cluster_operator.R` | forest outputs held fixed: scores 1e-11 elementwise, importance 1e-12, projections 1e-9 relative (observed <= 8.5e-15). The forests themselves are a stochastic screen, not parity |
| `mixture_design_R.json` | `sp.mixture_design` (simplex lattice, simplex centroid) | `mixexp` 1.2.7 `SLD`, `SCD` (GPL, CRAN archive, built with gfortran into a private library; `_generate_mixture_design_R.R`) | 1e-12 on every share, runs compared as a set. `kind='space_filling'` and `lower=` not compared (mixexp's `Xvert` returns zero rows for some edge centroids of a lower-bounded region) |
| `optimal_design_Stata.csv` | `sp.optimal_design` | Stata 18 `power twomeans, knownsds` (and `cluster m1() m2() rho()`; `_generate_optimal_design_Stata.do`) | sample sizes and cluster counts equal; unrounded n and detectable difference 2.5e-6: our closed form ignores the wrong-direction rejection tail, Stata counts it; rebuilt from our standard error with that tail to 1e-9 |
| `tte_longitudinal_R.json` / `tte_point.csv`, `long_ipw.csv`, `long_tv.csv`, `ccw_panel.csv` | `sp.target_trial_emulate` / `sp.clone_censor_weight` / `sp.longitudinal_analyze` / `sp.longitudinal_contrast` | R 4.5.2: `ipw` 1.3.0 (`ipwpoint`, `ipwtm(type = "cens")`), `sandwich` 3.1.1 (`vcovHC`, HC0), `ltmle` 1.3.0 (`gcomp = TRUE`, `SuperLearner` 2.0.40 `SL.lm`). All GPL, run as black boxes; written by `_generate_tte_longitudinal_R.R` on the data of `_generate_tte_longitudinal_data.py` | 1e-9 relative on estimates, SEs and weights (observed 2e-15; ltmle g-formula 1.9e-11). G-formula path: point estimates only (bootstrap SE not compared) |
| `proximal_interference_R.json` / `proximal_interference_Stata.json` / `proximal_ref_data.csv` | `sp.proximal` / `sp.negative_control_outcome` / `sp.negative_control_exposure` / `sp.double_negative_control` | R 4.5.2: `ivreg` 0.6.7 (default covariance), `stats::lm`, `sandwich` 3.1.1 (`vcovHC` HC1); Stata 18 `ivregress 2sls, small`, `ivregress 2sls, vce(robust) small`, `regress, vce(robust)`. Run as black boxes; written by `_generate_proximal_interference_R.R` / `_generate_proximal_interference_Stata.do` on the data of `_generate_proximal_interference_data.py` | 1e-9 relative on estimate and SE (observed <= 2.3e-14 R, <= 6e-15 Stata); bootstrap SEs (`n_boot > 0`) not compared |
| `proximal_interference_R.json` / `proximal_interference_Stata.json` / `interference_unit_data.csv`, `interference_cluster_data.csv`, `peer_network_data.csv` + `peer_network_edges.csv` | `sp.inward_outward_spillover` / `sp.cluster_cross_interference` / `sp.cluster_matched_pair` / `sp.peer_effects` (also through `sp.interference`) | R 4.5.2: `stats::lm`, `stats::t.test(paired = TRUE)`, `ivreg` 0.6.7 + `sandwich` 3.1.1 (`vcovHC` HC0); Stata 18 `regress`, `collapse` + `ttest`, `ivregress 2sls, vce(robust)`; network products W y, W X, W^2 X, W^3 X formed independently in R and in Mata | 1e-9 relative on every estimate and SE (observed <= 6e-14 R, <= 7e-14 Stata) |
| `conformal_cfcausal_R.json` / `conformal_cfcausal_data.csv` + `conformal_cfcausal_spec.json` | `sp.weighted_conformal_prediction` / `sp.conformal_counterfactual` / `sp.conformal_ite_interval`; also `sp.conformal_regression(method="split")`, `sp.conformal_cate` bands (randomized design), `sp.conformal_continuous` bands | `cfcausal` 0.2.1 (MIT, GitHub e4ca670) `conformal` + `predict` with supplied `trainid`, `wthigh=Inf, wtlow=0`; `conformalInference` 1.1 (GPL-2, black box) `conformal.pred.split`; written by `_generate_conformal_cfcausal_R.R` on the splits of `_generate_conformal_cfcausal_data.py` | 1e-12 relative (observed <= 3.1e-15); infinite bands in the same places. Known propensity and lm on both sides. ITE intervals use cfcausal's naive combination rule with unconditional weights (its naive method weights the missing-outcome population) |

> Three rows in the matching fixture are **dominance** rather than parity
> assertions — the reference implementation stops short of its own optimum,
> so pinning to its value would pin its slack. In each case StatsPAI is
> required to be at least as good on the objective the estimator is defined
> by, and the margin is asserted:
>
> - **`sp.cbps` ATT / `variant='over'`.** Run as a black box, `CBPS::CBPS`
>   stops at a point that is not stationary for its own GMM objective.
>   StatsPAI attains a lower GMM objective and better covariate balance
>   (max |SMD| 0.037 vs 0.106 on lalonde).
> - **`sp.ebalance`.** Entropy balancing is defined by exact moment
>   matching; StatsPAI drives the dual to a stationary point (relative
>   moment gap ~1e-15) where `ebal` stops around 1e-7.
> - **`sp.optimal_match`.** `optmatch` discretises distances for its
>   network-flow solver; StatsPAI solves the assignment problem exactly, so
>   the pinned quantity is total matched distance, not the pairs. The
>   problem is degenerate on this data — equally optimal assignments give
>   different ATTs (894.37 vs 846.70), which is why the ATT is not pinned.
>
> Two documented **parity boundaries** are deliberately not asserted:
> `m_order='farthest'` (MatchIt's rule of that name does not agree with the
> natural dynamic reading, and was not reverse-engineered) and the
> bias-correction regression convention (`Matching::Match`'s `BiasAdjust`
> regresses on the matching variables weighted by match counts; StatsPAI
> regresses on the full covariate vector with unweighted OLS, giving
> agreement to ~0.1% rather than exactly). Both are registered as
> `sp.match` limitations. With-replacement tie handling *was* a boundary
> and is now closed: `Matching::Match` pools controls whose squared
> inverse-variance-weighted distance is within `distance.tolerance` of the
> minimum, which `ties='all', tie_tolerance=1e-5` reproduces exactly.

| `tmle_*` | `sp.tmle` | base R `stats::glm` TMLE (van der Laan & Rubin 2006, *Int. J. Biostat.* 2(1), doi:10.2202/1557-4679.1043): unpenalised logistic Q(A,W) and g(W), g truncated to (0.025, 0.975), fluctuation epsilon via `glm(y ~ -1 + H, offset=qlogis(QA), binomial)`, psi = mean(Q*₁−Q*₀), SE = sd(EIF)/√n — no CRAN packages; valid because `sp.tmle` with single-learner `LogisticRegression(penalty=None)` libraries fits the identical unpenalised MLEs (SuperLearner predicts from full-data refits, weight trivially 1.0) and solves the same 1-D fluctuation score by Newton | psi 1e-9 (observed 5.6e-12), EIF SE 1e-9 (observed 1.3e-12), epsilon 1e-8 (observed 5.8e-11) |

For `panel_*`, the cluster-robust convention is `plm::vcovHC(type="HC1",
cluster="group")`, which `sp.panel(method='fe', cluster=<entity>)`
reproduces. Regenerate with
`Rscript tests/reference_parity/_fixtures/_generate_panel.R`.

**Panel FE bias-reduced / spatial / two-way SE menu**
(`test_panel_bias_reduced_parity.py`). `sp.panel(method='fe', vce=…)` gains the
same extended menu as `sp.feols`, computed on the entity-within design:

- `vce="CR2"` / `vce="CR3"` (== `vce="jackknife"`) — Pustejovsky-Tipton (2018)
  bias-reduced cluster-robust. Because OLS on the entity-demeaned design
  reproduces the linearmodels FE coefficients, and the within-transform's
  leverage adjustment reproduces `clubSandwich::vcovCR(plm, model="within")`
  exactly, the panel FE SEs equal the *identical* frozen clubSandwich reference
  as `test_feols_bias_reduced_parity.py` (`PLM_CR2_X=0.056095873`,
  `PLM_CR3_X=0.057956013`).
- `vce="conley"` (spatial HAC) and two-way `cluster=[a, b]` are anchored
  internally: `sp.panel(method='fe', …)` equals `sp.regress(…)` on the same data
  FE-demeaned by hand, whose Conley is pinned to Stata `acreg` and whose two-way
  cluster is pinned to `reghdfe` / `ivreg2` (see `sp.regress` SE-parity tests).

**GLM bias-reduced cluster SEs** (`test_feglm_bias_reduced_parity.py`).
`sp.fepois` / `sp.feglm` with `vce="CR2"/"CR3"/"jackknife"` reproduce R
`clubSandwich::vcovCR(glm, type=…)` for the Poisson and logit families to
convergence precision (`atol=1e-4`; the pyfixest-vs-R IRLS μ gap is ~1e-6). The
adjustment (`inference/jackknife.py::glm_cr_vcov`) is the IRLS-weighted
generalisation — `d = dμ/dη`, `V = Var(μ)`, working weight `w = d²/V`, bread
`(X' diag(w) X)^{-1}`, per-cluster weighted hat `diag(d) X_g M X_g' diag(d/V)`,
target `Θ = diag(V)`. Because the weighted-projection FWL does **not** preserve
the CR2 leverage under FE absorption (unlike OLS — verified: the absorbed design
differs by ~1%), the SE is computed on the FE-as-dummies design, guarded against
high-dimensional FE.

**GLM wild cluster bootstrap — bit-exact vs Stata `boottest`**
(`test_feglm_wild_boottest_parity.py`). `sp.fepois(vce="wild")` /
`sp.feglm(vce="wild")` run the restricted score wild cluster bootstrap
(Kline-Santos 2012), the method Stata `boottest` uses after `poisson`/`logit`,
with `boottest`'s exact studentization. The convention was
**reverse-engineered from boottest's own enumerated bootstrap distribution**
(numerators and t statistics extracted via `svmat`; the per-replication sign
vectors recovered uniquely from the numerator multiset; the denominator solved
as an exact quadratic form in the signs, LS residual ~1e-15) and corroborated
against the shipped `boottest.mata` source (`pustar :- ClustShare *
colsum(pustar)`):

- numerator: restricted one-step per-cluster contributions
  `q_g = (A s_g)[j]`, `N(w) = Σ w_g q_g` (matches boottest's saved numerators
  to 4e-9 and its `r(b)` to 7 digits);
- denominator: **cluster-share-centered** CRVE
  `D²(w) = Σ_g (w_g q_g − (n_g/N)·N(w))²` — zero-parameter exact
  (residual ~7e-11 across all 1024 enumerated replications);
- observed statistic = the identity draw's `t*` (= boottest's `r(z)`,
  reproduced to 1e-7);
- p-value counts **strict** exceedances `|t*| > |t_obs|` over the enumerated
  `2^G` grid (identity + its negation tie exactly and are excluded).

Frozen enumerated references (Stata 18 MP, boottest 4.5.3, `reps(2000)`):
Poisson (n=240, G=10): x3 `p=0.31640625 = 324/1024`, `z=-1.0999434`; x2 `p=0`.
Logit (n=300, G=9): x3 `p=0.95703125 = 490/512`, `z=0.0645052`; x1
`p=0.00390625 = 2/512`. All four p-values asserted with **exact equality**
(tie margins ≥ 4.6e-4 on these designs, far above IRLS convergence noise).
Bit-exactness holds in the enumerated regime (`2^G <= reps`, mirroring
boottest's own enumeration rule); sampled draws use the same formula but an
RNG stream that necessarily differs from Stata's. An earlier sampled-mode
reference (`reps(1023)` → `p=0.31378299`) predated the enumeration finding and
was superseded by the enumerated targets above.

**hdfe_ols extended `vce=` menu** (`test_hdfe_ols_se_menu_parity.py`).
`sp.hdfe_ols` computes the canonical menu on its absorber's within design:
`vce="robust"/"hc1"` is HC1 with **reghdfe's** `N/(N-k-df_a)` small-sample
factor, frozen against Stata 18 `reghdfe y x z, absorb(firm) vce(robust)`
(`se_x=0.0431561136`, `se_z=0.0467233768`, `df_r=480`) — the factor was pinned
numerically (`N/(N-k)` and plain HC0 both reject). `vce="CR2"/"CR3"/"jackknife"`
reuse the *identical* frozen `clubSandwich::vcovCR(plm, model="within")` anchor
as `sp.feols`/`sp.panel` via the extracted `cr_vcov_matrix` core;
`vce="conley"` equals `sp.regress(vce="conley")` on the hand-demeaned data
(acreg-pinned). `vce="wild"` is a grammar alias for the already-validated
native WCR path.

**panel FE wild cluster bootstrap**
(`test_panel_bias_reduced_parity.py::test_panel_fe_wild_byte_identical_to_regress_on_demeaned`).
`sp.panel(method="fe", vce="wild", cluster=...)` runs the WCR bootstrap on the
entity-within design through the **same** `inference.jackknife.wild_cluster_boot`
engine as `sp.regress(vce="wild")`, so with the same seed the p-values are
byte-identical to regress on the hand-demeaned data (whose wild path is pinned
to Stata `boottest`). The test includes a true-null covariate so the anchor is
discriminating (`0 < p < 1`), not a degenerate `p=0` comparison.

**2x2 DID wild cluster bootstrap** (`test_did2x2_wild_parity.py`).
`sp.did(method="2x2", vce="wild", cluster=...)` runs the verified WCR engine
(`inference.jackknife.wild_cluster_boot`) on the interaction design
`[1, D, T, DxT]`. Frozen Stata anchor: `reg y d t dt, vce(cluster gid)` +
`boottest dt, reps(9999) weighttype(rademacher)` → enumerated (2^12)
p=0.81640625, b_dt=0.0257697520; ours reproduces b to 1e-7 and p within
Monte-Carlo error (|diff|=0.0022 at B=9999; the engine samples rather than
enumerates), and is byte-identical to `sp.regress(vce="wild")` on the same
design with the same seed. Staggered DID methods refuse `vce=` (the CS
multiplier bootstrap on unit-level influence functions is itself the wild
bootstrap for that estimator — Callaway-Sant'Anna 2021 §4.1, R `did::mboot`).

**PPML HDFE conley** (`test_ppmlhdfe_extended_vce_parity.py`).
`sp.ppmlhdfe(vce="conley")` equals `sp.fepois(vce="conley")` on the same
model (conleyreg-pinned; the no-FE case is asserted against the frozen
conleyreg value 0.033367118927 directly), dummy design + high-dim guard.

**PPML HDFE two-way clustering** (`test_ppmlhdfe_twoway_parity.py`).
`sp.ppmlhdfe(cluster=[a, b])` is the CGM-2011 inclusion-exclusion sandwich on
the FE-residualised design with a single `G_min/(G_min-1)` small-sample factor
(`regression/count.py::_twoway_cluster_vcov`), **byte-identical to Stata 18
`ppmlhdfe y x1 x2, absorb(o d) cluster(ca cb)`** (frozen `x1=0.01820187`,
`x2=0.01793071`). The one-way path already matches Stata exactly, so the
two-way is validated end-to-end against the same reference.

**PPML HDFE wild bootstrap + CR2/CR3**
(`test_ppmlhdfe_extended_vce_parity.py`). `sp.ppmlhdfe(vce="wild")` runs the
boottest-convention score wild cluster bootstrap **on the FE-absorbed design
at scale**: the score bootstrap touches only per-cluster one-step
contributions `q_g` and cluster shares — never per-observation leverage — and
`q_g` is pure linear algebra at the restricted fit, so the μ̃-weighted
Frisch-Waugh-Lovell reduction is *exact* (verified to 1e-17 against the
full-dummy computation; 500-level FE runs in <1s). On low-dimensional FE it is
**byte-identical to `sp.fepois(vce="wild")`**, which is itself bit-exact vs
Stata `boottest` — a transitive Stata anchor. This is a *beyond-Stata*
capability: `boottest` errors after Stata's `ppmlhdfe` ("ppmlhdfe does not
accept the constraints() option" — verified empirically), so no direct
reference can exist. `vce="CR2"/"CR3"` use the reference-matching
FE-as-dummies design (equal to `fepois` and the frozen clubSandwich
references) with a hard guard against high-dimensional FE — the absorbed CR2
differs ~1% and has no published reference.

**GLM Conley spatial HAC — referenced to R conleyreg**
(`test_feglm_conley_parity.py`). `sp.fepois(vce="conley")` /
`sp.feglm(vce="conley")` follow R **conleyreg** 0.1.9 (the only reference
implementation supporting GLMs; Stata `acreg` is OLS/2SLS-only): score
sandwich `A (S' K S) A` with the uniform kernel on great-circle distances
(atan2-form haversine, earth radius **6371.01 km**, read from
`conleyreg/src/distance_functions.cpp`). Frozen references (Poisson no-FE,
Poisson + manual FE dummies — conleyreg's GLM path rejects `factor()` —
and logit) reproduce to ≤7.2e-8 absolute; the residual is conleyreg's
internal accumulation order, verified by feeding conleyreg's own
coefficients into the formula (residual unchanged) and by rejecting
rounded/strict kernel variants (all worse). **Convention split documented:**
the OLS Conley menu follows Stata `acreg`'s planar 111-km/degree distance;
the GLM menu follows conleyreg's spherical distance — each matches the
reference that exists for its model class.

**`sp.psmatch2` — the full Stata psmatch2 / pstest surface**
(`test_psmatch2_parity.py`, `test_psmatch2_llr_parity.py`,
`test_pstest_parity.py`, `test_psmdid_weight_parity.py`). Five frozen
Stata 18 MP + psmatch2 4.0.12 fixtures, each regenerable from a committed
`.do` file in `_fixtures/`. Observed py↔Stata relative gaps, measured on the
committed artifacts (not asserted bounds):

| path | Stata command | observed |
| --- | --- | ---: |
| nearest-neighbour ATT | `psmatch2 d x, out(y) n(1) logit` | 1.2e-16 |
| nearest-neighbour analytic SE | `r(seatt)` | **0** (exact) |
| `_weight` per row | — | **0** (exact, abs) |
| kernel (Epanechnikov, bw 0.5) ATT | `..., kernel kerneltype(epan)` | 9.1e-10 |
| radius ATT | `..., radius caliper(0.1)` | 2.8e-16 |
| Abadie-Imbens SE, `ai(1)` / `ai(2)` | `..., ai(J)` | 3.0e-15 / 1.7e-15 |
| local linear regression ATT | `..., llr kerneltype(K)` (4 kernels) | 2.1e-10 |
| Mahalanobis ATT | `psmatch2 d, mahalanobis(x) n(1)` | 1.2e-13 |
| `llr_stata_compat` ATT / SE | `..., llr kerneltype(epan)` | 6.4e-12 / 9.9e-9 |
| `pstest` per-covariate rows | `pstest x, both` | 1.3e-14 |
| `pstest` summary block (Ps R2, LR χ², Rubin B/R) | `pstest x, both` | 1.3e-9 |
| `pstest` MeanBias / MedBias | `pstest x, both` | 2.6e-9 |
| PSM-DID, 5 weight regimes | `reg y d post did [aw=/fw=_weight]` | 2.0e-14 |

Two entries are bounded by *fixture* precision rather than by the estimator.
`r(seatt)` for the `llr` reroute was captured at 8 significant digits
(`0.36195584`), and the MeanBias/MedBias that `pstest` reports agree with
the double-precision values only to single precision (**float**).

Three psmatch2 behaviours the fixtures exist to pin. Each is a black-box
observation on the live package (its outputs compared with candidate
computations; see `docs/dev/cleanroom/psmatch2.md` and
`docs/dev/cleanroom/pstest.md`).

* `psmatch2 ..., llr` with its **default** Epanechnikov kernel does not
  return local linear regression matching. Its output equals that of
  nearest-neighbour matching on an `lpoly`-smoothed control outcome, so a
  treated unit's raw outcome is compared with its match's *smoothed* one
  (`max|_y − _s_y[match]| = 0` exactly, vs `max|_y − y[match]| = 1.99`).
  With a non-Epanechnikov kernel the output is local linear regression
  matching. `llr_stata_compat=True` reproduces the substitution.
* psmatch2 reports `seatt = .` for LLR with the tricube kernel (the fixture
  case), while it reports a number for the normal, uniform and biweight
  kernels. StatsPAI refuses `se_method='psmatch2'` for LLR.
* The Ps R2 / LR χ² / Rubin B / Rubin R block of `pstest` equals that of a
  **probit** refit on the matched sample with `[iw=_weight]`. Substituting
  psmatch2's logit propensity score (`_pscore`) reproduces every
  per-covariate row while leaving Rubin's B 5.6% out.

**`sp.truncreg` — the covariance options**
(`test_truncreg_vce_parity.py`). Track A module 62 pins `truncreg`'s default
estimates against R and Stata; `robust=` and `cluster=` are a separate
promise, and one that was accepted and silently ignored before 1.29. The
fixture freezes the **full** covariance matrix Stata reports under
`vce(oim)`, `vce(robust)` and `vce(cluster cl)` on module 62's data
(`cl = mod(_n - 1, 50)`), regenerable from
`_fixtures/_generate_truncreg_vce_Stata.do` (Stata 18, built-in `truncreg`).
StatsPAI reports `ln_sigma` where Stata reports `sigma`, so the comparison
delta-maps our covariance with `J = diag(1, 1, 1, sigma)` — exact for a
sandwich at the optimum. Observed gaps on the committed artifact:

| quantity | `vce(oim)` | `vce(robust)` | `vce(cluster cl)` |
| --- | ---: | ---: | ---: |
| coefficients + sigma (rel) | 7.9e-8 | 7.9e-8 | 7.9e-8 |
| standard errors (rel) | 2.4e-7 | 4.5e-7 | 4.6e-7 |
| whole matrix, correlation units (abs) | 4.9e-7 | 9.0e-7 | 9.3e-7 |

Off-diagonal entries are compared in correlation units
(`|V - V_stata| / sqrt(V_ii V_jj)`) because a relative tolerance on a
covariance that passes through zero is meaningless. The budget is sized to
catch the failure that actually matters: a missing finite-sample factor
would move the robust matrix by `n / (n - 1)` = 1e-3 and the clustered one
by `G / (G - 1)` = 2e-2, three to four orders of magnitude outside it.

**`sp.overlap_weights` — the generalized weighting family**
(`test_overlap_weights_r_parity.py`). Frozen R fixture from
`WeightIt::weightit(..., method = "glm", estimand = E)` on a committed
400-row DGP, covering all four estimands that share one propensity fit:
ATO 2.5e-14, ATE 4.1e-14, ATT 2.3e-14, ATC 4.1e-14 (relative). The
propensity score itself matches R's `glm(family = binomial)` to 2.6e-14
absolute.

The fixture exists because it caught a real inconsistency: `overlap_weights`
fitted `sklearn.LogisticRegression(C=1e6)` — a *penalised* likelihood however
large `C` is — while `sp.match` / `sp.psmatch2` had always used the
unpenalised Newton-Raphson MLE. The same data therefore received two
different propensity scores depending on which StatsPAI function was called,
and the overlap-weight theory (Li, Morgan & Zaslavsky 2018) is derived at the
score equations of the *unpenalised* logit — its exact-balance property does
not survive regularisation. The penalised fit sat 8.5e-06 from R and pushed
all four estimands ~1e-6 off `WeightIt`; the MLE agrees to ~1e-14. A test
pins the size of the old defect so a revert cannot pass silently.

**`sp.cardinality_match` — exact solution of its own program**
(`test_cardinality_match_parity.py`). Cardinality matching (Zubizarreta
2012) maximises the number matched *subject to* an SMD tolerance on every
covariate; the constraint is what makes the selected sample useful.

There is deliberately no cross-package reference here.
`designmatch::cardmatch` solves a different program — it selects *both*
arms, while `sp.cardinality_match` keeps every treated unit and chooses
controls — so a same-answer comparison would be meaningless. The reference
is instead the **exact optimum of StatsPAI's own documented program**,
re-derived and solved independently in the test file. That is a stronger
check than agreement with another package solving something else: it pins
feasibility *and* optimality, on a 12-cell seed x tolerance grid, with a
third test guarding the oracle itself.

This caught a real defect. The implementation relaxed the binary program to
a continuous LP and kept the top `round(sum z)` weights. Rounding does not
preserve linear constraints, so the returned sample violated the advertised
tolerance in **9 of the 12 cells**, by up to 26% of the requested value —
and the balance table reported the breach as though it were fine. In some
cells the relaxation even matched the exact optimum's *count* while still
breaching balance, so it was not a size/feasibility trade-off, just wrong.
Now solved exactly with `scipy.optimize.milp` (HiGHS): 16 of 16 feasible,
and the count equals the independent optimum in every cell.

**Panel commands mirroring Stata's `xt` suite — frozen Stata 18 MP
fixtures (2026-11-05).** Stata 18 MP (born 07 Jun 2023). The six older
fixtures under `tests/fixtures/` were re-run on that date and reproduce the
committed numbers bit for bit before being extended; every fixture now
records the Stata build (and the community-command versions) in its own
rows. Tab-separated output becomes JSON through
`tests/fixtures/_stata_tsv.py`. Community commands were run as black boxes
from a private ado directory. Observed gaps are measured on the committed
artifacts.

| sp entry point | fixture / generator | reference and cases | observed | grade |
| --- | --- | --- | ---: | --- |
| `sp.xtivreg` | `tests/fixtures/xtivreg/stata_xtivreg{,_tinv,_more,_opts}.do`, `r_plm_xtivreg.R` | `xtivreg` re (G2SLS / ec2sls / nosa), fe, be × conventional / robust / cluster, one and two endogenous regressors, unbalanced and balanced, time-invariant regressors and instruments (41 fits); `fd`, `small`, `first`, `regress`, incl. a gapped panel (20 fits, 8 first stages); R plm 2.6.7 within and between IV (6 fits) | 2.3e-14 on 33 Stata fits, 1.6e-13 on the option fits and first stages, 3e-14 on plm; the other 8 are reproduced under Stata's K count (by default sigma_e and rho <= 2.5e-3, coefficients <= 1.2e-4) | aligned |
| `sp.xttobit` | `tests/fixtures/xttobit/stata_xttobit.do` | `xttobit` ll / ul / both, 12 and 40 nodes, collinear regressor (5 fits) | 4.2e-8 (coefficients, SEs, LR test) | bit-exact |
| `sp.xtintreg` | same | `xtintreg` default at 40 nodes, `intmethod(ghermite) intpoints(100)`, right-censored (default, tightened, non-adaptive), collinear (6 fits) | estimates 2e-7; SEs 6.8e-8 against the non-adaptive fits; default-fit SEs 0.47% / 2.3% (Stata's adaptive Hessian) | aligned |
| `sp.xtpcse` | `tests/fixtures/xtpcse/stata_xtpcse.do`, `r_pcse.R` | `xtpcse`, 46 option combinations on a balanced and a gapped panel; R pcse 1.9.1.1 (3 OLS-PCSE fits) | 2.5e-14; R 1.1e-15 | bit-exact |
| `sp.xtregar` | `tests/fixtures/xtregar/stata_xtregar.do` | `xtregar` fe / re, every rhotype iterated and twostep, rhof, lbi, gaps, balanced subset (35 fits) | 5.1e-15 on every stored scalar | bit-exact |
| `sp.mmqreg` | `tests/fixtures/mmqreg/stata_mmqreg.do` | SSC `mmqreg` 2.6, q 10 / 25 / 50 / 75 / 90, none / one / two absorbed sets, GLS / robust / cluster (24 fits); `xtqreg` 1.3 coefficients | 4e-12 on 18 fits; the 6 tied-quantile fits (n tau integer) agree to 1e-10 at Stata's end | aligned |
| `sp.xthtaylor` | `_fixtures/_generate_panel_xt_tools_stata.do` | `xthtaylor` conventional / robust / cluster, two endogenous time-varying regressors, `amacurdy` × 3 (7 fits) | 9.6e-15 | bit-exact |
| `sp.xtserial` | same | `xtserial` 1.1.0 (st0039): gapped panel, balanced half, a time-invariant regressor (4 specs) | 4.6e-14 | bit-exact |
| `sp.xtoverid` | same | SSC `xtoverid` 2.1.8 after `xtreg, re` vce(robust) / vce(cluster) (4 specs) | 2.5e-13 | bit-exact |
| `sp.xtsum` | same | `xtsum`, all 13 stored results for 4 variables (missing values, time-invariant) | 1.8e-14 | bit-exact |

Documented gaps (each pinned in its test):

* `xtivreg, re` on an unbalanced panel counts two or more endogenous
  regressors as one in the `K` of `s2_nu = SSR_within / (N - n - K + 1)`,
  but not in `sigma_u`; StatsPAI keeps the manual's `K = g2 + k1` in both.
  On a balanced panel with `vce(robust)` Stata's `K` counts a continuous
  time-invariant regressor through rounding noise. Both pinned by running
  StatsPAI with Stata's count (`monkeypatch` of `_re_sigma_e_k`).
* `xtivreg` options (each asserted in `tests/test_xtivreg_stata.py`): with
  a cluster-robust variance Stata's `fd` divides the residual sum of
  squares behind `sigma_e` by `G - 1`; on a gapped panel its `fd`
  `sigma_u`, `rho`, `corr` and within R-squared use a sample we could not
  recover (`e(N_g)` counts 88 panels, 86 have a difference); its `fd`
  between R-squared is not the manual's `corr(Zbar_i b, ybar_i)^2`; its
  `fe` chi2 without `small` includes the constant; its `re` first stage
  under `vce(robust)` is HC1 while the main fit clusters. StatsPAI keeps
  `sqrt(rss / (N_D - K))`, the manual's formula, the slope test and a
  clustered first stage.
* `xtintreg`: the analytic Hessian under adaptive quadrature is not the
  curvature of Stata's own likelihood; and on right-censored intervals the
  default fit stops 4.8e-8 below the maximum, which `nrtolerance(1e-12)`
  closes (4e-10).
* `mmqreg`: when `n tau` is an integer the sample quantile is an interval
  (both ends give the same check loss, asserted); StatsPAI takes the upper
  end, Stata either, by no rule found.
* `xtregar`: Stata does not divide the FE `_cons` standard error by
  `1 - rho`; StatsPAI does (simulation in the test).
* R `plm::pwfdtest` is a different statistic from `xtserial`; plm's
  random-effects IV uses other variance components than `xtivreg, re`.
  Neither is used as a reference.
* The Python side reads `panel_xt_tools.csv` with
  `float_precision='round_trip'`: pandas' default parser is not correctly
  rounded, and differs from Stata's `import delimited` in the last bit on
  about a fifth of the values.

### Graph, discovery, TMLE, IV, nonparametric and meta-learner fixtures (2026-11-13)

Added by the `parity-graph` line for the six families the scorecard
listed with the fewest matched estimators. Python reference packages were
run in an interpreter of their own, never in the repository environment;
GPL packages were run as black boxes.

| Fixture | sp entry point | Reference | Tolerance |
| --- | --- | --- | --- |
| `dag_dagitty_R.json` | `sp.dag(...)` `.adjustment_sets` / `.implied_independencies` / `.d_separated` / `.instrumental_variables` / `.path_status`; `sp.do_rule1` / `sp.do_rule2` / `sp.do_rule3` / `sp.do_calculus_apply` | R `dagitty` 0.3.4 on 120 random graphs (`_generate_dag_dagitty_cases.py`, `_generate_dag_dagitty_R.R`); the do-calculus rules through `dseparated` on graphs mutilated in R | exact (sets and truth values) |
| `partial_corr_pcalg_R.json` / `ness_gaussian.csv` | `sp.partial_corr_pvalue` | `pcalg::gaussCItest` 2.7.12 | p-value 1e-9 relative (observed 1.5e-12) |
| `lingam_package.json` / `_generate_lingam_data.py` | `sp.lingam` (causal order) | Python `lingam` 1.13.0 `DirectLiNGAM()` | exact on 40 data sets; the coefficient matrix is not compared (least squares here, adaptive Lasso there) |
| `pcmci_tigramite.json` / `_generate_pcmci_data.py` | `sp.pcmci(ci_test=<t test>)` | Python `tigramite` 5.2.10.1 `PCMCI.run_pcmci` with `ParCorr` | p-values and partial correlations 1e-10 absolute (observed 1e-15); the default Fisher z test differs from `ParCorr` in the reference distribution |
| `icp_R.json` / `icp_data.csv` | `sp.icp(test="normal")` | R `InvariantCausalPrediction::ICP` 0.8 | accepted sets exact on 32 fits, parent intervals 1e-9; the default `test="anova"` is another test |
| `nonlinear_icp_R.json` / `nonlinear_icp_data.csv` | `sp.nonlinear_icp` | R `nonlinearICP` 0.1.2.1 / `CondIndTests` 0.1.5 with `mgcv` 1.9.3 | accepted sets exact on four designs and two residual tests; Kolmogorov-Smirnov p-values 1e-6 against `ks.test(exact = TRUE)`, Levene-Wilcoxon p-values 1e-3 |
| `super_learner_R.json` / `super_learner_data.csv` | `sp.super_learner` | R `SuperLearner` 2.0.40, `method.CC_LS`, folds supplied as `validRows` | CV predictions 1e-9, risks 1e-9 relative, weights 1e-6 |
| `ltmle_survival_R.json` / `ltmle_survival.csv` | `sp.ltmle_survival` | R `ltmle` 1.3.0, `survivalOutcome = TRUE`, one call per horizon | risks 1e-8 absolute, SEs 1e-8 relative |
| `iv_compare_R.json` / `iv_compare_Stata.json` / `rd_iv_ivw.csv` | `sp.iv_compare` | R `ivmodel` 1.9.1; Stata `ivregress`, `ivreg2 fuller(1)` 4.1.12, `jive`, `weakivtest` | 1e-9 relative; `ivmodel`'s `heteroSE` for LIML / Fuller is another sandwich form and is not copied |
| `zero_first_stage_Stata.json` / `zero_first_stage.csv` | `sp.zero_first_stage` | Stata `regress` / `ivregress 2sls` / `reghdfe` / `ivreghdfe`, combined in the do-file | 1e-9 relative (observed 1e-14); the bootstrap SE is not compared |
| `series_R.json` / `series_data.csv` | `sp.series` | R `lm` on `poly(raw = TRUE)` and `splines::bs`, `sandwich` 3.1.1 | 1e-8 relative; derivative 1e-7 |
| `metalearner_econml.json` / `metalearner_doubleml_R.json` / `metalearner_train.csv` / `metalearner_new.csv` | `sp.predict_cate`; `sp.compare_metalearners` | Python `econml` 0.16.0 S / T / X learners; R `DoubleML` 1.0.2 `DoubleMLIRM` on supplied folds | effects 1e-10 absolute; average effect and SE 1e-9 relative after the `n` / `n - 1` divisor |
| `cate_gain_curve_fklearn.json` / `cate_gain_curve.csv` | `sp.cate_gain_curve` | Python `fklearn` 4.3.0 `effect_curves` / `effect_by_segment` | 1e-10 relative at each of 100 steps |

## What the tests verify

### Recovery tests

Each estimator is called on the DGP with the published-canonical call
signature.  The test asserts:

```text
|estimate - truth| <= n_sigma * estimated_SE
```

This simultaneously catches:

- **Bias**: a biased estimator will exceed `n_sigma * SE` on a large-N DGP.
- **SE miscalibration**: if SEs are too small, the true estimate
  drifts outside the 4-sigma band.

### Cross-estimator parity tests

On DGPs where two estimators are theoretically equivalent (e.g., CS
with never-treated vs not-yet-treated controls under homogeneity),
the tests assert pairwise agreement within combined SE.  This catches
implementation divergence that doesn't show up in any single recovery
test.

### Sign correctness

For each estimator, we include a test that a positive (or negative)
effect DGP produces a positive (or negative) point estimate.  This
is a smoke test for sign-flip bugs — the most common and
highest-impact regression in estimator code.

### Pinned fixtures (drift guards)

`tests/test_did_numerical_fixtures.py` already contains pinned ATT(g,t)
values for Callaway-Sant'Anna on a fixed-seed DGP.  That file is the
drift guard; this suite is the identification-validity guard.

## How to add a new parity test

1. Add a deterministic DGP to `conftest.py` with a `@pytest.fixture(scope='session')`.
2. Store the population parameter in `df.attrs['true_effect']`.
3. In the test file, call the estimator and assert recovery with
   `_within_n_se(estimate, truth, se, n_sigma=4.0)`.
4. Document the DGP source and derivation in this file.

## High-N analytical parity (tight tolerance)

`test_paper_parity.py` escalates the standard recovery tests from
4-sigma / n~2000 to **2-sigma / n=5000-8000**.  The tolerance is
derived from the closed-form population parameter implied by each
DGP, not from any external R or Stata output.

### DID (homogeneous, staggered)

- Fixture: `dgp_did(n_units=5000, effect=0.8, staggered=True, seed=2026)`.
- Population ATT: **0.8** (set by the DGP; all cohorts, all post-periods).
- Estimators tested: CS2021, Sun-Abraham, Wooldridge — all must
  recover 0.8 within 2 sigma, and agree with each other pairwise
  within 2 * combined SE.

### RD (sharp)

- Fixture: `n=8000, x~Unif(-1,1), y = 2 + 3x + x^2 + 1.0 * (x>=0) + N(0, 0.25)`.
- Population jump at cutoff: **1.0**.
- Estimators tested: `rdrobust` with MSE-RD and CER-RD bandwidths.
- Cross-bandwidth stability test: MSE vs CER estimates agree within
  2 * combined SE.

### IV (Wald = 2SLS algebraic identity)

- Fixture: `n=5000`, binary Z, binary D, no covariates.
- Claim: 2SLS estimate must equal the manual Wald ratio to 1e-8.
- This is an algebraic identity, not a statistical claim — any
  deviation larger than 1e-8 indicates a numerical bug.

### Matching / weighting (CIA)

- Fixture: `n=5000`, binary D, 3 covariates, homogeneous effect = **2.0**.
- Estimators tested: `ebalance`, `cbps(ATT)`, `aipw`.
- All must recover 2.0 within 2 sigma.

### Proximal causal inference family (`proximal`, `proximal_regression`, `fortified_pci`)

- **DGP** (`test_proximal_parity.py`, all seeded `np.random.default_rng`):
  unmeasured confounder `U ~ N(0,1)`; proxies `Z = U + N(0,1)`
  (treatment-side) and `W = U + N(0,1)` (outcome-side); measured
  covariate `X ~ N(0,1)`; outcome
  `Y = 1.5*D + 1.0*U + 0.3*X + N(0,1)`, so the **true ATE = `GAMMA_D = 1.5`**
  and naive OLS-on-`(D,X)` inherits `U`'s confounding. Continuous-D
  variant uses `D = 0.8*U + 0.5*X + N(0,1)`; binary-D variant draws
  `D ~ Bernoulli(expit(0.8*U + 0.5*X))`. A separate just-identified
  fixture drops `X` so the 2SLS system is square (`n=2000`).
- **Anchor A (closed-form, tol 1e-9):** with a single `Z`, single `W`
  and no covariates the proximal 2SLS reduces to the just-identified IV
  estimator `(Z'X)^{-1} Z'Y` (instruments `[1,D,Z]`, regressors
  `[1,D,W]`). `sp.proximal`'s coefficient on `D` must equal the
  hand-computed `np.linalg.solve` entry to machine precision (probed
  |diff| ~2e-16). Algebraic identity, not a finiteness check.
- **Anchor B (recovery, 4-sigma):** single-draw `proximal` within 4 of
  its own SE of 1.5 (probed z~1.1); 40-rep Monte-Carlo mean within
  `4*SD/sqrt(40)` of 1.5 (probed 1.5004).
- **Anchor C (naive-bias contrast):** hand-rolled OLS slope of `Y` on
  `(D,X)` is `> 6` sigma above truth (probed ~1.98, z~30); `proximal`
  recovers truth within 4 sigma AND lands strictly below naive by a
  0.10 margin (directional de-confounding).
- **Anchor D (family consistency):** with binary `D` and one proxy of each
  kind, `proximal_regression` and `fortified_pci` solve the same equations
  (tol 1e-8), their outcome-bridge estimate is that of `sp.proximal`
  (tol 1e-8), and they recover 1.5 within 4 SE while the difference in means
  is more than 6 SE away. Continuous `D` is refused.
- **Two bridges, each wrong in turn:**
  `test_dec20b_proximal_bridges_parity.py` compares `proximal_regression`,
  `fortified_pci` and `bidirectional_pci` with R on the same bytes and reads a
  frozen Monte Carlo (1,000 draws per scenario) with planted effects.
- **Tolerance rationale:** machine-precision (1e-9) for the algebraic
  identity (A); 1e-8 where two code paths solve the same equations (D);
  4-sigma recovery bands (B, C) per the suite convention above.
- **References (bib keys grep-confirmed in `paper.bib`):**
  `@tchetgen2020introduction`, `@miao2018identifying`,
  `@cui2024semiparametric` (linear-bridge 2SLS implemented here),
  `@yu2025fortified` (fortified PCI), `@min2025regression`
  (bidirectional PCI, in the R comparison only).

### Principal stratification family (`principal_strat`, `survivor_average_causal_effect`)

- **DGPs** (`test_principal_strat_parity.py`, all seeded
  `np.random.default_rng`): (1) *encouragement* — AIR monotonicity
  (no-defiers) IV DGP with hand-set strata shares (always-takers 0.2,
  never-takers 0.3, compliers 0.5), random `Z`, uptake `D` (`= Z` for
  compliers), and outcome `Y = 1 + level(stratum) + TRUE_LATE*D + N(0,1)`
  with exclusion (the only `D`-driven term is `TRUE_LATE = 2.0`); (2)
  *monotone-strata* — no instrument, always-survivors 0.3 / compliers 0.4
  / never-survivors 0.3, `S = 1[AS] or D[CO]`; (3) *perfect-compliance* —
  `S == D` so everyone is a complier; (4) *survivor-bias* — truncation by
  death with always-survivors 0.5 (`Y(0)~N(5,1.5)`, `Y(1)~N(6,1.5)`, so
  `TRUE_SACE = 1.0`), a "protected" stratum 0.3 observed only under `D=1`
  with `Y~N(5.5,1.5)` contaminating the `(D=1,S=1)` cell, and doomed 0.2.
- **Anchor A (recovery, 4-sigma):** `principal_strat(instrument='z')`
  recovers the Wald LATE on `Y` within 4 bootstrap SE of `TRUE_LATE=2.0`
  (probed z~0.03), AND the first stage `P(D=1|Z=1)-P(D=1|Z=0)` recovers
  the 0.5 complier share within 4 two-proportion sigma (hand-rolled SE,
  probed z~0.7). A +20% bias on `tau_Y` lands ~8 sigma out.
- **Anchor B (closed-form, tol 1e-9):** (i) the monotonicity complier
  LATE equals the hand-computed Wald-mixture
  `(mu_11*p11 - mu_01*p10)/(p11-p10)` of the *sample* cell means (probed
  |diff| 0.0); (ii) perfect compliance forces `pi_complier=1`,
  `pi_always=pi_never=0` (exact) and collapses the LATE to
  `E[Y|D=1,S=1]=mean(Y|D=1)` (probed |diff| 0.0).
- **Anchor C (naive-bias contrast on the SACE):** the naive survivor
  comparison `E[Y|D=1,S=1]-E[Y|D=0,S=1]` is `>4` two-proportion sigma off
  `TRUE_SACE=1.0` (probed z~-8) because the `(D=1,S=1)` cell mixes
  always-survivors with the protected stratum; the Zhang-Rubin sharp
  bounds from `survivor_average_causal_effect` strictly bracket the truth
  (probed `[-0.15, 1.71] ∋ 1.0`). Both halves asserted.
- **Anchor D (internal consistency):** (i) the SACE `CausalResult.estimate`
  equals `(sace_lower+sace_upper)/2` exactly (tol 1e-12, probed 0.0) with
  `sace_lower <= sace_upper`; (ii) the three stratum proportions sum to 1
  exactly (telescoping identity) and the complier share recovers the
  hand-set 0.4 within 4 two-proportion sigma (probed z~1.0).
- **Anchor E (determinism):** the Zhang-Rubin point endpoints carry no
  bootstrap noise (sorted q-slice), so two same-seed
  `survivor_average_causal_effect` calls return bitwise-equal
  `sace_lower`/`sace_upper`/`estimate` — the partial-identification
  analogue of seed-stability.
- **Tolerance rationale:** machine-precision (1e-9 / 1e-12) for the
  closed-form cell-mean identities (B) and the midpoint / telescoping
  identities (D); 4-sigma recovery bands (A, C, D-ii) per the suite
  convention above; the bracket and determinism predicates (C, E) are
  non-tautological — a 20% estimate bias breaks A and B.
- **References (bib keys grep-confirmed in `paper.bib`):**
  `@frangakis2002principal`, `@zhang2003estimation` (Zhang-Rubin sharp
  SACE bounds), `@angrist1996identification` (AIR / Wald LATE under the
  encouragement design), `@ding2017principal`.

### Distributional treatment effects (`distributional_te`, `stochastic_dominance`)

- **DGP** (`test_distributional_te_parity.py`, all seeded
  `np.random.default_rng`): a pure location shift. The DTE arm draws an
  equal-split sample with control `Y0 ~ N(0, 1)` and treated
  `Y1 ~ N(MU, 1)`, `MU = 1.2` hand-set; treatment is assigned
  independently of the outcome shocks, so `distributional_te`'s
  no-covariate IPW propensity is the constant `D.mean() = 0.5` and the
  counterfactual CDF is exactly the control ECDF. The dominance arm
  builds a 6-donor + 1-treated panel (donor levels 1..6, treated
  pre-level 3.5, treatment at `t=5`) fed to `sp.discos`; the
  post-treatment treated series is either a uniform `+3.0` shift (FOSD
  present) or a symmetric straddle (offsets `[-1,-0.5,0,0.5,1]`,
  mean-preserving, crossing).
- **Anchor 1 (quantile shift, 4-sigma):** a location shift moves every
  quantile by `MU`, so the median QTE from `distributional_te` recovers
  `MU = 1.2` within 4 of its bootstrap SE (probed ~1.24, z ~1.0); the
  0.25/0.5/0.75 QTEs all sit within 0.20 of `MU`.
- **Anchor 2 (CDF closed form, abs tol 0.03):** the treated CDF at the
  counterfactual median `y=0` estimates `F_{Y1}(0) = Phi(-MU) = 0.1151`
  (probed |diff| ~4e-4); the counterfactual CDF at `y=0` is ~0.5
  (control N(0,1) median), guarding against an arm swap.
- **Anchor 3 (mean shift = area between CDFs, abs tol 0.10):** the
  Hoeffding / layer-cake identity `E[Y1]-E[Y0] = ∫(F0 - F1) dy` recovers
  `MU` by trapezoidal integration of the two estimated CDFs (probed
  ~1.23; tol ~4 sigma of the mean-difference SE).
- **Anchor 4 (stochastic dominance, two-sided):** a uniform `+3.0` shift
  makes `Y1` first-order dominate `Y0`, so `stochastic_dominance(order=1)`
  returns `dominates=True`, `min_gap>0`, `fraction_positive=1.0` (probed
  min_gap ~2.99) and order-2 also dominates; the mean-preserving
  crossing spread returns `dominates=False` with `min_gap<0<max_gap`
  (probed -0.97, 0.94) — asserting BOTH directions is the
  non-tautological core.
- **Anchor 5 (DiSCo avg-QTE consistency, abs tol 0.10/0.20):** the
  average quantile treatment effect from `sp.discos` recovers the
  hand-set post shift (3.0 for FOSD, ~0 for the mean-preserving spread),
  tying the dominance fixtures' point estimates back to the same truth.
- **Tolerance rationale:** 4-sigma recovery band (anchor 1) per the
  suite convention; absolute tolerances on anchors 2/3/5 are ~2-4x the
  relevant ECDF / mean-difference sampling SD, so each pins the estimate
  to a closed-form normal quantity rather than checking finiteness; the
  dominance predicates (anchor 4) are pure sign / ordering facts. A 20%
  estimate bias breaks anchors 1, 3 and 5 (probed: median QTE 1.49 vs
  band, mean shift 0.91 vs 0.10 tol, DiSCo avg-QTE 3.61 vs 0.10 tol).
- **References (bib keys grep-confirmed in `paper.bib`):**
  `@chernozhukov2013inference` (counterfactual-distribution inference,
  the framework `distributional_te` implements),
  `@gunsilius2023distributional` (Distributional Synthetic Controls, the
  DiSCo estimator feeding `stochastic_dominance`).

### Quantile treatment effects family (`qte`, `qdid`)

- **File:** `test_qte_parity.py`. First numerical anchor for the quantile
  treatment effect estimators `sp.qte` (Firpo 2007: quantile-regression
  and IPW-distribution variants) and `sp.qdid` (Athey & Imbens 2006
  quantile difference-in-differences), which previously had only smoke
  tests.
- **DGP:** the pure location-shift potential-outcome model `Y1 = Y0 +
  delta` with a HAND-SET constant shift. Under a constant shift every
  quantile of the treated distribution sits exactly `delta` above the
  matching control quantile, so the true `QTE(tau) = delta` is flat in
  `tau` (recovery uses `DELTA = 2.0` for the cross-section and a separate
  `DELTA_DID = 2.5` layered on a common `TREND = 1.0` for the four-cell
  `qdid` panel).
- **Anchor A (closed-form exact collapse, 1e-9):** when the treated
  empirical distribution is *exactly* the control ECDF shifted by `delta`
  (same baseline draw, duplicated and shifted), the no-covariate
  distribution-method QTE — uniform IPW weights, so a plain
  empirical-quantile difference — equals `delta` at every `tau` (probed
  ~4e-16). A matching four-cell `qdid` panel whose additive common trend
  cancels in the DID-quantile contrast recovers `delta` to ~7e-16.
- **Anchor B (known-DGP recovery, 4-sigma):** `qte` recovers `DELTA` at
  `tau in {.25,.5,.75}` within 4 bootstrap SE (probed z <2 at n=2000) and
  a 25-rep Monte-Carlo mean of the median QTE lands within `4*SD/sqrt(R)`
  of `DELTA` (probed mean 2.012, band 0.142); `qdid` recovers `DELTA_DID`
  within 4 SE (probed z ~0.2-0.75).
- **Anchor C (homogeneity):** a constant shift induces NO quantile
  heterogeneity, so the across-quantile spread of estimated effects is
  small (`<0.30`; probed <0.22) AND each effect sits within 0.30 of
  `DELTA` — "flat at the right level", not merely flat.
- **Anchor D (cross-method consistency, 0.10):** the two `qte` engines
  (quantile regression vs IPW distribution) agree on the per-quantile
  effects under a homogeneous shift (probed max gap ~0.01), since both
  target the same `QTE(tau)`.
- **Anchor E (orientation):** a strictly positive `delta` yields strictly
  positive estimates from both `qte` methods and `qdid`; a strictly
  negative `delta` flips every sign.
- **Tolerance rationale:** machine-precision (1e-9, ~6 orders over the
  probed ~4e-16 / ~7e-16 float slack) for the empirical-quantile
  identities (A); 4-sigma recovery bands (B) per the suite convention;
  the homogeneity spread / cross-method gap / sign predicates (C, D, E)
  are non-tautological ordering facts. A 20% multiplicative estimate bias
  breaks anchors A, B and C (probed: closed-form dev 0.60 vs 1e-9,
  recovery z up to 7.0, homogeneity dev 0.536 vs 0.30).
- **References (bib keys grep-confirmed in `paper.bib`):**
  `@firpo2007efficient` (efficient semiparametric QTE, the
  quantile-regression / IPW estimators `qte` implements),
  `@athey2006identification` (nonlinear DiD / changes-in-changes, the
  quantile-DiD contrast `qdid` implements).

### Interference family (`spillover`, `network_exposure`, `interference`)

- **DGPs** (`test_interference_parity.py`, all seeded
  `np.random.default_rng`): *partial interference* — units in clusters of
  size 6, peer `exposure` = leave-one-out share of treated cluster-mates,
  outcome `Y = 1 + DIRECT*D + SPILL*exposure + N(0,1)` with hand-set
  **`DIRECT = 1.5`** and **`SPILL = 2.0`**; an i.i.d. variant draws own
  treatment Bernoulli(0.5), and a *correlated* variant lets a cluster-level
  propensity `p ~ U(0.1,0.9)` drive both own and peers' treatment (with
  `SPILL = 3.0`) so `D` and `exposure` are positively correlated. *Network*
  — a degree-2 ring under a Bernoulli(0.3) design,
  `Y = 1 + 2.0*Z + 1.0*1{>=1 treated neighbour} + N(0,1)`, so the AS4
  contrasts target **`DIRECT_NET = 2.0`** and **`SPILL_NET = 1.0`**.
- **Anchor A (closed-form additivity, tol 1e-12):** `spillover` reports
  `total == direct + spillover` and `estimate == total` exactly (the
  estimator literally sums the two scalars; probed |diff| = 0.0), and the
  `detail` table echoes the same three numbers; `network_exposure`'s AS4
  contrasts obey `composite(c11-c00) == direct(c10-c00) +
  spillover_on_treated(c11-c10)` and `composite == mu(c11)-mu(c00)`
  exactly (algebraic identity among the HT means; probed |diff| = 0.0).
- **Anchor B (recovery, 4-sigma / MC band):** (i) `spillover`'s
  exposure-stratified direct effect recovers `DIRECT` within 4 of its
  bootstrap SE on a single draw (probed z ~0.5) and a 40-rep MC mean
  within `4*SD/sqrt(40)` of 1.5 (probed 1.497); (ii) the
  `network_exposure` AS4 direct / spillover contrasts recover
  `DIRECT_NET` / `SPILL_NET` as 24-rep MC means within `4*SD/sqrt(24)`
  (probed 2.10 / 1.07) — the per-draw Aronow-Samii Theorem-1 variance
  bound is too conservative for a single-draw z, so recovery is on the MC
  mean; this leg also exercises the `sp.interference("network_exposure",
  ...)` dispatcher route.
- **Anchor C (naive-bias contrast):** on the correlated DGP the
  SUTVA-ignoring hand-rolled diff-in-means is `> 6` sigma above `DIRECT`
  (probed ~2.03, z ~8.7) because it absorbs the `SPILL`-driven exposure
  contamination; `spillover`'s direct effect recovers truth within 4 sigma
  (probed z ~0.8) AND lands strictly below naive by a 0.10 margin
  (directional de-confounding, both halves asserted).
- **Anchor D (null spillover):** with `SPILL = 0` the spillover effect is
  within 4 SEs of zero (probed z ~0.7), with `SPILL > 0` it is `> 4` SEs
  from zero (probed z ~8.5), and the direct effect recovers `DIRECT`
  under BOTH (invariant to spillover magnitude — rules out leakage into
  the direct slot).
- **Tolerance rationale:** machine-precision (1e-12) for the additivity /
  partition identities (A) — exact float sums of the components, not
  finiteness checks; 4-sigma single-draw and `4*SD/sqrt(R)` MC bands for
  recovery (B) per the suite convention; the naive margin (C) and
  null/non-null SE predicates (D) are non-tautological ordering facts. A
  20% multiplicative estimate bias breaks anchors B, C and D (probed:
  recovery z 4.7, naive-recovery z 4.4, network MC dev 0.52 vs band 0.34,
  null-DGP direct-invariance z 4.9).
- **References (bib keys grep-confirmed in `paper.bib`):**
  `@hudgens2008toward` (partial-interference direct/spillover
  decomposition implemented by `spillover`), `@aronow2017estimating`
  (exposure-mapping Horvitz-Thompson estimator implemented by
  `network_exposure`).

### Causal-discovery family (`pc_algorithm`, `lingam`, `notears`)

- **File:** `test_causal_discovery_parity.py`. First **structure-recovery**
  anchor for the three discovery estimators (previously smoke-only).
  Because these return graphs, the ground truth is the *known DAG* of a
  hand-built linear SEM and the anchors are edge-set precision/recall,
  orientation correctness and seed-stability — not scalar tolerances.
- **DGPs** (all seeded `np.random.default_rng`): (i) **chain**
  `X1 -> X2 -> X3 -> X4`, coef `CHAIN_COEF = 1.5`, low noise — true
  skeleton `{X1-X2, X2-X3, X3-X4}`, true directed `{X1->X2, X2->X3,
  X3->X4}`; a Gaussian variant for PC/skeleton facts and a non-Gaussian
  (cubed-uniform disturbance) variant for LiNGAM, whose identifiability
  needs non-Gaussianity; (ii) **pure collider** `X0 -> X2 <- X1`
  (`X0 ⟂ X1`) — identifiable v-structure; (iii) **fork+collider**
  `X0->X1, X0->X2, X1->X3, X2->X3` for NOTEARS.
- **Anchor A (PC skeleton precision = recall = 1):** the recovered
  undirected skeleton on the Gaussian chain EQUALS the true skeleton as a
  set (probed exact on 8/8 seeds). An extra/missing edge drops a metric
  below 1.0.
- **Anchor B (PC naive-correlation contrast):** `|corr(X1,X4)|` ~0.92 —
  a marginal-correlation edge detector would link X1-X4 — yet PC, by
  conditioning on the mediator X3, leaves X1-X4 ABSENT. Both the strong
  marginal dependence AND the dropped edge are asserted (de-confounding a
  spurious link, not a finiteness check).
- **Anchor C (PC v-structure orientation):** on the pure collider PC
  orients exactly `{X0->X2, X1->X2}` (both into the collider) with no
  spurious X0-X1 edge.
- **Anchor D (LiNGAM directed precision = recall = 1 + coefficients):**
  on the non-Gaussian chain LiNGAM recovers the directed edge set
  `{X1->X2, X2->X3, X3->X4}` and the causal order `[X1,X2,X3,X4]`
  exactly; a 40-rep MC of each `B` coefficient (`adjacency[i,j]` = direct
  effect of j on i) sits within `4*SD/sqrt(40)` of `1.5` (probed means
  ~1.50, SD ~0.01-0.03). A +20% coefficient bias (-> 1.8) is many bands
  out.
- **Anchor E (NOTEARS skeleton recovery + valid DAG):** on the
  fork+collider NOTEARS recovers the undirected skeleton exactly
  (precision = recall = 1) and returns `h(W) = tr(e^{W∘W}) - d ~ 0`
  (probed 0.0, tol 1e-6) — a genuine acyclic graph. NOTEARS is
  deliberately NOT anchored on edge *orientation* (varsortability on
  standardised Gaussian data, Reisach et al. 2021 — out of scope here).
- **Anchor F (seed stability):** PC skeleton, LiNGAM order and NOTEARS
  skeleton are identical across 3 independent seeds — the recovered
  structure is a property of the DGP, not the RNG.
- **Tolerance rationale:** the structure-recovery anchors are exact
  set/orientation identities (precision = recall = 1, no tolerance); the
  coefficient anchor uses a 4-sigma MC band (suite convention); the DAG
  anchor uses 1e-6 on `h(W)` (the augmented Lagrangian targets `h_tol=1e-8`
  then zeroes tiny weights, so probed `h = 0`). A 20% structural/coefficient
  bias breaks A, C, D and the order/coefficient facts (probed: spurious
  edge -> precision 0.75; flipped order/reversed collider fail equality;
  coef 1.8 vs band ~0.013).
- **References:** `@spirtes2000causation` (PC) and `@zheng2018dags`
  (NOTEARS) are grep-confirmed in `paper.bib`. DirectLiNGAM (Shimizu
  et al., JMLR 12, 2011) has no bib key in `paper.bib`, so the method is
  named without a fabricated citation per CLAUDE.md §10.

### Matrix-completion causal panel family (`matrix_completion`, `mc_panel`)

- **File:** `test_matrix_completion_parity.py`. First numerical anchor
  for `sp.matrix_completion` (article alias, `d` -> `treat`) and
  `sp.mc_panel`, both routing to `MCPanel.fit` (soft-imputed
  nuclear-norm completion, Athey et al. 2021), which previously had only
  smoke tests.
- **DGPs:** (1) *pure completion* — a KNOWN rank-2 matrix
  `M = a⊗b + c⊗e` (exact rank 2; singular values ~`18.6, 15.6, 0, ...`)
  observed as `Y = M + noise`, with ~30% of cells HELD OUT by labelling
  them `treat == 1`. Held-out cells never enter the control mask
  `Omega` (mc_panel.py:234), so `model_info['completed_matrix']` is the
  estimator's reconstruction of `M` on those cells. (2) *causal panel* —
  a staggered treated/control panel whose control surface is a known
  rank-2 trend `M = level + loading*ramp`; the last 6 units get a
  hand-set additive `TAU = 3.0` from period `T0` on, so the true
  counterfactual is `M` and `ATT == TAU`.
- **Anchor A (known-rank-2 recovery, noise floor 0.05):** with
  `max_rank=2` and a small `lambda`, the relative Frobenius error
  `||L - M||_F / ||M||_F` on the held-out cells is below 0.05 (probed
  ~0.017 at noise sd 0.02) — pins the reconstruction to the hand-set
  `M`, not finiteness.
- **Anchor B (noiseless near-exact collapse, rtol 1e-2):** with `Y = M`
  exactly and `lambda=1e-4`, the masked relative Frobenius error
  collapses to ~1e-5, a near-closed-form recovery (~3 orders under
  1e-2).
- **Anchor C (singular-value gap / rank-2 recovery):** run with `lambda`
  ONLY (no `max_rank`), so rank must EMERGE from thresholding. At the
  converged fixed point the data matrix's 3rd singular value is a
  genuine nonzero (probed ~0.78; the raw zero-filled data has it at
  ~5.1) that `lambda=1.0` drives to exactly 0, leaving
  `effective_rank == 2` and `s[2]/s[1] == 0` (1e-12). NOT a tautology of
  `max_rank`.
- **Anchor D (causal ATT recovery + naive-bias contrast):** `sp.mc_panel`
  recovers `TAU = 3.0` within 4 bootstrap SE (probed z ~0.2) AND a
  trend-ignoring naive pre/post contrast on the treated units is biased
  high by > 1.5 (probed ~6.7 vs 3.0); both are asserted, and mc_panel
  lands strictly below the naive value by > 1.0 (directional
  de-confounding). `sp.matrix_completion(d=...)` returns the same
  estimate to 1e-12 (alias-mapping pin).
- **Anchor E (determinism / seed-stability):** `random_state` pins the
  bootstrap, so two identical calls return bitwise-equal `estimate` and
  `se` (probed diff 0.0).
- **Tolerance rationale:** noise-floor 0.05 (A, ~3x over probed 0.017)
  and rtol 1e-2 (B, ~3 orders over probed 1e-5) for Frobenius recovery;
  4-sigma recovery band (D) per the suite convention; the rank gap,
  alias identity and determinism are exact (1e-12). A 20% multiplicative
  estimate bias breaks anchors A and D (probed: rel-Fro 0.19 vs 0.05;
  ATT z ~15 vs 4).
- **References (bib key grep-confirmed in `paper.bib`):**
  `@athey2021matrix` (Matrix Completion Methods for Causal Panel Data
  Models, the estimator `mc_panel` implements).

### Bunching family (`bunching`, `general_bunching`)

`tests/reference_parity/test_bunching_parity.py` — first numerical
anchor for the bunching estimators (previously smoke-only). Bunching
bins the running variable around a policy threshold, fits a
*counterfactual* polynomial to the density EXCLUDING a bunching region,
and reads off the excess mass = observed - counterfactual there. Every
anchor pins the estimate to a hand-set integer excess or a hand-set
elasticity, never to finiteness.

- **Anchor A (closed-form excess-mass integral, tol 1e-9):** the
  histogram is built DETERMINISTICALLY (points placed at bin centres) so
  per-bin counts follow a polynomial I control — first flat, then linear
  `a + b*center`. With exactly `EXCESS` extra points in one in-region
  bin, np.polyfit reproduces the counterfactual exactly and
  `model_info['excess_mass_raw']` equals the integer I planted while
  `counterfactual_at_threshold` equals the polynomial intercept
  (observed |diff| = 0.0). The linear variant pins the in-region
  counterfactual INTEGRAL (sum over the four in-region bin centres),
  computed by hand, not merely a constant. For `general_bunching` a flat
  density pins the elasticity to
  `EXCESS / (n * f_at * bandwidth^2)` (observed ~5e-17).
- **Anchor B (known-DGP recovery, rtol 0.10):** smooth uniform base +
  `N_EXTRA=2000` planted bunchers inside the default region —
  `excess_mass_raw` recovers `N_EXTRA` within 10% (probed max rel error
  4.9% over 6 seeds). `general_bunching` recovers a strongly nonzero
  corrected elasticity at |z| ~25. A reported kink `elasticity` (when
  `dt` is given) is pinned finite and positive.
- **Anchor C (null: smooth density, NO notch):** with no planted
  bunchers the normalised excess / corrected elasticity is within 4 SE
  of zero (probed |z| < 1) — the required contrast to B; a method that
  fabricated mass would fail it.
- **Anchor D (internal-consistency identity, tol 1e-9):** the reported
  normalised B equals `excess_mass_raw / counterfactual_at_threshold`
  exactly (bunching.py:242), and `general_bunching`'s naive (order-2)
  and bias-corrected elasticities coincide on a flat counterfactual
  where higher-order terms vanish.
- **Tolerance rationale:** 1e-9 for the closed-form integral and the
  normalisation identity (exact in arithmetic; observed 0.0 / ~5e-17);
  rtol 0.10 for stochastic recovery (~2x over probed 4.9%); 4-sigma
  band for the null. A 20% multiplicative estimate bias breaks anchors A
  and B (probed: closed-form excess off by exactly 20%; recovery rel
  error 0.215 vs 0.10).
- **References (bib keys grep-confirmed in `paper.bib`):**
  `@kleven2013using` (Using Notches to Uncover Optimization Frictions
  and Structural Elasticities) and `@chetty2011adjustment` (Adjustment
  Costs, Firm Responses, and Micro vs. Macro Labor Supply Elasticities)
  — the kink/notch bunching framework these estimators implement.

### Dynamic-panel GMM family (`xtabond`, `gmm`)

`tests/reference_parity/test_gmm_dynamic_panel_parity.py` — first
numerical anchor for the Arellano-Bond dynamic-panel GMM estimator
`sp.xtabond` and the generic moment-condition GMM `sp.gmm` (both
previously smoke-only). The DGP is the canonical Arellano-Bond panel
`y_it = RHO*y_{i,t-1} + BETA*x_it + alpha_i + e_it` with HAND-SET
`RHO = 0.5`, `BETA = 1.0`, a unit fixed effect `alpha_i` correlated with
the lagged dependent variable, a strictly-exogenous `x_it`, and a long
burn-in for near-stationarity (every draw seeded via `default_rng`).

- **Anchor A (known-DGP recovery, 4-sigma).** Over a 20-panel
  Monte-Carlo bank (N=250, T=7) the mean `xtabond` `rho_hat` recovers
  `RHO = 0.5` within `4·SD/√reps` (probed MC mean 0.504, band ~0.032;
  AB-GMM is essentially unbiased at this T); separately a single larger
  draw (N=400, T=7) recovers `BETA = 1.0` within 4 of its reported SE
  (probed `beta_hat` ~0.966, SE ~0.026).
- **Anchor B (Nickell-bias contrast).** The within-group (LSDV)
  estimator of `RHO` is biased DOWN at small T (Nickell 1981): across an
  8-seed bank its rho is asserted strictly below truth by a 0.10 margin
  (probed ~0.33, max 0.357). The test then asserts BOTH that AB-GMM
  recovers `RHO` within 4 sigma AND that it lands strictly above the
  within-group estimate on the same panel — directional de-biasing, not
  mere execution.
- **Anchor C (cross-method consistency: `sp.gmm` == `sp.xtabond`, rtol/atol
  1e-5).** The Arellano-Bond first-differenced moment system (regressors
  `[Δy_{t-1}, Δx]`, block-diagonal lagged-level instruments plus the `Δx`
  standard instrument, one-step weight `A = (Σ_i Z_i' H Z_i)^-1` with the
  MA(1) `_ab_H`) is rebuilt by hand and minimised through the *generic*
  `sp.gmm` one-step path with that `W = A`. Its `(rho, beta)` must equal
  `xtabond`'s coefficient table; probed max|diff| ~3e-7 (limited by BFGS
  `gtol=1e-8` vs xtabond's closed-form solve), so 1e-5 gives ~30x
  headroom while staying far tighter than any meaningful coefficient gap.
- **Anchor D (orientation).** `RHO > 0` and `BETA > 0` ⇒ both the
  lagged-Y and `x` coefficients come back positive.
- **Tolerance rationale.** 4-sigma recovery band (A, B) per the suite
  convention; `rtol/atol = 1e-5` for the GMM-vs-xtabond identity (C). A
  +20% multiplicative estimate bias breaks anchors A (MC mean →~0.605,
  ~3.3 band-widths out; BETA →1.2, ~8 sigma) and C (coefficients diverge
  by exactly 20% >> 1e-5) — confirmed by an adversarial mutation run
  (4 of 6 tests fail under injection).
- **References (bib keys grep-confirmed in `paper.bib`):**
  `@arellano1991some` (Some Tests of Specification for Panel Data — the
  estimator `xtabond` implements), `@blundell1998initial`,
  `@roodman2009xtabond`, and `@hansen1982large` (Large Sample Properties
  of GMM Estimators — the framework `sp.gmm` implements). The Nickell
  small-T bias (Nickell 1981, *Econometrica* 49(6)) is named without a
  bib key — no entry in `paper.bib`.

### Continuous-treatment dose-response family (`dose_response`, `continuous_did`)

`tests/reference_parity/test_dose_response_parity.py` gives the GPS
dose-response curve (`sp.dose_response`, Hirano-Imbens generalized
propensity score) and continuous-treatment DiD (`sp.continuous_did`)
their first numerical anchor — both previously had only smoke tests.
Two DGP shapes drive everything: a linear-Gaussian cross-section
`Y = BETA*D + g*X + noise` (population dose-response is a line of slope
`BETA = 0.8`), and a two-period continuous-dose panel whose post-period
gain is `TAU*D` (`TAU = 0.5`).

- **Anchor A (recovery):** with the dose independent of `X`
  (unconfounded), `sp.dose_response`'s `avg_marginal_effect` recovers
  `BETA` within abs tol 0.10 (probed dev 0.019); the headline
  `effect_25_to_75` recovers `BETA*(d75-d25)` within 4 sigma.
- **Anchor B (closed-form / internal consistency):** with linear
  treatment/outcome models the curve is a straight line, so
  `effect_25_to_75` equals `curve_slope*(dose_75-dose_25)` read off that
  same curve, abs tol 5e-2 (probed |diff| ~8e-3 — `np.gradient` endpoint
  slack + the Gaussian-pdf GPS column).
- **Anchor C (naive-bias contrast):** on the X-confounded DGP the naive
  `Y~D` OLS slope is biased high (~1.77 vs truth 0.80) while the
  flexible-GBM GPS marginal effect lands STRICTLY between truth and the
  naive slope (~0.91) — directional de-confounding, both asserted.
- **Anchor D (recovery):** `continuous_did(method='twfe')`'s `dose*post`
  coefficient recovers `TAU` within 4 sigma (probed z ~-1.6).
- **Anchor E (naive-bias contrast):** with a unit fixed effect
  correlated with dose, a cross-section regression of post-period `Y` on
  dose is ~94 sigma biased high (~3.50 vs 0.50); the DiD differences the
  FE away and recovers `TAU` within 4 sigma (probed z ~-0.1), both
  asserted plus the DiD slope < naive - 1.0.
- **Anchor F (cross-method consistency):** `method='cgs'` ties the same
  hand-set `TAU` through two estimands — the level ATT over the treated
  support equals `TAU*E[D|D>0]` (2.72 vs 2.77, 4 sigma) and the
  `acrt_overall` derivative recovers the slope `TAU` (0.506, SE 0.015).
- **Anchor G (determinism / seed-stability):** both estimators pin the
  bootstrap on an explicit seed; two identical calls return
  bitwise-equal `estimate` and `se` (probed diff 0.0).
- **Tolerance rationale:** abs tol 0.10 on the GPS marginal (A, ~5x over
  probed 0.019) and 5e-2 on the curve identity (B, ~6x over probed
  8e-3); 4-sigma recovery bands (A-iqr, D, E, F) per the suite
  convention. A 20% multiplicative estimate bias breaks anchors A
  (marginal dev 0.14 > 0.10), C and E (estimate exceeds the naive
  ceiling / falls outside the band), D (twfe z ~20 vs 4) and F
  (cgs-level z ~4.9 vs 4).
- **References (bib keys grep-confirmed in `paper.bib`):**
  `@hirano2004propensity` (The Propensity Score with Continuous
  Treatments — the GPS curve `dose_response` implements),
  `@kennedy2017parametric` (doubly-robust continuous-treatment effects),
  `@callaway2024difference` (Difference-in-Differences with a Continuous
  Treatment — target of `method='cgs'`) and `@dechaisemartin2018fuzzy`
  (Fuzzy Differences-in-Differences).

## External parity (offline procedure)

For true cross-package numerical parity with R/Stata, run the
following offline and record results in a comment block inside
the relevant test file:

```r
library(did)
data(mpdta)
r <- att_gt(yname="lemp", tname="year", idname="countyreal",
            gname="first.treat", data=mpdta, control_group="nevertreated")
summary(r)
# Record r$att[1] etc. as EXPECTED_ATT_GT in the test file.
```

```stata
use https://users.nber.org/~rdehejia/data/nsw_dw.dta, clear
teffects ipw (re78) (treat age education), atet
matrix list r(b)
```

The offline values are pinned as constants with a comment citing the
command that produced them.  This gives the strong external-parity
guarantee without requiring R/Stata in CI.

## feols(vce="wild") vs Stata reghdfe + boottest

`tests/reference_parity/test_feols_wild_boottest_parity.py` pins
`sp.feols(..., vce="wild")` to Stata's `boottest` (David Roodman), the canonical
wild cluster bootstrap implementation. Produced on a fixed 600-obs / 15-cluster
panel with Stata 18 MP, `reghdfe` 6.13.1, `boottest` 4.5.3:

```stata
import delimited wild_parity.csv, clear
reghdfe y x z, absorb(firm) vce(cluster firm)   // _b[x]=.06576571  _se[x]=.02719398
boottest x, reps(99999) weighttype(rademacher) nograph
// with 15 clusters, boottest enumerates all 2^15=32768 Rademacher draws (exact)
// r(p)=.02630615   r(CI)=[.0089431, .12568656]
```

StatsPAI `feols(vce="wild", cluster="firm", wild_reps=99999, seed=12345)`:
coef=0.06576571, CRV1 SE=0.02719398 (both match reghdfe to ~1e-9), wild
p=0.026530 (vs boottest's exact 0.026306 — Monte-Carlo agreement). The data
generator is inlined in the test so the pinned Stata values apply without
R/Stata in CI.

## ivreg(vce="wild") vs Stata ivreg2 + boottest (WRE)

`tests/reference_parity/test_iv_wild_boottest_parity.py` pins
`sp.ivreg(vce="wild")` — the WRE (wild restricted efficient) bootstrap of
Davidson-MacKinnon (2010) — to Stata `boottest` after `ivreg2`. Produced with
Stata 18 MP, `ivreg2` 04.1.12, `boottest` 4.5.3:

```stata
* strong instruments (F~284), 600 obs / 20 clusters
ivreg2 y w (d = z1 z2), cluster(firm)        // _b[d]=.07075778
boottest d, reps(99999) weighttype(rademacher) nograph   // r(p)=.20155202

* weak instruments (F~4), 400 obs / 16 clusters  (discriminates efficient RF)
ivreg2 y (d = z1), cluster(firm)             // _b[d]=.19650046
boottest d, reps(99999) weighttype(rademacher) nograph   // r(p)=.34120178
```

StatsPAI `ivreg(vce="wild", cluster="firm", wild_reps=99999)`: coef matches
ivreg2 to ~1e-9; the WRE p-value matches boottest to Monte-Carlo error
(strong 0.2016 vs 0.20155; weak 0.3415 vs 0.3412). The weak-IV panel selects
the *efficient* reduced form (the naive variant gives 0.426), confirming the
implementation matches boottest's WRE rather than a simpler approximation.

## Multi-endogenous WRE + two-way IV cluster

`test_iv_wild_boottest_parity.py` also pins:

* **Two endogenous regressors** (700 obs / 22 clusters): `ivreg2 y w (d1 d2 =
  z1 z2 z3), cluster(firm)` gives `_b[d1]=.09126668`, `_b[d2]=-.16573432`;
  `boottest d1/d2` gives `r(p)=.21079211` / `.01408014`. StatsPAI WRE (99999
  reps, seed 42): coefs match to ~1e-8, p = 0.2103 / 0.0149 (Monte-Carlo
  agreement; 0.2101 / 0.0151 before the restricted model was fitted by LIML,
  see `test_regcmd_stata_r_parity.py` for the exact enumerated comparison).
* **Two-way IV cluster** (800 obs / 25×18 clusters): `ivreg2 y w (d = z1 z2),
  cluster(firm year) small` gives `_b[d]=.31606801`, `_se[d]=.0519819`.
  `sp.ivreg(..., cluster=["firm","year"])` matches both exactly (the
  `(G_min/(G_min-1))*((n-1)/(n-k))` finite-sample factor equals ivreg2 `small`).

## IV CR2 / CR3 vs R clubSandwich

`test_iv_wild_boottest_parity.py` pins `ivreg(vce="CR2"/"CR3")` to
`clubSandwich::vcovCR(ivreg(...), type=...)` (R 4.5, clubSandwich + AER):

```r
library(AER); library(clubSandwich)
m <- ivreg(y ~ w + d | w + z1 + z2, data=df)     # strong panel
sqrt(diag(vcovCR(m, cluster=df$firm, type="CR2")))["d"]  # 0.05302589
sqrt(diag(vcovCR(m, cluster=df$firm, type="CR3")))["d"]  # 0.05482302
```

`sp.ivreg(..., vce="CR2"/"CR3")` matches to machine precision on both the
strong (0.05302589 / 0.05482302) and weak (0.31924312 / 0.33575834) panels.
The adjustment is A_g = (I - H_g)^{-p} on the projected 2SLS regressors
(p = 1/2 for CR2, p = 1 for CR3), with H_g = Xhat_g (Xhat'X)^{-1} Xhat_g'.

## IV Conley spatial HAC vs Stata acreg

`test_iv_wild_boottest_parity.py` pins `ivreg(vce="conley")` to `acreg`
(Colella-Lalive-Sakalli-Thoenig), 500 obs with lat/lon:

```stata
ssc install acreg
acreg y w (d = z1 z2), spatial latitude(lat) longitude(lon) dist(200)
// _b[d]=.37557529   _se[d]=.03839704
```

`sp.ivreg(..., vce="conley", conley_lat="lat", conley_lon="lon",
conley_cutoff=200)` matches coef and SE to machine precision. Key detail
(read from acreg.ado): the distance is a **planar** approximation, not
great-circle — 111 km per degree latitude and `cos(lat_b)*111` per degree
longitude anchored at the column point b (an asymmetric weight matrix, then V
is symmetrised). Uniform kernel inside the cutoff; no small-sample correction
without acreg's `small` option.

## regress(vce=...) — OLS standard-error cells vs Stata/R

`tests/reference_parity/test_ols_se_external_parity.py` pins the native
`sp.regress(vce=...)` cells to the same 400-obs regression panel used
elsewhere (`ols_reg_panel.csv` under `_fixtures/`, with
`ols_conley_panel.csv` adding synthetic lat/lon for Conley):

* **CR2 / CR3 / jackknife** vs R `sandwich::vcovCL(HC2/3)` — the
  Pustejovsky-Tipton 2018 small-sample factor on top of the
  bias-reduced adjustment. Frozen values: `0.0267156` (HC2) and
  `0.0284225` (HC3). Matches to 1e-5.
* **two-way** (cluster=[a,b]) vs Stata `reghdfe y x, vce(cluster a b)`
  (Cameron-Gelbach-Miller 2011 inclusion-exclusion). Frozen value:
  `0.019039`. Matches to 1e-5.
* **Conley** vs Stata `acreg y x, spatial lat lon dist(5)` (the
  same acreg-compatible planar-distance formula we use for the IV path
  in `iv_conley_vcov`). Frozen value: `0.05587958`. Matches to 1e-5.
* **wild WCR**: MC-based; the test asserts a finite p in [0,1] (the
  Stata `boottest` external parity for the WCR is already covered by
  `test_feols_wild_boottest_parity.py`).
