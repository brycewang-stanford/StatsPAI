# Clean-room spec: `nonparametric/lprobust.py` (audit row H5)

Rewrite of `sp.lprobust_at_point` and the five `sp.lpbwselect_*` selectors,
which until 2026-10-20 self-declared being a port of R `nprobust` (GPL-3).
Implementation: `src/statspai/nonparametric/lprobust.py` (public API),
`src/statspai/nonparametric/_lprobust_bw.py` (building blocks, input
validation) and `src/statspai/nonparametric/_lprobust_select.py` (selector
plumbing: plug-in error mapping, rule-of-thumb inputs, the `imse-dpi` grid
loop, the CE rescaling).

## Inputs used

- Papers: Calonico, Cattaneo and Farrell (2019, JSS) [@calonico2019nprobust],
  Sections 2.1 to 2.6; Calonico, Cattaneo and Farrell (2018, JASA) and its
  supplement S.II.2 [@calonico2018effect]; the supplement of Calonico,
  Cattaneo and Titiunik (2014, ECMA) S.2.6 [@calonico2014robust] (pilot
  constants, regularization term).
- Help pages: R `?lprobust`, `?lpbwselect`; Stata `lprobust.sthlp`,
  `lpbwselect.sthlp`.
- Black box: R `nprobust` 1.0.0 (exported `lprobust()` / `lpbwselect()` only)
  on the committed CSVs and on constructed data; the replaced Python module
  through its public outputs only (to measure output changes).
- Not read: any source of `nprobust` / `rdrobust` / `lpdensity` (R, Stata,
  Python), the unredacted replaced module or its history,
  `tests/reference_parity/_fixtures/_verify_rdbwselect_cascade.R`.
  One line of the old module was shown once by a Python `RuntimeWarning`
  (a `bw = (...) ** r_exp if denom > 0 else inf` expression); it states the
  closed form below, which the paper gives anyway.

"Black-box" below means the statement was learned by running the reference,
not from the papers.

## Estimand and estimator (paper, Section 2.1 and 2.5)

At a point `x0`, with `u_h = (x - x0)/h`, `W_h = diag(K(u_h)/h)`, `R_p` the
basis `(1, u_h, ..., u_h^p)` and `q = p + 1`:

- conventional: `tau_us = nu! e_nu' (R_p'W_h R_p)^{-1} R_p'W_h Y / h^nu`;
- bias-corrected: replace `R_p'W_h` by
  `Xi = R_p'W_h - rho^(p+1) Lambda_p e_(p+1)' (R_q'W_b R_q)^{-1} R_q'W_b`,
  `rho = h/b`, `Lambda_p = R_p'W_h u_h^(p+1)`;
- both are linear in `Y`; `se = nu!/h^nu * sqrt(sum_i l_i^2 v_i)` with `l`
  the row of the corresponding operator.

Sample: rows with `K > 0` in the `h` window or the `b` window (union). The
compact kernels are supported on `|u| <= 1` (Epanechnikov `0.75(1-u^2)`,
triangular `1-|u|`, uniform `0.5`); the gaussian kernel uses every row.
Black-box: `N` counts the union window (Stata fixture: 317 at `h=0.8, b=1.2`).

Differences from the reference, kept from the replaced code: no `bwcheck` is
applied to supplied bandwidths (black-box: R `lprobust` enlarges a supplied
`h` and `b` to the distance to the 21st nearest observation by default;
`did_had` passes bandwidths it wants used as given). The function needs more
than `p + 2` rows in the window and raises if the `h` window holds fewer than
`p + 1` distinct `x` values or the `b` window fewer than `q + 1`.

## Variance: nearest-neighbour residuals (CCF 2018 supplement S.II.2.3)

`v_i = J_i/(J_i + 1) (y_i - mean of matched y)^2`; the match set is every
other row whose distance to `x_i` is at most the `nnmatch`-th smallest such
distance (ties at the last neighbour all enter), computed within the
estimation sample. Black-box: the reference's standard errors are reproduced
to 1e-15 with ties matched whole and residuals computed inside the window,
not on the full sample. The estimator has `vce = "nn"` only; the residual
choices `hc0`-`hc3` and `cr1`-`cr3` exist inside `lpbwselect_ce_dpi`.

## MSE-optimal direct plug-in (`mse-dpi`, paper Section 2.3, `p - nu` odd)

Closed form `h = ((1+2nu) V / (2(o+1-nu) n D))^(1/(2o+3))` for a fit of order
`o` estimating derivative `nu`, with (all at a pilot bandwidth `v`):

- `V = n v nu!^2 sum_i l_i^2 v_i` (pre-asymptotic variance, NN residuals in
  the pilot window);
- bias multiplier `c = nu!/(o+1)! e_nu' Gamma^{-1} Lambda` at `v`;
- `D = c^2 (d^2 + 3 bwregul Var(d))`, `d` an estimate of `m^(o+1)(x0)` from
  an order-`o+1` local fit at a second bandwidth, `Var(d)` its NN sandwich
  variance. The `3 Var` regularization is the one of the CCT (2014)
  supplement. `D <= 0` gives an infinite bandwidth (then capped).

Black-box facts (each reproduced to 1e-12 or better against R):

1. Pilot `v = C_K min(sd, IQR/1.349) n^(-1/5)`, `sd` with `n-1`, quartiles
   type 7, `C_K` = 2.34 / 2.576 / 1.843 / 1.06 (epa / tri / uni / gau), the
   normal-reference constants of the CCT supplement rounded as shown.
2. Three stages ("second generation"):
   - stage 1: `o = p+2, nu = p+2`; `d` = `m^(p+3)` from an order-`p+3`
     kernel-weighted fit at bandwidth `max(x) - min(x)`; no regularization.
     Found on exactly quartic data, where only a weighted wide fit (not an
     unweighted global polynomial) reproduces the reference for
     non-uniform kernels;
   - stage 2: `o = p+1, nu = p+1` gives `b`, with `d` from stage 1's
     bandwidth; regularized;
   - stage 3: `o = p, nu = deriv` gives `h`, with `d` at `b`; regularized.
3. Every stage bandwidth (and the pilot) is floored at the distance to the
   `bwcheck`-th nearest observation; stage bandwidths are capped at
   `max|x - x0|`. R rejects `bwcheck = 0`; so does this module.
4. Every local fit inside a selector (pilot, derivative and wide fits)
   must see more distinct `x` values in its window than it has
   coefficients; otherwise `DataInsufficient`. With exactly `order + 1`
   distinct values the fit interpolates the cell means and its constants
   are not estimates. Black-box: R refuses the same windows (on a 12-point
   integer support at `x0 = 0`, R errors for both the triangular window
   with 4 distinct values and the Epanechnikov one with 3). The criterion
   is a count, so it does not depend on floating-point thresholds.
5. Returned extra keys (kept from the old API): `V_h = (1+2nu) V / nu!^2`,
   `B_h = 2(p+1-nu) (c d)^2 / nu!^2`, likewise `V_b`, `B_b` for stage 2,
   so `h^(2p+3) = V_h / (n (B_h + regularization))`.

`p - deriv` even raises `MethodIncompatibility` (the paper's Case 2 needs a
numerical minimization; not implemented, as before).

## Rule of thumb (`mse-rot`)

Black-box (old outputs and R): `h = ((1+2nu) V / (2(p+1-nu) n B^2))^(1/(2p+3))`
with `B = C1 m^(p+1)(x0)/(p+1)!` and `V = C2 sigma^2 / f(x0)`:

- `C1 = e_nu' S^{-1} c`, `C2 = e_nu' S^{-1} T S^{-1} e_nu` with the moments
  over the one-sided support `[0, 1]`, at every evaluation point (interior
  points included);
- `m^(p+1)` from an order-`p+3` kernel-weighted fit at bandwidth `range(x)`;
- `sigma^2 = SSR/(n - p - 4)` of an unweighted global polynomial of degree
  `p + 3`;
- `f` the uniform-kernel density estimate `#{|x - x0| <= v} / (2 n v)` at the
  pilot `v` of the chosen kernel;
- no cap, no `bwcheck` floor (black-box: R returns `h > max|x - x0|` and
  `h < bmin` unchanged);
- gaussian kernel (**black-box, 2026-12-25**): the moments run over the half
  line `[0, inf)` and `f` uses the pilot constant of the Epanechnikov kernel.
  Needed density against that one: equal to 1e-11 at three points.

## Integrated selectors

- `imse-rot` (black-box): `V` and `B^2` of `mse-rot` averaged over
  `quantile(x, seq(0.05, 0.95, by = 0.025))` (37 points), then the same
  closed form. It ignores `eval` and `imsegrid`.
- `imse-dpi` (black-box, isolated on exactly cubic data where `d` is known):
  grid `imsegrid` equally spaced points on `[min x, max x]`; at each point the
  pointwise stages 1 and 2 above (with that point's floored pilot);
  `b = closed form(mean V_b, mean c^2 d^2)` (no regularization); `h = closed
  form(mean V_h, mean c^2 d^2)` where each point's `d` is estimated at that
  point's own regularized, capped and floored `mse-dpi` `b`. No cap or floor
  on the two averages. It ignores `eval`.

## Coverage-error rule of thumb (`ce-rot`, paper Section 2.6)

`h_ce = h_mse n^(-p/((2p+3)(p+3)))`, `b_ce = b_mse n^(-(q+2)/((2q+5)(q+3)))`.
Black-box: the exponent's parity is that of `o - nu` (for `b`, `q - (p+1)`
is even), and the `bwcheck` floor acts before the rescaling.

## Coverage-error direct plug-in (`ce-dpi`, 2026-12-29)

Implementation: `_lprobust_ce.py`; the residual conventions are in
`_lprobust_bw.py` (`fit_residuals`, `sandwich_sum`).

Inputs: the supplement of [@calonico2018effect], S.II.1.2 and S.II.2.2 (terms of
the expansion), Section 2.6 of [@calonico2019nprobust] (what is minimized), and
the appendix of Calonico, Cattaneo and Farrell, "Coverage Error Optimal
Confidence Intervals for Local Polynomial Regression", Bernoulli 28(4),
2998-3022, 2022, doi 10.3150/21-BEJ1445 (arXiv:1808.01398), which prints the
same terms; the help pages; and output of R `nprobust` 1.0.0 and Stata
`lpbwselect` 1.0.0. No source was read. The terms were separated by running
the programs on constructed data (twins at equal distance from `x0`, which fix
the nearest-neighbour residuals; `bwcheck = n`, which fixes the pilot).

Steps, for `p - nu` odd and `q = p + 1`:

1. `h` of `mse-dpi`, same options. The expansion is evaluated at that `h` with
   `rho = 1`, where the bias-corrected estimate is the order-`q` fit.
2. Averages run over the `N` rows of the window (black box: not over `n`).
   `G = mean(r r'K)/h`, `l0 = nu! e_nu' G^-1 r K`,
   `l1(i,j) = h l0_i - l0_j r_j' G^-1 r_i K_i`. `v_i = e_i^2`, `e` the signed
   residual. The averages over pairs leave out `i = j` (black box).
3. `q1` is the sum of the printed terms, `q2 = -z/(2 s2)`,
   `q3 = z^3/3 * mean(l0^3 e^3)/h / s2^2`, `s2 = mean(l0^2 v)/h`.
4. `B1 = m^(p+2)/(p+2)! * mean(l0 u^(p+2))/h`, `B2` with `p + 3`. The
   derivatives come from unweighted polynomials over the whole sample, of
   degree `p + 4` and `p + 5` (black box).
5. Boundary form: minimize
   `|q1/(n h) + n h^(2p+5) (B1 + h B2)^2 q2 + h^(p+2) (B1 + h B2) q3|` over
   `(0, range(x))`. Interior form: with `eta = B1/h_mse + B2`, minimize
   `|q1/s + s^(2p+7) eta^2 q2 + s^(p+3) eta q3|` over the same interval and
   return `s n^(-1/(p+4))`.
6. Brent's line search, absolute tolerance `eps^(1/4)` (R's `optimize`
   default; Stata lands on the same values), whatever the range of `x`. With
   `x` in `[0, 0.01]` this moves `h` by a few percent from the exact minimum
   (black box: R's values are reproduced to 2e-9 with this tolerance and only
   to 4e-2 with one that follows the range). `search_tol=` sets another one,
   and a warning gives both bandwidths when they differ by more than 1 percent.
   R has no such argument, but `(c x, y / sqrt(c))` is the same problem in other
   units, so R on rescaled data checks a tolerance `c` times finer.
7. The reported `b` is that of `ce-rot`. No cap or `bwcheck` floor on `h`.

Black-box facts that differ from the printed formula or that it leaves open:

- **`z` is 1.959964**, rounded. With the exact quantile the bandwidths are off
  by 3e-9; with this value by 1e-13.
- **The raw power inside `l1`.** The supplement prints `X^(p+1)` of row `i`
  where the average over rows belongs. In the sums over pairs the programs
  evaluate it as printed. The term with `l1(i,i)` uses the average.
- **Units.** The squared skewness is multiplied by
  `z^3/3 + 7z/4 + s2 z(z^2-3)/4`. The last part carries `s2`, in the units of
  `x y^2`, and so is not free of the units of either: `x` times `c` acts as `y`
  times `sqrt(c)`. Both papers print it and both programs have it.
  `lpbwselect_ce_dpi` warns when it moves `h` by more than 10 percent.
- **`B1`, `B2` with `nu > 0`.** The programs use `e_0' G^-1` (the weights of the
  fitted value) where the formula has `nu! e_nu' G^-1`. The default follows
  them; `bias_weights = "derivative"` follows the formula.
  `test_derivative_weights_give_the_bias_of_the_estimate` shows which bias each
  one is.
- **`p - nu` even**: both programs return their `ce-rot`. Refused here, as for
  the other selectors.
- **Residuals.** `hc1` multiplies by `sqrt(N/(N-k))`. In the coverage-error
  step the residual is that of the order-`q` fit and the leverage of `hc2` and
  `hc3` that of the order-`p` fit. `cr1`, `cr2`, `cr3` take the pointwise
  residuals of `hc1`, `hc2`, `hc3` (the help page describes block-adjusted
  ones); clusters enter the `mse-dpi` stages through the sum by cluster times
  `(N-1)/(N-k) G/(G-1)` with the counts of the window, and not the
  coverage-error step.

Known limits of the programs, checked by running them:

- The global polynomials use raw powers of `x`. With `x` in `[30, 32]` R's
  bandwidth differs from the one for `x - 30` by up to a factor of two; Stata's
  is off by 2e-5 with an origin of 10 and by a factor of two with one of 100.
  With `p = 5` R's own answer moves by up to 1e-4 when the origin moves by 0.5.
  Here the fit is on centred `x`.
- They do not centre `y` either: with `y` near 1e5 and `p = 3` R's `h` and `b`
  move by up to 3e-5. R on `y - 1e5` gives our values.
- Stata, `p = 3` with `x` in `[0, 0.01]`: already the `mse-dpi` bandwidth is off
  by up to 45 percent from the one for `200 x`, divided by 200. R's scales.
- Where the objective reaches zero, the line search ends on a side that
  rounding decides, so `h` can differ by up to the tolerance (1.2e-4 in the units
  of `x`). On `ce_dpi_data.csv` one of 260 points is affected (7e-6 relative); on
  ten other data sets, 2 of about 1,500 (3e-5 and 3.5e-4, the latter with n = 70).
- Stata: the option `interior` stops with Mata error 3001 under `ce-dpi`; missing
  values in `y` stop `lpbwselect` with error 3301.
- R `lprobust` then widens `h` and `b = h / rho`, each on its own, to the
  `bwcheck`-th neighbour, for every selector and for supplied bandwidths; Stata
  `lprobust` does not. `sp.lprobust` and `sp.did_had` follow Stata;
  `sp.lprobust(widen=True)` follows R.

Verification: `tests/reference_parity/test_ce_dpi_parity.py`. R: 80 cases at five
points, Stata: 48, worst 1.7e-8 outside the point above; a finer search against
R on rescaled data; `widen=True` against R `lprobust` for all six selectors; R
`DIDHAD` and Stata `did_had` end to end, also with doses below 0.03 and with 40
groups.

## Numerics

QR on `sqrt(W) R` for every weighted fit; the global polynomial on `x`
rescaled to `[-1, 1]`. Differences between this module, the replaced code
and R were arbitrated by re-evaluating the same formulas in 50-digit
arithmetic (`mpmath` at 50 to 60 digits, normal equations solved at that precision,
nearest-neighbour variances from the double-precision data). Two examples,
listed as high precision / this module / R / replaced code:
`mse-rot` at the largest `x` of the Stata fixture (`p = 3`, uniform):
2.305973027596 / 2.305973027593 / 2.305973106 / 2.305973787, so this
module is within 1.4e-12 of the 50-digit value, R 3.4e-8 and the replaced
code 3.3e-7; `mse-dpi` (`p = 1`, epa, same
point, `bwcheck = 21`): 2.813292466211719 / 2.8132924662117165 / not run /
2.813292466380733 (replaced code off by 6e-11). These differences, up to
2e-9 on the `did_had` path and 1.5e-6 at `p = 3`, were accepted by the
coordinating line (cr-rd-core) on 2026-10-20.

## Verification

- `tests/reference_parity/test_lprobust_parity.py` (Stata fixture and R
  values pinned before the rewrite) passes unchanged.
- `tests/reference_parity/test_lprobust_cleanroom.py`: 600 R black-box cases
  from `_fixtures/_generate_lprobust_selectors_R.R` at rel 1e-9 (1e-8 for the
  rule of thumb at `p = 3`), plus identities.
- `did_had` tests unchanged.

## Output changes against the replaced code

Over ~9,300 calls (5 datasets, 4 kernels, orders 0-3, option sweeps):
`p = 1, deriv = 0` (the `did_had` path) agrees to 2e-9 relative; larger
differences (up to 1.5e-6, `mse-rot` `p = 3` at the sample maximum) are
rounding in ill-conditioned fits, and the high-precision checks above show
the new values are the accurate ones. Behaviour changes: `bwcheck = 0` now
raises (it returned the maximum distance for every bandwidth, an artefact of
indexing the `bwcheck`-th distance at position -1); singular pilot windows
raise `NumericalInstability` or `DataInsufficient` where the old code
sometimes returned numbers from a singular solve; exactly identified pilot
windows (distinct `x` = coefficients) raise `DataInsufficient`, as in the
reference; supplied-bandwidth fits whose window has too few
distinct `x` values raise instead of returning unstable numbers.
