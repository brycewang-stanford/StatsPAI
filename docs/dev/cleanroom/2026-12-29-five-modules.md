# Clean-room record: five modules (2026-12-29)

Rows Y1 to Y5 of `docs/dev/2026-10-20-license-provenance-audit.md`. The full
rules, and what settled each open point, are in the "Provenance" section of
each module. This file records who read what and how the result was checked.

For every module one session wrote the new file without opening the old one,
its git history or the source of the reference program. A second session
swapped the files, read the new one, and repeated part of the comparison with
new random data.

| Module | Read | Not read |
| --- | --- | --- |
| `matching/_psmatch2_noreplace.py` | `psmatch2` help file; Stata 18 and the old module as black boxes | `psmatch2.ado`, the old module |
| `matching/_psmatch2_trim.py` | `psmatch2` and `kdensity` help files; the public text on `trim` in `sp.psmatch2`; both black boxes | same |
| `matching/_nnmatch_weighted.py` | `nnmatch` help file; `sp.match` docstring; both black boxes | `nnmatch.ado`, the old module, `matching/nnmatch.py` |
| `measurement_error/_simex_asymptotic.py` | help pages of R `simex`; the callers, tests and notes in this repository; both black boxes | the source of R `simex`, the old module |
| `regression/robust_reg.py` | the manual entry [R] rreg; tests and fixtures here; both black boxes | `rreg.ado`, the old module |

One exposure to record: the docstring of
`tests/reference_parity/test_rreg_stata_parity.py` and the registry named the
count of positive weights in the pseudovalue factor. Stata's output confirms
that count on its own (`genwt()`, `e(rmse)` and `e(V)` over several `tune()`).

## Checks

| Module | Against the old module | Against the reference program |
| --- | --- | --- |
| `_psmatch2_noreplace` | 12,872 + 6,000 calls, identical | Stata: 480 + 160 runs, same pairs, `r(att)` to 4e-15 |
| `_psmatch2_trim` | identical for continuous scores; differs in the edge cases listed in the CHANGELOG, where Stata sides with the new one | Stata: 10,760 runs, 4 differ (equal densities, decided by rounding in Stata); 300 runs of the second session, same flags |
| `_nnmatch_weighted` | 16,000 random inputs (233,000 matched sets) and 1,440 calls of `sp.match` at the default `dtol`: identical | Stata: `dtol=0` agrees in 1,420 of 1,440 runs (old: 1,033) and in 600 of 600 with `robust()` |
| `_simex_asymptotic` | 1,999 random inputs: 5e-12 for the linear, quadratic and log-linear curves; the old nonlinear curve loses its digits | R `simex` 1.8: 1e-10 (linear and quadratic; Gaussian, logit, Poisson). Exact rational arithmetic, all curves: 5e-14 |
| `robust_reg` | 599 ordinary data sets: 6e-12 (coefficients), 3e-14 (standard errors) | Stata: 311 of the 312 random data sets both programs fit, 1.5e-10; the last has 5 rows and converges in neither |
