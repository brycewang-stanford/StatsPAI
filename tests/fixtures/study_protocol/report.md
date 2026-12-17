# A study kept from the first version

- **outcome**: y
- **treatment**: d
- **estimand**: LATE for compliers

## Result

The primary analysis of the protocol (step `main`) gives 0.5717, standard error 0.2502, interval [0.07836, 1.065], p = 0.02336. Verdict of the protocol's own checks: **caution**.

```python
sp.ivreg(formula='y ~ x + (d ~ z)', robust='robust')
```

## Steps

| Step | Role | Call | Status | Estimate | SE | 95% CI | p | Checks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| first_stage | diagnostic | sp.effective_f_test | done | - | - | - | - | CAUTION |
| main | primary | sp.ivreg | done | 0.5717 | 0.2502 | [0.07836, 1.065] | 0.02336 | - |
| weak_iv_robust | diagnostic | sp.anderson_rubin_test | done | - | - | - | - | - |
| reduced_form | variation | sp.regress | done | 0.2545 | 0.1037 | [0.04991, 0.4591] | 0.01503 | - |
| ols | variation | sp.regress | done | 0.1535 | 0.06185 | [0.03155, 0.2755] | 0.01389 | - |

## Diagnostics

- `first_stage`: F_eff = 21.06, first_stage_F = 20.76, n_instruments = 1, n_obs = 200, fe_dof = 0, stock_yogo_10pct = 23.1, alpha = 0.05
- `weak_iv_robust`: ar_stat = 7.082, ar_df = [1, 197], ar_pvalue = 0.008427, ar_ci = [0.1503, 1.206], beta_2sls = 0.5717, first_stage_F = 20.76, first_stage_f = 20.76, effective_F = 21.06, effective_f = 21.06, tF_critical_value = 2.573, n_instruments = 1

## Checks

- **CAUTION** `first_stage`: F_eff = 21.06 (rule: >= 23.11; Olea-Pflueger critical value for a worst-case bias of 10%; below it, read the Anderson-Rubin interval)

## Calls beside the primary one

- `first_stage`: `sp.effective_f_test(endog='d', instruments=['z'], exog=['x'], vcov='HC1')`
- `weak_iv_robust`: `sp.anderson_rubin_test(y='y', endog='d', instruments=['z'], exog=['x'], vcov='HC1')`
- `reduced_form`: `sp.regress(formula='y ~ z + x', robust='robust')`
- `ols`: `sp.regress(formula='y ~ d + x', robust='robust')`

## Human checkpoints

- `main`: Does the instrument affect the outcome only through the treatment? **approved by PI at 2026-12-17T06:13:51.373Z. z was drawn at random**

## Everything that was estimated

4 estimation call(s) in the ledger: 1 primary, 2 declared variation(s), 1 not declared.

- 1 not declared, ledger line 9; reason: without the covariate

## Record

- protocol `protocol.yaml`, SHA-256 `a8e3b73ae4e359334de9df17bfc87703792a9c6eac550d7ee78877f7664dddd2`
- data `data.csv`, 200 rows, SHA-256 `d343bd992676794dc3b938701585752ec982d0fa35fb30511c0e410f51d995c0`
- ledger `specification-history.jsonl`, seal `4310f10d17da00e4ee1b9986a8ec00a61d1e7b724e9a0846a7f9aa5545c1d5d7`
- StatsPAI 1.55.0

Check it with `statspai protocol verify <this folder>`.

What this record shows: which calls were declared before they ran, every estimate made through this protocol's ledger, and whether the numbers come out again from the same data. What it does not show: analyses run outside the ledger, whether the data had been looked at before the protocol was written, who typed the name on a checkpoint, or whether the identifying assumption is true.
