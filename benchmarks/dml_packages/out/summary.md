Shared folds and shared learners. Estimate (standard error).

| data, model, learners | DoubleML | StatsPAI | EconML | CausalML | Causalis | paneldml | R DoubleML | Stata ddml | R ddml |
|---|---|---|---|---|---|---|---|---|---|
| pension, plr_linear | 5905.19 (1533.2) | 5905.19 (1533.2) | 5905.19 (1533.28) |  |  |  | 5905.19 (1533.2) | 5905.18 (1533.3) | 5905.18 (1533.3) |
| pension, plr_logit | 6103.36 (1472.42) | 6103.36 (1472.42) | 6103.36 (1472.49) | 6103.36 (12.4961) |  |  | 6103.36 (1472.42) | 6103.35 (1472.51) |  |
| pension, plr_rf | 8889.73 (1337.89) | 8889.73 (1337.89) | 8889.73 (1337.96) | 8889.73 (12.3141) |  |  |  |  |  |
| pension, irm_ate_linear | 1874.45 (3593.31) | 1874.45 (3593.31) | 1874.45 (3593.49) |  | 1874.45 (3593.49) | 1874.45 (3593.49) | 1874.45 (3593.31) | 1874.45 (3593.31) | 1874.45 (3593.49) |
| pension, irm_att_linear | -950.514 (8932.48) | -950.514 (8932.48) |  |  | -950.514 (8932.93) | -950.514 (8932.68) | -955.61 (8936.97) | -955.61 (8936.97) | -949.24 (8931.81) |
| pension, irm_ate_linear_normalized | 1993.6 (3496.1) | 1993.6 (3496.1) |  |  | 1993.6 (3489.22) | 1993.6 (3496.28) |  |  |  |
| pension, irm_ate_rf | 7963.91 (1160.27) | 7963.91 (1160.27) | 7963.91 (1160.33) |  | 7963.91 (1160.33) |  |  |  |  |
| pension, irm_att_rf | 10558 (1650.83) | 10558 (1650.83) |  |  | 10558 (1650.91) |  |  |  |  |
| bonus, plr_linear | -0.0723102 (0.0353473) | -0.0723102 (0.0353473) | -0.0723102 (0.0353508) | -0.0723102 (0.00049603) |  |  | -0.0723102 (0.0353473) |  | -0.0723098 (0.0353542) |
| bonus, plr_logit | -0.0722661 (0.035345) | -0.0722661 (0.035345) | -0.0722661 (0.0353484) | -0.0722661 (0.00049603) |  |  | -0.0722661 (0.035345) |  |  |
| bonus, plr_rf | -0.0782484 (0.0353658) | -0.0782484 (0.0353658) | -0.0782484 (0.0353693) | -0.0782484 (0.000495819) |  |  |  |  |  |
| bonus, irm_ate_linear | -0.070073 (0.0357461) | -0.070073 (0.0357461) | -0.070073 (0.0357496) |  | -0.070073 (0.0357496) | -0.070073 (0.0357496) | -0.070073 (0.0357461) |  | -0.070073 (0.0357496) |
| bonus, irm_att_linear | -0.0751461 (0.0357147) | -0.0751461 (0.0357147) |  |  | -0.0751461 (0.0357182) | -0.0751461 (0.0357452) | -0.0751472 (0.0357148) |  | -0.0751458 (0.0357181) |
| bonus, irm_ate_linear_normalized | -0.0700875 (0.0355546) | -0.0700875 (0.0355546) |  |  | -0.0700875 (0.035558) | -0.0700875 (0.0355581) |  |  |  |
| bonus, irm_ate_rf | -0.0757681 (0.0357274) | -0.0757681 (0.0357274) | -0.0757681 (0.0357309) |  | -0.0757681 (0.0357309) |  |  |  |  |
| bonus, irm_att_rf | -0.0796266 (0.0356316) | -0.0796266 (0.0356316) |  |  | -0.0796266 (0.0356351) |  |  |  |  |
| sim, plr_linear | 0.990122 (0.059207) | 0.990122 (0.059207) | 0.990122 (0.0592218) |  |  |  | 0.990122 (0.059207) | 0.990119 (0.0592432) | 0.990119 (0.0592432) |
| sim, plr_logit | 0.995195 (0.0593814) | 0.995195 (0.0593814) | 0.995195 (0.0593963) |  |  |  | 0.995195 (0.0593814) |  |  |
| sim, plr_rf | 1.02241 (0.051372) | 1.02241 (0.051372) | 1.02241 (0.0513848) |  |  |  |  |  |  |
| sim, irm_ate_linear | 0.973858 (0.0709106) | 0.973858 (0.0709106) | 0.973858 (0.0709283) |  |  | 0.973858 (0.0709283) | 0.973858 (0.0709106) | 0.973858 (0.0709106) | 0.973858 (0.0709283) |
| sim, irm_att_linear | 0.947901 (0.0882431) | 0.947901 (0.0882431) |  |  |  | 0.947901 (0.0919667) | 0.948787 (0.0889837) | 0.948787 (0.0889837) | 0.947665 (0.0880875) |
| sim, irm_ate_linear_normalized | 0.976536 (0.0699145) | 0.976536 (0.0699145) |  |  |  | 0.976536 (0.069932) |  |  |  |
| sim, irm_ate_rf | 1.05593 (0.0594133) | 1.05593 (0.0594133) | 1.05593 (0.0594281) |  |  |  |  |  |  |
| sim, irm_att_rf | 1.06342 (0.0672332) | 1.06342 (0.0672332) |  |  |  |  |  |  |  |
| pension, pliv_linear | 8514.5 (2206.68) | 8514.5 (2206.68) | 8514.5 (2206.68) |  |  |  | 8514.5 (2206.68) | 8514.49 (2206.82) | 8514.49 (2206.82) |
| pension, iivm_linear | 2721.69 (5216.74) | 2721.69 (5216.74) |  |  |  |  | 2721.69 (5216.74) |  | 2721.69 (5217) |
| pension, iivm_linear_folds_zd | 3727.77 (4587.46) | 3727.77 (4587.46) |  |  | 3727.77 (4587.46) |  |  |  |  |
| pension, iivm_rf | 11437.5 (1664.58) | 11437.5 (1664.58) |  |  |  |  |  |  |  |
| cluster, plr_iid | 0.400914 (0.0223466) | 0.400914 (0.0223466) | 0.400914 (0.0223521) |  |  |  |  |  |  |
| cluster, plr_clustered | 0.400914 (0.0302889) | 0.400914 (0.0302889) |  |  |  |  |  | 0.400914 (0.0304957) |  |
| cluster, two_treatments_d1 | 0.468926 (0.0227519) | 0.468926 (0.0227519) | 0.468046 (0.0227872) |  |  |  | 0.468926 (0.0227519) |  |  |
| cluster, two_treatments_d2 | -0.204473 (0.0252667) | -0.204473 (0.0252667) | -0.204327 (0.0253014) |  |  |  | -0.204473 (0.0252667) |  |  |
| did, att_linear | 2.00546 (0.0707215) | 2.00546 (0.0707215) |  |  |  |  |  |  |  |
| did, att_linear_not_normalized | 2.00563 (0.0715777) | 2.00563 (0.0715777) |  |  |  |  |  |  |  |

Relative gap to Python DoubleML, estimate / standard error, largest over the rows a package has:

- StatsPAI: 34 rows; estimate 0.0e+00 (sim plr_rf), SE 0.0e+00 (pension plr_linear); rows with both gaps below 1e-8: 34
- EconML: 19 rows; estimate 1.9e-03 (cluster two_treatments_d1), SE 1.6e-03 (cluster two_treatments_d1); rows with both gaps below 1e-8: 1
- CausalML: 5 rows; estimate 0.0e+00 (pension plr_logit), SE 9.9e-01 (pension plr_logit); rows with both gaps below 1e-8: 0
- Causalis: 11 rows; estimate 0.0e+00 (pension irm_ate_linear_normalized), SE 2.0e-03 (pension irm_ate_linear_normalized); rows with both gaps below 1e-8: 1
- paneldml: 9 rows; estimate 0.0e+00 (sim irm_att_linear), SE 4.2e-02 (sim irm_att_linear); rows with both gaps below 1e-8: 0
- R DoubleML: 16 rows; estimate 5.4e-03 (pension irm_att_linear), SE 8.4e-03 (sim irm_att_linear); rows with both gaps below 1e-8: 13
- Stata ddml: 9 rows; estimate 5.4e-03 (pension irm_att_linear), SE 8.4e-03 (sim irm_att_linear); rows with both gaps below 1e-8: 2
- R ddml: 11 rows; estimate 1.3e-03 (pension irm_att_linear), SE 1.8e-03 (sim irm_att_linear); rows with both gaps below 1e-8: 0

Sensitivity, 401(k), cf_y = cf_d = 0.03, one-sided 95% limits

- sens_irm_bounds: DoubleML -2020.16, 5769.05; StatsPAI -2020.16, 5769.05; EconML -2020.16, 5769.05
- sens_irm_ci: DoubleML -7799.96, 11844.5; StatsPAI -8095.58, 11548.8
- sens_irm_ci_alpha10: EconML -8095.58, 11548.8
- sens_irm_rv: DoubleML 0.0145545, 5.9255e-06; StatsPAI 0.0145533, 0
- sens_plr_bounds: DoubleML 2111.51, 9698.86; StatsPAI 2111.51, 9698.86; EconML 2111.51, 9698.86
- sens_plr_ci: DoubleML -355.647, 12356.6; StatsPAI -546.205, 12166
- sens_plr_ci_alpha10: EconML -548.388, 12164.5
- sens_plr_rv: DoubleML 0.0463039, 0.027215; StatsPAI 0.0463036, 0.0259182; EconML 0.0463036, 0.0259043

Each package's defaults over ten seeds (`run_defaults.py`)

| data | setting | n | mean | min | max | mean SE | range / SE |
|---|---|---|---|---|---|---|---|
| pension | Causalis_IRM_default | 10 | 9235.78 | 8322.99 | 10595.9 | 1549.65 | 1.467 |
| sim | Causalis_IRM_default | 10 | 0.939119 | 0.838087 | 1.01563 | 0.0837718 | 2.119 |
| pension | CausalML_XGBRRegressor_default | 10 | 7014.56 | 5536.59 | 8840.53 | 14.3197 | 230.727 |
| sim | CausalML_XGBRRegressor_default | 10 | 1.00908 | 0.96433 | 1.05643 | 0.00118297 | 77.859 |
| pension | DoubleML_plr_lasso | 10 | 5878.05 | 5737.27 | 5978.72 | 1532.39 | 0.158 |
| pension | DoubleML_plr_rf | 10 | 8779.95 | 8566.52 | 8999.18 | 1346.29 | 0.321 |
| pension | DoubleML_plr_rf_10_repeats | 10 | 8767.09 | 8606.62 | 8843.69 | 1344.92 | 0.176 |
| pension | DoubleML_irm_rf | 10 | 7833.09 | 7764.99 | 8061.96 | 1167.47 | 0.254 |
| sim | DoubleML_plr_lasso | 10 | 0.98624 | 0.982436 | 0.989847 | 0.0590241 | 0.126 |
| sim | DoubleML_plr_rf | 10 | 1.01988 | 1.00696 | 1.03364 | 0.0511162 | 0.522 |
| sim | DoubleML_irm_rf | 10 | 1.06155 | 1.04691 | 1.07694 | 0.0594737 | 0.505 |
| pension | EconML_LinearDML_default | 10 | 7340.24 | 5370.61 | 8599.78 | 1465.2 | 2.204 |
| pension | EconML_LinearDRLearner_default | 10 | 2169.14 | -7725.08 | 8160.94 | 5912.19 | 2.687 |
| sim | EconML_LinearDML_default | 10 | 1.0063 | 0.975944 | 1.04025 | 0.0525762 | 1.223 |
| sim | EconML_LinearDRLearner_default | 10 | 1.02107 | 0.990412 | 1.05676 | 0.0529548 | 1.253 |
| pension | EconML_LinearDML_cv5_mc_iters5 | 5 | 8185.49 | 6692.16 | 9108.08 | 1448.32 | 1.668 |
| pension | StatsPAI_plr_default | 10 | 8578.84 | 8362.21 | 8952.14 | 1418.36 | 0.416 |
| pension | StatsPAI_irm_default | 10 | 8415.09 | 7455.69 | 9656.48 | 1389.17 | 1.584 |
| pension | StatsPAI_plr_rf | 10 | 8779.95 | 8566.52 | 8999.18 | 1346.29 | 0.321 |
| sim | StatsPAI_plr_default | 10 | 1.01913 | 1.00857 | 1.03017 | 0.0510749 | 0.423 |
| sim | StatsPAI_irm_default | 10 | 1.00518 | 0.963958 | 1.05256 | 0.0631436 | 1.403 |
| sim | StatsPAI_plr_rf | 10 | 1.01988 | 1.00696 | 1.03364 | 0.0511162 | 0.522 |
