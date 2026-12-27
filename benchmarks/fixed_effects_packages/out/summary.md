# Same specification, every package

Reference: R fixest with tight tolerances. 'rel' is |x / fixest - 1|.


## castle_1way_iid

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | -0.0078779076 | 0.0277755791 | 550 | 0.0e+00 | 0.0e+00 |
| fixest_default | -0.0078779076 | 0.0277755791 | 550 | 0.0e+00 | 0.0e+00 |
| statspai | -0.0078779076 | 0.0277755791 | 550 | 0.0e+00 | 0.0e+00 |
| statspai_hdfe_ols | -0.0078779076 | 0.0277755791 | 550 | 0.0e+00 | 0.0e+00 |
| pyfixest | -0.0078779076 | 0.0277755791 | 550 | 0.0e+00 | 0.0e+00 |
| pyfixest_tight | -0.0078779076 | 0.0277755791 | 550 | 0.0e+00 | 0.0e+00 |
| fereg | -0.0078779076 | 0.0277755791 | 550 | 3.8e-15 | 3.6e-15 |
| fereg_tight | -0.0078779076 | 0.0277755791 | 550 | 3.8e-15 | 3.6e-15 |
| hdfe_stream | -0.0078779076 | 0.0277755791 | 550 | 1.3e-15 | 0.0e+00 |
| hdfe_stream_pf | -0.0078779076 | 0.0277755791 | 550 | 1.3e-15 | 0.0e+00 |
| fasthdfe | -0.0078779076 | 0.0277755791 | 550 | 0.0e+00 | 0.0e+00 |
| PanelOLS | -0.0078779076 | 0.0277755791 | 550 | 2.4e-15 | 0.0e+00 |
| AbsorbingLS | -0.0078779076 | 0.0264564793 | 550 | 1.3e-15 | 4.7e-02 |
| AbsorbingLS_debiased | -0.0078779076 | 0.0277755791 | 550 | 1.3e-15 | 0.0e+00 |
| statsmodels | -0.0078779076 | 0.0277755791 | 550 | 1.8e-13 | 3.6e-15 |

## castle_2way_iid

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 0.0693984339 | 0.0334258232 | 550 | 0.0e+00 | 0.0e+00 |
| fixest_default | 0.0693984339 | 0.0334258232 | 550 | 0.0e+00 | 0.0e+00 |
| statspai | 0.0693984339 | 0.0334258232 | 550 | 0.0e+00 | 0.0e+00 |
| statspai_hdfe_ols | 0.0693984339 | 0.0334258232 | 550 | 0.0e+00 | 0.0e+00 |
| pyfixest | 0.0693984339 | 0.0334258232 | 550 | 1.3e-15 | 0.0e+00 |
| pyfixest_tight | 0.0693984339 | 0.0334258232 | 550 | 1.3e-15 | 0.0e+00 |
| fereg | 0.0693984339 | 0.0334258232 | 550 | 2.8e-15 | 2.9e-15 |
| fereg_tight | 0.0693984339 | 0.0334258232 | 550 | 2.8e-15 | 2.9e-15 |
| hdfe_stream | 0.0693984339 | 0.0334258232 | 550 | 0.0e+00 | 0.0e+00 |
| hdfe_stream_pf | 0.0693984339 | 0.0334258232 | 550 | 0.0e+00 | 0.0e+00 |
| fasthdfe | 0.0693984339 | 0.0334600534 | 550 | 0.0e+00 | 1.0e-03 |
| PanelOLS | 0.0693984339 | 0.0334258232 | 550 | 0.0e+00 | 0.0e+00 |
| AbsorbingLS | 0.0693984339 | 0.0315177493 | 550 | 0.0e+00 | 5.7e-02 |
| AbsorbingLS_debiased | 0.0693984339 | 0.0334258232 | 550 | 0.0e+00 | 0.0e+00 |
| statsmodels | 0.0693984339 | 0.0334258232 | 550 | 4.8e-14 | 0.0e+00 |

## castle_2way_hc1

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 0.0693984339 | 0.0343119688 | 550 | 0.0e+00 | 0.0e+00 |
| fixest_default | 0.0693984339 | 0.0343119688 | 550 | 0.0e+00 | 0.0e+00 |
| statspai | 0.0693984339 | 0.0343119688 | 550 | 0.0e+00 | 0.0e+00 |
| statspai_hdfe_ols | 0.0693984339 | 0.0343119688 | 550 | 0.0e+00 | 0.0e+00 |
| pyfixest | 0.0693984339 | 0.0343119688 | 550 | 1.3e-15 | 0.0e+00 |
| pyfixest_tight | 0.0693984339 | 0.0343119688 | 550 | 1.3e-15 | 0.0e+00 |
| fereg | 0.0693984339 | 0.0343119688 | 550 | 2.8e-15 | 5.9e-15 |
| fereg_tight | 0.0693984339 | 0.0343119688 | 550 | 2.8e-15 | 5.9e-15 |
| hdfe_stream | 0.0693984339 | 0.0343119688 | 550 | 0.0e+00 | 0.0e+00 |
| hdfe_stream_pf | 0.0693984339 | 0.0343119688 | 550 | 0.0e+00 | 0.0e+00 |
| fasthdfe | 0.0693984339 | 0.0343471065 | 550 | 0.0e+00 | 1.0e-03 |
| PanelOLS | 0.0693984339 | 0.0343119688 | 550 | 0.0e+00 | 0.0e+00 |
| AbsorbingLS | 0.0693984339 | 0.0323533103 | 550 | 0.0e+00 | 5.7e-02 |
| AbsorbingLS_debiased | 0.0693984339 | 0.0343119688 | 550 | 0.0e+00 | 2.9e-15 |
| statsmodels | 0.0693984339 | 0.0343119688 | 550 | 4.8e-14 | 2.9e-15 |

## castle_2way_cl

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 0.0693984339 | 0.0558596357 | 550 | 0.0e+00 | 0.0e+00 |
| fixest_default | 0.0693984339 | 0.0558596357 | 550 | 0.0e+00 | 0.0e+00 |
| statspai | 0.0693984339 | 0.0558596357 | 550 | 0.0e+00 | 0.0e+00 |
| statspai_hdfe_ols | 0.0693984339 | 0.0558596357 | 550 | 0.0e+00 | 0.0e+00 |
| pyfixest | 0.0693984339 | 0.0558596357 | 550 | 1.3e-15 | 1.8e-15 |
| pyfixest_tight | 0.0693984339 | 0.0558596357 | 550 | 1.3e-15 | 1.8e-15 |
| fereg | 0.0693984339 | 0.0558596357 | 550 | 2.8e-15 | 1.9e-15 |
| fereg_tight | 0.0693984339 | 0.0558596357 | 550 | 2.8e-15 | 1.9e-15 |
| hdfe_stream | 0.0693984339 | 0.0558596357 | 550 | 0.0e+00 | 1.8e-15 |
| hdfe_stream_pf | 0.0693984339 | 0.0558596357 | 550 | 0.0e+00 | 1.8e-15 |
| fasthdfe | 0.0693984339 | 0.0558596357 | 550 | 0.0e+00 | 0.0e+00 |
| PanelOLS | 0.0693984339 | 0.0580554529 | 550 | 0.0e+00 | 3.9e-02 |
| AbsorbingLS | 0.0693984339 | 0.0547414255 | 550 | 0.0e+00 | 2.0e-02 |
| AbsorbingLS_debiased | 0.0693984339 | 0.0585915257 | 550 | 0.0e+00 | 4.9e-02 |
| statsmodels | 0.0693984339 | 0.0585915257 | 550 | 4.8e-14 | 4.9e-02 |

## castle_2way_cl2

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 0.0693984339 | 0.0551058408 | 550 | 0.0e+00 | 0.0e+00 |
| fixest_default | 0.0693984339 | 0.0551058408 | 550 | 0.0e+00 | 0.0e+00 |
| statspai | 0.0693984339 | 0.0551058408 | 550 | 0.0e+00 | 1.8e-15 |
| statspai_hdfe_ols | 0.0693984339 | 0.0551058408 | 550 | 0.0e+00 | 1.8e-15 |
| pyfixest | 0.0693984339 | 0.0551058408 | 550 | 1.3e-15 | 0.0e+00 |
| pyfixest_tight | 0.0693984339 | 0.0551058408 | 550 | 1.3e-15 | 0.0e+00 |
| fereg | 0.0693984339 | 0.0551058408 | 550 | 2.8e-15 | 3.7e-15 |
| fereg_tight | 0.0693984339 | 0.0551058408 | 550 | 2.8e-15 | 3.7e-15 |
| hdfe_stream | 0.0693984339 | 0.0551058408 | 550 | 0.0e+00 | 0.0e+00 |
| hdfe_stream_pf | 0.0693984339 | 0.0551058408 | 550 | 0.0e+00 | 0.0e+00 |
| fasthdfe | 0.0693984339 | 0.0551058408 | 550 | 0.0e+00 | 0.0e+00 |
| PanelOLS | 0.0693984339 | 0.0556714218 | 550 | 0.0e+00 | 1.0e-02 |
| AbsorbingLS | 0.0693984339 | 0.0524934839 | 550 | 0.0e+00 | 4.7e-02 |
| AbsorbingLS_debiased | 0.0693984339 | 0.0570144226 | 550 | 0.0e+00 | 3.5e-02 |
| statsmodels | 0.0693984339 | 0.0570144226 | 550 | 4.8e-14 | 3.5e-02 |

## castle_wt_cl

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 0.0755332449 | 0.0331936068 | 550 | 0.0e+00 | 0.0e+00 |
| fixest_default | 0.0755332449 | 0.0331936068 | 550 | 0.0e+00 | 0.0e+00 |
| statspai | 0.0755332449 | 0.0331936068 | 550 | 1.3e-15 | 0.0e+00 |
| statspai_hdfe_ols | 0.0755332449 | 0.0331936068 | 550 | 1.3e-15 | 0.0e+00 |
| pyfixest | 0.0755332449 | 0.0331936068 | 550 | 1.3e-15 | 0.0e+00 |
| pyfixest_tight | 0.0755332449 | 0.0331936068 | 550 | 1.3e-15 | 0.0e+00 |
| fereg | 0.0755332449 | 0.0331936068 | 550 | 0.0e+00 | 2.9e-15 |
| fereg_tight | 0.0755332449 | 0.0331936068 | 550 | 0.0e+00 | 2.9e-15 |
| hdfe_stream | 0.0755332449 | 0.0331936068 | 550 | 0.0e+00 | 0.0e+00 |
| hdfe_stream_pf | 0.0755332449 | 0.0331936068 | 550 | 0.0e+00 | 0.0e+00 |
| fasthdfe | - | - | - | no weights argument | |
| PanelOLS | 0.0755332449 | 0.0344984327 | 550 | 0.0e+00 | 3.9e-02 |
| AbsorbingLS | 0.0755332449 | 0.0325291301 | 550 | 0.0e+00 | 2.0e-02 |
| AbsorbingLS_debiased | 0.0755332449 | 0.0348169845 | 550 | 0.0e+00 | 4.9e-02 |
| statsmodels | 0.0755332449 | 0.0348169845 | 550 | 2.1e-14 | 4.9e-02 |

## castle_regyear_cl

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 0.0576707912 | 0.0658646689 | 550 | 0.0e+00 | 0.0e+00 |
| fixest_default | 0.0576707912 | 0.0658646689 | 550 | 0.0e+00 | 0.0e+00 |
| statspai | 0.0576707912 | 0.0658646689 | 550 | 1.8e-15 | 1.6e-15 |
| statspai_hdfe_ols | 0.0576707912 | 0.0658646689 | 550 | 1.8e-15 | 1.6e-15 |
| pyfixest | 0.0576707912 | 0.0658646689 | 550 | 1.8e-15 | 1.6e-15 |
| pyfixest_tight | 0.0576707912 | 0.0658646689 | 550 | 1.8e-15 | 1.6e-15 |
| fereg | 0.0576707912 | 0.0658646689 | 550 | 0.0e+00 | 0.0e+00 |
| fereg_tight | 0.0576707912 | 0.0658646689 | 550 | 0.0e+00 | 0.0e+00 |
| hdfe_stream | 0.0576707912 | 0.0656698987 | 550 | 0.0e+00 | 3.0e-03 |
| hdfe_stream_pf | 0.0576707912 | 0.0658646689 | 550 | 0.0e+00 | 0.0e+00 |
| fasthdfe | 0.0576707912 | 0.0658646689 | 550 | 1.8e-15 | 0.0e+00 |
| PanelOLS | 0.0576707912 | 0.0686790045 | 550 | 1.8e-15 | 4.3e-02 |
| AbsorbingLS | 0.0576707912 | 0.0625352756 | 550 | 1.8e-15 | 5.1e-02 |
| AbsorbingLS_debiased | 0.0576707912 | 0.0693131731 | 550 | 1.8e-15 | 5.2e-02 |
| statsmodels | 0.0576707912 | 0.0693131731 | 550 | 1.4e-13 | 5.2e-02 |

## castle_regyear_iid

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 0.0576707912 | 0.0388290431 | 550 | 0.0e+00 | 0.0e+00 |
| fixest_default | 0.0576707912 | 0.0388290431 | 550 | 0.0e+00 | 0.0e+00 |
| statspai | 0.0576707912 | 0.0388290431 | 550 | 1.8e-15 | 2.4e-15 |
| statspai_hdfe_ols | 0.0576707912 | 0.0387019428 | 550 | 1.8e-15 | 3.3e-03 |
| pyfixest | 0.0576707912 | 0.0388290431 | 550 | 1.8e-15 | 2.4e-15 |
| pyfixest_tight | 0.0576707912 | 0.0388290431 | 550 | 1.8e-15 | 2.4e-15 |
| fereg | 0.0576707912 | 0.0388290431 | 550 | 0.0e+00 | 0.0e+00 |
| fereg_tight | 0.0576707912 | 0.0388290431 | 550 | 0.0e+00 | 0.0e+00 |
| hdfe_stream | 0.0576707912 | 0.0387019428 | 550 | 0.0e+00 | 3.3e-03 |
| hdfe_stream_pf | 0.0576707912 | 0.0388290431 | 550 | 0.0e+00 | 2.4e-15 |
| fasthdfe | 0.0576707912 | 0.0388716889 | 550 | 1.8e-15 | 1.1e-03 |
| PanelOLS | 0.0576707912 | 0.0388290431 | 550 | 1.8e-15 | 2.4e-15 |
| AbsorbingLS | 0.0576707912 | 0.0353555636 | 550 | 1.8e-15 | 8.9e-02 |
| AbsorbingLS_debiased | 0.0576707912 | 0.0388290431 | 550 | 1.8e-15 | 2.4e-15 |
| statsmodels | 0.0576707912 | 0.0387019428 | 550 | 1.4e-13 | 3.3e-03 |

## castle_pois_cl

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 0.0404916705 | 0.0395871085 | 550 | 0.0e+00 | 0.0e+00 |
| fixest_default | 0.0404916705 | 0.0395870991 | 550 | 4.4e-14 | 2.4e-07 |
| statspai | 0.0404916705 | 0.0395871085 | 550 | 2.4e-15 | 3.3e-13 |
| statspai_hdfe_ols | - | - | - | least squares only | |
| pyfixest | 0.0404916705 | 0.0395871083 | 550 | 2.4e-15 | 3.2e-09 |
| pyfixest_tight | 0.0404916705 | 0.0395871083 | 550 | 2.4e-15 | 3.0e-09 |
| fereg | 0.0404916705 | 0.0395870991 | 550 | 4.4e-14 | 2.4e-07 |
| fereg_tight | 0.0404916705 | 0.0395871085 | 550 | 0.0e+00 | 0.0e+00 |
| hdfe_stream | 0.0404916705 | 0.0395871083 | 550 | 2.4e-15 | 3.0e-09 |
| hdfe_stream_pf | 0.0404916705 | 0.0395871083 | 550 | 2.4e-15 | 3.0e-09 |
| fasthdfe | 0.0404916705 | 0.0391885096 | 550 | 2.4e-15 | 1.0e-02 |
| PanelOLS | - | - | - | PanelOLS has no IV and no Poisson | |
| AbsorbingLS | - | - | - | AbsorbingLS has no IV and no Poisson | |
| AbsorbingLS_debiased | - | - | - | AbsorbingLS has no IV and no Poisson | |
| statsmodels | 0.0404916705 | 0.0415231688 | 550 | 3.0e-14 | 4.9e-02 |

## jobs_3way_iid

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 0.9606402991 | 0.0188856985 | 7184 | 0.0e+00 | 0.0e+00 |
| fixest_default | 0.9606402991 | 0.0188856985 | 7184 | 9.8e-14 | 1.1e-14 |
| statspai | 0.9606402991 | 0.0188856985 | 7184 | 4.2e-15 | 0.0e+00 |
| statspai_hdfe_ols | 0.9606402991 | 0.0188856985 | 7184 | 6.2e-15 | 0.0e+00 |
| pyfixest | 0.9606402991 | 0.0188856985 | 7184 | 0.0e+00 | 5.3e-15 |
| pyfixest_tight | 0.9606402991 | 0.0188856985 | 7184 | 4.2e-15 | 0.0e+00 |
| fereg | 0.9606402991 | 0.0188856985 | 7184 | 4.2e-15 | 0.0e+00 |
| fereg_tight | 0.9606402991 | 0.0188856985 | 7184 | 4.2e-15 | 0.0e+00 |
| hdfe_stream | 0.9606402991 | 0.0188856985 | 7184 | 1.1e-15 | 0.0e+00 |
| hdfe_stream_pf | 0.9606402991 | 0.0188856985 | 7184 | 1.1e-15 | 0.0e+00 |
| fasthdfe | 0.9606402991 | 0.0188888076 | 7184 | 5.1e-15 | 1.6e-04 |
| PanelOLS | - | - | - | PanelOLS absorbs at most two effects | |
| AbsorbingLS | 0.9606402991 | 0.0173683585 | 7184 | 4.2e-15 | 8.0e-02 |
| AbsorbingLS_debiased | 0.9606402991 | 0.0188856985 | 7184 | 4.2e-15 | 0.0e+00 |
| statsmodels | 0.9606402991 | 0.0188856985 | 7184 | 7.3e-15 | 5.3e-15 |

## jobs_3way_hc1

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 0.9606402991 | 0.0187381860 | 7184 | 0.0e+00 | 0.0e+00 |
| fixest_default | 0.9606402991 | 0.0187381861 | 7184 | 9.8e-14 | 1.4e-09 |
| statspai | 0.9606402991 | 0.0187381860 | 7184 | 4.2e-15 | 3.7e-14 |
| statspai_hdfe_ols | 0.9606402991 | 0.0187381860 | 7184 | 6.2e-15 | 1.2e-11 |
| pyfixest | 0.9606402991 | 0.0187381861 | 7184 | 0.0e+00 | 1.3e-09 |
| pyfixest_tight | 0.9606402991 | 0.0187381860 | 7184 | 4.2e-15 | 4.2e-13 |
| fereg | 0.9606402991 | 0.0187381860 | 7184 | 4.2e-15 | 3.2e-14 |
| fereg_tight | 0.9606402991 | 0.0187381860 | 7184 | 4.2e-15 | 3.2e-14 |
| hdfe_stream | 0.9606402991 | 0.0187381860 | 7184 | 1.1e-15 | 1.1e-12 |
| hdfe_stream_pf | 0.9606402991 | 0.0187381860 | 7184 | 1.1e-15 | 1.1e-12 |
| fasthdfe | 0.9606402991 | 0.0187412708 | 7184 | 5.1e-15 | 1.6e-04 |
| PanelOLS | - | - | - | PanelOLS absorbs at most two effects | |
| AbsorbingLS | 0.9606402991 | 0.0172326976 | 7184 | 4.2e-15 | 8.0e-02 |
| AbsorbingLS_debiased | 0.9606402991 | 0.0187381860 | 7184 | 4.2e-15 | 1.2e-11 |
| statsmodels | 0.9606402991 | 0.0187381860 | 7184 | 7.3e-15 | 4.3e-14 |

## jobs_3way_cl

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 0.9606402991 | 0.0201805686 | 7184 | 0.0e+00 | 0.0e+00 |
| fixest_default | 0.9606402991 | 0.0201805687 | 7184 | 9.8e-14 | 5.0e-09 |
| statspai | 0.9606402991 | 0.0201805686 | 7184 | 4.2e-15 | 1.2e-13 |
| statspai_hdfe_ols | 0.9606402991 | 0.0201805686 | 7184 | 6.2e-15 | 2.1e-11 |
| pyfixest | 0.9606402991 | 0.0201805689 | 7184 | 0.0e+00 | 1.3e-08 |
| pyfixest_tight | 0.9606402991 | 0.0201805686 | 7184 | 4.2e-15 | 4.7e-13 |
| fereg | 0.9606402991 | 0.0201805686 | 7184 | 4.2e-15 | 4.0e-14 |
| fereg_tight | 0.9606402991 | 0.0201805686 | 7184 | 4.2e-15 | 4.0e-14 |
| hdfe_stream | 0.9606402991 | 0.0201805686 | 7184 | 1.1e-15 | 2.7e-12 |
| hdfe_stream_pf | 0.9606402991 | 0.0201805686 | 7184 | 1.1e-15 | 2.7e-12 |
| fasthdfe | 0.9606402991 | 0.0201822029 | 7184 | 5.1e-15 | 8.1e-05 |
| PanelOLS | - | - | - | PanelOLS absorbs at most two effects | |
| AbsorbingLS | 0.9606402991 | 0.0186172934 | 7184 | 4.2e-15 | 7.7e-02 |
| AbsorbingLS_debiased | 0.9606402991 | 0.0203443115 | 7184 | 4.2e-15 | 8.1e-03 |
| statsmodels | 0.9606402991 | 0.0203443115 | 7184 | 7.3e-15 | 8.1e-03 |

## jobs_3way_cl2

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 0.9606402991 | 0.0189037683 | 7184 | 0.0e+00 | 0.0e+00 |
| fixest_default | 0.9606402991 | 0.0189037685 | 7184 | 9.8e-14 | 1.4e-08 |
| statspai | 0.9606402991 | 0.0189037683 | 7184 | 4.2e-15 | 1.6e-14 |
| statspai_hdfe_ols | 0.9606402991 | 0.0189037683 | 7184 | 6.2e-15 | 9.6e-12 |
| pyfixest | 0.9606402991 | 0.0189037685 | 7184 | 0.0e+00 | 1.0e-08 |
| pyfixest_tight | 0.9606402991 | 0.0189037683 | 7184 | 4.2e-15 | 2.1e-14 |
| fereg | 0.9606402991 | 0.0189037683 | 7184 | 4.2e-15 | 7.9e-14 |
| fereg_tight | 0.9606402991 | 0.0189037683 | 7184 | 4.2e-15 | 7.9e-14 |
| hdfe_stream | 0.9606402991 | 0.0189037683 | 7184 | 1.1e-15 | 1.5e-12 |
| hdfe_stream_pf | 0.9606402991 | 0.0189037683 | 7184 | 1.1e-15 | 1.5e-12 |
| fasthdfe | 0.9606402991 | 0.0189037683 | 7184 | 5.1e-15 | 1.4e-11 |
| PanelOLS | - | - | - | PanelOLS absorbs at most two effects | |
| AbsorbingLS | 0.9606402991 | 0.0187972248 | 7184 | 4.2e-15 | 5.6e-03 |
| AbsorbingLS_debiased | 0.9606402991 | 0.0205450994 | 7184 | 4.2e-15 | 8.7e-02 |
| statsmodels | 0.9606402991 | 0.0205450994 | 7184 | 7.3e-15 | 8.7e-02 |

## jobs_3way_wt_cl

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 0.9623649129 | 0.0209199659 | 7184 | 0.0e+00 | 0.0e+00 |
| fixest_default | 0.9623649129 | 0.0209199659 | 7184 | 2.1e-14 | 3.5e-10 |
| statspai | 0.9623649129 | 0.0209199659 | 7184 | 5.2e-15 | 1.7e-13 |
| statspai_hdfe_ols | 0.9623649129 | 0.0209199659 | 7184 | 3.1e-15 | 2.8e-11 |
| pyfixest | 0.9623649129 | 0.0209199665 | 7184 | 5.2e-15 | 3.2e-08 |
| pyfixest_tight | 0.9623649129 | 0.0209199659 | 7184 | 5.2e-15 | 1.4e-12 |
| fereg | 0.9623649129 | 0.0209199659 | 7184 | 6.2e-15 | 4.3e-14 |
| fereg_tight | 0.9623649129 | 0.0209199659 | 7184 | 6.2e-15 | 4.3e-14 |
| hdfe_stream | 0.9623649129 | 0.0209199659 | 7184 | 3.1e-15 | 3.3e-12 |
| hdfe_stream_pf | 0.9623649129 | 0.0209199659 | 7184 | 3.1e-15 | 3.3e-12 |
| fasthdfe | - | - | - | no weights argument | |
| PanelOLS | - | - | - | PanelOLS absorbs at most two effects | |
| AbsorbingLS | 0.9623649129 | 0.0192994141 | 7184 | 5.2e-15 | 7.7e-02 |
| AbsorbingLS_debiased | 0.9623649129 | 0.0210897085 | 7184 | 5.2e-15 | 8.1e-03 |
| statsmodels | 0.9623649129 | 0.0210897082 | 7184 | 1.0e-15 | 8.1e-03 |

## jobs_iv_hc1

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 0.5816820559 | 0.0188070247 | 7184 | 0.0e+00 | 0.0e+00 |
| fixest_default | 0.5816820559 | 0.0188070247 | 7184 | 3.4e-15 | 1.6e-14 |
| statspai | 0.5816820559 | 0.0188070247 | 7184 | 7.1e-15 | 0.0e+00 |
| statspai_hdfe_ols | 0.5816820559 | 0.0188070247 | 7184 | 1.8e-15 | 2.7e-14 |
| pyfixest | 0.5816820559 | 0.0188070247 | 7184 | 5.3e-15 | 2.1e-10 |
| pyfixest_tight | 0.5816820559 | 0.0188070247 | 7184 | 8.9e-15 | 2.1e-14 |
| fereg | 0.5816820559 | 0.0188070247 | 7184 | 1.8e-15 | 5.3e-15 |
| fereg_tight | 0.5816820559 | 0.0188070247 | 7184 | 1.8e-15 | 5.3e-15 |
| hdfe_stream | 0.5816820559 | 0.0188070247 | 7184 | 8.9e-15 | 9.0e-14 |
| hdfe_stream_pf | 0.5816820559 | 0.0188070247 | 7184 | 8.9e-15 | 9.0e-14 |
| fasthdfe | - | - | - | no IV | |
| PanelOLS | - | - | - | PanelOLS has no IV and no Poisson | |
| AbsorbingLS | - | - | - | AbsorbingLS has no IV and no Poisson | |
| AbsorbingLS_debiased | - | - | - | AbsorbingLS has no IV and no Poisson | |
| statsmodels | - | - | - | no IV with fixed effects in the public API | |

## jobs_iv_cl

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 0.5816820559 | 0.0203169487 | 7184 | 0.0e+00 | 0.0e+00 |
| fixest_default | 0.5816820559 | 0.0203169487 | 7184 | 3.4e-15 | 9.4e-14 |
| statspai | 0.5816820559 | 0.0203169487 | 7184 | 7.1e-15 | 3.5e-14 |
| statspai_hdfe_ols | 0.5816820559 | 0.0203169487 | 7184 | 1.8e-15 | 1.4e-13 |
| pyfixest | 0.5816820559 | 0.0203169487 | 7184 | 5.3e-15 | 1.8e-09 |
| pyfixest_tight | 0.5816820559 | 0.0203169487 | 7184 | 8.9e-15 | 2.2e-13 |
| fereg | 0.5816820559 | 0.0203169487 | 7184 | 1.8e-15 | 0.0e+00 |
| fereg_tight | 0.5816820559 | 0.0203169487 | 7184 | 1.8e-15 | 0.0e+00 |
| hdfe_stream | 0.5816820559 | 0.0203169487 | 7184 | 8.9e-15 | 3.3e-13 |
| hdfe_stream_pf | 0.5816820559 | 0.0203169487 | 7184 | 8.9e-15 | 3.3e-13 |
| fasthdfe | - | - | - | no IV | |
| PanelOLS | - | - | - | PanelOLS has no IV and no Poisson | |
| AbsorbingLS | - | - | - | AbsorbingLS has no IV and no Poisson | |
| AbsorbingLS_debiased | - | - | - | AbsorbingLS has no IV and no Poisson | |
| statsmodels | - | - | - | no IV with fixed effects in the public API | |

## jobs_pois_iid

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 0.2681672228 | 0.0126931094 | 7118 | 0.0e+00 | 0.0e+00 |
| fixest_default | 0.2681672228 | 0.0126931094 | 7118 | 3.8e-15 | 1.8e-13 |
| statspai | 0.2681672228 | 0.0126931090 | 7118 | 7.4e-15 | 2.9e-08 |
| statspai_hdfe_ols | - | - | - | least squares only | |
| pyfixest | 0.2681672228 | 0.0126930957 | 7118 | 6.0e-14 | 1.1e-06 |
| pyfixest_tight | 0.2681672228 | 0.0126931095 | 7118 | 3.8e-15 | 7.6e-09 |
| fereg | 0.2681672228 | 0.0126931094 | 7118 | 3.8e-15 | 0.0e+00 |
| fereg_tight | 0.2681672228 | 0.0126931094 | 7118 | 3.8e-15 | 0.0e+00 |
| hdfe_stream | 0.2681672228 | 0.0126930957 | 7118 | 6.0e-14 | 1.1e-06 |
| hdfe_stream_pf | 0.2681672228 | 0.0126930957 | 7118 | 6.0e-14 | 1.1e-06 |
| fasthdfe | 0.2681672228 | 0.0117695476 | 7118 | 3.8e-15 | 7.3e-02 |
| PanelOLS | - | - | - | PanelOLS has no IV and no Poisson | |
| AbsorbingLS | - | - | - | AbsorbingLS has no IV and no Poisson | |
| AbsorbingLS_debiased | - | - | - | AbsorbingLS has no IV and no Poisson | |
| statsmodels | 0.2681672228 | 0.0117695476 | 7184 | 3.8e-15 | 7.3e-02 |

## jobs_pois_hc1

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 0.2681672228 | 0.0118119356 | 7118 | 0.0e+00 | 0.0e+00 |
| fixest_default | 0.2681672228 | 0.0118119356 | 7118 | 3.8e-15 | 1.2e-13 |
| statspai | 0.2681672228 | 0.0118119349 | 7118 | 7.4e-15 | 5.8e-08 |
| statspai_hdfe_ols | - | - | - | least squares only | |
| pyfixest | 0.2681672228 | 0.0118119099 | 7118 | 6.0e-14 | 2.2e-06 |
| pyfixest_tight | 0.2681672228 | 0.0118119357 | 7118 | 3.8e-15 | 1.5e-08 |
| fereg | 0.2681672228 | 0.0118119356 | 7118 | 3.8e-15 | 0.0e+00 |
| fereg_tight | 0.2681672228 | 0.0118119356 | 7118 | 3.8e-15 | 0.0e+00 |
| hdfe_stream | 0.2681672228 | 0.0118119099 | 7118 | 6.0e-14 | 2.2e-06 |
| hdfe_stream_pf | 0.2681672228 | 0.0118119099 | 7118 | 6.0e-14 | 2.2e-06 |
| fasthdfe | 0.2681672228 | 0.0109524888 | 7118 | 3.8e-15 | 7.3e-02 |
| PanelOLS | - | - | - | PanelOLS has no IV and no Poisson | |
| AbsorbingLS | - | - | - | AbsorbingLS has no IV and no Poisson | |
| AbsorbingLS_debiased | - | - | - | AbsorbingLS has no IV and no Poisson | |
| statsmodels | 0.2681672228 | 0.0109517195 | 7184 | 3.8e-15 | 7.3e-02 |

## jobs_pois_cl

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 0.2681672228 | 0.0127909453 | 7118 | 0.0e+00 | 0.0e+00 |
| fixest_default | 0.2681672228 | 0.0127909453 | 7118 | 3.8e-15 | 2.7e-13 |
| statspai | 0.2681672228 | 0.0127909446 | 7118 | 7.4e-15 | 5.8e-08 |
| statspai_hdfe_ols | - | - | - | least squares only | |
| pyfixest | 0.2681672228 | 0.0127909179 | 7118 | 6.0e-14 | 2.1e-06 |
| pyfixest_tight | 0.2681672228 | 0.0127909455 | 7118 | 3.8e-15 | 1.5e-08 |
| fereg | 0.2681672228 | 0.0127909453 | 7118 | 3.8e-15 | 0.0e+00 |
| fereg_tight | 0.2681672228 | 0.0127909453 | 7118 | 3.8e-15 | 0.0e+00 |
| hdfe_stream | 0.2681672228 | 0.0127909179 | 7118 | 6.0e-14 | 2.1e-06 |
| hdfe_stream_pf | 0.2681672228 | 0.0127909179 | 7118 | 6.0e-14 | 2.1e-06 |
| fasthdfe | 0.2681672228 | 0.0118602650 | 7118 | 3.8e-15 | 7.3e-02 |
| PanelOLS | - | - | - | PanelOLS has no IV and no Poisson | |
| AbsorbingLS | - | - | - | AbsorbingLS has no IV and no Poisson | |
| AbsorbingLS_debiased | - | - | - | AbsorbingLS has no IV and no Poisson | |
| statsmodels | 0.2681672228 | 0.0127917171 | 7184 | 3.8e-15 | 6.0e-05 |

## jobs_single_iid

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 1.0097132154 | 0.0201739108 | 7184 | 0.0e+00 | 0.0e+00 |
| fixest_default | 1.0097132154 | 0.0201739108 | 7184 | 0.0e+00 | 0.0e+00 |
| statspai | 1.0097132154 | 0.0201739108 | 7184 | 0.0e+00 | 5.0e-15 |
| statspai_hdfe_ols | 1.0097132154 | 0.0201739108 | 7184 | 0.0e+00 | 5.0e-15 |
| pyfixest | 1.0097132154 | 0.0201739108 | 7184 | 0.0e+00 | 0.0e+00 |
| pyfixest_tight | 1.0097132154 | 0.0201739108 | 7184 | 0.0e+00 | 0.0e+00 |
| fereg | 1.0097132154 | 0.0201739108 | 7184 | 0.0e+00 | 0.0e+00 |
| fereg_tight | 1.0097132154 | 0.0201739108 | 7184 | 0.0e+00 | 0.0e+00 |
| hdfe_stream | 1.0097132154 | 0.0201739108 | 7184 | 0.0e+00 | 5.0e-15 |
| hdfe_stream_pf | 1.0097132154 | 0.0201739108 | 7184 | 0.0e+00 | 5.0e-15 |
| fasthdfe | 1.0097132154 | 0.0201755445 | 7184 | 0.0e+00 | 8.1e-05 |
| PanelOLS | 1.0097132154 | 0.0201739108 | 7304 | 0.0e+00 | 0.0e+00 |
| AbsorbingLS | 1.0097132154 | 0.0185493286 | 7304 | 0.0e+00 | 8.1e-02 |
| AbsorbingLS_debiased | 1.0097132154 | 0.0201739108 | 7304 | 0.0e+00 | 0.0e+00 |
| statsmodels | 1.0097132154 | 0.0201739108 | 7304 | 9.9e-15 | 5.0e-15 |

## jobs_single_cl

| run | coefficient | SE | N | rel coef | rel SE |
|---|---|---|---|---|---|
| fixest | 1.0097132154 | 0.0197606483 | 7184 | 0.0e+00 | 0.0e+00 |
| fixest_default | 1.0097132154 | 0.0197606483 | 7184 | 0.0e+00 | 4.0e-14 |
| statspai | 1.0097132154 | 0.0197606483 | 7184 | 0.0e+00 | 5.1e-15 |
| statspai_hdfe_ols | 1.0097132154 | 0.0197606483 | 7184 | 0.0e+00 | 1.5e-14 |
| pyfixest | 1.0097132154 | 0.0197606483 | 7184 | 0.0e+00 | 3.0e-11 |
| pyfixest_tight | 1.0097132154 | 0.0197606483 | 7184 | 0.0e+00 | 5.1e-15 |
| fereg | 1.0097132154 | 0.0197606483 | 7184 | 0.0e+00 | 0.0e+00 |
| fereg_tight | 1.0097132154 | 0.0197606483 | 7184 | 0.0e+00 | 0.0e+00 |
| hdfe_stream | 1.0097132154 | 0.0197606483 | 7184 | 0.0e+00 | 1.5e-13 |
| hdfe_stream_pf | 1.0097132154 | 0.0197606483 | 7184 | 0.0e+00 | 1.5e-13 |
| fasthdfe | 1.0097132154 | 0.0197606483 | 7184 | 0.0e+00 | 1.2e-12 |
| PanelOLS | 1.0097132154 | 0.0214671102 | 7304 | 0.0e+00 | 8.6e-02 |
| AbsorbingLS | 1.0097132154 | 0.0197383881 | 7304 | 0.0e+00 | 1.1e-03 |
| AbsorbingLS_debiased | 1.0097132154 | 0.0214752299 | 7304 | 0.0e+00 | 8.7e-02 |
| statsmodels | 1.0097132154 | 0.0214752299 | 7304 | 9.9e-15 | 8.7e-02 |

## Largest relative difference from fixest, over the cases a run covers

| run | cases | max rel coef | max rel SE | cases with SE beyond 1e-6 | N differs |
|---|---|---|---|---|---|
| fixest_default | 21 | 9.8e-14 | 2.4e-07 | none | none |
| statspai | 21 | 7.4e-15 | 5.8e-08 | none | none |
| statspai_hdfe_ols | 17 | 6.2e-15 | 3.3e-03 | castle_regyear_iid | none |
| pyfixest | 21 | 6.0e-14 | 2.2e-06 | jobs_pois_iid, jobs_pois_hc1, jobs_pois_cl | none |
| pyfixest_tight | 21 | 8.9e-15 | 1.5e-08 | none | none |
| fereg | 21 | 4.4e-14 | 2.4e-07 | none | none |
| fereg_tight | 21 | 6.2e-15 | 7.9e-14 | none | none |
| hdfe_stream | 21 | 6.0e-14 | 3.3e-03 | castle_regyear_cl, castle_regyear_iid, jobs_pois_iid, jobs_pois_hc1, jobs_pois_cl | none |
| hdfe_stream_pf | 21 | 6.0e-14 | 2.2e-06 | jobs_pois_iid, jobs_pois_hc1, jobs_pois_cl | none |
| fasthdfe | 17 | 5.1e-15 | 7.3e-02 | castle_2way_iid, castle_2way_hc1, castle_regyear_iid, castle_pois_cl, jobs_3way_iid, jobs_3way_hc1, jobs_3way_cl, jobs_pois_iid, jobs_pois_hc1, jobs_pois_cl, jobs_single_iid | none |
| PanelOLS | 10 | 2.4e-15 | 8.6e-02 | castle_2way_cl, castle_2way_cl2, castle_wt_cl, castle_regyear_cl, jobs_single_cl | jobs_single_iid, jobs_single_cl |
| AbsorbingLS | 15 | 5.2e-15 | 8.9e-02 | castle_1way_iid, castle_2way_iid, castle_2way_hc1, castle_2way_cl, castle_2way_cl2, castle_wt_cl, castle_regyear_cl, castle_regyear_iid, jobs_3way_iid, jobs_3way_hc1, jobs_3way_cl, jobs_3way_cl2, jobs_3way_wt_cl, jobs_single_iid, jobs_single_cl | jobs_single_iid, jobs_single_cl |
| AbsorbingLS_debiased | 15 | 5.2e-15 | 8.7e-02 | castle_2way_cl, castle_2way_cl2, castle_wt_cl, castle_regyear_cl, jobs_3way_cl, jobs_3way_cl2, jobs_3way_wt_cl, jobs_single_cl | jobs_single_iid, jobs_single_cl |
| statsmodels | 19 | 1.8e-13 | 8.7e-02 | castle_2way_cl, castle_2way_cl2, castle_wt_cl, castle_regyear_cl, castle_regyear_iid, castle_pois_cl, jobs_3way_cl, jobs_3way_cl2, jobs_3way_wt_cl, jobs_pois_iid, jobs_pois_hc1, jobs_pois_cl, jobs_single_cl | jobs_pois_iid, jobs_pois_hc1, jobs_pois_cl, jobs_single_iid, jobs_single_cl |
