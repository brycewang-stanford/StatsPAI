
### smoking_out

| Package, call | ATT | ATT it reports | pre-period RMSPE | slack | donors with weight >= 0.01 |
|---|---|---|---|---|---|
| R, Synth 1.1-10, custom.v, all outcomes | -19.51363 | -19.51363 | 1.656400 |  | Utah 0.394, Montana 0.232, Nevada 0.205, Connecticut 0.109, New Hampshire 0.045, Colorado 0.015 |
| StatsPAI, default | -19.51363 | -19.51363 | 1.656400 |  | Utah 0.394, Montana 0.232, Nevada 0.205, Connecticut 0.109, New Hampshire 0.045, Colorado 0.015 |
| diff-diff, custom V, all outcomes | -19.51363 | -19.51363 | 1.656400 |  | Utah 0.394, Montana 0.232, Nevada 0.205, Connecticut 0.109, New Hampshire 0.045, Colorado 0.015 |
| diff-diff, default (nested) | -19.51363 | -19.51363 | 1.656400 |  | Utah 0.394, Montana 0.232, Nevada 0.205, Connecticut 0.109, New Hampshire 0.045, Colorado 0.015 |
| diff-diff, n_starts=20 | -19.51363 | -19.51363 | 1.656400 |  | Utah 0.394, Montana 0.232, Nevada 0.205, Connecticut 0.109, New Hampshire 0.045, Colorado 0.015 |
| mlsynth, default | -19.51363 | -19.51363 | 1.656400 |  | Utah 0.394, Montana 0.232, Nevada 0.205, Connecticut 0.109, New Hampshire 0.045, Colorado 0.015 |
| pysyncon, custom_V, all outcomes | -19.51358 | -19.51358 | 1.656400 |  | Utah 0.394, Montana 0.232, Nevada 0.205, Connecticut 0.109, New Hampshire 0.045, Colorado 0.015 |
| scpi_pkg, simplex | -19.51365 | -19.51365 | 1.656400 |  | Utah 0.394, Montana 0.232, Nevada 0.205, Connecticut 0.109, New Hampshire 0.045, Colorado 0.015 |
| augsynth-py, Synth(fixedeff=False) | -19.51359 | -19.51359 | 1.656402 |  | Utah 0.394, Montana 0.232, Nevada 0.205, Connecticut 0.109, New Hampshire 0.045, Colorado 0.015 |
| augsynth-py, Synth() default, unit intercept | -34.29592 | -11.10904 | 23.206547 |  | Connecticut 0.266, Nevada 0.228, Illinois 0.154, Colorado 0.096, Nebraska 0.093, Montana 0.081, New Hampshire 0.059, Kansas 0.014 ... |
| causaltensor, OLSSCPanelSolver | -19.51363 | -19.51363 | 1.656400 |  | Utah 0.394, Montana 0.232, Nevada 0.205, Connecticut 0.109, New Hampshire 0.045, Colorado 0.015 |
| CausalPy, WeightedProportion (least squares) | -19.51363 | -19.51363 | 1.656400 |  | Utah 0.394, Montana 0.232, Nevada 0.205, Connecticut 0.109, New Hampshire 0.045, Colorado 0.015 |
| CausalPy, WeightedSumFitter (posterior mean) | -26.25502 | -26.25502 | 4.892352 |  | Utah 0.255, Nevada 0.075, New Mexico 0.053, Idaho 0.052, Montana 0.044, Colorado 0.037, New Hampshire 0.026, Connecticut 0.024 ... |

### basque_out

| Package, call | ATT | ATT it reports | pre-period RMSPE | slack | donors with weight >= 0.01 |
|---|---|---|---|---|---|
| R, Synth 1.1-10, custom.v, all outcomes | -0.89459 | -0.89459 | 0.075558 |  | Madrid (Comunidad De) 0.483, Baleares (Islas) 0.311, Rioja (La) 0.206 |
| StatsPAI, default | -0.89459 | -0.89459 | 0.075558 |  | Madrid (Comunidad De) 0.483, Baleares (Islas) 0.311, Rioja (La) 0.206 |
| diff-diff, custom V, all outcomes | -0.89459 | -0.89459 | 0.075558 |  | Madrid (Comunidad De) 0.483, Baleares (Islas) 0.311, Rioja (La) 0.206 |
| diff-diff, default (nested) | -0.89459 | -0.89459 | 0.075558 |  | Madrid (Comunidad De) 0.483, Baleares (Islas) 0.311, Rioja (La) 0.206 |
| diff-diff, n_starts=20 | -0.89459 | -0.89459 | 0.075558 |  | Madrid (Comunidad De) 0.483, Baleares (Islas) 0.311, Rioja (La) 0.206 |
| mlsynth, default | -0.89459 | -0.89459 | 0.075558 |  | Madrid (Comunidad De) 0.483, Baleares (Islas) 0.311, Rioja (La) 0.206 |
| pysyncon, custom_V, all outcomes | -0.89460 | -0.89460 | 0.075558 |  | Madrid (Comunidad De) 0.483, Baleares (Islas) 0.311, Rioja (La) 0.206 |
| SyntheticControlMethods, Synth | -0.04514 | -0.04514 | 0.174339 |  | Madrid (Comunidad De) 0.747, Murcia (Region de) 0.253 |
| scpi_pkg, simplex | -0.89459 | -0.89459 | 0.075558 |  | Madrid (Comunidad De) 0.483, Baleares (Islas) 0.311, Rioja (La) 0.206 |
| augsynth-py, Synth(fixedeff=False) | -0.89459 | -0.89459 | 0.075558 |  | Madrid (Comunidad De) 0.483, Baleares (Islas) 0.311, Rioja (La) 0.206 |
| augsynth-py, Synth() default, unit intercept | -0.24448 | -0.93935 | 0.698163 |  | Rioja (La) 0.468, Cataluna 0.360, Baleares (Islas) 0.097, Madrid (Comunidad De) 0.074 |
| causaltensor, OLSSCPanelSolver | -0.89459 | -0.89459 | 0.075558 |  | Madrid (Comunidad De) 0.483, Baleares (Islas) 0.311, Rioja (La) 0.206 |
| CausalPy, WeightedProportion (least squares) | -0.89448 | -0.89448 | 0.075558 |  | Madrid (Comunidad De) 0.483, Baleares (Islas) 0.311, Rioja (La) 0.206 |
| CausalPy, WeightedSumFitter (posterior mean) | -0.62874 | -0.62874 | 0.092681 |  | Madrid (Comunidad De) 0.511, Baleares (Islas) 0.238, Cataluna 0.065, Navarra (Comunidad Foral De) 0.021, Rioja (La) 0.019, Cantabria 0.018, Principado De Asturias 0.018, Aragon 0.017 ... |

### germany_out

| Package, call | ATT | ATT it reports | pre-period RMSPE | slack | donors with weight >= 0.01 |
|---|---|---|---|---|---|
| R, Synth 1.1-10, custom.v, all outcomes | -1.66254 | -1.66254 | 0.072976 |  | Austria 0.323, USA 0.278, Italy 0.160, Netherlands 0.112, Switzerland 0.087, France 0.014 |
| StatsPAI, default | -1.66844 | -1.66844 | 0.072301 |  | Austria 0.291, USA 0.273, Italy 0.191, Netherlands 0.133, Switzerland 0.081, France 0.030 |
| diff-diff, custom V, all outcomes | -1.66844 | -1.66844 | 0.072301 |  | Austria 0.291, USA 0.273, Italy 0.191, Netherlands 0.133, Switzerland 0.081, France 0.030 |
| diff-diff, default (nested) | -1.66708 | -1.66708 | 0.072359 |  | Austria 0.296, USA 0.270, Italy 0.210, Netherlands 0.140, Switzerland 0.084 |
| diff-diff, n_starts=20 | -1.67395 | -1.67395 | 0.072357 |  | Austria 0.295, USA 0.269, Italy 0.208, Netherlands 0.141, Switzerland 0.085 |
| mlsynth, default | -1.66844 | -1.66844 | 0.072301 |  | Austria 0.291, USA 0.273, Italy 0.191, Netherlands 0.133, Switzerland 0.081, France 0.030 |
| pysyncon, custom_V, all outcomes | -1.66776 | -1.66776 | 0.072302 |  | Austria 0.290, USA 0.273, Italy 0.192, Netherlands 0.133, Switzerland 0.081, France 0.031 |
| scpi_pkg, simplex | -1.66844 | -1.66844 | 0.072301 |  | Austria 0.291, USA 0.273, Italy 0.191, Netherlands 0.133, Switzerland 0.081, France 0.030 |
| augsynth-py, Synth(fixedeff=False) | -1.66943 | -1.66943 | 0.072302 |  | Austria 0.291, USA 0.273, Italy 0.191, Netherlands 0.133, Switzerland 0.081, France 0.030 |
| augsynth-py, Synth() default, unit intercept | -1.56962 | -1.72761 | 0.171614 |  | Austria 0.441, USA 0.274, Italy 0.177, Netherlands 0.058, Switzerland 0.036, Japan 0.014 |
| causaltensor, OLSSCPanelSolver | -1.66844 | -1.66844 | 0.072301 |  | Austria 0.291, USA 0.273, Italy 0.191, Netherlands 0.133, Switzerland 0.081, France 0.030 |
| CausalPy, WeightedProportion (least squares) | -1.66449 | -1.66449 | 0.072302 |  | Austria 0.289, USA 0.273, Italy 0.193, Netherlands 0.132, Switzerland 0.082, France 0.032 |
| CausalPy, WeightedSumFitter (posterior mean) | -1.66007 | -1.66007 | 0.084313 |  | USA 0.285, Austria 0.246, Switzerland 0.109, Belgium 0.063, Italy 0.050, France 0.047, Netherlands 0.042, Norway 0.036 ... |

### smoking_pred

| Package, call | ATT | ATT it reports | pre-period RMSPE | slack | donors with weight >= 0.01 |
|---|---|---|---|---|---|
| R, Synth 1.1-10, default | -18.71948 | -18.71948 | 1.791390 | 2.9e-03 | Utah 0.343, Nevada 0.236, Montana 0.182, Colorado 0.175, Connecticut 0.062 |
| R, MSCMT 1.4.4, best of 5 seeds | -18.98160 | -18.98160 | 1.754042 | 0.0e+00 | Utah 0.335, Nevada 0.236, Montana 0.202, Colorado 0.160, Connecticut 0.068 |
| R, tidysynth 0.2.1, README recipe | -18.84561 | -18.84561 | 1.779382 | 5.1e-05 | Utah 0.342, Nevada 0.238, Montana 0.209, Colorado 0.149, Connecticut 0.062 |
| StatsPAI, default | -18.98160 | -18.98160 | 1.754042 | 0.0e+00 | Utah 0.335, Nevada 0.236, Montana 0.202, Colorado 0.160, Connecticut 0.068 |
| StatsPAI, v_method='regression' | -17.96890 | -17.96890 | 2.037850 | 0.0e+00 | Colorado 0.356, Utah 0.344, Nevada 0.217, Connecticut 0.083 |
| StatsPAI, v_search='multistart' | -18.94698 | -18.94698 | 1.756155 | 4.2e-03 | Utah 0.336, Nevada 0.236, Montana 0.200, Colorado 0.160, Connecticut 0.068 |
| diff-diff, default (nested) | -18.92330 | -18.92330 | 1.761341 | 0.0e+00 | Utah 0.333, Nevada 0.237, Montana 0.200, Colorado 0.156, Connecticut 0.066 |
| diff-diff, n_starts=20 | -18.92330 | -18.92330 | 1.761341 | 0.0e+00 | Utah 0.333, Nevada 0.237, Montana 0.200, Colorado 0.156, Connecticut 0.066 |
| mlsynth, default | -18.98160 | -18.98160 | 1.754042 | 0.0e+00 | Utah 0.335, Nevada 0.236, Montana 0.202, Colorado 0.160, Connecticut 0.068 |
| mlsynth, backend='malo' | -19.60006 | -19.60006 | 1.657520 | distance 1.5e-04, smallest 1.3e-27 | Utah 0.381, Montana 0.249, Nevada 0.212, Connecticut 0.107, New Hampshire 0.038, Colorado 0.012 |
| pysyncon, default (Nelder-Mead) | -19.99560 | -19.99560 | 4.654713 | 6.9e-05 | Colorado 0.621, Connecticut 0.281, Utah 0.099 |
| pysyncon, optim_initial='ols' | -17.76712 | -17.76712 | 1.965875 | 4.1e-03 | Utah 0.362, Colorado 0.324, Nevada 0.233, Connecticut 0.082 |
| pysyncon, optim_method='BFGS' | -17.92553 | -17.92553 | 2.023860 | 3.9e-04 | Colorado 0.353, Utah 0.347, Nevada 0.219, Connecticut 0.081 |
| SyntheticControlMethods, Synth | -18.37361 | -18.37361 | 2.669406 | 2.5e+01 | Utah 0.747, New Hampshire 0.253 |
| causaltensor, OLSSCPanelSolver | -19.60210 | -19.60210 | 1.657059 |  | Utah 0.393, Montana 0.244, Nevada 0.205, Connecticut 0.112, New Hampshire 0.046 |

V, rescaled to sum to one

| Package, call | lnincome_1980_1988 | age15to24_1980_1988 | retprice_1980_1988 | beer_1984_1988 | cigsale_1975_1975 | cigsale_1980_1980 | cigsale_1988_1988 |
|---|---|---|---|---|---|---|---|
| R, Synth 1.1-10, default | 0.00058 | 0.0034 | 0.031 | 0.012 | 0.49 | 0.39 | 0.068 |
| R, MSCMT 1.4.4, best of 5 seeds | 3.3e-09 | 0.33 | 0.33 | 2.5e-07 | 0.33 | 3.3e-09 | 3.7e-07 |
| R, tidysynth 0.2.1, README recipe | 0.00029 | 0.0073 | 0.055 | 0.02 | 0.47 | 0.41 | 0.037 |
| StatsPAI, default | 3.3e-09 | 0.33 | 0.33 | 2.5e-07 | 0.33 | 4.1e-09 | 3.7e-07 |
| StatsPAI, v_method='regression' | 0.0024 | 0.00033 | 0.0021 | 0.0021 | 0.53 | 0.4 | 0.068 |
| StatsPAI, v_search='multistart' | 6.5e-05 | 0.0048 | 0.3 | 0.0045 | 0.67 | 0.018 | 0.0077 |
| diff-diff, default (nested) | 8.4e-15 | 1.8e-06 | 0.26 | 0.24 | 0.5 | 1.2e-12 | 8.5e-13 |
| diff-diff, n_starts=20 | 8.4e-15 | 1.8e-06 | 0.26 | 0.24 | 0.5 | 1.2e-12 | 8.5e-13 |
| mlsynth, default | 3.3e-09 | 0.33 | 0.33 | 2.5e-07 | 0.33 | 1.2e-08 | 3.7e-07 |
| mlsynth, backend='malo' | 0 | 0 | 0 | 0 | 0.98 | 0 | 0.02 |
| pysyncon, default (Nelder-Mead) | 0.081 | 0.21 | 0.18 | 0.013 | 0.16 | 0.19 | 0.16 |
| pysyncon, optim_initial='ols' | 0.0019 | 0.00034 | 0.0018 | 0.0022 | 0.48 | 0.45 | 0.061 |
| pysyncon, optim_method='BFGS' | 0.0024 | 0.00033 | 0.0021 | 0.0021 | 0.53 | 0.4 | 0.068 |
| SyntheticControlMethods, Synth | 0.16 | 0.16 | 0.08 | 0.15 | 0.14 | 0.18 | 0.14 |

### basque_pred

| Package, call | ATT | ATT it reports | pre-period RMSPE | slack | donors with weight >= 0.01 |
|---|---|---|---|---|---|
| R, Synth 1.1-10, default | -0.58468 | -0.58468 | 0.088758 | 4.1e-07 | Cataluna 0.831, Madrid (Comunidad De) 0.169 |
| R, MSCMT 1.4.4, best of 5 seeds | -0.87648 | -0.87648 | 0.075942 | 0.0e+00 | Madrid (Comunidad De) 0.485, Baleares (Islas) 0.303, Rioja (La) 0.213 |
| StatsPAI, default | -0.87648 | -0.87648 | 0.075942 | 0.0e+00 | Madrid (Comunidad De) 0.485, Baleares (Islas) 0.303, Rioja (La) 0.213 |
| StatsPAI, v_method='regression' | -1.44363 | -1.44363 | 0.259483 | 0.0e+00 | Baleares (Islas) 0.640, Cataluna 0.329, Madrid (Comunidad De) 0.031 |
| StatsPAI, v_search='multistart' | -0.74479 | -0.74479 | 0.081618 | 5.7e-04 | Madrid (Comunidad De) 0.414, Baleares (Islas) 0.295, Cantabria 0.177, Cataluna 0.115 |
| diff-diff, default (nested) | -0.58418 | -0.58418 | 0.088778 | distance 5.8e-16, smallest 5.8e-16 | Cataluna 0.833, Madrid (Comunidad De) 0.167 |
| diff-diff, n_starts=20 | -0.86119 | -0.86119 | 0.076630 | distance 3.1e-16, smallest 3.1e-16 | Madrid (Comunidad De) 0.439, Baleares (Islas) 0.279, Rioja (La) 0.183, Cataluna 0.100 |
| mlsynth, default | -0.87648 | -0.87648 | 0.075942 | 0.0e+00 | Madrid (Comunidad De) 0.485, Baleares (Islas) 0.303, Rioja (La) 0.213 |
| mlsynth, backend='malo' | -0.76436 | -0.76436 | 0.080372 | distance 1.5e-14, smallest 2.8e-29 | Madrid (Comunidad De) 0.402, Baleares (Islas) 0.258, Cataluna 0.245, Navarra (Comunidad Foral De) 0.027, Extremadura 0.017, Castilla-La Mancha 0.013 |
| pysyncon, default (Nelder-Mead) | -0.03226 | -0.03226 | 0.331514 | 6.0e-06 | Cantabria 0.447, Madrid (Comunidad De) 0.426, Baleares (Islas) 0.121 |
| pysyncon, optim_initial='ols' | -0.54407 | -0.54407 | 0.179124 | 0.0e+00 | Cataluna 1.000 |
| pysyncon, optim_method='BFGS' | -0.38657 | -0.38657 | 0.277682 | 0.0e+00 | Cataluna 0.910, Cantabria 0.090 |
| SyntheticControlMethods, Synth | -0.89253 | -0.89253 | 0.075588 | 7.2e+00 | Madrid (Comunidad De) 0.484, Baleares (Islas) 0.311, Rioja (La) 0.204 |
| causaltensor, OLSSCPanelSolver | -0.76641 | -0.76641 | 0.080847 |  | Madrid (Comunidad De) 0.388, Baleares (Islas) 0.281, Cataluna 0.180, Cantabria 0.150 |

V, rescaled to sum to one

| Package, call | school.illit_1964_1969 | school.prim_1964_1969 | school.med_1964_1969 | school.high_1964_1969 | school.post.high_1964_1969 | invest_1964_1969 | gdpcap_1960_1969 | sec.agriculture_1961_1969 | sec.energy_1961_1969 | sec.industry_1961_1969 | sec.construction_1961_1969 | sec.services.venta_1961_1969 | sec.services.nonventa_1961_1969 | popdens_1969_1969 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R, Synth 1.1-10, default | 0.0058 | 0.0053 | 0.00068 | 0.0042 | 5.2e-05 | 0.0015 | 0.2 | 0.09 | 0.058 | 0.052 | 0.0023 | 0.01 | 0.14 | 0.43 |
| R, MSCMT 1.4.4, best of 5 seeds | 1.4e-06 | 1e-08 | 1e-08 | 1e-08 | 1e-08 | 1e-08 | 1 | 1e-08 | 1e-08 | 1e-08 | 1.8e-07 | 1e-08 | 1e-08 | 2.8e-07 |
| StatsPAI, default | 1.2e-06 | 7.1e-07 | 2.2e-08 | 1.6e-08 | 1e-08 | 1e-08 | 1 | 1e-08 | 1.2e-08 | 1e-08 | 1.5e-07 | 1e-08 | 1e-08 | 1.3e-08 |
| StatsPAI, v_method='regression' | 0.00081 | 0.024 | 0.028 | 0.11 | 0.05 | 0.0017 | 0.76 | 0.0011 | 0.00025 | 0.0036 | 0.00069 | 0.0048 | 0.0035 | 0.0054 |
| StatsPAI, v_search='multistart' | 1e-08 | 1e-08 | 1.4e-08 | 2.2e-08 | 1.6e-08 | 5.2e-08 | 0.0042 | 1e-08 | 1e-08 | 1e-08 | 1e-08 | 1e-08 | 1e-08 | 1 |
| diff-diff, default (nested) | 7.5e-21 | 6.6e-22 | 1.2e-19 | 4.6e-18 | 1e-18 | 2.1e-17 | 1 | 8.2e-18 | 5.5e-17 | 1.1e-17 | 2.7e-16 | 1.8e-17 | 5.7e-16 | 3.1e-19 |
| diff-diff, n_starts=20 | 4.7e-30 | 2.1e-26 | 1.2e-16 | 1.8e-19 | 6.1e-91 | 2.4e-18 | 1 | 2.1e-21 | 1.3e-49 | 8e-21 | 1.6e-16 | 3.5e-27 | 3.5e-22 | 3.1e-11 |
| mlsynth, default | 2.4e-06 | 1.4e-05 | 8.8e-08 | 3.9e-08 | 1e-08 | 1e-08 | 1 | 1.1e-08 | 1.6e-08 | 1e-08 | 1.3e-07 | 3.2e-08 | 1e-08 | 2.3e-08 |
| mlsynth, backend='malo' | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pysyncon, default (Nelder-Mead) | 0.22 | 0.042 | 0.00099 | 0.036 | 0.00013 | 0.038 | 0.17 | 0.15 | 0.021 | 2.2e-06 | 2e-05 | 0.007 | 0.0074 | 0.31 |
| pysyncon, optim_initial='ols' | 5.1e-08 | 1.5e-06 | 1.8e-07 | 1.7e-06 | 2.6e-06 | 4e-08 | 1.7e-05 | 0.4 | 0.067 | 0.41 | 0.0047 | 0.1 | 0.012 | 1.5e-07 |
| pysyncon, optim_method='BFGS' | 3e-07 | 1.5e-07 | 2.2e-07 | 3.1e-06 | 2.1e-06 | 2.4e-06 | 2.2e-05 | 0.38 | 0.064 | 0.34 | 0.005 | 0.2 | 0.011 | 2.1e-06 |
| SyntheticControlMethods, Synth | 0.17 | 0.0062 | 0.18 | 0.18 | 0.18 | 1.8e-09 | 0.12 | 0 | 0 | 0.0057 | 0.081 | 0.031 | 0.047 | 0.0012 |

### germany_pred

| Package, call | ATT | ATT it reports | pre-period RMSPE | slack | donors with weight >= 0.01 |
|---|---|---|---|---|---|
| R, Synth 1.1-10, default | -1.47040 | -1.47040 | 0.099784 | 2.9e+03 | Austria 0.478, USA 0.174, Switzerland 0.155, Japan 0.093, Norway 0.019, UK 0.011, Australia 0.010 |
| R, MSCMT 1.4.4, best of 5 seeds | -1.53485 | -1.53485 | 0.104054 | 0.0e+00 | Austria 0.459, Switzerland 0.158, USA 0.151, Japan 0.123, Netherlands 0.108 |
| StatsPAI, default | -1.53485 | -1.53485 | 0.104054 | 0.0e+00 | Austria 0.459, Switzerland 0.158, USA 0.151, Japan 0.123, Netherlands 0.108 |
| StatsPAI, v_method='regression' | -1.61121 | -1.61121 | 0.112686 | 0.0e+00 | Austria 0.415, USA 0.186, Japan 0.159, Switzerland 0.136, Netherlands 0.104 |
| StatsPAI, v_search='multistart' | -1.53485 | -1.53485 | 0.104054 | 5.1e-03 | Austria 0.459, Switzerland 0.158, USA 0.151, Japan 0.123, Netherlands 0.108 |
| diff-diff, default (nested) | -1.53485 | -1.53485 | 0.104054 | distance 4.5e-15, smallest 4.5e-15 | Austria 0.459, Switzerland 0.158, USA 0.151, Japan 0.123, Netherlands 0.108 |
| diff-diff, n_starts=20 | -1.53485 | -1.53485 | 0.104054 | distance 1.4e-15, smallest 1.4e-15 | Austria 0.459, Switzerland 0.158, USA 0.151, Japan 0.123, Netherlands 0.108 |
| mlsynth, default | -1.53485 | -1.53485 | 0.104054 | 0.0e+00 | Austria 0.459, Switzerland 0.158, USA 0.151, Japan 0.123, Netherlands 0.108 |
| mlsynth, backend='malo' | -1.72397 | -1.72397 | 0.072557 | distance 1.3e-11, smallest 6.4e-29 | Austria 0.299, USA 0.281, Italy 0.140, Netherlands 0.135, Switzerland 0.071, France 0.067 |
| pysyncon, default (Nelder-Mead) | -1.56101 | -1.56101 | 0.105511 | 1.1e-03 | Austria 0.431, USA 0.160, Switzerland 0.157, Japan 0.141, Netherlands 0.111 |
| pysyncon, optim_initial='ols' | -1.60528 | -1.60528 | 0.102138 | 6.6e-01 | Austria 0.375, USA 0.177, Netherlands 0.157, Japan 0.148, Switzerland 0.144 |
| pysyncon, optim_method='BFGS' | -1.65142 | -1.65142 | 0.106026 | 6.3e-02 | Austria 0.388, USA 0.195, Japan 0.153, Netherlands 0.133, Switzerland 0.130 |
| SyntheticControlMethods, Synth | -1.61061 | -1.61061 | 0.169385 | 2.7e+02 | USA 0.732, Greece 0.237, Spain 0.032 |
| causaltensor, OLSSCPanelSolver | -1.87735 | -1.87735 | 0.076137 |  | Austria 0.462, USA 0.274, Netherlands 0.140, Switzerland 0.065, UK 0.060 |

V, rescaled to sum to one

| Package, call | gdp_1981_1990 | trade_1981_1990 | infrate_1981_1990 | industry_1981_1989 | schooling_1980_1985 |
|---|---|---|---|---|---|
| R, Synth 1.1-10, default | 0.88 | 0.0015 | 1.5e-07 | 0.072 | 0.042 |
| R, MSCMT 1.4.4, best of 5 seeds | 1.9e-07 | 1e-08 | 1.9e-07 | 1 | 1.4e-06 |
| StatsPAI, default | 1.9e-07 | 1e-08 | 1.9e-07 | 1 | 1.4e-06 |
| StatsPAI, v_method='regression' | 0.97 | 0.0012 | 0.0084 | 0.0092 | 0.0071 |
| StatsPAI, v_search='multistart' | 2e-07 | 1e-08 | 1.4e-07 | 1 | 9.9e-07 |
| diff-diff, default (nested) | 1.5e-13 | 8e-15 | 1.5e-13 | 1 | 1.1e-12 |
| diff-diff, n_starts=20 | 4.6e-14 | 2.5e-15 | 4.6e-14 | 1 | 3.4e-13 |
| mlsynth, default | 1.9e-07 | 1e-08 | 1.9e-07 | 1 | 1.4e-06 |
| mlsynth, backend='malo' | 0 | 1 | 0 | 0 | 0 |
| pysyncon, default (Nelder-Mead) | 0.12 | 0.012 | 0.2 | 0.46 | 0.21 |
| pysyncon, optim_initial='ols' | 0.97 | 1.2e-06 | 0.011 | 0.0083 | 0.0064 |
| pysyncon, optim_method='BFGS' | 0.98 | 0.00079 | 0.008 | 0.0086 | 0.0067 |
| SyntheticControlMethods, Synth | 0.45 | 0.38 | 0.11 | 5e-12 | 0.062 |
