#!/usr/bin/env Rscript
# R reference for sp.two_step_bootstrap on the resamples numpy draws
# (two_step_boot_draws.json). Each case is a textbook two-step estimator:
#   rows       2SLS by hand: lm(d ~ z + x), then lm(y ~ dhat + x)
#   cluster    Heckman two-step: probit glm(s ~ z + x), inverse Mills ratio,
#              then lm(y ~ d + x + mills) on the selected rows
#   idcluster  first stage lm(d ~ z), then fixest::feols(y ~ dhat | cid), a
#              cluster drawn twice being two fixed effects
# Reference numbers: stats::var over the replicates, quantile(type = 7).
#
#   Rscript tests/reference_parity/_fixtures/_generate_two_step_boot_R.R
suppressMessages({library(fixest); library(jsonlite)})
setFixest_nthreads(1); setFixest_notes(FALSE)
here <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(here, "two_step_boot_data.csv"))
draws <- fromJSON(file.path(here, "two_step_boot_draws.json"))
steps <- list(
  rows = function(f) {
    f$dhat <- fitted(lm(d ~ z + x, f)); coef(lm(y ~ dhat + x, f))
  },
  cluster = function(f) {
    # glm stops on the change of the deviance, which is quadratic in the
    # error of the coefficients: epsilon = 1e-15 still leaves them 3e-9 off.
    # 1e-300 iterates until the deviance no longer changes.
    p <- glm(s ~ z + x, binomial("probit"), f,
             control = glm.control(epsilon = 1e-300, maxit = 100))
    xb <- predict(p); f$mills <- dnorm(xb) / pnorm(xb)
    coef(lm(y ~ d + x + mills, f[f$s == 1, ]))
  },
  idcluster = function(f) {
    f$dhat <- fitted(lm(d ~ z, f)); coef(feols(y ~ dhat | cid, f, fixef.tol = 1e-11))
  }
)
out <- list(versions = list(R = R.version.string,
                            fixest = as.character(packageVersion("fixest"))))
for (case in names(steps)) {
  step <- steps[[case]]; z <- draws[[case]]
  base <- d; base$cid <- d$g
  b <- t(sapply(seq_len(z$n_boot), function(k) {
    f <- d[if (is.list(z$rows)) z$rows[[k]] else z$rows[k, ], ]
    if (case == "idcluster") f$cid <- z$cid[[k]]
    step(f)
  }))
  if (nrow(b) == 1) b <- t(b)
  est <- step(base)
  out[[case]] <- list(
    names = names(est), estimate = unname(est), replicates = unname(b),
    cov = unname(var(b)), se = unname(apply(b, 2, sd)),
    lower = unname(apply(b, 2, quantile, 0.025, type = 7)),
    upper = unname(apply(b, 2, quantile, 0.975, type = 7)))
}
write_json(out, file.path(here, "two_step_boot_R.json"), digits = I(17), auto_unbox = TRUE)
