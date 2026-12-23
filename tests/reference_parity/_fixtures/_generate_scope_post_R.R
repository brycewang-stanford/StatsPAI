# R reference for tests/reference_parity/test_scope_post_parity.py
#
# sensemakr 0.1.6, EValue 4.1.4, fixest 0.14.0, marginaleffects 0.32.0, jsonlite. Run from this directory:
#   Rscript _generate_scope_post_R.R
# Reads scope_post.csv; writes scope_post_R.json at 17 significant digits.
suppressPackageStartupMessages({
  library(sensemakr)
  library(EValue)
  library(fixest)
  library(marginaleffects)
  library(jsonlite)
})
d <- read.csv("scope_post.csv")
d$gf <- factor(d$g)
d$dup <- 2 * d$x2 + 1 # collinear with x2: lm drops it
d$yn <- -d$yl

sens <- function(formula, treat, bench, alpha = 0.05, kd = 1, ky = kd) {
  fit <- lm(formula, data = d)
  s <- suppressWarnings(sensemakr(
    model = fit, treatment = treat, benchmark_covariates = bench,
    kd = kd, ky = ky, q = 1, alpha = alpha
  ))
  list(stats = as.list(s$sensitivity_stats), bounds = s$bounds)
}
sm <- list(
  base = sens(yl ~ x1 + x2 + h, "x1", "x2"),
  alpha10 = sens(yl ~ x1 + x2 + h, "x1", "x2", alpha = 0.10, kd = 1:3),
  alpha01 = sens(yl ~ x1 + x2 + h, "x1", "x2", alpha = 0.01),
  ky = sens(yl ~ x1 + x2 + h, "x1", "x2", kd = c(1, 2), ky = c(2, 5)),
  negative = sens(yn ~ x1 + x2 + h, "x1", "x2", kd = 1:2),
  insignificant = sens(yl ~ z1 + x1 + x2, "z1", c("x1", "x2")),
  factor = sens(yl ~ x1 + x2 + gf, "x1", list(gf = c("gf2", "gf3")),
                alpha = 0.10, kd = 1:2),
  group = sens(yl ~ x1 + x2 + h + z1, "x1", list(both = c("x2", "h")),
               alpha = 0.10, kd = 1:2),
  collinear = sens(yl ~ x1 + x2 + h + dup, "x1", "h")
)

pair <- function(e) {
  lims <- e["E-values", c("lower", "upper")]
  lims <- lims[!is.na(lims)]
  list(rr = unname(e["RR", "point"]), est = unname(e["E-values", "point"]),
       ci = if (length(lims)) unname(lims[[1]]) else NULL)
}
z <- function(a) qnorm(1 - a / 2)
# evalues.* take limits for ratios; log-scale limits from a standard error
ratio <- function(f, est, se, alpha = 0.05, ...) {
  pair(suppressMessages(f(est, exp(log(est) - z(alpha) * se),
                          exp(log(est) + z(alpha) * se), ...)))
}
q <- function(e) pair(suppressMessages(e))
ev <- list(
  rr_noci = q(evalues.RR(2.5)),
  rr_se = ratio(evalues.RR, 1.8, 0.2),
  rr_se10 = ratio(evalues.RR, 1.8, 0.2, alpha = 0.10),
  rr_se_low = ratio(evalues.RR, 0.55, 0.2),
  rr_true = q(evalues.RR(0.6, 0.4, 0.9, true = 0.8)),
  or_se = ratio(evalues.OR, 2.4, 0.25, rare = FALSE),
  or_se_rare = ratio(evalues.OR, 2.4, 0.25, rare = TRUE),
  or_low = q(evalues.OR(0.5, 0.3, 0.8, rare = FALSE)),
  or_true = q(evalues.OR(2.4, 1.6, 3.5, rare = FALSE, true = 1.3)),
  or_noci = q(evalues.OR(2.4, rare = FALSE)),
  hr_se = ratio(evalues.HR, 1.9, 0.2, rare = FALSE),
  hr_se_rare = ratio(evalues.HR, 1.9, 0.2, rare = TRUE),
  hr_low = q(evalues.HR(0.6, 0.4, 0.8, rare = FALSE)),
  hr_noci = q(evalues.HR(0.6, rare = FALSE)),
  hr_true = q(evalues.HR(1.9, 1.4, 2.6, rare = FALSE, true = 1.2)),
  md_neg = q(evalues.MD(-0.4, 0.1)),
  md_noci = q(evalues.MD(0.4)),
  md_true = q(evalues.MD(0.4, 0.1, true = 0.1)),
  md_cross = q(evalues.MD(0.1, 0.1)),
  ols_delta = q(evalues.OLS(0.5, 0.1, sd = 2, delta = 3)),
  ols_neg = q(evalues.OLS(-0.5, 0.1, sd = 2, delta = 1)),
  ols_true = q(evalues.OLS(0.5, 0.1, sd = 2, delta = 1, true = 0.2)),
  ols_noci = q(evalues.OLS(0.5, sd = 2, delta = 1))
)
# absorbed Poisson / logit: z for coefficients and combinations, F for wald()
nl <- function(m) {
  ci <- function(level) unname(as.matrix(confint(m, level = level))[1, ])
  h <- as.data.frame(hypotheses(m, "x1 - 2*x2 = 0"))
  w <- wald(m, c("x1", "x2"), print = FALSE)
  list(
    b = unname(coef(m)[1]), se = unname(se(m)[1]), p = unname(pvalue(m)[1]),
    ci95 = ci(0.95), ci90 = ci(0.90),
    lincom = list(b = h$estimate, se = h$std.error, stat = h$statistic,
                  p = h$p.value, ll = h$conf.low, ul = h$conf.high),
    wald = w[c("stat", "p", "df1", "df2")]
  )
}
tight <- list(fixef.tol = 1e-10, glm.tol = 1e-12, glm.iter = 100)
nlfits <- list(
  pois_iid = nl(do.call(fepois, c(list(yc ~ x1 + x2 | uid, d, vcov = "iid"), tight))),
  pois_cluster = nl(do.call(fepois, c(list(yc ~ x1 + x2 | uid, d, vcov = ~uid), tight))),
  logit_iid = nl(do.call(feglm, c(list(yb ~ x1 + x2 | h, d, family = binomial(),
                                       vcov = "iid"), tight))),
  logit_cluster = nl(do.call(feglm, c(list(yb ~ x1 + x2 | h, d, family = binomial(),
                                           vcov = ~cl), tight)))
)
out <- list(
  meta = list(R = R.version.string,
              sensemakr = as.character(packageVersion("sensemakr")),
              EValue = as.character(packageVersion("EValue")),
              fixest = as.character(packageVersion("fixest")),
              marginaleffects = as.character(packageVersion("marginaleffects"))),
  sensemakr = sm, evalue = ev, fixest = nlfits
)
write(toJSON(out, digits = I(17), auto_unbox = TRUE, dataframe = "rows",
             null = "null", na = "null", pretty = 1), "scope_post_R.json")
