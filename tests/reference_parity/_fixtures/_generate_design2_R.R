#!/usr/bin/env Rscript
# R references for the design2 parity round (2026-12-20).
#   plm::plmtest                       -> sp.xttest0
#   car::deltaMethod                   -> sp.nlcom
#   WebPower::wp.regression            -> sp.power_ols, sp.power("ols")
#   ivmodel::TSLS.power                -> sp.power_iv, sp.power("iv")
#   stats::quantile + lm + sandwich::vcovHC -> sp.robustness_report (the
#                                         winsorised and trimmed rows)
#   marginaleffects::avg_predictions, survey::postStratify + svymean,
#   and stats::quantile / sd / mad of a matrix of draws
#                                      -> sp.poststratify
# Run from the repository root (WebPower in a private library):
#   python tests/reference_parity/_fixtures/_generate_design2_data.py
#   R_LIBS=~/.statspai-rlib-pc-design2 Rscript \
#       tests/reference_parity/_fixtures/_generate_design2_R.R
# Writes design2_R.json and design2_poststrat_draws.csv (the matrix of
# draws both sides summarise).
suppressPackageStartupMessages({
  library(jsonlite); library(plm); library(car); library(sandwich)
  library(WebPower); library(ivmodel); library(marginaleffects)
  library(survey); library(MASS)
})
F <- "tests/reference_parity/_fixtures"
out <- list()

# ---- xttest0 -------------------------------------------------------------
d <- read.csv(file.path(F, "design2_panel.csv"))
bp <- function(f, dat) {
  p <- pdata.frame(dat, index = c("id", "t"))
  b <- plmtest(f, data = p, effect = "individual", type = "bp")
  h <- plmtest(f, data = p, effect = "individual", type = "honda")
  list(lm = unname(b$statistic), p_chi2 = unname(b$p.value),
       honda = unname(h$statistic), p_honda = unname(h$p.value))
}
out$xttest0 <- list(
  unbal = bp(y ~ x1 + x2, d),
  unbal1 = bp(y ~ x1, d),
  bal = bp(y ~ x1 + x2, d[d$bal == 1, ])
)

# ---- nlcom ---------------------------------------------------------------
dm <- function(fit, g, ...) {
  r <- deltaMethod(fit, g, ...)
  list(b = r$Estimate, se = r$SE)
}
ols <- lm(y ~ x1 + x2, d)
lg <- glm(d ~ x1 + x2, family = binomial, data = d,
          control = glm.control(epsilon = 1e-14, maxit = 100))
b <- coef(ols); names(b) <- c("b0", "b1", "b2")
out$nlcom <- list(
  ols_ratio = dm(ols, "x1/x2"),
  ols_turn = dm(ols, "-x1/(2*x2)"),
  ols_exp = dm(ols, "exp(x1)-1"),
  ols_prod = dm(ols, "x1*x2+(Intercept)^2"),
  # stats::D has no derivative for abs(); the coefficient of x2 is negative,
  # so sqrt(-x2) is the same function at the estimate as Stata's sqrt(abs()).
  ols_fun = dm(ols, "sqrt(-x2)+log((Intercept))"),
  ols_normal = dm(ols, "pnorm(x1)-dnorm(x2)"),
  # (qnorm and plogis are not in D's table either: the quantile enters as
  # a constant and the inverse logit is written out.)
  ols_quant = dm(ols, "(Intercept)+x1*q", constants = c(q = qnorm(0.05))),
  hc1_ratio = dm(ols, "x1/x2", vcov. = vcovHC(ols, type = "HC1")),
  logit_ratio = dm(lg, "x1/x2"),
  logit_invlogit = dm(lg, "1/(1+exp(-(Intercept)-x1))-1/(1+exp(-(Intercept)))"),
  posted_ratio = dm(b, "b1/b2", vcov. = vcov(ols)),
  posted_b = unname(b),
  posted_V = unname(vcov(ols))
)

# ---- power: WebPower::wp.regression --------------------------------------
# sp.power_ols(n, effect_size = e, sigma = s, r2_other = r, n_covariates = k)
# is wp.regression(n, p1 = k + 1, p2 = k, f2 = e^2 / (s^2 (1 - r))).
wp <- function(n, e, s, r, k, alpha = 0.05) {
  f2 <- e^2 / (s^2 * (1 - r))
  list(n = n, effect_size = e, sigma = s, r2_other = r, n_covariates = k,
       alpha = alpha,
       power = wp.regression(n = n, p1 = k + 1, p2 = k, f2 = f2,
                             alpha = alpha)$power)
}
out$power_ols <- list(
  wp(500, 0.2, 1, 0, 0), wp(100, 0.3, 1, 0.1, 3),
  wp(80, 1.2, 4, 0.35, 6, 0.01), wp(30, 0.5, 1, 0.5, 10),
  wp(12, 0.8, 2, 0.2, 2, 0.10)
)

# ---- power: ivmodel::TSLS.power ------------------------------------------
# sp.power_iv(n, effect_size = beta, r2_z = rho_ZD^2, sigma = sigmau) with a
# unit-variance endogenous regressor (sigmaDsq = 1).
tp <- function(n, beta, rho, sigmau, alpha = 0.05) {
  list(n = n, effect_size = beta, rho_ZD = rho, r2_z = rho^2, sigma = sigmau,
       alpha = alpha,
       power = TSLS.power(n = n, beta = beta, rho_ZD = rho, sigmau = sigmau,
                          sigmaDsq = 1, alpha = alpha))
}
out$power_iv <- list(
  tp(400, 0.2, 0.3, 1), tp(1000, 0.2, 0.14, 1), tp(250, -0.5, 0.25, 2),
  tp(5000, 0.1, 0.5, 1.5, 0.01), tp(60, 1.0, 0.6, 3, 0.10)
)

# ---- robustness_report: winsorised and trimmed outcome -----------------------
# stats::quantile (type 7, the default), lm and sandwich::vcovHC(type = "HC1").
hc1 <- function(dat) {
  m <- lm(y ~ x1 + x2, dat)
  se <- sqrt(diag(vcovHC(m, type = "HC1")))[["x1"]]
  b <- coef(m)[["x1"]]; df <- m$df.residual
  list(b = b, se = se, lo = b - qt(0.975, df) * se, hi = b + qt(0.975, df) * se,
       p = 2 * pt(-abs(b / se), df), n = nrow(dat), r2 = summary(m)$r.squared)
}
w <- d; q <- quantile(d$y, c(0.05, 0.95), names = FALSE)
w$y <- pmin(pmax(w$y, q[1]), q[2])
q2 <- quantile(d$y, c(0.02, 0.98), names = FALSE)
out$robustness_report <- list(
  winsor_5 = hc1(w),
  trim_2 = hc1(d[d$y >= q2[1] & d$y <= q2[2], ])
)

# ---- poststratify ----------------------------------------------------------
poll <- read.csv(file.path(F, "design2_poll.csv"), stringsAsFactors = TRUE)
cells <- read.csv(file.path(F, "design2_cells.csv"), stringsAsFactors = TRUE)
lgt <- glm(vote ~ pid + age, family = binomial, data = poll,
           control = glm.control(epsilon = 1e-14, maxit = 100))
ap <- avg_predictions(lgt, newdata = cells, wts = "N")
apb <- avg_predictions(lgt, newdata = cells, wts = "N", by = "region")
sat <- lm(score ~ pid * age, data = poll)
aps <- avg_predictions(sat, newdata = cells, wts = "N")
pop <- aggregate(N ~ pid + age, data = cells, FUN = sum)
names(pop)[3] <- "Freq"
des <- postStratify(svydesign(ids = ~1, data = poll), ~pid + age, pop)
sm <- svymean(~score, des)
set.seed(20261220)
beta <- mvrnorm(200, coef(lgt), vcov(lgt))
X <- model.matrix(~pid + age, cells)
epred <- plogis(beta %*% t(X))
write.table(format(epred, digits = 17), file.path(F, "design2_poststrat_draws.csv"),
            sep = ",", quote = FALSE, row.names = FALSE, col.names = FALSE)
epred <- as.matrix(read.csv(file.path(F, "design2_poststrat_draws.csv"),
                            header = FALSE))
summ <- function(idx) {
  w <- cells$N[idx]
  dr <- as.vector(epred[, idx, drop = FALSE] %*% w / sum(w))
  q <- quantile(dr, c(0.05, 0.95), names = FALSE)
  list(estimate = mean(dr), median = median(dr), sd = sd(dr), mad_sd = mad(dr),
       lower = q[1], upper = q[2], population = sum(w))
}
out$poststratify <- list(
  logit_overall = ap$estimate,
  logit_by_region = setNames(as.list(apb$estimate), as.character(apb$region)),
  logit_cell_predictions = unname(predict(lgt, cells, type = "response")),
  saturated_overall = aps$estimate,
  survey_poststratified_mean = unname(coef(sm)),
  draws_level = 0.90,
  draws_overall = summ(seq_len(nrow(cells))),
  draws_by_region = lapply(split(seq_len(nrow(cells)), cells$region), summ)
)

out$provenance <- list(
  R = R.version.string,
  plm = as.character(packageVersion("plm")),
  car = as.character(packageVersion("car")),
  sandwich = as.character(packageVersion("sandwich")),
  WebPower = as.character(packageVersion("WebPower")),
  ivmodel = as.character(packageVersion("ivmodel")),
  marginaleffects = as.character(packageVersion("marginaleffects")),
  survey = as.character(packageVersion("survey")),
  MASS = as.character(packageVersion("MASS")),
  generated_by = "tests/reference_parity/_fixtures/_generate_design2_R.R"
)
writeLines(toJSON(out, auto_unbox = TRUE, digits = I(17), pretty = TRUE),
           file.path(F, "design2_R.json"))
cat("wrote design2_R.json\n")
