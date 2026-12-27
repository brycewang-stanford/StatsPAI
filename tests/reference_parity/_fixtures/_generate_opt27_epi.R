#!/usr/bin/env Rscript
# Reference for tests/reference_parity/test_opt27_epi_parity.py, run from the
# repository root. Composed from standard commands:
#
# * marginal structural models: ipw::ipwtm for the weights (geeglm's maximum
#   likelihood dispersion for a continuous treatment), lm(weights = ) and
#   sandwich::vcovCL(type = "HC1"). Trimming per period: the ratio of
#   consecutive ipwtm weights is clipped at its quantiles, then cumulated.
# * the g-formula for survival: one row per person and period, glm, vcovCL on
#   households, and the delta method for the standardised curves.
suppressMessages({library(ipw); library(geepack); library(sandwich); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
num <- function(x) unname(as.numeric(x))
out <- list()

long <- read.csv(file.path(fx, "teffects_long.csv"))
long <- long[order(long$id, long$t), ]
lag0 <- function(x) c(0, head(x, -1))
for (v in c("a", "ac")) {
  long[[paste0(v, "_lag")]] <- ave(long[[v]], long$id, FUN = lag0)
  long[[paste0("cum_", v)]] <- ave(long[[v]], long$id, FUN = cumsum)
}
sw <- list(
  a = ipwtm(exposure = a, family = "binomial", link = "logit",
            numerator = ~ a_lag + v, denominator = ~ a_lag + v + l,
            id = id, timevar = t, type = "all", data = long)$ipw.weights,
  ac = ipwtm(exposure = ac, family = "gaussian",
             numerator = ~ ac_lag + v, denominator = ~ ac_lag + v + l,
             id = id, timevar = t, type = "all", data = long,
             corstr = "independence")$ipw.weights)
clip <- function(x, p) pmin(pmax(x, quantile(x, p)), quantile(x, 1 - p))
per <- function(w, p) {
  r <- w / ave(w, long$id, FUN = function(x) c(1, head(x, -1)))
  ave(clip(r, p), long$id, FUN = cumprod)
}
last <- !duplicated(long$id, fromLast = TRUE)
fit <- function(v, w, rows) {
  d <- long[rows, ]; d$w <- w[rows]; d$x <- d[[paste0("cum_", v)]]
  m <- lm(y ~ x + v, d, weights = w)
  list(coef = num(coef(m)), se = num(sqrt(diag(vcovCL(m, cluster = ~id, type = "HC1")))))
}
all <- rep(TRUE, nrow(long))
out$msm <- list(
  per_period_weights = per(sw$a, 0.05),
  per_period = fit("a", per(sw$a, 0.05), all),
  last = fit("a", sw$a, last),
  last_trimmed = fit("a", clip(sw$a, 0.05), last),
  ml = fit("ac", sw$ac, all),
  ml_per_period = fit("ac", per(sw$ac, 0.05), all))

s <- read.csv(file.path(fx, "opt27_gsurv.csv"))
gf <- function(horizon, cluster) {
  dur <- pmin(s$dur, horizon); ev <- s$event * (s$dur <= horizon)
  i <- rep(seq_len(nrow(s)), dur); p <- s[i, ]; p$k <- sequence(dur) - 1
  p$e <- as.integer(p$k == dur[i] - 1 & ev[i] == 1)
  f <- e ~ a * k + I(k^2)
  m <- glm(f, binomial, p, control = glm.control(epsilon = 1e-15, maxit = 100))
  V <- vcovCL(m, cluster = p[[cluster]], type = "HC0", cadjust = TRUE)
  curve <- function(a) {              # survival and its gradient at each period
    X <- model.matrix(~ a * k + I(k^2), data.frame(a = a, k = 0:(horizon - 1)))
    h <- num(plogis(X %*% coef(m)))
    S <- cumprod(1 - h)
    list(S = S, G = -S * apply(h * X, 2, cumsum))
  }
  c0 <- curve(0); c1 <- curve(1); se <- function(G) num(sqrt(rowSums((G %*% V) * G)))
  list(S0 = c0$S, S1 = c1$S, se_S0 = se(c0$G), se_S1 = se(c1$G), se_diff = se(c1$G - c0$G))
}
out$survival <- list(h6_household = gf(6, "house"), h6_person = gf(6, "person"),
                     h12_household = gf(12, "house"))
P <- c("ipw", "geepack", "sandwich")
out$versions <- lapply(setNames(P, P), function(p) as.character(packageVersion(p)))
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE), file.path(fx, "opt27_epi_R.json"))
