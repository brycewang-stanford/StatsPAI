# Generalised linear mixed models outside the logit: covariance structures,
# random slopes, crossed factors, binomial denominators (2026-12-25)
#   Rscript tests/reference_parity/_fixtures/_generate_option_values_me_R.R
# glmmTMB (joint Laplace approximation) on glmm_multilevel_data.csv. nlminb
# stops short of the maximum, so Newton steps on TMB's own gradient finish the
# fit, and the covariance is the inverse of the derivative of that gradient.
suppressPackageStartupMessages({
  library(glmmTMB)
  library(jsonlite)
})
fx <- "tests/reference_parity/_fixtures/"
d <- read.csv(paste0(fx, "glmm_multilevel_data.csv"))
d$ys <- pmin(d$ycnt, 6)
# ynb has no random slope and ynb and ygam have no rater effect (the variances
# are estimated at zero), so these take their place
d$ynbs <- floor(5 * d$ygam)
d$ynbr <- d$ynbs * (1 + d$rater %% 3)
d$ygr <- d$ygam * (1 + d$rater %% 3)
for (v in c("cl", "rater")) d[[v]] <- factor(d[[v]])

tmb <- function(form, family) {
  m <- glmmTMB(form, data = d, family = family)
  gr <- m$obj$gr
  p <- m$fit$par
  nm <- names(p)
  hess <- function(p) {
    J <- sapply(seq_along(p), function(j) {
      D <- function(h) {
        e <- replace(0 * p, j, h)
        as.numeric(gr(p + e) - gr(p - e)) / (2 * h)
      }
      (4 * D(5e-4) - D(1e-3)) / 3
    })
    (J + t(J)) / 2
  }
  for (i in 1:5) p <- p - solve(hess(p), as.numeric(gr(p)))
  stopifnot(max(abs(gr(p))) < 1e-7)
  V <- solve(hess(p))
  se <- sqrt(diag(V))
  b <- which(nm == "beta")
  k <- which(nm == "theta")
  a <- which(nm == "betadisp")
  # log standard deviations first, then the scaled correlation parameter
  out <- list(ll = -as.numeric(m$obj$fn(p)), names = names(fixef(m)$cond),
              b = unname(p[b]), se = unname(se[b]))
  s <- if (length(k) == 3) k[1:2] else k
  out$var <- unname(exp(2 * p[s]))
  out$se_var <- unname(2 * exp(2 * p[s]) * se[s])
  if (length(k) == 3) {
    cv <- function(q) exp(q[1] + q[2]) * q[3] / sqrt(1 + q[3]^2)
    q <- p[k]
    g <- c(cv(q), cv(q), exp(q[1] + q[2]) * (1 + q[3]^2)^(-1.5))
    out$cov <- unname(cv(q))
    out$se_cov <- sqrt(drop(t(g) %*% V[k, k] %*% g))
  }
  if (length(a)) {
    out$disp <- unname(p[a])
    out$se_disp <- unname(se[a])
  }
  out
}
fam <- list(
  meprobit = list("ybin", binomial("probit")), mecloglog = list("ybin", binomial("cloglog")),
  mepoisson = list("ycnt", poisson()), menbreg = list("ynbs", nbinom2()),
  megamma = list("ygam", Gamma("log"))
)
re <- list(
  identity = "homdiag(1 + x | cl)", independent = "diag(1 + x | cl)",
  unstructured = "us(1 + x | cl)", slope = "(0 + x | cl)",
  crossed = "(1 | rater) + (1 | cl)"
)
out <- list(`_R` = R.version.string, `_glmmTMB` = as.character(packageVersion("glmmTMB")),
            `_lme4` = as.character(packageVersion("lme4")))
for (f in names(fam)) for (s in names(re)) {
  y <- fam[[f]][[1]]
  if (s == "crossed") y <- c(ynbs = "ynbr", ygam = "ygr", ybin = "ybin", ycnt = "ycnt")[[y]]
  form <- as.formula(paste(y, "~ x + grp +", re[[s]]))
  out[[paste0(s, "_", f)]] <- tmb(form, fam[[f]][[2]])
}
for (l in c("probit", "cloglog", "logit"))
  out[[paste0("trials_me", l)]] <- tmb(cbind(ys, 6 - ys) ~ x + grp + (1 | cl), binomial(l))

writeLines(toJSON(out, digits = 15, auto_unbox = TRUE, pretty = TRUE),
           paste0(fx, "option_values_me_R.json"))
