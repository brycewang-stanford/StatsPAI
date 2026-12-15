# Reference values for tests/reference_parity/test_profile_ci_parity.py
#
# Two things per model:
#   exact    the roots of D(b) - D(bhat) = phi * qnorm^2, each D(b) a full
#            glm() refit with the coefficient moved into the offset, solved by
#            uniroot() to 1e-12. This is the definition of the interval.
#   confint  what confint(glm) prints (MASS / stats: a spline through a few
#            refits), read at its own precision.
#
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_profile_ci_R.R
suppressMessages({library(jsonlite); library(MASS)})
dir <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(dir, "marginaleffects_data.csv"))
d$f <- d$g + 1
small <- data.frame(dose = rep(0:2, each = 4),
                    ill = c(0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1))
ctl <- glm.control(epsilon = 1e-14, maxit = 200)

exact <- function(X, y, off, w, family, phi, level) {
  q2 <- qnorm(1 - (1 - level) / 2)^2
  full <- glm.fit(X, y, weights = w, offset = off, family = family, control = ctl)
  se <- sqrt(diag(solve(crossprod(X * sqrt(full$weights)))) * phi)
  t(sapply(seq_len(ncol(X)), function(j) {
    rise <- function(b) {
      o <- off + X[, j] * b
      held <- suppressWarnings(glm.fit(X[, -j, drop = FALSE], y, weights = w,
        offset = o, family = family, control = ctl,
        start = full$coefficients[-j]))
      (held$deviance - full$deviance) / phi - q2
    }
    b0 <- full$coefficients[[j]]
    s <- se[j] * sqrt(q2)
    c(uniroot(rise, c(b0 - 1.6 * s, b0 - 0.5 * s), tol = 1e-13)$root,
      uniroot(rise, c(b0 + 0.5 * s, b0 + 1.6 * s), tol = 1e-13)$root)
  }))
}

one <- function(formula, data, family, level = 0.95, w = NULL, off = NULL) {
  data$.w <- if (is.null(w)) 1 else w
  data$.o <- if (is.null(off)) 0 else off
  fit <- suppressWarnings(glm(formula, family = family, data = data, weights = .w,
                              offset = .o, control = ctl))
  phi <- summary(fit)$dispersion
  mf <- model.frame(fit)
  y <- model.response(mf); X <- model.matrix(fit)
  ww <- data$.w
  if (is.matrix(y)) { ww <- rowSums(y); y <- y[, 1] / ww }
  ci <- suppressWarnings(suppressMessages(confint(fit, level = level)))
  ex <- exact(X, y, data$.o, ww, family, phi, level)
  list(terms = names(coef(fit)), estimate = unname(coef(fit)), dispersion = phi,
       level = level, exact = unname(ex), confint = unname(ci))
}

ig <- inverse.gaussian()
out <- list(
  small_logit = one(ill ~ dose, small, binomial()),
  logit = one(y ~ x + z + factor(g), d, binomial()),
  logit_90 = one(y ~ x + z, d, binomial(), level = 0.90),
  logit_weights = one(y ~ x + z, d, binomial(), w = d$w),
  probit = one(y ~ x + z, d, binomial("probit")),
  cloglog = one(y ~ x + z, d, binomial("cloglog")),
  poisson = one(cnt ~ x + z, d, poisson()),
  poisson_exposure = one(cnt ~ x + z, d, poisson(), off = log(d$w)),
  grouped = one(cbind(cnt, f) ~ x + z, d, binomial()),
  gaussian = one(w ~ x + z, d, gaussian()),
  gaussian_log = one(w ~ x + z, d, gaussian("log")),
  gamma = one(w ~ x + z, d, Gamma()),
  gamma_log = one(w ~ x + z, d, Gamma("log")),
  gamma_identity = one(w ~ x + z, d, Gamma("identity")),
  inverse_gaussian = one(w ~ x + z, d, ig)
)

# Negative binomial. theta held: confint(glm.nb). Everything refitted: the
# profile over theta too, by glm.nb() with the coefficient in the offset.
nbctl <- glm.control(epsilon = 1e-13, maxit = 200)
nb <- glm.nb(cnt ~ x, d, control = nbctl)
held <- exact(model.matrix(nb), d$cnt, rep(0, nrow(d)), rep(1, nrow(d)),
              negative.binomial(nb$theta), 1, 0.95)
X <- model.matrix(nb)
full_ll <- as.numeric(logLik(nb))
joint <- t(sapply(1:2, function(j) {
  rise <- function(b) {
    d$o <- X[, j] * b
    d$v <- X[, -j]
    m <- glm.nb(cnt ~ 0 + v + offset(o), d, control = nbctl)
    2 * (full_ll - as.numeric(logLik(m))) - qchisq(0.95, 1)
  }
  b0 <- coef(nb)[[j]]; s <- 1.96 * sqrt(vcov(nb)[j, j])
  c(uniroot(rise, c(b0 - 1.6 * s, b0 - 0.5 * s), tol = 1e-10)$root,
    uniroot(rise, c(b0 + 0.5 * s, b0 + 1.6 * s), tol = 1e-10)$root)
}))
out$nb <- list(terms = names(coef(nb)), estimate = unname(coef(nb)),
               theta = nb$theta, held = unname(held), joint = unname(joint),
               confint = unname(suppressMessages(confint(nb))))

out$versions <- list(R = R.version.string, MASS = as.character(packageVersion("MASS")))
write_json(out, file.path(dir, "profile_ci_R.json"), digits = 16, auto_unbox = TRUE,
           pretty = TRUE)
