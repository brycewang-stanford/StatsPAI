# SIMEX: probit fits, the curve of the jackknife variance, other lambdas
# (test_option_values_simex_parity.py)
#   Rscript tests/reference_parity/_fixtures/_generate_option_values_simex_R.R
# R simex 1.8 fed the committed draws of _generate_simex_det_data.py through a
# replaced rnorm / misclass, as in _generate_simex_det_R.R.
suppressMessages({library(simex); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
df <- read.csv(file.path(fx, "simex_det_data.csv"))
df$w3 <- df$w + 3
draws <- as.matrix(read.csv(gzfile(file.path(fx, "simex_det_draws.csv.gz"))))
mcv <- read.csv(gzfile(file.path(fx, "simex_det_mc.csv.gz")))
ctl <- glm.control(epsilon = 1e-16, maxit = 100)
counter <- 0L
imp <- parent.env(asNamespace("simex"))
unlockBinding("rnorm", imp)
assign("rnorm", function(n, mean = 0, sd = 1) {
  counter <<- counter + 1L
  draws[, counter]
}, envir = imp)
assignInNamespace("misclass", function(data.org, mc.matrix, k = 1) {
  counter <<- counter + 1L
  out <- data.org
  out[[1]] <- factor(mcv[[paste0("x", counter - 1L)]], levels = levels(out[[1]]))
  out
}, "simex")
# simex stops nls() at a relative offset of 1e-5, which leaves the
# extrapolated standard errors 2e-6 short.  The same least squares, taken on to
# the minimum: for a given pole the curve is linear.
rational <- function(l, v, pole) {
  ssr <- function(g) sum(resid(lm(v ~ I(1 / (g + l))))^2)
  slope <- function(g) {         # d ssr / d pole
    f <- lm(v ~ I(1 / (g + l)))
    sum(resid(f) * coef(f)[[2]] / (g + l)^2)
  }
  g <- uniroot(slope, pole * c(.97, 1.03), extendInt = "yes", tol = 1e-13)$root
  stopifnot(ssr(g) <= ssr(pole))
  f <- lm(v ~ I(1 / (g + l)))
  coef(f)[[1]] + coef(f)[[2]] / (g - 1)
}
out <- list()
record <- function(key, s) out[[key]] <<- list(
  names = names(coef(s)), b = unname(coef(s)),
  se = unname(sqrt(diag(s$variance.jackknife))))
fits <- list(
  gaussian = lm(y ~ w + z, df, x = TRUE, y = TRUE),
  gaussian1 = lm(yb ~ w3, df, x = TRUE, y = TRUE),
  poisson1 = glm(cnt ~ w3, poisson, df, control = ctl, x = TRUE, y = TRUE),
  probit = glm(d ~ w + z, binomial("probit"), df, control = ctl, x = TRUE, y = TRUE),
  poisson = glm(cnt ~ w + z, poisson, df, control = ctl, x = TRUE, y = TRUE))
cases <- list(
  c("probit", "quadratic", "quadratic"), c("probit", "linear", "linear"),
  c("gaussian", "quadratic", "linear"), c("poisson", "quadratic", "linear"),
  # outcomes whose variance curves have their pole outside (-1, max(lambda))
  c("gaussian1", "quadratic", "nonlinear"), c("poisson1", "quadratic", "nonlinear"))
for (cs in cases) for (grid in c("default", "short")) {
  counter <- 0L
  lam <- if (grid == "default") c(.5, 1, 1.5, 2) else c(.25, .75, 1.25)
  if (cs[1] == "gaussian1" && grid == "short") next
  s <- simex(fits[[cs[1]]], if (grepl("1", cs[1])) "w3" else "w",
             measurement.error = 0.5, lambda = lam, B = 20, fitting.method = cs[2],
             jackknife.estimation = cs[3], asymptotic = FALSE)
  key <- paste(c(cs, grid), collapse = "_")
  if (cs[3] == "nonlinear") {
    pole <- sapply(s$extrapolation.variance, function(e) coef(e)[[3]])
    stopifnot(pole > 1 | pole < -max(lam))
  }
  record(key, s)
  if (cs[3] == "nonlinear") {
    path <- s$variance.jackknife.lambda[-1, ]
    k <- sqrt(length(pole))
    out[[key]]$se_package <- out[[key]]$se
    out[[key]]$se <- sapply(seq_len(k), function(j) {
      i <- (j - 1) * k + j
      sqrt(rational(path[, 1], path[, i + 1], pole[i]))
    })
  }
}
dfm <- df
dfm$xs <- factor(dfm$xs, levels = c(0, 1))
P <- matrix(c(.85, .15, .10, .90), 2, dimnames = list(c("0", "1"), c("0", "1")))
for (jk in c("quadratic", "linear", "loglinear")) {
  counter <- 0L
  m <- glm(db ~ xs + z, binomial, dfm, control = ctl, x = TRUE, y = TRUE)
  record(paste0("mc_logit_", jk),
         mcsimex(m, "xs", P, lambda = c(.5, 1, 1.5, 2), B = 20,
                 fitting.method = "quadratic", jackknife.estimation = jk,
                 asymptotic = FALSE))
}
write_json(out, file.path(fx, "option_values_simex_R.json"), digits = I(17),
           auto_unbox = TRUE, pretty = TRUE)
