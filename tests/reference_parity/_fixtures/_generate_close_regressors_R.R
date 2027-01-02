# Regressors that differ by 1e-5 or 1e-6, and powers of a calendar year, in
# R. lm(), glm() and ivreg() solve by an orthogonal factorisation and keep
# about ten digits here. fixest works from the cross-products and keeps about
# three, so it is asked only which columns it keeps, in three units of x: its
# collin.tol is absolute. lm() tests year^3 against its raw length and drops
# it, so the cubic is fitted in year - 2013; the coefficient of the cube and
# its standard error do not depend on the origin.
#   Rscript _generate_close_regressors_R.R      (from this directory)
suppressMessages({library(fixest); library(ivreg); library(jsonlite)})
set.seed(20270102)
n <- 600
d <- data.frame(h = rep(1:12, each = 50), year = rep(2001:2025, 24))
d$x <- rnorm(n) + 0.3 * (d$h %% 4)
d$v <- rnorm(n); d$m <- rnorm(n); d$s <- rnorm(n); d$w <- runif(n, 0.5, 2)
e <- rnorm(n)
for (k in 5:6) {
  d[[paste0("x", k)]] <- d$x + 10^-k * d$v      # a close regressor
  d[[paste0("m", k)]] <- d$m + 10^-k * d$s      # a close instrument
}
d$year2 <- d$year^2
d$year3 <- d$year^3
d$e <- 0.8 * d$m + 0.5 * d$s + 0.5 * e + 0.2 * d$x + rnorm(n)
d$y <- 1 + 0.4 * d$x + 0.3 * d$v + 0.1 * d$h + 0.5 * d$e + e
eta <- 0.2 + 0.3 * d$x + 0.2 * d$v + 0.05 * d$h
d$c <- rpois(n, exp(eta))
d$b <- rbinom(n, 1, plogis(eta - 0.5))
write.csv(d, "close_regressors.csv", row.names = FALSE)
d <- read.csv("close_regressors.csv")
d$u <- d$year - 2013; d$u2 <- d$u^2; d$u3 <- d$u^3
d$h <- factor(d$h)
ctl <- glm.control(epsilon = 1e-13, maxit = 100)
grab <- function(fit, se = sqrt(diag(vcov(fit)))) {
  at <- !grepl("^h|factor", names(coef(fit)))
  list(b = as.list(coef(fit)[at]), se = as.list(se[at]))
}
rhs <- c(x5 = "x + x5", x6 = "x + x6", cubic = "u + u2 + u3")
out <- list(R = R.version.string, fixest = as.character(packageVersion("fixest")),
            ivreg = as.character(packageVersion("ivreg")))
for (r in names(rhs)) for (fe in c("none", "h")) {
  f <- function(y) as.formula(paste(y, "~", rhs[[r]], if (fe == "h") "+ h"))
  out[[paste(r, fe, sep = "_")]] <- list(
    feols = grab(lm(f("y"), d)), weighted = grab(lm(f("y"), d, weights = w)),
    fepois = grab(glm(f("c"), poisson, d, control = ctl)),
    logit = grab(glm(f("b"), binomial, d, control = ctl)),
    probit = grab(glm(f("b"), binomial("probit"), d, control = ctl)))
}
iv <- list(exog5 = y ~ x + x5 + e + h | x + x5 + h + m + s,
           exog6 = y ~ x + x6 + e + h | x + x6 + h + m + s,
           instr5 = y ~ x + e + h | x + h + m + m5,
           instr6 = y ~ x + e + h | x + h + m + m6)
for (r in names(iv)) out[[r]] <- grab(ivreg(iv[[r]], data = d))
for (unit in c(0.1, 1, 10))
  out$fixest_keeps[[as.character(unit)]] <- I(names(coef(feols(
    y ~ a + a6 | h, transform(d, a = unit * x, a6 = unit * x6), notes = FALSE))))
write(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE), "close_regressors_R.json")
