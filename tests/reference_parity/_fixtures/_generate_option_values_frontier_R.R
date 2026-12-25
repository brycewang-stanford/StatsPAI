# Frontiers: returns to scale of DEA indices and optima, and the variance
# estimators of mixture and panel frontiers (2026-12-25)
#   Rscript tests/reference_parity/_fixtures/_generate_option_values_frontier_R.R
# DEA: Benchmarking on dea_units.csv and dea_panel.csv. The mixture and panel
# likelihoods are written here from the published densities and maximised by
# Newton steps; numDeriv gives the scores of the opg and robust variances.
suppressPackageStartupMessages({
  library(Benchmarking)
  library(numDeriv)
  library(jsonlite)
})
fx <- "tests/reference_parity/_fixtures/"
out <- list(versions = list(R = as.character(getRversion()),
                            Benchmarking = as.character(packageVersion("Benchmarking")),
                            numDeriv = as.character(packageVersion("numDeriv"))))
v <- function(x) as.numeric(x)
quiet <- function(expr) { capture.output(r <- suppressWarnings(expr)); r }

# ---- DEA
pd <- read.csv(paste0(fx, "dea_panel.csv"))
for (r in c("drs", "irs", "fdh")) for (o in c("in", "out")) {
  q <- quiet(malmquist(as.matrix(pd[, c("x1", "x2")]), as.matrix(pd$y), pd$unit,
                       pd$year, RTS = r, ORIENTATION = o))
  out[[paste("malm", r, o, sep = "_")]] <- list(
    id = v(q$id), time = v(as.character(q$time)), m = v(q$m), tc = v(q$tc), ec = v(q$ec))
}
d <- read.csv(paste0(fx, "dea_units.csv"))
X <- unname(as.matrix(d[, c("x1", "x2")])); Y <- unname(as.matrix(d[, c("y1", "y2")]))
W <- unname(as.matrix(d[, c("w1", "w2")])); P <- unname(as.matrix(d[, c("p1", "p2")]))
co <- tryCatch(cost.opt(X, Y, W, RTS = "fdh+"), error = function(e) conditionMessage(e))
re <- tryCatch(revenue.opt(X, Y, P, RTS = "fdh+"), error = function(e) conditionMessage(e))
out[["cost_fdh+"]] <- if (is.character(co)) co else list(cost = v(co$cost), x = unname(co$xopt))
out[["revenue_fdh+"]] <- if (is.character(re)) re else list(revenue = v(re$rev), y = unname(re$yopt))

# ---- likelihoods
newton <- function(ll, b, cl = NULL, extra = 5) {
  f <- function(b) sum(ll(b))
  b <- optim(b, function(b) { z <- f(b); if (is.finite(z)) -z else 1e10 }, method = "BFGS",
             control = list(maxit = 2000, reltol = 1e-14))$par
  arg <- list(eps = 1e-3, d = 1e-2, r = 6)
  # steps of a fraction of a standard error, whatever the size of the
  # parameter (numDeriv's are a fraction of the parameter)
  hess <- function(b) {
    h <- 0.03 * sqrt(diag(solve(crossprod(jacobian(ll, b, method.args = arg)))))
    k <- length(b)
    D <- function(s) {
      H <- matrix(0, k, k)
      for (i in 1:k) for (j in 1:i) {
        u <- replace(numeric(k), i, s * h[i])
        w <- replace(numeric(k), j, s * h[j])
        H[i, j] <- H[j, i] <-
          (f(b + u + w) - f(b + u - w) - f(b - u + w) + f(b - u - w)) / (4 * s^2 * h[i] * h[j])
      }
      H
    }
    A <- list(D(1), D(1 / 2), D(1 / 4))
    A <- list((4 * A[[2]] - A[[1]]) / 3, (4 * A[[3]] - A[[2]]) / 3)
    (16 * A[[2]] - A[[1]]) / 15
  }
  for (i in 1:extra) {
    S <- jacobian(ll, b, method.args = arg)
    H <- hess(b)
    b <- b - drop(solve(H, colSums(S)))
  }
  S <- jacobian(ll, b, method.args = arg)
  H <- hess(b)
  stopifnot(max(abs(colSums(S))) < 1e-6)
  sw <- function(S) {
    m <- nrow(S)
    sqrt(diag(solve(H) %*% crossprod(S) %*% solve(H)) * m / (m - 1))
  }
  z <- list(ll = f(b), b = b, oim = sqrt(diag(solve(-H))),
            opg = sqrt(diag(solve(crossprod(S)))), robust = sw(S))
  if (!is.null(cl)) z$cluster <- sw(rowsum(S, cl))
  z
}
half <- function(e, lv, lu, sign) {
  s <- sqrt(exp(2 * lv) + exp(2 * lu))
  log(2) - log(s) + dnorm(e / s, log = TRUE) + pnorm(sign * e * exp(lu - lv) / s, log.p = TRUE)
}
mix <- function(a, b) pmax(a, b) + log1p(exp(-abs(a - b)))
z <- read.csv(paste0(fx, "frontier_struct_zisf.csv"))
Xz <- cbind(1, z$x1, z$x2)
g20 <- (seq_len(nrow(z)) - 1) %% 40
zisf <- function(y, sign) function(b) {
  e <- drop(y - Xz %*% b[1:3])
  # b[4] is the logit of the share of efficient units
  mix(plogis(b[4], log.p = TRUE) + dnorm(e, sd = exp(b[5]), log = TRUE),
      plogis(-b[4], log.p = TRUE) + half(e, b[5], b[6], sign))
}
b0 <- unname(coef(lm(y ~ x1 + x2, z)))
out$zisf_p <- newton(zisf(z$y, -1), c(b0 + c(0.3, 0, 0), 0, -1.8, -0.6), g20)
out$zisf_c <- newton(zisf(-z$y, 1), c(-b0 - c(0.3, 0, 0), 0, -1.8, -0.6), g20)

l <- read.csv(paste0(fx, "frontier_struct_lcsf.csv"))
Xl <- cbind(1, l$x1, l$x2)
g40 <- (seq_len(nrow(l)) - 1) %% 40
ref <- fromJSON(paste0(fx, "frontier_struct_R.json"))$lcsf_prod_z
lcsf <- function(b) {
  e1 <- drop(l$y - Xl %*% b[1:3]); e2 <- drop(l$y - Xl %*% b[6:8])
  p <- b[11] + b[12] * l$z
  mix(plogis(p, log.p = TRUE) + half(e1, b[4], b[5], -1),
      plogis(-p, log.p = TRUE) + half(e2, b[9], b[10], -1))
}
cf <- unlist(ref$coef)
out$lcsf_names <- names(cf)
# sfaR: log variances (u first), class 1 against class 2
st <- c(cf[1:3], cf[5] / 2, cf[4] / 2, cf[6:8], cf[10] / 2, cf[9] / 2, cf[11:12])
out$lcsf <- newton(lcsf, unname(st), g40)

# ---- Battese-Coelli panel frontier: one score per unit
p <- read.csv("tests/r_parity/data/29_panel_sfa.csv")
Xp <- cbind(1, p$lnk, p$lnl)
last <- ave(p$year, p$unit, FUN = max)
bc <- function(mu, eta, id = p$unit) function(b) {
  e <- drop(p$lny - Xp %*% b[1:3]); sv2 <- exp(2 * b[4]); su2 <- exp(2 * b[5])
  m <- if (mu) b[6] else 0
  h <- if (eta) exp(-b[length(b)] * (p$year - last)) else rep(1, nrow(p))
  s <- function(x) drop(rowsum(x, id))
  n <- s(rep(1, nrow(p))); hh <- s(h^2); he <- s(h * e); ee <- s(e^2)
  ss2 <- su2 * sv2 / (sv2 + su2 * hh)
  ms <- (m * sv2 - su2 * he) / (sv2 + su2 * hh)
  -n / 2 * log(2 * pi) - n / 2 * log(sv2) - log(su2) / 2 + log(ss2) / 2 +
    pnorm(ms / sqrt(ss2), log.p = TRUE) - pnorm(m / sqrt(su2), log.p = TRUE) -
    0.5 * (ee / sv2 + m^2 / su2 - ms^2 / ss2)
}
b1 <- unname(coef(lm(lny ~ lnk + lnl, p))) + c(0.5, 0, 0)
out$ti_hn <- newton(bc(FALSE, FALSE), c(b1, -1.2, -0.5))
out$ti_tn <- newton(bc(TRUE, FALSE), c(b1, -1.2, -0.2, -0.5))
out$tvd_hn <- newton(bc(FALSE, TRUE), c(b1, -1.2, -0.5, 0.01))
out$tvd_tn <- newton(bc(TRUE, TRUE), c(out$ti_tn$b, 0))
# the cross-section with a truncated normal: Stata's frontier has no robust
# variance for it and returns zeros for vce(opg)
out$cs_tn <- newton(bc(TRUE, FALSE, seq_len(nrow(p))),
                    c(2.02, 0.565, 0.375, -1.3, 0.2, -2.4), p$unit)
writeLines(toJSON(out, digits = 15, auto_unbox = TRUE, pretty = TRUE),
           paste0(fx, "option_values_frontier_R.json"))
