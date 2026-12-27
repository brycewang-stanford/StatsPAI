# Reference for tests/reference_parity/test_opt27_qte_R_parity.py on dq_iv.csv
# and qte_panel_hd.csv (committed data of older fixtures).
#   Rscript _generate_opt27_qte.R <fixture dir>
# * sp.qte(se = "bootstrap"): the weighted quantiles behind qte::unc_qte and
#   quantreg::rq on the same resampled rows, opt27_qte_rows.csv.
# * sp.qte_hd_panel(n_boot): fixest::feols + quantreg::rq on the same
#   resampled units, opt27_qte_units.csv.
# * sp.dist_iv(n_boot): the kappa weights written out with stats::glm.
# * sp.distributional_te(n_grid): stats::ecdf, spatstat.univar::ewcdf.
suppressMessages({library(qte); library(quantreg); library(fixest)
                  library(spatstat.univar); library(jsonlite)})
dir <- commandArgs(TRUE)[1]
d <- read.csv(file.path(dir, "dq_iv.csv"))
rows <- as.matrix(read.csv(file.path(dir, "opt27_qte_rows.csv")))
rows_iv <- as.matrix(read.csv(file.path(dir, "opt27_qte_rows_iv.csv")))
units <- as.matrix(read.csv(file.path(dir, "opt27_qte_units.csv")))
taus <- c(0.1, 0.25, 0.5, 0.75, 0.9)
out <- list(versions = list(R = R.version.string,
  qte = as.character(packageVersion("qte")), quantreg = as.character(packageVersion("quantreg")),
  fixest = as.character(packageVersion("fixest")),
  spatstat.univar = as.character(packageVersion("spatstat.univar"))), taus = taus)
draws <- function(f, idx) {
  b <- t(apply(idx, 2, f))
  list(estimates = b, se = apply(b, 2, sd),
       lower = apply(b, 2, quantile, 0.025), upper = apply(b, 2, quantile, 0.975))
}
# qte 2.1.0 reads its quantiles off a table and lands up to 6e-3 beside the
# order statistic, so unc_qte only has to agree to that; the exact values are the
# order statistics of the weighted samples (Firpo 2007).
score <- function(dd) unname(fitted(glm(d ~ x1 + x2, binomial, dd,
                                        control = glm.control(1e-14, 100))))
level <- function(y, w) {
  o <- order(y); f <- cumsum(w[o]) / sum(w)
  sapply(taus, function(tau) y[o][which(f >= tau - 1e-12)[1]])
}
firpo <- function(target) function(i) {
  dd <- d[i, ]; p <- score(dd); a <- dd$d == 1
  w <- if (target == "qte") ifelse(a, 1 / p, 1 / (1 - p)) else ifelse(a, 1, p / (1 - p))
  e <- level(dd$y[a], w[a]) - level(dd$y[!a], w[!a])
  package <- suppressWarnings(unc_qte("y", "d", dd, xformula = ~ x1 + x2, probs = taus,
                                      biters = 2, target = target))$qte
  stopifnot(max(abs(package - e)) < 6e-3)
  e
}
out$firpo_qte <- draws(firpo("qte"), rows)
out$firpo_qtt <- draws(firpo("qtt"), rows)
# levels beside multiples of 1/n, where a quantile regression can have two optima
out$taus_qr <- taus + 0.00037
out$conditional_qr <- draws(function(i) sapply(out$taus_qr, function(tau)
  unname(coef(rq(y ~ d + x1 + x2, tau = tau, data = d[i, ]))["d"])), rows)

# both quantiles interpolate the distribution function (R's type 4), that of the
# controls weighted by the odds
odds <- function(dd) {
  p <- pmin(pmax(score(dd), 0.01), 0.99)
  (p / (1 - p))[dd$d == 0]
}
out$distribution <- draws(function(i) {
  dd <- d[i, ]; y0 <- dd$y[dd$d == 0]; w <- odds(dd); o <- order(y0)
  q0 <- approx(cumsum(w[o]) / sum(w), y0[o], taus, rule = 2, ties = "ordered")$y
  as.numeric(quantile(dd$y[dd$d == 1], taus, type = 4)) - q0
}, rows)

# -- compliers -------------------------------------------------------------------
complier <- function(covariates) function(i) {
  dd <- d[i, ]
  f <- if (covariates) z ~ x1 + x2 else z ~ 1
  p <- unname(fitted(glm(f, binomial, dd, control = glm.control(1e-14, 100))))
  if (covariates) p <- pmin(pmax(p, 0.01), 0.99)
  k1 <- dd$d * (dd$z - p) / (p * (1 - p)); k0 <- (1 - dd$d) * (p - dd$z) / (p * (1 - p))
  grid <- sort(unique(dd$y))
  inv <- function(k) {
    f <- cummax(sapply(grid, function(g) sum(k[dd$y <= g])) / sum(k))
    sapply(taus, function(tau) grid[which(f >= tau - 1e-12)[1]])
  }
  inv(k1) - inv(k0)
}
out$iv <- draws(complier(TRUE), rows_iv)
out$iv_nocov <- draws(complier(FALSE), rows_iv)

# -- panel -----------------------------------------------------------------------
pd <- read.csv(file.path(dir, "qte_panel_hd.csv"))
by_unit <- split(seq_len(nrow(pd)), pd$unit)
rhs <- paste(c("d", paste0("x", 1:8), "factor(time)"), collapse = " + ")
panel <- function(method) function(pick) {
  dd <- do.call(rbind, lapply(seq_along(pick), function(k)
    transform(pd[by_unit[[pick[k]]], ], unit = k)))
  f <- as.formula(paste("y ~", rhs))
  if (method == "canay") {
    b <- coef(feols(as.formula(paste("y ~", rhs, "| unit")), data = dd))
    M <- model.matrix(f, dd)[, names(b)]
    dd$y <- dd$y - ave(dd$y - as.numeric(M %*% b), dd$unit)
  }
  sapply(taus, function(tau) unname(suppressWarnings(coef(rq(f, tau = tau, data = dd)))["d"]))
}
out$panel_canay <- draws(panel("canay"), units)
out$panel_pooled <- draws(panel("pooled"), units)

# -- distribution functions on a grid of another size ------------------------------
y1 <- d$y[d$d == 1]; y0 <- d$y[d$d == 0]
margin <- 0.01 * diff(range(y1))
cdf0 <- ewcdf(y0, odds(d))
out$grid <- lapply(c(coarse = 7, fine = 400), function(m) {
  g <- seq(min(y1) - margin, max(y1) + margin, length.out = m)
  f1 <- ecdf(y1)(g); f0 <- cdf0(g)
  dte <- f1 - f0
  list(grid = g, dte = dte, ks = max(abs(dte)),
       cvm = sum(diff(g) * (dte[-1]^2 + dte[-m]^2) / 2))
})
write(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
      file.path(dir, "opt27_qte_R.json"))
