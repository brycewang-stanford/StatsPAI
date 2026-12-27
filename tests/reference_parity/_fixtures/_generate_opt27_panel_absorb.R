# Reference numbers for tests/reference_parity/test_opt27_panel_absorb_R_parity.py.
# fixest and clubSandwich as black boxes, on _fixtures/opt27_panel_absorb.csv.
# Run from the repository root: Rscript <this file>
suppressMessages({library(fixest); library(clubSandwich); library(jsonlite)})
setFixest_notes(FALSE)
fx <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fx, "opt27_panel_absorb.csv"))
out <- list(versions = lapply(c(fixest = "fixest", clubSandwich = "clubSandwich"),
                              function(p) as.character(packageVersion(p))))
fit <- function(f, ...) {
  m <- feols(f, data = d, fixef.rm = "singleton", fixef.tol = 1e-11, ...)
  ct <- coeftable(m)
  as.data.frame(list(term = rownames(ct), b = ct[, 1], se = ct[, 2], p = ct[, 4],
                     n = m$nobs, df = degrees_freedom(m, "t")))
}
fe <- y ~ x1 + x2 + x3 | firm + year
lin <- y ~ x1 + x2 + x4
one <- y ~ x1 + x2 | firm
out$fits <- list(
  iid = fit(fe, vcov = "iid"), robust = fit(fe, vcov = "hc1"),
  cluster = fit(fe, vcov = ~region), firm = fit(fe, vcov = ~firm),
  twoway = fit(fe, vcov = ~region + year),
  w_iid = fit(fe, vcov = "iid", weights = ~w),
  w_cluster = fit(fe, vcov = ~region, weights = ~w),
  w_twoway = fit(fe, vcov = ~region + year, weights = ~w),
  zero_iid = fit(one, vcov = "iid", weights = ~w0),
  zero_cluster = fit(one, vcov = ~region, weights = ~w0),
  linear_iid = fit(lin, vcov = "iid"), linear_cluster = fit(lin, vcov = ~region),
  linear_zero = fit(lin, vcov = ~region, weights = ~w0))
# a regressor with mean 1e5 and spread 1: its slopes are those of e, which
# feols estimates without the loss of digits
out$fits$far_cluster <- fit(y ~ x1 + x2 + e, vcov = ~region)
d$far <- 1e5 + d$e
m <- summary(lm(y ~ x1 + x2 + far, d))$coefficients
out$far <- list(b = unname(m[, 1]), se = unname(m[, 2]))
# CR2 / CR3 of the regression without the collinear column, singletons removed
k <- d[complete.cases(d[, c("y", "x1", "x2")]) & !d$firm %in% c(998, 999), ]
l <- lm(y ~ x1 + x2 + factor(firm) + factor(year), k)
out$CR2 <- unname(sqrt(diag(vcovCR(l, cluster = k$region, type = "CR2")))[2:3])
# lm on the dummies has no CR3 when a cluster takes a firm dummy with it
l <- lm(y ~ x1 + x2 + factor(firm), k)
out$CR3_year <- unname(sqrt(diag(vcovCR(l, cluster = k$year, type = "CR3")))[2:3])
# demean: rows of the complete cases, singletons kept
k <- d[complete.cases(d[, c("y", "x1", "x2", "w")]), ]
dm <- function(...) as.matrix(demean(k[, c("y", "x1")], k[, c("firm", "year")],
                                     tol = 1e-11, iter = 10000, ...))
out$demean <- unname(dm())
out$demean_w <- unname(dm(weights = k$w))
write_json(out, file.path(fx, "opt27_panel_absorb_R.json"), digits = I(17), auto_unbox = TRUE)
