# ---------------------------------------------------------------------------
# R reference for tests/reference_parity/test_regdiag_parity.py
#
# Regression diagnostics after lm(): lmtest (dwtest, gqtest, bptest,
# resettest, bgtest), CompQuadForm::imhof for the exact Durbin-Watson
# distribution, car::vif, stats::shapiro.test, tseries::jarque.bera.test.
# Reads regdiag_data.csv (written by _generate_regdiag_data.py).
#
# Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_regdiag_R.R
# ---------------------------------------------------------------------------
suppressMessages({
  library(lmtest); library(CompQuadForm); library(car); library(tseries)
  library(jsonlite)
})
here <- "tests/reference_parity/_fixtures"
full <- read.csv(file.path(here, "regdiag_data.csv"))
short <- full[1:60, ]
fml <- y ~ x1 + x2 + d
ht <- function(h) {
  o <- list(statistic = unname(h$statistic), pvalue = unname(h$p.value))
  if (!is.null(h$parameter)) o$df <- unname(h$parameter)
  o
}
out <- list(versions = list(
  R = R.version.string,
  lmtest = as.character(packageVersion("lmtest")),
  CompQuadForm = as.character(packageVersion("CompQuadForm")),
  car = as.character(packageVersion("car")),
  tseries = as.character(packageVersion("tseries"))))

# --- Durbin-Watson ---------------------------------------------------------
# The exact distribution by Imhof's method, on the eigenvalues of M A M.
imhof_dw <- function(m) {
  X <- model.matrix(m); n <- nrow(X); k <- ncol(X)
  e <- residuals(m); dw <- sum(diff(e)^2) / sum(e^2)
  A <- diag(c(1, rep(2, n - 2), 1))
  A[cbind(1:(n - 1), 2:n)] <- -1; A[cbind(2:n, 1:(n - 1))] <- -1
  M <- diag(n) - X %*% solve(crossprod(X), t(X))
  ev <- sort(eigen(M %*% A %*% M, symmetric = TRUE)$values,
             decreasing = TRUE)[1:(n - k)]
  q <- imhof(0, ev - dw, epsabs = 1e-13, epsrel = 1e-13, limit = 1e5)
  list(statistic = dw, lower = 1 - q$Qq)
}
dw <- list()
for (nm in c("short", "full")) {
  dat <- get(nm); m <- lm(fml, dat)
  one <- list(imhof = imhof_dw(m))
  for (alt in c("greater", "less", "two.sided")) {
    one[[paste0("exact_", alt)]] <- ht(dwtest(m, alternative = alt, exact = TRUE))
    # Pan's algorithm converges slowly in long series; 5000 terms
    one[[paste0("pan5000_", alt)]] <- ht(dwtest(m, alternative = alt, exact = TRUE,
                                                iterations = 5000))
    one[[paste0("normal_", alt)]] <- ht(dwtest(m, alternative = alt, exact = FALSE))
    one[[paste0("default_", alt)]] <- ht(dwtest(m, alternative = alt))
  }
  dw[[nm]] <- one
}
m1 <- lm(y ~ 1, short)
dw$short_intercept_only <- list(default_greater = ht(dwtest(m1)),
                                normal_greater = ht(dwtest(m1, exact = FALSE)),
                                imhof = imhof_dw(m1))
out$dwtest <- dw

# --- Goldfeld-Quandt -------------------------------------------------------
m <- lm(fml, full)
gq <- function(...) {
  h <- gqtest(fml, data = full, ...)
  list(statistic = unname(h$statistic), df1 = unname(h$parameter[1]),
       df2 = unname(h$parameter[2]), pvalue = unname(h$p.value))
}
out$gqtest <- list(
  default = gq(),
  by_x1 = gq(order.by = ~x1),
  by_x1_less = gq(order.by = ~x1, alternative = "less"),
  by_x1_two = gq(order.by = ~x1, alternative = "two.sided"),
  by_x1_point04 = gq(order.by = ~x1, point = 0.4),
  by_x1_point50 = gq(order.by = ~x1, point = 50),
  by_x1_frac02 = gq(order.by = ~x1, fraction = 0.2),
  by_x1_frac31 = gq(order.by = ~x1, fraction = 31),
  by_x1_point50_frac20 = gq(order.by = ~x1, point = 50, fraction = 20),
  by_x1_point04_frac015 = gq(order.by = ~x1, point = 0.4, fraction = 0.15),
  by_x2_two = gq(order.by = ~x2, alternative = "two.sided"),
  by_external = gq(order.by = ~I(x1 * x2 - t / 50)),
  time_point03_frac01_two = gq(point = 0.3, fraction = 0.1, alternative = "two.sided"))

# --- the other tests sp.estat runs after a regression ----------------------
out$estat <- list(
  bptest_koenker = ht(bptest(m)),
  bptest_normal = ht(bptest(m, studentize = FALSE)),
  bptest_koenker_x1 = ht(bptest(m, ~x1, data = full)),
  bptest_normal_x1_d = ht(bptest(m, ~ x1 + d, data = full, studentize = FALSE)),
  white = ht(bptest(m, ~ x1 + x2 + d + I(x1^2) + I(x2^2) + x1:x2 + x1:d + x2:d,
                    data = full)),
  reset_fitted_23 = ht(resettest(m, power = 2:3, type = "fitted")),
  reset_fitted_234 = ht(resettest(m, power = 2:4, type = "fitted")),
  reset_fitted_2 = ht(resettest(m, power = 2, type = "fitted")),
  # powers 2..4 of the continuous regressors (the powers of a dummy are the
  # dummy): the F test of the added columns, from two explicit lm() fits
  reset_rhs_234 = (function() {
    a <- anova(m, lm(y ~ x1 + x2 + d + I(x1^2) + I(x2^2) + I(x1^3) + I(x2^3) +
                       I(x1^4) + I(x2^4), full))
    list(statistic = a$F[2], pvalue = a$`Pr(>F)`[2], df = c(a$Df[2], a$Res.Df[2]))
  })(),
  bg1_chisq = ht(bgtest(m, order = 1)),
  bg3_chisq = ht(bgtest(m, order = 3)),
  bg3_F = ht(bgtest(m, order = 3, type = "F")),
  vif = as.list(vif(m)),
  shapiro = ht(shapiro.test(residuals(m))),
  jarque_bera = ht(jarque.bera.test(residuals(m))))

write(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE, force = TRUE),
      file.path(here, "regdiag_R.json"))
