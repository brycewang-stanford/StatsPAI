# Reference numbers of tests/reference_parity/test_iv_diag_test_vcov_parity.py.
# The heteroskedasticity-robust Anderson-Rubin test of one coefficient:
#   ivdiag  ivDiag::AR_test (its statistic at 0; no controls and with them)
#   wald    lm(y - b d ~ controls + instruments) and lmtest::waldtest of the
#           instruments with sandwich::vcovHC ("const" is the
#           homoskedastic variance), F form; the ends of the 95% set
#           by uniroot on that p-value
# Run in this folder: Rscript _generate_iv_diag_test_vcov_R.R
suppressMessages({library(ivDiag); library(sandwich); library(lmtest); library(jsonlite)})
raw <- read.csv("opt27_iv_data.csv")
Z <- list("1" = "z1", "2" = c("z1", "z2"), "3" = c("z1", "z2", "z3"))
sets <- list(none = character(), x = c("x1", "x2"), fe = c("x1", "x2", "factor(firm)"))
out <- list(ivdiag = list(), wald = list())
for (k in names(Z)) for (s in names(sets)) {
  z <- Z[[k]]
  d <- raw[complete.cases(raw[c("y", "d", z, "x1", "x2", "firm")]), ]
  ctl <- if (s == "none") NULL else c("x1", "x2")
  fe <- if (s == "fe") "firm" else NULL
  out$ivdiag[[paste(k, s, sep = "|")]] <- unname(suppressMessages(
    AR_test(d, "y", "d", z, ctl, FE = fe, prec = 15, CI = FALSE))$Fstat)
  small <- reformulate(c("1", sets[[s]]), "e"); full <- reformulate(c(sets[[s]], z), "e")
  for (type in c("HC0", "HC1", "const")) {
    test <- function(b) {
      d$e <- d$y - b * d$d
      w <- waldtest(lm(small, d), lm(full, d), test = "F",
                    vcov = function(m) vcovHC(m, type = type))
      c(w$F[2], w$Df[2], w$Res.Df[2], w$`Pr(>F)`[2])
    }
    g <- function(b) test(b)[4] - .05
    grid <- seq(-10, 10, by = .02); v <- sapply(grid, g)
    at <- which(diff(sign(v)) != 0)
    out$wald[[paste(k, s, type, sep = "|")]] <- list(
      zero = test(0), seven = test(.7), n = nrow(d),
      ends = I(sapply(at, function(i) uniroot(g, grid[i + 0:1], tol = 1e-14)$root)))
  }
}
pk <- c("ivDiag", "sandwich", "lmtest")
out$versions <- c(list(R = as.character(getRversion())),
                  lapply(setNames(pk, pk), function(p) as.character(packageVersion(p))))
write_json(out, "iv_diag_test_vcov_R.json", digits = I(17), auto_unbox = TRUE, pretty = 1)
