# npindex with a kernel of bounded support when a row can be left without a
# neighbour (2026-12-28). np predicts zero for such a row, so that its optimum
# depends on the level of the outcome: here s and s + 10 give two bandwidths.
# opt27_index_gap.csv: 110 rows of a sine index with rounded, skewed and discrete
# regressors, from numpy's default_rng(701), written with full precision.
#   Rscript _generate_opt27_index_gap.R
suppressMessages({library(np); library(jsonlite)}); options(np.messages = FALSE)
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(f)); d <- read.csv(file.path(here, "opt27_index_gap.csv"))
X <- d[, c("a", "w", "z")]; out <- list(np = as.character(packageVersion("np")))
for (up in c(0, 10)) { y <- d$s + up; set.seed(1)
  go <- function(...) npindexbw(xdat = X, ydat = y, method = "ichimura", ckertype = "epanechnikov", ...)
  b <- go(nmulti = 20, optim.reltol = 1e-14, optim.abstol = 1e-14, optim.maxit = 5000)
  for (i in 1:8) { b2 <- go(bws = c(b$beta, b$bw) * (1 + c(0, 1, -1, 1) * c(1e-2, 1e-3, 5e-2, 3e-3)[1 + i %% 4]), nmulti = 1,
                            optim.reltol = 1e-16, optim.abstol = 1e-16, optim.maxit = 10000)
    if (b2$fval < b$fval) b <- b2 }
  out[[paste0("plus", up)]] <- list(beta = unname(as.numeric(b$beta[-1])), bw = b$bw, value = b$fval) }
write_json(out, file.path(here, "opt27_index_gap_R.json"), auto_unbox = TRUE, digits = NA)
