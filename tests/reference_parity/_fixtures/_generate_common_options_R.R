# 1. R fixest 0.14.0: which regressors collin.tol keeps, and the estimates, for
#    collin_tol= of sp.feols and sp.fepois.
# 2. R gsynth 1.4.0: min.T0, the number of pre-treatment periods below which a
# treated unit is dropped, for min_T0= of sp.gsynth.
#   Rscript _generate_common_options_R.R      (from this directory)
suppressMessages({library(fixest); library(gsynth); library(jsonlite)})
set.seed(20261226)
N <- 40; TT <- 24
start <- c(4, 6, 6, 9, 9, 12, 15, 15, rep(NA, N - 8))
f <- as.numeric(arima.sim(list(ar = 0.7), TT)); lam <- rnorm(N) + 0.5 * !is.na(start)
d <- expand.grid(time = 1:TT, unit = 1:N)
d$d <- as.integer(!is.na(start[d$unit]) & d$time >= start[d$unit])
d$y <- rnorm(N)[d$unit] + 0.1 * d$time + lam[d$unit] * f[d$time] + 1.5 * d$d +
  rnorm(nrow(d), sd = 0.4)
write.csv(d, "common_options_gsynth.csv", row.names = FALSE)
d <- read.csv("common_options_gsynth.csv")
out <- list(gsynth = as.character(packageVersion("gsynth")))
for (k in c(2, 5, 8, 11)) for (r in 1:2) {
  g <- suppressWarnings(gsynth(y ~ d, data = d, index = c("unit", "time"),
    force = "two-way", CV = FALSE, r = r, se = FALSE, min.T0 = k, tol = 1e-14,
    parallel = FALSE))
  out[[sprintf("T%d_r%d", k, r)]] <- list(att = as.numeric(g$att.avg),
    n_treated = length(g$tr))
  cat(k, r, format(g$att.avg, digits = 15), length(g$tr), "\n")
}
set.seed(20261227)
n <- 600
e <- data.frame(x = rnorm(n), v = rnorm(n), h = rep(1:10, length.out = n))
for (k in 1:6) e[[paste0("x", k)]] <- e$x + 10^-k * e$v
e$y <- 1 + 0.3 * e$x + 0.1 * e$h + rnorm(n)
e$c <- rpois(n, exp(0.2 + 0.3 * e$x + 0.05 * e$h))
write.csv(e, "common_options_collinear.csv", row.names = FALSE)
e <- read.csv("common_options_collinear.csv")
out$fixest <- as.character(packageVersion("fixest"))
out$collin <- list()
for (tol in c(1e-12, 1e-10, 1e-7, 1e-3, 1e-1)) for (k in 1:6) {
  f <- function(fit) list(b = as.list(coef(fit)), se = as.list(se(fit)))
  rhs <- paste0("~ x + x", k, " | h")
  out$collin[[length(out$collin) + 1]] <- list(tol = tol, k = k,
    feols = f(feols(as.formula(paste("y", rhs)), e, collin.tol = tol,
                    vcov = "iid", notes = FALSE, fixef.tol = 1e-11)),
    fepois = f(fepois(as.formula(paste("c", rhs)), e, collin.tol = tol,
                      vcov = "iid", notes = FALSE, glm.tol = 1e-12)))
}
write(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE), "common_options_R.json")
