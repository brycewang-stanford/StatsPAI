# sp.rdpower(target_power=) and the design mode of sp.rdsampsi against R
# rdpower 3.0, run through its documented arguments only.
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_rd_power.R
# mde:    rdmde(data = cbind(vote, margin)) on rdsenate.csv
# design: rdsampsi() without data takes variance=, samph=, nsamples=, bias=
#   and init.cond= (without init.cond it stops with "object 'Y' not found").
#   It solves power(tau; sqrt((V.l / h.l + V.r / h.r) / m)) = beta for m.
#   sp.rdsampsi has the standard error sqrt(0.35 (v.l / (n h.l) +
#   v.r / (ratio n h.r))), so variance = 0.35 (v.l, v.r / ratio) makes R's
#   total sample size the left sample size n of sp.rdsampsi.
# R's iteration does not return for every starting value; the ones below do.
suppressMessages({
  library(rdpower)
  library(jsonlite)
})
fx <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fx, "rdsenate.csv"))
YX <- cbind(d$vote, d$margin)
quiet <- function(e) {
  setTimeLimit(elapsed = 20, transient = TRUE)
  invisible(capture.output(r <- suppressWarnings(e)))
  setTimeLimit(elapsed = Inf)
  r
}
mde <- function(beta, alpha, start, ...) {
  r <- quiet(rdmde(data = YX, beta = beta, alpha = alpha, init.cond = start, ...))
  c(list(target_power = beta, alpha = alpha, mde = unname(r$mde)), list(...))
}
design <- function(tau, v, h, ratio, beta, alpha, start) {
  r <- quiet(rdsampsi(tau = tau, beta = beta, alpha = alpha, samph = h,
                      variance = 0.35 * v / c(1, ratio), bias = c(0, 0),
                      nsamples = c(1000, 300, 1000, 300), init.cond = start))
  list(tau = tau, var_left = v[1], var_right = v[2], h_left = h[1], h_right = h[2],
       ratio = ratio, target_power = beta, alpha = alpha, n = unname(r$sampsi.tot))
}
out <- list(
  mde = list(
    mde(0.8, 0.05, 4), mde(0.9, 0.05, 5), mde(0.3, 0.05, 2), mde(0.3, 0.2, 1),
    mde(0.1, 0.05, 1), mde(0.8, 0.05, 4, p = 2), mde(0.6, 0.1, 3, kernel = "uniform")
  ),
  design = list(
    design(0.15, c(1, 1), c(0.5, 0.5), 1, 0.8, 0.05, 400),
    design(0.25, c(2, 0.5), c(0.3, 0.8), 1.4, 0.9, 0.05, 400),
    design(0.25, c(2, 0.5), c(0.3, 0.8), 0.7, 0.9, 0.05, 400),
    design(-0.1, c(0.3, 3), c(1.2, 0.4), 2, 0.7, 0.01, 2000),
    design(0.2, c(1, 1), c(0.5, 0.5), 1, 0.3, 0.2, 20)
  ),
  meta = list(R = R.version.string, rdpower = as.character(packageVersion("rdpower")),
              rdrobust = as.character(packageVersion("rdrobust")))
)
write_json(out, file.path(fx, "opt27_rd_power_R.json"), digits = I(17), auto_unbox = TRUE)
