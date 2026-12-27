#!/usr/bin/env Rscript
# Reference for tests/reference_parity/test_opt27_synth_R_parity.py.
#
# * MCPanel::mcnnm_fit (the method authors' package) with unit effects only and
#   time effects only on an unbalanced panel, and with covariates partialled out
#   first by lm() on the untreated cells (composed: lm + mcnnm_fit).
# * fect(method = "ife", r = k): two-way effects and k factors, the problem
#   sp.mc_panel(max_rank = k, lambda_reg = 0) states.
# * scpi(rho.max = ...). scpi 4.0.1 needs CVXR > 1.9; put it in a private
#   library named in R_LIBS.
#
#   python tests/reference_parity/_fixtures/_generate_opt27_synth_data.py
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_synth.R
suppressPackageStartupMessages({library(MCPanel); library(fect); library(scpi); library(jsonlite)})
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
d <- read.csv(file.path(here, "opt27_synth_panel.csv"))
units <- sort(unique(d$unit)); times <- sort(unique(d$time))
N <- length(units); TT <- length(times)
cell <- cbind(match(d$unit, units), match(d$time, times))
wide <- function(v) { m <- matrix(NA_real_, N, TT); m[cell] <- v; m }
D <- wide(d$d); D[is.na(D)] <- 0

mc <- function(y, theta, u, v) {
  Y <- wide(y); mask <- (!is.na(Y) & D == 0) * 1; Y0 <- ifelse(is.na(Y), 0, Y)
  # rel_tol = 0: exactly niter sweeps, far past MCPanel's default stopping rule
  f <- mcnnm_fit(Y0, mask, lambda_L = 2 * theta / sum(mask), to_estimate_u = u,
                 to_estimate_v = v, niter = 5000L, rel_tol = 0)
  Fhat <- f$L + outer(f$u, rep(1, TT)) + outer(rep(1, N), f$v)
  list(att = mean((Y - Fhat)[D == 1]), fit = Fhat)
}
fe <- c(twoway = "+ factor(unit) + factor(time)", unit = "+ factor(unit)",
        time = "+ factor(time)", none = "")
uv <- list(twoway = c(1, 1), unit = c(1, 0), time = c(0, 1), none = c(0, 0))
out <- list(theta = 4, mc = list(), mc_cov = list(), ife = list(), scpi = list())
for (k in names(uv)) {
  out$mc[[k]] <- mc(d$y, out$theta, uv[[k]][1], uv[[k]][2])
  b <- coef(lm(as.formula(paste("y ~ x1 + x2", fe[[k]])), data = d[d$d == 0, ],
               tol = 1e-14))[c("x1", "x2")]
  # centred at the mean of the untreated cells: the level only matters without
  # fixed effects, where the penalty is on the whole matrix
  x <- scale(as.matrix(d[, c("x1", "x2")]),
             center = colMeans(d[d$d == 0, c("x1", "x2")]), scale = FALSE)
  adj <- d$y - x %*% b
  out$mc_cov[[k]] <- c(list(beta = unname(b)),
                       mc(as.vector(adj), out$theta, uv[[k]][1], uv[[k]][2])["att"])
}
panel <- read.csv(file.path(here, "did_synth_mc_panel.csv"))
for (r in c(1, 2, 3)) {
  f <- fect(y ~ d, data = panel, index = c("unit", "time"), method = "ife", r = r,
            force = "two-way", CV = FALSE, se = FALSE, tol = 1e-13,
            max.iteration = 200000L, min.T0 = 4, parallel = FALSE)
  out$ife[[paste0("r", r)]] <- list(att = f$att.avg, n = length(f$id))
}
long <- read.csv(file.path(here, "scpi_cleanroom_long.csv"))
tm <- sort(unique(long$time))
prep <- scdata(df = long, id.var = "unit", time.var = "time", outcome.var = "y",
               period.pre = tm[tm < 18], period.post = tm[tm >= 18], unit.tr = "tr",
               unit.co = sort(setdiff(unique(long$unit), "tr")), verbose = FALSE)
for (rho in c("type-1", "type-2")) for (cap in c(0.02, 0.3, 1)) {
  f <- scpi(prep, w.constr = list(name = "simplex"), sims = 10, rho = rho, rho.max = cap,
            u.sigma = "HC4", e.method = "all", cores = 1, verbose = FALSE)
  ir <- f$inference.results
  out$scpi[[length(out$scpi) + 1]] <- list(
    rho = rho, rho_max = cap, value = unname(as.numeric(ir$rho)),
    Sigma_diag = unname(diag(as.matrix(ir$Sigma))), e_mean = unname(as.numeric(ir$e.mean)))
}
out$versions <- lapply(c(MCPanel = "MCPanel", fect = "fect", scpi = "scpi", CVXR = "CVXR"),
                       function(p) as.character(packageVersion(p)))
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, matrix = "rowmajor", na = "null"),
           file.path(here, "opt27_synth_R.json"))
cat("att", sapply(out$mc, `[[`, "att"), "\ncov", sapply(out$mc_cov, `[[`, "att"),
    "\nife", sapply(out$ife, `[[`, "att"), "\nn", sapply(out$ife, `[[`, "n"),
    "\nrho", sapply(out$scpi, `[[`, "value"), "\n")
