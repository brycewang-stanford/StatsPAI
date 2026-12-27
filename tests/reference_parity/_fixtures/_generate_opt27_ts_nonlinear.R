# Options of the threshold and smooth-transition models that no comparison had
# used (2026-12-27): an outside threshold variable with ties, thresholds given as
# a grid, starting values. Packages are run as black boxes.
# Data: opt27_ts_data.csv. Run: Rscript <this file>
.libPaths(c("~/.cache/statspai-refs/Rlib", "~/.statspai-rlib-pc-ts2",
            "~/.statspai-rlib-pc-ts3", .libPaths()))
suppressPackageStartupMessages({ library(jsonlite); library(tsDyn) })
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
setwd(dirname(normalizePath(f)))
quiet <- function(e) { sink(nullfile()); on.exit(sink()); suppressWarnings(suppressMessages(force(e))) }
D <- read.csv("opt27_ts_data.csv"); n <- nrow(D)
out <- list(versions = list(R = R.version.string, tsDyn = as.character(packageVersion("tsDyn"))))

# ---- setar(thVar =): with embedding dimension 2 the threshold series is used at
# lag 2; moved one period ahead it is used at lag 1.
ahead <- function(x, k) c(x[(1 + k):n], rep(x[n], k))
se <- function(y, z, mL, mH, trim) {
  m <- quiet(setar(y, m = 2, mL = mL, mH = mH, thVar = z, trim = trim))
  list(th = as.numeric(getTh(m)), b = unname(coef(m)[seq_len(mL + mH + 2)]), ssr = deviance(m)) }
out$setar <- list(d2 = se(D$y1, D$z, 2, 1, .1), d1 = se(D$y1, ahead(D$z, 1), 2, 1, .1),
                  d1_trim20 = se(D$y2, ahead(D$z, 1), 1, 2, .2),
                  # the first five periods missing
                  d1_w = se(D$w[6:n], ahead(D$z, 1)[6:n], 2, 1, .1))

# ---- star: nls of the two regimes with the transition on z at lag 1 -----------
L <- function(x, k) c(rep(NA, k), x[1:(n - k)])
S <- data.frame(y = D$st, l1 = L(D$st, 1), l2 = L(D$st, 2), z = L(D$z, 1))[3:n, ]
ctl <- nls.control(maxiter = 500, tol = 1e-7, minFactor = 1e-12)
# deriv() gives nls the exact gradient, without it the tolerance is out of reach
lf <- deriv(~ (a0 + a1 * l1 + a2 * l2) * (1 - 1 / (1 + exp(-g * (z - c)))) + (b0 + b1 * l1 + b2 * l2) / (1 + exp(-g * (z - c))),
            c("a0", "a1", "a2", "b0", "b1", "b2", "g", "c"), function(a0, a1, a2, b0, b1, b2, g, c, l1, l2, z) NULL)
ef <- deriv(~ (a0 + a1 * l1) * exp(-g * (z - c)^2) + (b0 + b1 * l1) * (1 - exp(-g * (z - c)^2)),
            c("a0", "a1", "b0", "b1", "g", "c"), function(a0, a1, b0, b1, g, c, l1, z) NULL)
lst <- nls(y ~ lf(a0, a1, a2, b0, b1, b2, g, c, l1, l2, z), S,
           start = list(a0 = .3, a1 = .8, a2 = 0, b0 = -.4, b1 = -.5, b2 = 0, g = 3, c = .1), control = ctl)
S1 <- data.frame(y = D$st, l1 = L(D$st, 1), z = L(D$z, 1))[2:n, ]
est <- nls(y ~ ef(a0, a1, b0, b1, g, c, l1, z), S1,
           start = list(a0 = .5, a1 = .8, b0 = -.4, b1 = -.4, g = 1, c = -1), control = ctl)
tab <- function(m) list(b = unname(coef(m)), se = unname(summary(m)$coefficients[, 2]),
                        ssr = deviance(m), ll = as.numeric(logLik(m)))
out$star <- list(lstar = tab(lst), estar = tab(est))

# ---- tvar(grid =): sum of squares of TVAR at each candidate value -------------
Y <- D[, c("y1", "y2")]; th <- ahead(D$z, 0)
grid <- c(-.45, -.2, 0, .15, .3, .6)
tv <- function(g, lag, inc) { m <- quiet(TVAR(Y, lag = lag, nthresh = 1, thDelay = 1, trim = .1, thVar = D$z,
    gamma = g, include = inc, plot = FALSE, trace = FALSE))
  list(ssr = sum(residuals(m)^2), Bdown = unname(coef(m)$Bdown), Bup = unname(coef(m)$Bup)) }
out$tvar <- list(grid = grid, const = lapply(grid, tv, lag = 1, inc = "const"),
                 lag2 = lapply(grid, tv, lag = 2, inc = "const"))

# ---- a VECM with a threshold among three columns ------------------------------
W <- data.frame(a = cumsum(D$y1) + D$y2, b = cumsum(D$y1))
hs <- function(...) quiet(TVECM.HStest(W, ngridTh = 2000, nboot = 0, ...))$stat
out$hs <- list(l1 = hs(lag = 1, trim = .1, fixed.beta = 1), l2 = hs(lag = 2, trim = .15, fixed.beta = 1))
set.seed(1); b <- quiet(TVECM.HStest(W, lag = 1, ngridTh = 100, trim = .1, fixed.beta = 1, nboot = 300, boot.type = "ResBoot"))
set.seed(1); b2 <- quiet(TVECM.HStest(W, lag = 1, ngridTh = 100, trim = .1, fixed.beta = 1, nboot = 300, boot.type = "FixedReg"))
out$hs_boot <- list(residual = b$PvalBoot, fixed = b2$PvalBoot)
one <- function(...) { m <- quiet(TVECM(W, beta = list(exact = 1), ngridTh = 2000, plot = FALSE, trace = FALSE, ...))
  list(ssr = deviance(m), th = as.numeric(getTh(m)), Bdown = unname(coef(m)$Bdown), Bup = unname(coef(m)$Bup)) }
out$tvecm <- one(lag = 2, nthresh = 1, trim = .1)
write(toJSON(out, digits = NA, auto_unbox = TRUE), "opt27_ts_nonlinear.json")
