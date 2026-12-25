# nnmatch / bwregul / bwcheck of nprobust's selectors, loess.control(cell,
# iterations), multimode's critical bandwidth on an interval, bw.SJ and np's
# tests with categorical variables (2026-12-25).
# Data: np_semi_data.csv, lprobust_selectors_data.csv. Run: Rscript <this file>
.libPaths(c(.libPaths(), path.expand("~/.cache/statspai-refs/Rlib")))
suppressMessages({library(np); library(nprobust); library(multimode); library(jsonlite)})
options(np.messages = FALSE)
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(f))
d <- read.csv(file.path(here, "np_semi_data.csv"))
s <- read.csv(file.path(here, "lprobust_selectors_data.csv")); s <- s[s$design == "smooth", ]
out <- list(versions = sapply(c("np", "nprobust", "multimode"), function(p) as.character(packageVersion(p))))
for (sel in c("mse-dpi", "ce-rot", "imse-dpi")) for (nn in c(1, 5)) for (g in c(0, .5)) for (bc in c(1, 40)) {
  b <- lpbwselect(s$y, s$x, eval = .4, p = 1, kernel = "epa", bwselect = sel, nnmatch = nn,
                  bwregul = g, bwcheck = bc, imsegrid = 12)$bws
  out$selectors[[length(out$selectors) + 1]] <- list(rule = sel, nn = nn, regul = g, check = bc, h = b[1, 2], b = b[1, 3])
}
at <- seq(min(d$z), max(d$z), length.out = 15)
for (cl in c(.1, .2, .5)) for (it in c(2, 6)) {
  m <- loess(y ~ z, d, span = .5, family = "symmetric",
             control = loess.control(cell = cl, iterations = it, statistics = "exact"))
  out$loess[[length(out$loess) + 1]] <- list(cell = cl, iterations = it, fit = predict(m, at))
}
out$at <- at
for (b in list(c(-Inf, Inf), c(-1.5, 1.5), c(-1, 2))) for (k in 1:2)
  out$critical[[length(out$critical) + 1]] <- list(low = max(b[1], -99), high = min(b[2], 99), modes = k,
    h = bw.crit(d$a, mod0 = k, lowsup = b[1], uppsup = b[2], tol = 1e-12, n = 2^15))
# bw.SJ bins the differences into nb classes and stops at tol
out$sj <- list(a = bw.SJ(d$a, method = "ste", nb = 1e7, tol = 1e-14),
               pooled = bw.SJ(c(d$a, d$b), method = "ste", nb = 1e7, tol = 1e-14))
d$u <- factor(d$g %% 3); d$o <- ordered(d$t); Z <- d[, c("z", "u", "o")]
bw <- function(D) npudensbw(D, bws = c(.6, .3, .4), bandwidth.compute = FALSE, ukertype = "liracine", okertype = "liracine")
r <- npdeneqtest(Z[1:40, ], Z[41:80, ], bw.x = bw(Z[1:40, ]), bw.y = bw(Z[41:80, ]), boot.num = 9)
out$deneq_mixed <- c(r$Tn, r$In)
b <- npregbw(xdat = Z, ydat = d$y, bws = c(.6, .3, .4), regtype = "lc", bandwidth.compute = FALSE,
             ukertype = "liracine", okertype = "liracine")
out$sig_mixed <- sapply(1:3, function(j) npsigtest(b, boot.num = 9, index = j, pivot = FALSE)$In)
out$reg_mixed <- as.numeric(fitted(npreg(b)))
write(toJSON(out, digits = 17, auto_unbox = TRUE), file.path(here, "option_values_smooth_R.json"))
