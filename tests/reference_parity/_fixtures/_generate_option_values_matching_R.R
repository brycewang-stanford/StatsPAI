# Reference numbers for
# tests/reference_parity/test_option_values_matching_R_parity.py.
# sbw 1.2, optweight and optmatch as black boxes. Run from the repository root.
suppressMessages({library(sbw); library(optweight); library(optmatch)
  library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fx, "option_values_matching.csv"))
V <- c("x1", "x2", "x3")
num <- function(x) unname(as.numeric(x))
out <- list(versions = lapply(
  c(sbw = "sbw", optweight = "optweight", optmatch = "optmatch"),
  function(p) as.character(packageVersion(p))))

# quadratic objective, the three target populations and both scales
one <- function(est, std, tol) {
  f <- sbw(dat = d[c("t", V)], ind = "t", out = NULL,
           bal = list(bal_cov = V, bal_alg = FALSE, bal_tol = tol, bal_std = std),
           par = list(par_est = est), sol = list(sol_nam = "quadprog"))
  w <- f$dat_weights$sbw_weights
  num(sum(w * d$y * d$t) / sum(w * d$t) -
      sum(w * d$y * (1 - d$t)) / sum(w * (1 - d$t)))
}
cells <- list()
# (for the ATE sbw's "group" scale gives each arm its own tolerance, which
# sp.sbw refuses)
for (e in c("att", "atc", "ate")) for (s in c("target", "group")[1:(1 + (e != "ate"))])
  for (tol in c(0.02, 0.1))
    cells[[paste(e, s, tol, sep = "_")]] <- suppressMessages(one(e, s, tol))
out$sbw <- cells

# entropy objective: optweight with norm = "entropy", one arm at a time
# against the target means (all units for the ATE)
tl <- 0.05 * sapply(d[V], sd)
arm <- function(k, target) {
  s <- d$t == k
  w <- optweight.svy.fit(as.matrix(d[s, V]), targets = target, tols = tl,
    norm = "entropy", std.binary = FALSE, std.cont = FALSE, min.w = 0,
    solver = "clarabel", tol_gap_abs = 1e-13, tol_gap_rel = 1e-13,
    tol_feas = 1e-13)$w
  weighted.mean(d$y[s], w)
}
m <- function(k) colMeans(d[d$t %in% k, V])
out$entropy <- list(
  ATT = num(mean(d$y[d$t == 1]) - arm(0, m(1))),
  ATC = num(arm(1, m(0)) - mean(d$y[d$t == 0])),
  ATE = num(arm(1, m(0:1)) - arm(0, m(0:1))))

# optimal pairs on the Euclidean distance
D <- as.matrix(dist(d[V]))[d$t == 1, d$t == 0]
rownames(D) <- which(d$t == 1); colnames(D) <- which(d$t == 0)
p <- pairmatch(D, controls = 1, tol = 1e-9, data = setNames(d$t, seq_len(nrow(d))))
s <- split(seq_len(nrow(d)), p)
pr <- t(sapply(s, function(i) c(i[d$t[i] == 1], i[d$t[i] == 0])))
out$pairs <- list(total = sum(D[cbind(as.character(pr[, 1]), as.character(pr[, 2]))]),
                  att = mean(d$y[pr[, 1]] - d$y[pr[, 2]]))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
           file.path(fx, "option_values_matching_R.json"))
