# Options that no comparison had used: marginal effects, small-sample
# corrections of fixest, HonestDiD directions, balance tables, stable
# balancing weights, sensitivity bounds (2026-12-25).
# Data: option_gaps_ldv.csv. Run: Rscript _generate_option_gaps_effects_R.R
suppressMessages({
  library(marginaleffects); library(fixest); library(HonestDiD)
  library(cobalt); library(WeightIt); library(jsonlite)
  library(sensitivitymv)
})
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(f))
d <- read.csv(file.path(here, "option_gaps_ldv.csv"))
d$fcat <- factor(d$cat)
num <- function(v) unname(as.numeric(v))
out <- list()

# ------------------------------------------------------------ marginal effects
ct <- glm.control(epsilon = 1e-14, maxit = 100)
m <- list(
  logit = glm(bin ~ x1 * x2 + z + ivb + fcat, data = d, family = binomial, control = ct),
  poisson = glm(cntp ~ x1 * x2 + z + ivb + fcat, data = d, family = poisson, control = ct),
  ols = lm(yc ~ x1 * x2 + z + ivb + fcat, data = d))
keep <- function(r) {
  o <- r[order(as.character(r$contrast), method = "radix"), ]
  list(label = as.character(o$contrast), est = num(o$estimate), se = num(o$std.error))
}
nv <- list(iqr = "iqr", sd = "sd", `2sd` = "2sd", minmax = "minmax")
fv <- c("reference", "sequential", "pairwise", "revpairwise", "revsequential", "revreference")
for (k in names(m)) {
  for (v in names(nv)) out$cmp[[paste(k, v, sep = "_")]] <- keep(avg_comparisons(m[[k]], variables = list(x1 = nv[[v]])))
  for (v in fv) out$cmp[[paste(k, v, sep = "_")]] <- keep(avg_comparisons(m[[k]], variables = list(fcat = v)))
  for (s in c("dydx", "eyex", "eydx", "dyex")) {
    out$avg_slope[[paste(k, s, sep = "_")]] <- keep(avg_slopes(m[[k]], variables = "x1", slope = s, numderiv = "richardson"))
    r <- comparisons(m[[k]], variables = "x1", comparison = paste0(s, "avg"), by = "ivb", numderiv = "richardson")
    r <- r[order(r$ivb), ]
    out$slope_by[[paste(k, s, sep = "_")]] <- list(est = num(r$estimate), se = num(r$std.error))
  }
}
# fcat = 2 predicts bin perfectly, so m$logit has no finite coefficient for it;
# what follows needs finite linear predictors
g <- glm(bin ~ x1 * x2 + z + ivb, data = d, family = binomial, control = ct)
for (cc in c("difference", "ratio", "lnratio", "lift", "lnor", "expdydx")) {
  r <- comparisons(g, variables = "x1", comparison = cc, newdata = d[1:25, ], numderiv = "richardson")
  out$row[[cc]] <- list(est = num(r$estimate), se = num(r$std.error))
}
for (cc in c("differenceavg", "ratioavg", "lnratioavg", "liftavg", "lnoravg")) {
  r <- avg_comparisons(g, variables = "x1", comparison = cc, numderiv = "richardson")
  out$of_avg[[cc]] <- c(num(r$estimate), num(r$std.error))
}
# marginaleffects 0.32.0 averages this one over a change of one unit but divides
# by the step of a derivative (527 here); the mean of its own unit-level values
# is the average
r <- comparisons(g, variables = "x1", comparison = "expdydx", numderiv = "richardson",
                 hypothesis = function(x) data.frame(term = "avg", estimate = mean(x$estimate)))
out$of_avg$expdydxavg <- c(num(r$estimate), num(r$std.error))
for (cc in c("difference", "ratio")) {
  r <- avg_comparisons(g, variables = "x1", comparison = cc, wts = "pw", numderiv = "richardson")
  out$wts[[cc]] <- c(num(r$estimate), num(r$std.error))
}
r <- avg_slopes(g, variables = "x1", wts = "pw", numderiv = "richardson"); out$wts$slope <- c(num(r$estimate), num(r$std.error))
r <- avg_predictions(g, wts = "pw", numderiv = "richardson"); out$wts$pred <- c(num(r$estimate), num(r$std.error))
r <- avg_comparisons(g, variables = "x1", type = "link"); out$link$cmp <- c(num(r$estimate), num(r$std.error))
r <- avg_slopes(g, variables = "x1", type = "link", numderiv = "richardson"); out$link$slope <- c(num(r$estimate), num(r$std.error))
r <- avg_predictions(g, by = "ivb", type = "link"); r <- r[order(r$ivb), ]
out$link$pred <- c(num(r$estimate), num(r$std.error))
r <- avg_predictions(g, variables = list(x1 = c(-1, 0, 2)), numderiv = "richardson"); r <- r[order(r$x1), ]
out$pred_variables <- c(num(r$estimate), num(r$std.error))
r <- avg_comparisons(g, variables = c("x1", "ivb"), cross = TRUE, numderiv = "richardson")
out$cross <- c(num(r$estimate), num(r$std.error))
for (fn in c("mean", "median", "min", "max", "range", "fivenum", "threenum", "unique")) {
  h <- list(mean = mean, median = median, min = min, max = max, range = range, fivenum = "fivenum", threenum = "threenum", unique = unique)[[fn]]
  sub <- d[1:12, ]
  r <- tryCatch(datagrid(newdata = sub[, c("x1", "z")], FUN_numeric = if (is.character(h)) match.fun(h) else h), error = function(e) NULL)
  if (!is.null(r)) out$grid[[fn]] <- list(x1 = sort(unique(num(r$x1))), n = nrow(r))
}

# ------------------------------------------------------------ fixest corrections
fit <- feols(yc ~ x1 + x2 + z | g + fcat, d, fixef.rm = "singleton")
i <- 0
for (kk in c("none", "nonnested", "full")) for (ka in c(TRUE, FALSE)) for (ga in c(TRUE, FALSE)) for (gd in c("conventional", "min")) {
  s <- ssc(K.fixef = kk, K.adj = ka, G.adj = ga, G.df = gd)
  key <- paste(kk, ka, ga, gd, sep = "_")
  out$ssc[[key]] <- list(cl = num(se(fit, cluster = ~g, ssc = s)), iid = num(se(fit, vcov = "iid", ssc = s)),
    hc = num(se(fit, vcov = "hetero", ssc = s)), tw = num(se(fit, cluster = ~ g + fcat, ssc = s)))
}
pf <- fepois(cntp ~ x1 + x2 + z | g + fcat, d, glm.tol = 1e-11, fixef.tol = 1e-9)
for (kk in c("none", "nonnested", "full")) out$ssc_pois[[kk]] <- num(se(pf, cluster = ~g, ssc = ssc(K.fixef = kk)))

# ------------------------------------------------------------ HonestDiD
# FLCI, C-F and C-LF rest on an approximate program or on simulated critical
# values in R and are compared in test_honest_did_converged_R_parity.py and
# test_honest_restrictions_R_parity.py. The conditional test has no such step.
b <- c(0.02, -0.03, 0.05, 0.30, 0.42, 0.36); L <- outer(1:6, 1:6, function(i, j) 0.4^abs(i - j)); V <- 0.01 * L
write_json(list(b = b, V = V), file.path(here, "option_gaps_effects_moments.json"), digits = NA, matrix = "rowmajor")
Mv <- c(0, 0.05); Mb <- c(0.5, 1)
hd <- function(r) lapply(split(as.data.frame(r), seq_len(nrow(r))), function(z) num(c(z$lb, z$ub)))
for (meth in "Conditional") for (dr in c("none", "positive", "negative", "increasing", "decreasing")) {
  a <- list(betahat = b, sigma = V, numPrePeriods = 3, numPostPeriods = 3, Mvec = Mv, method = meth, l_vec = basisVector(1, 3))
  if (dr %in% c("positive", "negative")) a$biasDirection <- dr
  if (dr %in% c("increasing", "decreasing")) a$monotonicityDirection <- dr
  out$honest_sd[[paste(meth, dr, sep = "_")]] <- unname(hd(do.call(createSensitivityResults, a)))
}
for (meth in "Conditional") for (bd in c("deviation from parallel trends", "deviation from linear trend")) for (dr in c("none", "positive", "increasing")) {
  a <- list(betahat = b, sigma = V, numPrePeriods = 3, numPostPeriods = 3, Mbarvec = Mb, method = meth, bound = bd, l_vec = matrix(rep(1 / 3, 3)))
  if (dr == "positive") a$biasDirection <- dr
  if (dr == "increasing") a$monotonicityDirection <- dr
  out$honest_rm[[paste(meth, if (grepl("linear", bd)) "SDRM" else "RM", dr, sep = "_")]] <- unname(hd(do.call(createSensitivityResults_relativeMagnitudes, a)))
}

# ------------------------------------------------------------ balance, weights
cv <- d[, c("x1", "x2", "z", "ivb")]
for (e in c("ATO", "ATM", "ATC", "ATT", "ATE")) {
  w <- weightit(bin ~ x1 + x2 + z + ivb, d, method = "glm", estimand = e, epsilon = 1e-14)
  out$weightit[[e]] <- num(w$weights)
  b <- bal.tab(w, un = TRUE, binary = "std")$Balance[2:5, ]
  out$bal[[e]] <- list(adj = num(b$Diff.Adj), un = num(b$Diff.Un))
  b <- bal.tab(w, un = TRUE, binary = "std", s.d.denom = "weighted")$Balance[2:5, ]
  out$bal_weighted[[e]] <- list(adj = num(b$Diff.Adj), un = num(b$Diff.Un))
}

# ------------------------------------------------------------ sensitivity bounds
set.seed(7); pr <- data.frame(t = round(rnorm(40, 0.45, 1), 4), c = round(rnorm(40), 4))
write.csv(pr, file.path(here, "option_gaps_effects_pairs.csv"), row.names = FALSE)
for (G in c(1, 1.5, 2)) {
  out$sens[[as.character(G)]] <- list(
    sign = pbinom(sum(pr$t > pr$c) - 1, 40, G / (1 + G), lower.tail = FALSE),
    huber = senmv(as.matrix(pr), gamma = G)$pval,
    t = senmv(as.matrix(pr), gamma = G, trim = Inf)$pval)
}
write_json(out, file.path(here, "option_gaps_effects_R.json"), auto_unbox = TRUE, digits = NA, pretty = FALSE)
