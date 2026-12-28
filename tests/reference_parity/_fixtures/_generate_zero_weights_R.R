# Reference numbers for tests/reference_parity/test_zero_weights_parity.py.
# Run from the repository root. Every file has rows of weight zero; each program
# gets the whole file and decides itself what to do with them.
suppressMessages({library(fixest); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures/zero_weights_"
d <- read.csv(paste0(fx, "rows.csv")); p <- read.csv(paste0(fx, "panel.csv"))
fit <- function(m, ...) list(coef = as.list(coef(m)), se = as.list(se(m, ...)), n = nobs(m),
                             df = degrees_freedom(m, "t"))
out <- list(version = list(R = as.character(getRversion()),
                           fixest = as.character(packageVersion("fixest"))))
out$feols_iid <- fit(feols(y ~ x + x1 | g, d, weights = ~w, vcov = "iid", notes = FALSE))
out$feols_cluster <- fit(feols(y ~ x + x1 | g, d, weights = ~w, cluster = ~s, notes = FALSE))
out$fepois <- fit(fepois(count ~ x + x1 | g, d, weights = ~w, vcov = "iid", notes = FALSE,
                         glm.tol = 1e-10, fixef.tol = 1e-9))
a <- anova(lm(y ~ x + factor(s), d, weights = w))
out$anova <- list(ss = a[["Sum Sq"]], df = a[["Df"]], F = a[["F value"]][1:2], p = a[["Pr(>F)"]][1:2])
p$cohort <- ifelse(p$first == 0, 1000, p$first)
p$rel <- ifelse(p$first == 0, -1000, pmax(-2, pmin(2, p$t - p$first)))
s <- feols(y ~ sunab(cohort, t) | id + t, p, weights = ~w, cluster = ~id, notes = FALSE)
out$sunab <- fit(s)
out$event <- fit(feols(y ~ i(rel, ref = c(-1, -1000)) | id + t, p, weights = ~w,
                       cluster = ~id, notes = FALSE))
out$twfe <- fit(feols(y ~ d | id + t, p, weights = ~w, cluster = ~id, notes = FALSE))
suppressMessages(library(survey))
des <- svydesign(~1, weights = ~w, data = d)
r <- rake(des, list(~d, ~s), list(data.frame(d = 0:1, Freq = c(45, 55)),
                                  data.frame(s = 0:2, Freq = c(30, 30, 40))),
          control = list(maxit = 200, epsilon = 1e-12))
out$rake <- weights(r) / sum(weights(r))
g <- calibrate(des, ~ x + x1 - 1, c(x = 5, x1 = 3), calfun = "linear")
out$calibrate <- unname(weights(g))
out$version$survey <- as.character(packageVersion("survey"))
# ---- programs that count the row (they are given the same files) -----------
suppressMessages({library(interflex); library(didFF); library(DasGuptR)
                  library(tmle); library(ltmle); library(MASS)})
# cut points and evaluation grid come from all rows
flex <- function(..., vcov = "robust") suppressMessages(interflex(
  data = d, Y = "y", D = "d", X = "x", weights = "w", vartype = "delta",
  vcov.type = vcov, figure = FALSE, parallel = FALSE, ...))
for (v in c("homoscedastic", "robust")) {
  o <- flex(estimator = "binning", nbins = 3, vcov = v); b <- o$est.bin[[1]]
  out[[paste0("interflex_binning_", v)]] <- list(
    x = unname(b[, 1]), me = unname(b[, 2]), se = unname(b[, 3]),
    p_wald = as.numeric(o$tests$p.wald))  # p.lr is NaN in R
}
# sandwich's error with a weight of zero, on its own
m <- lm(y ~ x * d, d, weights = w)
out$linear_hc1 <- list(
  fixest = unname(se(feols(y ~ x * d, d, weights = ~w, vcov = "hetero", notes = FALSE)))[3:4],
  sandwich = unname(sqrt(diag(sandwich::vcovHC(m, "HC1"))))[3:4])
k <- flex(estimator = "kernel", bw = 1)$est.kernel[[1]]
out$interflex_kernel <- list(x = unname(k[, 1]), me = unname(k[, 2]))
# the bins cover the outcomes of all units; one unit of weight zero is the
# highest and one the lowest
lowest <- min(p$id[p$bad == 1])
p$y2 <- p$y + ifelse(p$bad == 1, ifelse(p$id == lowest, -4, 4), 0)
ff <- function(f) suppressMessages(suppressWarnings(f(
  data = p, yname = "y2", tname = "t", idname = "id", gname = "first",
  weightsname = "w", nbins = 5, control_group = "nevertreated", cores = 1)))$table
out$didff <- list(density = ff(didFF::didFF)$implied_density)
r <- ff(didFF::distDD)
out$distdd <- list(estimate = r$test.estimates, se = r$test.se)
# a cell without population keeps its rate
cells <- data.frame(pop = rep(0:1, each = 4), cell = rep(1:4, 2),
                    rate = c(.1, .25, .4, .7, .15, .2, .55, .6),
                    size = c(100, 200, 0, 50, 120, 90, 60, 40))
r <- suppressMessages(dgnpop(cells, pop = "pop", factors = c("size", "rate"),
                             id_vars = "cell", ratefunction = "sum(size*rate)/sum(size)"))
effect <- function(f) r$rate[r$factor == f & r$pop == 0] - r$rate[r$factor == f & r$pop == 1]
out$kitagawa <- list(size = effect("size"), rate = effect("rate"))
# sd(IC) / sqrt(n) with the row in n
d$yb <- as.integer(d$y > 1); d$d2 <- as.integer(d$z > 0)
for (y in c("yb", "y")) {
  e <- tmle(d[[y]], d$d, d[, c("x", "x1")], Q = cbind(plogis(.3 * d$x), plogis(.3 * d$x + .5)),
            g1W = plogis(.4 * d$x), family = if (y == "yb") "binomial" else "gaussian",
            gbound = c(.01, .99), alpha = .9995, obsWeights = d$w)$estimates$ATE
  out[[paste0("tmle_", y)]] <- list(psi = e$psi, se = sqrt(e$var.psi))
  z <- d[, c("x", "d", "x1", "d2", y)]
  nodes <- list(data = z, Anodes = c("d", "d2"), Lnodes = "x1", Ynodes = y,
                observation.weights = d$w, variance.method = "ic",
                gbounds = c(.01, 1), SL.library = "glm")
  e <- summary(suppressMessages(do.call(ltmle, c(nodes, list(
    abar = list(c(1, 1), c(0, 0)))))))$effect.measures
  out[[paste0("ltmle_", y)]] <- list(psi1 = e$treatment$estimate, psi0 = e$control$estimate,
                                     ate = e$ATE$estimate, se = e$ATE$std.dev)
}
regimes <- array(0, c(nrow(d), 2, 4))
regimes[, 1, 2] <- 1; regimes[, 2, 3] <- 1; regimes[, , 4] <- 1
z <- d[, c("x", "d", "x1", "d2", "yb")]
for (h in c("null", "empirical")) {
  a <- list(data = z, Anodes = c("d", "d2"), Lnodes = "x1", Ynodes = "yb", regimes = regimes,
            summary.measures = array(c(0, 1, 1, 2), c(4, 1, 1), dimnames = list(NULL, "cumA", NULL)),
            working.msm = "Y ~ cumA", final.Ynodes = "yb", observation.weights = d$w,
            variance.method = "ic", gbounds = c(.01, 1), SL.library = "glm")
  a["msm.weights"] <- if (h == "null") list(NULL) else "empirical"
  r <- summary(suppressMessages(suppressWarnings(do.call(ltmleMSM, a))))$cmat
  out[[paste0("ltmle_msm_", h)]] <- list(coef = unname(r[, 1]), se = unname(r[, 2]))
}
# sp.noisy_covariates has no package; the steps of the paper, as in
# _generate_opt27_noisy.R (ATE, regression and balancing weighted, rank 2)
Z <- as.matrix(d[, c("x", "x1", "e", "z")]); a <- d$d; w <- d$w / mean(d$w)
fold <- (seq_len(nrow(d)) - 1) %% 3; psi <- numeric(nrow(d))
dict <- function(a, X) cbind(a * X, (1 - a) * X)
for (f in 0:2) {
  te <- fold == f; tr <- !te; s <- svd(Z[tr, ])
  C <- cbind(1, s$u[, 1:2] %*% diag(s$d[1:2]) %*% t(s$v[, 1:2])); H <- cbind(1, Z[te, ])
  P <- ginv(dict(a[tr], C) * sqrt(w[tr]), tol = 1e-9)
  gain <- function(X) dict(rep(1, nrow(X)), X) - dict(rep(0, nrow(X)), X)
  eta <- P %*% t(P) %*% colSums(w[tr] * gain(C)); g <- P %*% (sqrt(w[tr]) * d$y[tr])
  B <- dict(a[te], H)
  psi[te] <- w[te] * (gain(H) %*% g + (B %*% eta) * (d$y[te] - B %*% g))
}
out$noisy <- list(estimate = mean(psi), se = sqrt(mean((psi - mean(psi))^2) / nrow(d)))
for (k in c("interflex", "didFF", "DasGuptR", "tmle", "ltmle"))
  out$version[[k]] <- as.character(packageVersion(k))
write_json(out, paste0(fx, "R.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
