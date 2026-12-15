# Reference posteriors for tests/reference_parity/test_bayes_choice_parity.py
#
# Reads the synthetic bayes_choice_*.csv files (made by
# _generate_bayes_choice_data.py) and writes bayes_choice_R.json: for every
# parameter the posterior mean, sd, 2.5 / 50 / 97.5 percentiles and effective
# sample size of one long chain.
#
# Requires: bayesm, MCMCpack, coda, jsonlite.
#   Rscript tests/reference_parity/_fixtures/_generate_bayes_choice.R [section ...]
# With section names only those are redone (about 30 minutes for all).
suppressMessages({library(bayesm); library(MCMCpack); library(coda); library(jsonlite)})
here = dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
file = file.path(here, "bayes_choice_R.json")
out = if (file.exists(file)) fromJSON(file, simplifyVector = FALSE) else list()
only = commandArgs(TRUE)
want = function(s) length(only) == 0 || s %in% only
read = function(nm) read.csv(file.path(here, paste0("bayes_choice_", nm, ".csv")))
num = function(m, names) {
  m = as.matrix(m); class(m) = "matrix"; attr(m, "mcpar") = NULL; colnames(m) = names
  q = apply(m, 2, quantile, c(.025, .5, .975))
  data.frame(name = names, mean = colMeans(m), sd = apply(m, 2, sd),
    ess = unname(effectiveSize(mcmc(m))), q025 = q[1, ], q50 = q[2, ], q975 = q[3, ],
    row.names = NULL)
}
quiet = function(expr) { sink(tempfile()); on.exit(sink()); suppressWarnings(expr) }
drop = function(m, b) m[-seq_len(b), , drop = FALSE]

d = read("panel"); n = max(d$case) + 1; J = 3; N = max(d$person) + 1
y = d$brand[d$choice == 1]
X4 = cbind(d$price, d$feat, 1 * (d$brand == 2), 1 * (d$brand == 3))

## ---- multinomial logit, rmnlIndepMetrop -----------------------------------
if (want("mnl")) { set.seed(101)
  o = quiet(rmnlIndepMetrop(Data = list(p = J, y = y, X = X4), Prior = list(A = 0.01 * diag(4)),
    Mcmc = list(R = 200000, keep = 5, nprint = 0)))
  out$mnl = num(drop(o$betadraw, 2000), c("price", "feat", "2:Intercept", "3:Intercept"))
}
## ---- multinomial probit with attributes, rmnpGibbs ------------------------
if (want("mnp")) { set.seed(102)
  D = NULL; i1 = which(d$brand == 1)
  D = matrix(0, 2 * n, 4); D[seq(1, 2 * n, 2), ] = X4[i1 + 1, ] - X4[i1, ]
  D[seq(2, 2 * n, 2), ] = X4[i1 + 2, ] - X4[i1, ]
  o = quiet(rmnpGibbs(Data = list(p = J, y = ifelse(y == 1, 3, y - 1), X = D),
    Prior = list(A = 0.01 * diag(4), nu = 5, V = 5 * diag(2)), Mcmc = list(R = 150000, keep = 5, nprint = 0)))
  b = drop(o$betadraw, 4000); S = drop(o$sigmadraw, 4000)
  out$mnp = num(cbind(b / sqrt(S[, 1]), S[, 4] / S[, 1], S[, 2] / S[, 1]),
    c("price", "feat", "2:Intercept", "3:Intercept", "var(3)", "cov(2,3)"))
}
## ---- hierarchical logit ----------------------------------------------------
lgt = lapply(0:(N - 1), function(i) { s = d$person == i
  list(y = d$brand[s & d$choice == 1], X = as.matrix(d[s, c("price", "feat")])) })
Z = matrix(d$z[!duplicated(d$person)], ncol = 1)
hb = function(o, b) {
  R = length(o$nmix$compdraw); keep = (b + 1):R
  m = t(sapply(keep, function(r) { cd = o$nmix$compdraw[[r]]; pr = o$nmix$probdraw[r, ]
    mu = 0; M2 = 0
    for (k in seq_along(cd)) { root = backsolve(cd[[k]]$rooti, diag(2))
      mu = mu + pr[k] * cd[[k]]$mu; M2 = M2 + pr[k] * (crossprod(root) + tcrossprod(cd[[k]]$mu)) }
    V = M2 - tcrossprod(mu); s = sqrt(diag(V)); c(mu, s, V[1, 2] / prod(s)) }))
  un = o$betadraw[c(1, 40), , keep]
  num(cbind(m, o$Deltadraw[keep, ], un[1, 1, ], un[1, 2, ], un[2, 1, ], un[2, 2, ]),
    c("mean_price", "mean_feat", "sd_price", "sd_feat", "corr(price,feat)", "price:z", "feat:z",
      "unit0:price", "unit0:feat", "unit39:price", "unit39:feat"))
}
if (want("hmnl")) { set.seed(103)
  o = quiet(rhierMnlRwMixture(Data = list(p = J, lgtdata = lgt, Z = Z), Prior = list(ncomp = 1),
    Mcmc = list(R = 120000, keep = 10, nprint = 0)))
  out$hmnl = hb(o, 1000)
}
if (want("hmnl2")) { set.seed(104)
  o = quiet(rhierMnlRwMixture(Data = list(p = J, lgtdata = lgt, Z = Z), Prior = list(ncomp = 2, a = c(5, 5), Amu = 1, nu = 10, V = 10 * diag(2)),
    Mcmc = list(R = 120000, keep = 10, nprint = 0)))
  out$hmnl2 = hb(o, 1000)
}
fix = list(alim = c(0.1, 0.10001), nulim = c(log(4), log(4) + 1e-5), vlim = c(1, 1.0001))
if (want("hmnldp")) { set.seed(105)
  o = quiet(rhierMnlDP(Data = list(p = J, lgtdata = lgt, Z = Z),
    Prior = list(Prioralpha = list(Istarmin = 2, Istarmax = 2.001, power = .8), lambda_hyper = fix),
    Mcmc = list(R = 120000, keep = 10, nprint = 0)))
  un = o$betadraw[c(1, 40), , ]
  out$hmnldp = num(cbind(o$Deltadraw, un[1, 1, ], un[1, 2, ], un[2, 1, ], un[2, 2, ], o$Istardraw)[-(1:1000), ],
    c("price:z", "feat:z", "unit0:price", "unit0:feat", "unit39:price", "unit39:feat", "n_clusters"))
  out$hmnldp_alpha = range(o$alphadraw)
}
## ---- mixtures of bivariate normals ----------------------------------------
x = as.matrix(read("mixture")); pts = rbind(c(-1, .5), c(1.5, 2), c(0, 1), c(3, 0))
dens = function(cd, pr) sapply(1:4, function(i) sum(sapply(seq_along(cd), function(k) {
  u = crossprod(cd[[k]]$rooti, pts[i, ] - cd[[k]]$mu)
  pr[k] * exp(-sum(u^2) / 2) * prod(diag(cd[[k]]$rooti)) / (2 * pi) })))
if (want("nmix")) { set.seed(106)
  o = quiet(rnmixGibbs(Data = list(y = x), Prior = list(ncomp = 3, a = rep(2, 3), nu = 5, V = 2 * diag(2)),
    Mcmc = list(R = 60000, keep = 5, nprint = 0))); R = length(o$nmix$compdraw); k = 1001:R
  out$nmix = num(t(sapply(k, function(r) dens(o$nmix$compdraw[[r]], o$nmix$probdraw[r, ]))), paste0("f", 1:4))
}
# rDPGibbs standardises the columns and returns the components on the original scale
if (want("dpfix")) { set.seed(107)
  o = quiet(rDPGibbs(Data = list(y = x), Prior = list(lambda_hyper = fix,
    Prioralpha = list(Istarmin = 3, Istarmax = 3.001, power = .8)), Mcmc = list(R = 60000, keep = 3, nprint = 0)))
  R = length(o$nmix$compdraw); k = 1001:R
  f = t(sapply(k, function(r) dens(o$nmix$compdraw[[r]], 1)))
  out$dpfix = num(cbind(f, o$Istardraw[k]), c(paste0("f", 1:4), "n_clusters")); out$dpfix_alpha = range(o$alphadraw)
}
## ---- IV with Dirichlet process errors --------------------------------------
if (want("ivdp")) { set.seed(108); v = read("iv")
  # rivDP stops when Prioralpha or SCALE = FALSE is given (objects 'Istarmin' and
  # 'scalex' not found), so the prior of the concentration is its default, on the
  # grid of alphadraw, and the base measure is in units of sd(x), sd(y)
  o = quiet(rivDP(Data = list(y = v$y, x = v$d, w = matrix(v$w), z = cbind(v$w, v$z1, v$z2)),
    Prior = list(lambda_hyper = list(alim = c(.01, .010001), nulim = c(log(4), log(4) + 1e-5), vlim = c(.5, .50001))),
    Mcmc = list(R = 120000, keep = 5, nprint = 0)))
  k = -(1:1000)
  out$ivdp = num(cbind(o$betadraw, o$gammadraw, o$deltadraw, o$Istardraw, o$alphadraw)[k, ],
    c("d", "w", "fs:w", "fs:z1", "fs:z2", "n_clusters", "alpha")); out$ivdp_alpha = sort(unique(as.vector(o$alphadraw)))
}
## ---- scale usage -----------------------------------------------------------
# rscaleUsage draws Lambda on a grid that contains singular matrices; once the
# chain is on one, Lambda and tau never move again (also on bayesm's own
# customerSat data). So: 40 short chains, the first 200 draws dropped, and only
# the chains that stayed away from singular matrices; the effective sample size
# comes from the spread of their means. e moves slowly (about 60 effective
# draws in all), so half of the chains start at 0 and half at 0.1.
if (want("scale")) { q = as.matrix(read("ratings")); kept = list(); at = NULL
  for (s in 1:40) { set.seed(900 + s)
    o = quiet(rscaleUsage(Data = list(k = 7, x = q), Mcmc = list(R = 600, nprint = 0, e = if (s %% 2) 0 else .1)))
    L = o$Lambdadraw
    if (min(L[, 1] * L[, 4] - L[, 2]^2) < 1e-8) next
    S = o$Sigmadraw; V = S[, c(1, 7, 13, 19, 25)]; at = c(at, s %% 2)
    kept[[length(kept) + 1]] = cbind(o$mudraw, V, S[, 2] / sqrt(V[, 1] * V[, 2]), S[, 20] / sqrt(V[, 4] * V[, 5]),
      L[, c(1, 2, 4)], o$edraw, o$taudraw[, 1:3], o$sigmadraw[, 1:3])[-(1:200), ]
  }
  nm = c(paste0("mean(q", 1:5, ")"), paste0("var(q", 1:5, ")"), "corr(q1,q2)", "corr(q4,q5)", "var(tau)",
    "cov(tau,ln_sigma)", "var(ln_sigma)", "e", paste0("tau", 1:3), paste0("sigma", 1:3))
  out$scale = num(do.call(rbind, kept), nm); M = sapply(kept, colMeans); rownames(M) = nm
  out$scale$ess = out$scale$sd^2 / (apply(M, 1, var) / ncol(M)); out$scale_chains = list(kept = length(kept), run = 40,
    e_from_0 = mean(M["e", at == 1]), e_from_0.1 = mean(M["e", at == 0]))
}
## ---- non-homothetic logit: the likelihood itself ---------------------------
if (want("nhlogit")) { set.seed(110); m = 40
  lnp = matrix(round(rnorm(m * 3), 4), ncol = 3); E = matrix(round(rnorm(m * 2), 4), ncol = 2)
  th = rbind(c(.2, -.4, .7, -1, 0, 1, .8, -.3, 1.7), c(0, .5, -1, .3, -2, .1, 2, 1, .6), c(1, 0, 0, -6, -5, 3, .1, .2, 4))
  ch = simnhlogit(th[1, ], lnp, E)$y
  out$nhlogit = list(lnprice = lnp, expend = E, choice = ch, theta = th,
    loglik = apply(th, 1, function(t) llnhlogit(t, ch, lnp, E)))
}
## ---- hierarchical linear model with own error variances --------------------
g = read("groups")
if (want("hlm")) { set.seed(111)
  reg = lapply(0:24, function(i) { s = g$g == i; list(y = g$y[s], X = cbind(1, g$x[s])) })
  ZZ = cbind(1, g$z[!duplicated(g$g)])
  o = quiet(rhierLinearModel(Data = list(regdata = reg, Z = ZZ), Mcmc = list(R = 100000, keep = 5, nprint = 0)))
  k = -(1:1000); V = o$Vbetadraw
  out$hlm = num(cbind(o$Deltadraw, V[, c(1, 4, 2)], o$taudraw[, 1:2], o$betadraw[1, 1, ], o$betadraw[1, 2, ])[k, ],
    c("Intercept", "z", "x", "x:z", "var(Intercept)", "var(x)", "cov(Intercept,x)", "s2_0", "s2_1",
      "b0:Intercept", "b0:x"))
}
## ---- mixed logit with observation-level errors -----------------------------
# (MCMChpoisson of the same package stops at its own check of the counts under
# R 4.2 and later; the Poisson model is compared with Stata instead.)
nm = c("Intercept", "x", "var(Intercept)", "cov(Intercept,x)", "cov2", "var(x)", "sigma2")
grab = function(o) { m = as.matrix(o); i = c(grep("^beta", colnames(m)), grep("^VCV", colnames(m)), which(colnames(m) == "sigma2"))
  num(m[, i], nm)[-5, ] }
if (want("logit")) out$logit = grab(quiet(MCMChlogit(fixed = yes ~ x, random = ~x, group = "g", data = g,
  burnin = 20000, mcmc = 400000, thin = 20, verbose = 0, seed = 113, mubeta = 0, Vbeta = 100, r = 4, R = 0.25 * diag(2),
  nu = 10, delta = 9, beta.start = 0, sigma2.start = 1, Vb.start = diag(2)))$mcmc)

out$versions = list(R = R.version.string, bayesm = as.character(packageVersion("bayesm")),
  MCMCpack = as.character(packageVersion("MCMCpack")), coda = as.character(packageVersion("coda")))
write_json(out, file, digits = 8, auto_unbox = TRUE, dataframe = "rows", matrix = "rowmajor")
