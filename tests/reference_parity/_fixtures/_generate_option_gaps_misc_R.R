# Options that no comparison had used: time series, penalised regression,
# epidemiology, networks, panel tests, frontiers, extremes (2026-12-25).
# Data: option_gaps_ldv.csv and what this script writes to
# option_gaps_misc_*.csv. Run: Rscript _generate_option_gaps_misc_R.R
suppressMessages({
  library(forecast); library(glmnet); library(leaps); library(survival)
  library(epitools); library(metafor); library(igraph); library(plm)
  library(Benchmarking); library(evd); library(ismev); library(MASS)
  library(mgcv); library(spdep); library(GWmodel)
  library(DescTools); library(jsonlite); library(vars)
  library(sp)
})
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(f))
d <- read.csv(file.path(here, "option_gaps_ldv.csv"))
quiet <- function(e) { r <- NULL; invisible(capture.output(r <- suppressMessages(suppressWarnings(e)))); r }
num <- function(v) unname(as.numeric(v))
out <- list()
set.seed(1225)

# ------------------------------------------------------------ exponential smoothing
n <- 96
s <- 100 * exp(0.006 * (1:n) + 0.1 * sin(2 * pi * (1:n) / 12)) * exp(cumsum(rnorm(n, 0, 0.004)) + rnorm(n, 0, 0.02))
s <- round(s, 6)
write.csv(data.frame(y = s), file.path(here, "option_gaps_misc_ts.csv"), row.names = FALSE)
y <- ts(s, frequency = 12)
ets_out <- function(m) list(method = m$method, loglik = m$loglik, aic = m$aic,
  aicc = m$aicc, bic = m$bic, mse = m$mse,
  par = as.list(m$par[intersect(c("alpha", "beta", "gamma", "phi"), names(m$par))]),
  init = num(m$initstate), fitted = num(m$fitted), fc = num(forecast(m, h = 6, level = 80)$mean))
for (ic in c("aic", "aicc", "bic")) out$ets[[paste0("ic_", ic)]] <- ets_out(ets(y, ic = ic))
out$ets$additive <- ets_out(ets(y, additive.only = TRUE))
for (b in c("usual", "admissible", "both")) {
  out$ets[[paste0("bounds_", b)]] <- ets_out(ets(y, model = "AAA", damped = FALSE, bounds = b))
}
out$ets$fixed <- ets_out(ets(y, model = "MAM", damped = TRUE, alpha = 0.3, beta = 0.05,
                             gamma = 0.1, phi = 0.9))
out$ets$AAdN <- ets_out(ets(y, model = "AAN", damped = TRUE))
out$ets$MMM <- ets_out(ets(y, model = "MMM", damped = FALSE, allow.multiplicative.trend = TRUE))
out$ets$unrestricted <- ets_out(ets(y, model = "ANM", restrict = FALSE))

# ------------------------------------------------------------ Diebold-Mariano, VAR order
e <- cbind(rnorm(80), rnorm(80, 0, 1.2)); e <- round(e, 8)
write.csv(data.frame(e1 = e[, 1], e2 = e[, 2]), file.path(here, "option_gaps_misc_dm.csv"), row.names = FALSE)
for (v in c("acf", "bartlett")) for (h in c(1, 3)) for (a in c("two.sided", "less", "greater")) {
  r <- dm.test(e[, 1], e[, 2], h = h, alternative = a, varestimator = v, power = 1)
  out$dm[[paste(v, h, a, sep = "_")]] <- c(num(r$statistic), num(r$p.value))
}

# ------------------------------------------------------------ penalised regression
X <- as.matrix(d[, c("x1", "x2", "z", "w", "ivt", "prop")]); yy <- d$yc
for (int in c(TRUE, FALSE)) for (al in c(1, 0.5)) {
  g <- glmnet(X, yy, alpha = al, intercept = int, lambda = c(0.3, 0.1, 0.03, 0.01), thresh = 1e-20)
  out$glmnet[[paste(int, al, sep = "_")]] <- as.numeric(as.matrix(coef(g)))
}
rs <- regsubsets(yc ~ x1 + x2 + z + w + ivt + prop, data = d, nvmax = 6, method = "exhaustive")
out$adjr2 <- summary(rs)$adjr2

# ------------------------------------------------------------ 2 x 2 tables
tab <- matrix(c(12, 5, 38, 45), 2)   # a b / c d by row: 12 38 / 5 45
zero <- matrix(c(7, 0, 23, 30), 2)
# fisher.test() solves for the limits with uniroot's default tolerance (1e-4);
# the same equations are solved here to rounding error.
dnh <- function(or) { k <- 0:17; lw <- dhyper(k, 50, 50, 17, log = TRUE) + k * log(or); w <- exp(lw - max(lw)); w / sum(w) }
lim <- function(fun) uniroot(fun, c(1e-3, 1e3), tol = 1e-14)$root
out$or_exact <- c(lim(function(or) sum(dnh(or)[(12:17) + 1]) - 0.05),
                  lim(function(or) sum(dnh(or)[(0:12) + 1]) - 0.05), fisher.test(tab)$p.value)
stopifnot(max(abs(out$or_exact[1:2] / fisher.test(tab, conf.level = 0.9)$conf.int - 1)) < 1e-3)
z <- zero + 0.5; lor <- log(z[1, 1] * z[2, 2] / (z[1, 2] * z[2, 1]))
rr <- rma.uni(measure = "OR", ai = 7, bi = 23, ci = 0, di = 30, add = 0.5, to = "all", level = 90)
out$or_haldane <- num(c(exp(rr$b), exp(rr$ci.lb), exp(rr$ci.ub)))
rr <- rma.uni(measure = "RR", ai = 7, bi = 23, ci = 0, di = 30, add = 0.5, to = "all", level = 90)
out$rr_haldane <- num(c(exp(rr$b), exp(rr$ci.lb), exp(rr$ci.ub)))
out$rd_newcombe <- num(BinomDiffCI(12, 50, 5, 50, conf.level = 0.9, method = "score"))
strata <- list(c(12, 38, 5, 45), c(20, 30, 12, 40), c(7, 23, 4, 33))
m <- do.call(rbind, strata)
for (ms in c("OR", "RR")) {
  r <- rma.mh(measure = ms, ai = m[, 1], bi = m[, 2], ci = m[, 3], di = m[, 4], level = 90)
  out$mh[[ms]] <- num(c(exp(r$b), exp(r$ci.lb), exp(r$ci.ub)))
}
r <- rateratio.wald(c(25, 14), c(1100, 1200), conf.level = 0.9)$measure
out$irr_wald <- num(r[2, ])

# ------------------------------------------------------------ networks
# igraph ignores the weights in power_centrality(), so Bonacich power comes
# from sna, which takes the matrix.
A <- matrix(0, 12, 12); for (i in 1:11) for (j in (i + 1):12) if (runif(1) < 0.35) A[i, j] <- round(runif(1, 0.5, 3), 3)
A <- A + t(A); for (i in 1:11) if (A[i, i + 1] == 0) A[i, i + 1] <- A[i + 1, i] <- 1
write.csv(A, file.path(here, "option_gaps_misc_net.csv"), row.names = FALSE)
G <- graph_from_adjacency_matrix(A, mode = "undirected", weighted = TRUE)
U <- (A > 0) * 1; GU <- graph_from_adjacency_matrix(U, mode = "undirected")
for (w in c("TRUE", "FALSE")) {
  g <- if (w == "TRUE") G else GU; a <- if (w == "TRUE") A else U
  out$net[[w]] <- list(
    pagerank = num(page_rank(g, damping = 0.7)$vector),
    betweenness = num(igraph::betweenness(g, normalized = TRUE)),
    closeness = num(igraph::closeness(g, normalized = TRUE)),
    eigen = num(eigen_centrality(g)$vector),
    katz = num(alpha_centrality(g, alpha = 0.03, exo = 1)),
    hub = num(hits_scores(g)$hub),
    bonacich = num(sna::bonpow(a, exponent = 0.05)))
}

# ------------------------------------------------------------ panel tests
data("Grunfeld", package = "plm")
write.csv(Grunfeld, file.path(here, "option_gaps_misc_grunfeld.csv"), row.names = FALSE)
pd <- pdata.frame(Grunfeld, index = c("firm", "year"))
po <- plm(inv ~ value + capital, pd, model = "pooling")
for (t in c("bp", "honda", "kw", "ghm")) for (ef in c("individual", "time", "twoways")) {
  if (t == "ghm" && ef != "twoways") next
  r <- quiet(plmtest(po, effect = ef, type = t))
  out$plmtest[[paste(t, ef, sep = "_")]] <- c(num(r$statistic), num(r$p.value))
}
for (t in c("cd", "lm", "sclm", "rho", "absrho")) {
  r <- quiet(pcdtest(inv ~ value + capital, data = pd, test = t))
  out$pcdtest[[t]] <- num(r$statistic)
}

# ------------------------------------------------------------ data envelopment
xi <- cbind(d$pw[1:40] + 1, d$fw[1:40]); yo <- cbind(d$cntp[1:40] + 1)
write.csv(data.frame(x1 = xi[, 1], x2 = xi[, 2], y1 = yo[, 1]),
          file.path(here, "option_gaps_misc_dea.csv"), row.names = FALSE)
for (r in c("vrs", "crs", "drs", "irs", "fdh")) for (o in c("in", "out"))
  out$dea[[paste(r, o, sep = "_")]] <- num(eff(dea(xi, yo, RTS = r, ORIENTATION = o)))

# ------------------------------------------------------------ extremes, lower tail
x <- round(rgumbel(150, 10, 2), 6)
write.csv(data.frame(x = x), file.path(here, "option_gaps_misc_gev.csv"), row.names = FALSE)
g <- quiet(fgev(-x, std.err = TRUE, control = list(reltol = 1e-15, maxit = 5000)))
g <- quiet(fgev(-x, start = as.list(g$estimate), std.err = TRUE,
                control = list(reltol = 1e-15, maxit = 5000, ndeps = rep(1e-5, 3))))
nll <- function(p) -sum(dgev(-x, p[1], p[2], p[3], log = TRUE))
b <- num(g$estimate)
hess <- function(p) numDeriv::hessian(nll, p, method.args = list(d = 1e-3))
for (i in 1:6) b <- b - solve(hess(b), numDeriv::grad(nll, b, method.args = list(d = 1e-3)))
out$gev_lower <- list(par = b, se = sqrt(diag(solve(hess(b)))), dev = 2 * nll(b))

# ------------------------------------------------------------ additive models
for (l in c("log", "identity", "inverse")) {
  g <- gam(gam_y ~ s(x1, k = 8, bs = "ps") + x2,
           data = transform(d, gam_y = exp(0.8 + 0.2 * x1 + 0.1 * tob) + 0.5),
           family = Gamma(link = l), method = "REML",
           control = gam.control(epsilon = 1e-12, newton = list(conv.tol = 1e-11, maxNstep = 5,
             maxSstep = 2, maxHalf = 30, use.svd = FALSE)))
  out$gam_gamma[[l]] <- list(coef = coef(g)[["x2"]], edf = sum(g$edf), dev = deviance(g),
                             reml = num(g$gcv.ubre))
}
for (l in c("logit", "probit", "cloglog", "cauchit")) {
  g <- gam(bin ~ s(x1, k = 8, bs = "ps") + x2, data = d, family = binomial(link = l), method = "REML",
           control = gam.control(epsilon = 1e-12, newton = list(conv.tol = 1e-11, maxNstep = 5,
             maxSstep = 2, maxHalf = 30, use.svd = FALSE)))
  out$gam_binomial[[l]] <- list(coef = coef(g)[["x2"]], edf = sum(g$edf), dev = deviance(g),
                                reml = num(g$gcv.ubre))
}
for (l in c("log", "sqrt", "identity")) {
  g <- quiet(gam(cntp ~ s(x1, k = 8, bs = "ps") + x2, data = d, family = poisson(link = l), method = "REML",
           control = gam.control(epsilon = 1e-12, newton = list(conv.tol = 1e-11, maxNstep = 5,
             maxSstep = 2, maxHalf = 30, use.svd = FALSE))))
  out$gam_poisson[[l]] <- list(coef = coef(g)[["x2"]], edf = sum(g$edf), dev = deviance(g),
                               reml = num(g$gcv.ubre))
}

# ------------------------------------------------------------ frailty, Breslow ties
d$time <- ceiling(4 * exp(-0.4 * d$x1) * -log(d$prop))
write.csv(d[, c("time", "bin2", "x1", "x2", "g")], file.path(here, "option_gaps_misc_surv.csv"), row.names = FALSE)
cp <- coxph(Surv(time, bin2) ~ x1 + x2 + frailty(g, distribution = "gamma", eps = 1e-11),
            d, ties = "breslow", control = coxph.control(eps = 1e-12, outer.max = 60))
out$frailty <- list(coef = num(coef(cp)), theta = cp$history[[1]]$theta)

# ------------------------------------------------------------ geographically weighted regression
sp <- SpatialPointsDataFrame(cbind(d$prop[1:200] * 10, d$pw[1:200] * 5), data = d[1:200, c("yc", "x1", "x2")])
write.csv(data.frame(u = coordinates(sp)[, 1], v = coordinates(sp)[, 2], d[1:200, c("yc", "x1", "x2")]),
          file.path(here, "option_gaps_misc_gwr.csv"), row.names = FALSE)
for (k in c("gaussian", "exponential", "bisquare")) for (ad in c(TRUE, FALSE)) {
  g <- quiet(gwr.basic(yc ~ x1 + x2, data = sp, bw = if (ad) 60 else 3, kernel = k, adaptive = ad))
  out$gwr[[paste(k, ad, sep = "_")]] <- list(b1 = num(g$SDF$x1), aicc = g$GW.diagnostic$AICc,
    aic = g$GW.diagnostic$AIC, rss = g$GW.diagnostic$RSS.gw)
}
write_json(out, file.path(here, "option_gaps_misc_R.json"), auto_unbox = TRUE,
           digits = NA, pretty = TRUE)
