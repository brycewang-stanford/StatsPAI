# References of tests/reference_parity/test_parts_m1_multi_parity.py:
# np, panelvar, WeightIt, sirt, causal.decomp, rdpower and base R.
# np, panelvar, sirt and causal.decomp are run as black boxes; parts marked
# "definition" are formulas in base R on package or lm / glm output.
#   Rscript tests/reference_parity/_fixtures/_generate_parts_m1_multi.R
# from the repository root, with the packages on R_LIBS. Writes
# parts_m1_multi_R.json.
suppressMessages({library(np); library(panelvar); library(WeightIt); library(sirt)
                  library(causal.decomp); library(rdrobust); library(rdpower)
                  library(jsonlite)})
options(np.messages = FALSE, digits = 17)
dir <- "tests/reference_parity/_fixtures"
rd <- function(f) read.csv(file.path(dir, f))
quiet <- function(e) { sink(nullfile()); on.exit(sink()); suppressWarnings(e) }
out <- list()

# -- np: significance test, homoskedasticity test, Klein-Spady variance --------
d <- rd("np_semi_data.csv")
x <- d[, c("a", "w")]; h <- c(.8, .9); n <- nrow(d)
reg <- function(y, rt) npreg(npregbw(xdat = x, ydat = y, bws = h, regtype = rt,
                                     bandwidth.compute = FALSE), gradients = TRUE)
for (rt in c("lc", "ll")) {
  f <- reg(d$y, rt); r <- d$y - fitted(f)
  # npreg is linear in the outcome: its weights are its gradients for the
  # unit vectors, which gives the variance sum_i G_i^2 r_i^2 of each gradient
  G <- lapply(1:n, function(j) reg(as.numeric(1:n == j), rt)$grad)
  sand <- sapply(1:2, function(k) {
    W <- sapply(G, function(g) g[, k])
    stopifnot(max(abs(W %*% d$y - f$grad[, k])) < 1e-10)
    mean((W %*% d$y)^2 / (W^2 %*% r^2))
  })
  b <- npregbw(xdat = x, ydat = d$y, bws = h, regtype = rt, bandwidth.compute = FALSE)
  out$npsig[[rt]] <- list(sandwich = sand,
    np_in = npsigtest(b, boot.num = 9, pivot = TRUE)$In,
    np_from_gerr = colMeans((f$grad / f$gerr)^2),
    unstudentised = colMeans(f$grad^2))
}
u2 <- (d$y - fitted(reg(d$y, "ll")))^2; e <- u2 - mean(u2)
loo <- function(v, K2) npksum(txdat = x, tydat = v, bws = h, leave.one.out = TRUE,
                              kernel.pow = K2)$ksum
In <- sum(e * loo(e, 1)) / (n * (n - 1) * prod(h))
s2 <- 2 * sum(e^2 * loo(e^2, 2)) / (n * (n - 1) * prod(h))
out$nphet <- list(raw = In, statistic = n * sqrt(prod(h)) * In / sqrt(s2), sigma2 = mean(u2))
ks <- function(X) {
  q <- npindex(txdat = X, tydat = d$k, bws = c(1, .8, -.5, .5), method = "kleinspady",
               gradients = TRUE)
  list(vcov = unname(vcov(q)[-1, -1]), fitted = unname(fitted(q)))
}
X <- d[, c("a", "b", "w")]; X2 <- X; X2$b <- X2$b + 10
out$ks <- list(data = ks(X), shifted = ks(X2))

# -- panelvar: stability and impulse responses -----------------------------------
pan <- rd("dec20_ts2_panel.csv")
pv <- function(p, tr, st) {
  f <- quiet(pvargmm(dependent_vars = c("y1", "y2"), lags = p, data = pan,
    panel_identifier = c("id", "year"), system_instruments = FALSE,
    min_instr_dependent_vars = 2L, transformation = tr, steps = st,
    max_instr_dependent_vars = 99L))
  irf <- function(o) list(y1 = unname(o$y1), y2 = unname(o$y2))
  list(modulus = stability(f)$Modulus, oirf = irf(oirf(f, n.ahead = 6)),
       girf = irf(girf(f, n.ahead = 6, ma_approx_steps = 6)))
}
out$pvar <- list(fod1 = pv(1, "fod", "twostep"), fod2 = pv(2, "fod", "onestep"),
                 fd1 = pv(1, "fd", "twostep"))
f <- quiet(pvarfeols(dependent_vars = c("y1", "y2"), lags = 1, transformation = "demean",
                     data = pan, panel_identifier = c("id", "year")))
o <- oirf(f, n.ahead = 6)
U <- as.matrix(f$residuals); unit <- rep(1:length(unique(pan$id)), each = 8)
dm <- apply(U, 2, function(u) u - ave(u, unit))
out$pvar$fe <- list(oirf = list(y1 = unname(o$y1), y2 = unname(o$y2)),
                    coef = unname(f$OLS$coef), n = nrow(U), ssr = unname(crossprod(U)),
                    ssr_demeaned = unname(crossprod(dm)),
                    largest_unit_mean = max(abs(tapply(U[, 1], unit, mean))))

# -- external validity: WeightIt's entropy balancing; augmented IPW (definition) --
tr <- rd("inference_dec20.csv"); tg <- rd("inference_dec20_target.csv")
z <- c(rep(0, nrow(tr)), rep(1, nrow(tg)))
S <- data.frame(z = z, rbind(tr[, c("x", "w")], tg[, c("x", "w")]))
eb <- weightit(z ~ x + w, data = S, method = "ebal", estimand = "ATT", reltol = 1e-14,
               maxit = 5000)$weights[z == 0]
diffw <- function(w, y) weighted.mean(y[tr$d == 1], w[tr$d == 1]) -
  weighted.mean(y[tr$d == 0], w[tr$d == 0])
balance <- colSums(eb * tr[, c("x", "w")]) / sum(eb) - colMeans(tg[, c("x", "w")])
g <- glm(I(1 - z) ~ x + w, data = S, family = binomial, epsilon = 1e-14, maxit = 100)
odds <- ((1 - fitted(g)) / fitted(g))[z == 0]
m <- lm(y ~ d * (x + w), data = tr)
at <- function(D, a) predict(m, transform(D, d = a))
out$pate <- list(calibration = diffw(eb, tr$y), max_imbalance = max(abs(balance)),
  aipw = mean(at(tg, 1) - at(tg, 0)) + diffw(odds, tr$y - fitted(m)))

# -- concentrated Dirichlet sample --------------------------------------------------
comp <- as.matrix(rd("parts_m1_dirichlet.csv")); comp <- comp / rowSums(comp)
q <- dirichlet.mle(comp, maxit = 2e6, convcrit = 1e-15)
# definition: the root of the score, by Newton steps from sirt's estimate
a <- q$alpha; lm1 <- colMeans(log(comp))
for (i in 1:50) a <- a - solve(trigamma(sum(a)) - diag(trigamma(a)),
                              digamma(sum(a)) - digamma(a) + lm1)
out$dirichlet <- list(sirt = unname(q$alpha), alpha = unname(a),
  score_sirt = max(abs(digamma(sum(q$alpha)) - digamma(q$alpha) + lm1)),
  score = max(abs(digamma(sum(a)) - digamma(a) + lm1)))

# -- worker and firm effects: dense least squares (definition) ------------------------
k <- rd("parts_m1_akm.csv")
n <- nrow(k); W <- model.matrix(~ 0 + factor(worker), k); Fm <- model.matrix(~ factor(firm), k)[, -1]
full <- lm(y ~ 0 + factor(worker) + factor(firm) + x + factor(year), data = k)
b <- coef(full); bx <- b[c("x", paste0("factor(year)", 1:4))]
yt <- k$y - drop(cbind(k$x, model.matrix(~ factor(year), k)[, -1]) %*% bx)
D <- cbind(W, Fm); Sinv <- solve(crossprod(D)); coefs <- drop(Sinv %*% crossprod(D, yt))
nw <- ncol(W); al <- drop(W %*% coefs[1:nw]); ps <- drop(Fm %*% coefs[-(1:nw)])
u <- yt - al - ps; P <- rowSums((D %*% Sinv) * D)
A <- function(M1, M2) crossprod(scale(M1, scale = FALSE), scale(M2, scale = FALSE)) / n
Q <- function(i) { M <- matrix(0, ncol(D), ncol(D)); w <- 1:nw; f <- (nw + 1):ncol(D)
  if (i == 1) M[w, w] <- A(W, W) else if (i == 2) M[f, f] <- A(Fm, Fm) else {
    M[w, f] <- A(W, Fm) / 2; M[f, w] <- t(M[w, f]) }
  M }
s2 <- sum(u^2) / (n - ncol(D) - length(bx))
s2i <- (yt - mean(yt)) * u / (1 - P)                       # Kline, Saggio and Solvsten
plug <- c(mean((al - mean(al))^2), mean((ps - mean(ps))^2), mean((al - mean(al)) * (ps - mean(ps))))
homo <- plug - s2 * sapply(1:3, function(i) sum(Q(i) * Sinv))
B <- function(i) rowSums((D %*% (Sinv %*% Q(i) %*% Sinv)) * D)
kss <- plug - sapply(1:3, function(i) sum(B(i) * s2i))
kss0 <- plug - sapply(1:3, function(i) sum(B(i) * yt * u / (1 - P)))
out$akm <- list(beta = unname(bx), se = unname(summary(full)$coefficients[names(bx), 2]),
                plugin = plug, homoskedastic = homo, kss_demeaned = kss, kss = kss0, sigma2 = s2,
                var_y = mean((yt - mean(yt))^2))

# -- causal.decomp with a 0/1 mediator in linear models -----------------------------------
q <- rd("dec22_disparity.csv"); q$m <- as.numeric(q$m > median(q$m)); q$g <- factor(q$g)
q$c1 <- q$c1 - mean(q$c1); q$c2 <- q$c2 - mean(q$c2)
fm <- lm(m ~ g + c1 + c2, data = q); fy <- lm(y ~ g + m + m:g + c1 + c2, data = q)
r <- pocr(fit.y = fy, fit.m = fm, group = "g", covariates = c("c1", "c2"), sims = 2)
out$disparity <- unname(r$result[, 1])

# -- rdpower: conventional power with bias() -------------------------------------------------
t <- rd("parts_m1_misc.csv"); Z <- cbind(t$y, t$x1 - 0.1)
out$rdpower <- lapply(list(c(0, 0), c(.8, -1.1)), function(bb) {
  r <- quiet(rdpower(Z, tau = .6, bias = bb))
  list(bias = bb, tau = .6, h = c(r$samph.l, r$samph.r), se = r$se.conv, power = r$power.conv) })

# -- summaries of a set of regressions -----------------------------------------------------------
fits <- list(lm(y ~ x1, t), lm(y ~ x1 + x2, t), lm(y ~ x1 + xneg, t), lm(y ~ x1 + x2 + xneg, t),
             lm(yout ~ x1, t))
est <- sapply(fits, function(m) coef(m)["x1"])
pv <- sapply(fits, function(m) summary(m)$coefficients["x1", 4])
i <- 1:4
out$curve <- list(estimate = unname(est[i]), p = unname(pv[i]), median = median(est[i]),
                  share_significant = mean(pv[i] < .05), share_positive = mean(est[i] > 0))
out$versions <- lapply(setNames(nm = c("np", "panelvar", "WeightIt", "sirt", "causal.decomp",
  "rdpower", "rdrobust")), function(p) as.character(packageVersion(p)))
out$versions$R <- R.version.string
write(toJSON(out, digits = NA, auto_unbox = TRUE, matrix = "rowmajor"),
      file.path(dir, "parts_m1_multi_R.json"))
