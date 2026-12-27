# Options of the meta-learner, policy, dynamic-regime and text tools against R.
#   python tests/reference_parity/_fixtures/_generate_opt27_ml_misc_resample.py
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_ml_misc_R.R
# Writes opt27_ml_misc.csv, opt27_ml_misc_mdp.csv, opt27_ml_misc_R.json; reads
# causal_text_annot.csv, policytree_multi.csv and opt27_ml_misc_resample.csv
# (rows drawn by numpy, so that both sides see the same bootstrap samples).
.libPaths(c(.libPaths(), "~/.statspai-rlib-pc-graph2"))
suppressMessages({library(jsonlite); library(sandwich); library(GenericML)
  library(grf); library(ivreg); library(markovchain); library(policytree)})
here <- "tests/reference_parity/_fixtures/"
rd <- function(f) read.csv(paste0(here, f)); out <- list()

# ---- data: 40 clusters of unequal size, folds over clusters -------------
set.seed(27); n <- 400
d <- data.frame(g = sample(rep(1:40, times = rep(c(4, 8, 12, 16), 10)), n))
u <- rnorm(40, 0, .7); d$x1 <- round(rnorm(n), 4); d$x2 <- round(rnorm(n), 4)
d$fold <- (d$g - 1) %% 3
d$d <- rbinom(n, 1, plogis(1.1 * d$x1 - .4 * d$x2))
d$y <- round(3 + d$x1 + .5 * d$x2^2 + d$d * (1 + d$x1 - .5 * d$x2) + u[d$g] + rnorm(n), 4)
# a second stage for the dynamic regimes, with propensities near 0 and 1
d$a1 <- rbinom(n, 1, plogis(1.6 * d$x1)); d$s2 <- round(.6 * d$x1 + d$a1 + rnorm(n), 4)
d$a2 <- rbinom(n, 1, plogis(1.5 * d$s2 - 1))
d$z <- round(20 + d$x1 + d$a1 * (1 - .5 * d$x1) + d$a2 * (.5 * d$s2 - .6) + rnorm(n), 4)
write.csv(d, paste0(here, "opt27_ml_misc.csv"), row.names = FALSE); d <- rd("opt27_ml_misc.csv")

# ---- metalearner ---------------------------------------------------------
lin <- function(y) as.formula(paste(y, "~ x1 + x2"))
quad <- function(y) as.formula(paste(y, "~ x1 * x2 + I(x1^2) + I(x2^2)"))
logit <- function(data) glm(d ~ x1 + x2, binomial, data, control = list(epsilon = 1e-15, maxit = 100))
score <- function(treated) {
  phi <- numeric(n)
  for (k in 0:2) {
    a <- d[d$fold != k, ]; i <- which(d$fold == k); b <- d[i, ]
    m0 <- predict(lm(lin("y"), a[a$d == 0, ]), b); m1 <- predict(lm(treated("y"), a[a$d == 1, ]), b)
    e <- predict(logit(a), b, type = "response"); stopifnot(min(e) > .01, max(e) < .99)
    phi[i] <- m1 - m0 + b$d * (b$y - m1) / e - (1 - b$d) * (b$y - m0) / (1 - e)
  }
  m <- lm(phi ~ 1)
  list(ate = coef(m)[[1]], robust = sqrt(vcovHC(m, type = "HC1")[1, 1]),
    cluster = sqrt(vcovCL(m, cluster = d$g, type = "HC0", cadjust = TRUE)[1, 1]))
}
f0 <- lm(lin("y"), d[d$d == 0, ]); f1 <- lm(quad("y"), d[d$d == 1, ])
d$m0 <- predict(f0, d); d$m1 <- predict(f1, d); e <- fitted(logit(d))
d$r1 <- d$y - d$m0; d$r0 <- d$m1 - d$y
t1 <- predict(lm(quad("r1"), d[d$d == 1, ]), d); t0 <- predict(lm(lin("r0"), d[d$d == 0, ]), d)
out$metalearner <- list(single = score(lin), pair = score(quad), t_cate = unname(d$m1 - d$m0),
  x_cate = unname(e * t0 + (1 - e) * t1))

# ---- gate_test, blp_test: the proxy is the CATE of the T-learner --------
S <- unname(d$m1 - d$m0); p <- unname(fitted(logit(d)))
control <- setup_X1(funs_Z = character(0))
out$generic <- list(propensity = p)
for (K in c(3, 5)) {
  G <- quantile_group(S, cutoffs = (1:(K - 1)) / K)
  g <- GATES(d$y, d$d, p, rep(0, n), S, membership = G, HT = FALSE,
    X1_control = control, vcov_control = setup_vcov(estimator = "vcovHC", arguments = list(type = "HC1")),
    monotonize = FALSE, diff = setup_diff(subtract_from = "most", subtracted = 1))
  out$generic[[paste0("gates_", K)]] <- g$generic_targets
}
out$generic$blp <- BLP(d$y, d$d, p, rep(0, n), S, HT = FALSE, X1_control = control,
  vcov_control = setup_vcov(estimator = "vcovHC", arguments = list(type = "HC1")))$generic_targets

# ---- cate_eval: scores with propensities cut at the clip ----------------
rate <- function(clip, target) {
  q <- pmin(pmax(p, clip), 1 - clip)
  s <- d$m1 - d$m0 + d$d * (d$y - d$m1) / q - (1 - d$d) * (d$y - d$m0) / (1 - q)
  rank_average_treatment_effect.fit(s, S, target = target, R = 0)$estimate
}
out$cate_eval <- lapply(setNames(c(0, .02, .2, .3), c("0", "0.02", "0.2", "0.3")), function(k)
  list(cut = sum(p < k | p > 1 - k), autoc = rate(k, "AUTOC"), qini = rate(k, "QINI")))

# ---- dynamic regimes with binding propensity bounds ---------------------
# sum (A - pi) H (u - b - A H'psi) = 0 is an instrumental-variables fit
bounds <- c(.1, .85)
regime <- function(optimal) {
  u <- d$z; psi <- list(); share <- numeric(2)
  for (k in 2:1) {
    H <- if (k == 2) cbind(1, d$a1, d$x1, d$s2) else cbind(1, d$x1)
    A <- if (k == 2) d$a2 else d$a1
    q <- fitted(glm(A ~ H - 1, binomial, control = list(epsilon = 1e-15, maxit = 100)))
    share[k] <- sum(q < bounds[1] | q > bounds[2]); q <- pmin(pmax(q, bounds[1]), bounds[2])
    AH <- A * H; Z <- (A - q) * H
    b <- unname(coef(ivreg(u ~ AH | Z))[-1]); psi[[k]] <- b; blip <- drop(H %*% b)
    u <- u - (A - if (optimal) (blip > 0) else 0) * blip
  }
  list(psi = psi, value = mean(u), cut = share)
}
out$regime <- list(bounds = bounds, a_learning = regime(TRUE), snmm = regime(FALSE))

# ---- dynamic systems: three trajectories, rows in random order ----------
Ti <- c(150, 90, 200); md <- do.call(rbind, lapply(1:3, function(i) {
  x <- 0; rows <- NULL
  for (t in seq_len(Ti[i])) {
    a <- rbinom(1, 1, c(.4, .5, .6)[x + 1])
    rows <- rbind(rows, data.frame(id = i, t = t + 10 * i, x = x, a = a, y = round(x + a + .3 * i + rnorm(1), 4)))
    x <- sample(0:2, 1, prob = c(.5 - .2 * a, .3, .2 + .2 * a) + c(0, .1, -.1) * (x == 1))
  }
  rows
}))
md <- md[sample(nrow(md)), ]; write.csv(md, paste0(here, "opt27_ml_misc_mdp.csv"), row.names = FALSE)
md <- rd("opt27_ml_misc_mdp.csv"); md <- md[order(md$id, md$t), ]; N <- nrow(md)
end <- c(md$id[-1] != md$id[-N], TRUE); cur <- which(!end)
ps <- prop.table(table(md$x, md$a), 1)          # frequencies over all periods
follow <- function(target) {
  rho <- ifelse(md$a[cur] == target, 1 / ps[cbind(as.character(md$x[cur]), as.character(md$a[cur]))], 0)
  P <- matrix(0, 3, 3); r <- numeric(3)
  for (s in 0:2) {
    i <- md$x[cur] == s
    r[s + 1] <- weighted.mean(md$y[cur][i], rho[i])
    for (v in 0:2) P[s + 1, v + 1] <- weighted.mean(md$x[cur + 1][i] == v, rho[i])
  }
  pi <- as.numeric(steadyStates(new("markovchain", transitionMatrix = P, states = c("0", "1", "2"))))
  list(value = sum(pi * r), P = P, r = r)
}
out$mdp <- list(always1 = follow(1)$value, always0 = follow(0)$value)
# marginal effect: forward sums within a trajectory; NeweyWest on the series
# with zeros between trajectories keeps the products inside them
K <- 2; md$G <- NA
for (i in 1:3) { r <- which(md$id == i); for (t in seq_len(length(r) - K)) md$G[r[t]] <- sum(md$y[r[t]:r[t + K]]) }
m <- md[!is.na(md$G), ]; e <- fitted(glm(a ~ x, binomial, m, control = list(epsilon = 1e-15, maxit = 100)))
r <- m$G - predict(lm(G ~ x, m[m$a == 0, ]), m); psi <- m$a * r - (1 - m$a) * e / (1 - e) * r
v <- psi - mean(psi)
out$marginal <- list(estimate = mean(psi), n = nrow(m))
for (L in c(2, 5, 12)) {
  pad <- unlist(lapply(1:3, function(i) c(v[m$id == i], rep(0, L + 1))))
  nw <- NeweyWest(lm(pad ~ 1), lag = L, prewhite = FALSE, adjust = FALSE)[1, 1]
  out$marginal[[paste0("lags_", L)]] <- sqrt(nw) * length(pad) / nrow(m)
}
out$marginal$pad_mean <- mean(v)

# ---- policytree: split.step ---------------------------------------------
pt <- rd("policytree_multi.csv"); X <- as.matrix(pt[, c("x1", "x2", "x3", "x4")])
out$split_step <- list()
for (depth in 1:2) for (step in c(2, 7, 25)) for (size in c(1, 20)) {
  G <- as.matrix(pt[, c("g0", "g1", "g2")]); two <- cbind(0, pt$g1 - pt$g0)
  value <- function(R) { t <- policy_tree(X, R, depth = depth, split.step = step, min.node.size = size)
    a <- predict(t, X); c(mean(R[cbind(1:nrow(X), a)])) }
  out$split_step[[length(out$split_step) + 1]] <- list(depth = depth, step = step, size = size,
    three = value(G), two = value(two))
}

# ---- bootstrap of the annotator correction ------------------------------
an <- rd("causal_text_annot.csv")[121:320, ]; idx <- as.matrix(rd("opt27_ml_misc_resample.csv")) + 1
beta <- function(z, y, t, h) {
  v <- z[!is.na(z[[h]]), ]
  coef(lm(as.formula(paste(y, "~", t, "+ x1")), z))[[2]] / coef(lm(as.formula(paste(h, "~", t, "+ x1")), v))[[2]]
}
boot <- function(y, t, h) {
  point <- beta(an, y, t, h); draws <- apply(idx, 1, function(i) beta(an[i, ], y, t, h))
  z0 <- qnorm(mean(draws < point))
  list(estimate = point, se = sd(draws), ci = unname(quantile(draws, pnorm(2 * z0 + qnorm(c(.025, .975))))),
    draws = length(draws))
}
out$annotator <- list(hausman = boot("y_b", "tl_b", "th_b"), reliability = boot("y_c", "sl", "sh"))
out$versions <- c(list(R = R.version.string), sapply(c("GenericML", "grf", "ivreg", "markovchain",
  "policytree", "sandwich"), function(k) as.character(packageVersion(k)), simplify = FALSE))
write_json(out, paste0(here, "opt27_ml_misc_R.json"), digits = I(15), auto_unbox = TRUE)
