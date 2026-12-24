# References for options of causal functions that the earlier fixtures left
# out (2026-12-24, line m2). Each block names what it compares; the packages
# are run as black boxes, everything else is base R written here.
#
#   Rscript _generate_parts_m2_misc.R
#   (jsonlite, sandwich, ivreg, quadprog, synthdid, car, dyadRobust, ri2,
#   randomizr, ivmte, dosearch, interference, spatstat.explore)
# Writes parts_m2_misc_*.csv (simulated data) and parts_m2_misc_R.json.
suppressPackageStartupMessages({
  library(jsonlite); library(sandwich); library(ivreg); library(quadprog)
  library(synthdid); library(car); library(dyadRobust); library(ri2)
  library(randomizr); library(ivmte); library(dosearch); library(interference)
  library(spatstat.explore)
})
args <- commandArgs(FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
if (length(here) == 0) here <- "."
rd <- function(f) read.csv(file.path(here, f))
wr <- function(d, f) {
  d[] <- lapply(d, function(v) if (is.double(v)) round(v, 6) else v)
  write.csv(d, file.path(here, f), row.names = FALSE, quote = FALSE)
  rd(f)
}
pk <- c("sandwich", "ivreg", "quadprog", "synthdid", "car", "dyadRobust", "ri2",
        "ivmte", "dosearch", "interference", "spatstat.explore")
out <- list(versions = c(list(R = R.version.string),
  sapply(pk, function(p) as.character(packageVersion(p)), simplify = FALSE)))
tight <- glm.control(epsilon = 1e-14, maxit = 100)

# ---- lingam: coefficients given the causal order ---------------------------
# every variable on its predecessors by lm(); raw units
set.seed(11); n <- 600
e <- matrix(runif(4 * n, -1, 1), n)
a <- e[, 1]; b <- 1.4 * a + e[, 2]; c1 <- -0.9 * b + 0.5 * a + 0.8 * e[, 3]
g <- wr(data.frame(c = 10 * c1 + 3, a = a, d = 0.7 * c1 + 0.6 * a + e[, 4], b = b / 5),
        "parts_m2_misc_lingam.csv")
ord <- c("a", "b", "c", "d")
B <- matrix(0, 4, 4, dimnames = list(names(g), names(g)))
for (k in 2:4) B[ord[k], ord[seq_len(k - 1)]] <- coef(lm(reformulate(ord[seq_len(k - 1)],
                                                          ord[k]), g))[-1]
out$lingam <- list(order = ord, names = names(g), B = unname(B))

# ---- match_distance(ps = covariates): glm logit, then a caliper penalty ----
m <- rd("ml_causal_cate.csv")[1:120, ]
p <- fitted(glm(w ~ x1 + x2 + x3, binomial, m, control = tight))
gap <- abs(outer(p[m$w == 1], p[m$w == 0], "-")); w <- 0.2 * sd(p)
out$match_distance <- list(pscore = unname(p), half_width = w,
                           D = unname(50 * pmax(gap - w, 0)))

# ---- ps_select: likelihood-ratio statistic of every step ---------------------
# Imbens-Rubin stepwise selection written with glm() and anova(test = "Chisq")
z <- rd("ml_causal_cate.csv"); vars <- paste0("x", 1:5)
steps <- list(); cur <- "x3"; pool <- setdiff(vars, cur)
add <- function(stage, cur, pool, thr) {
  repeat {
    if (!length(pool)) break
    f0 <- glm(reformulate(cur, "w"), binomial, z, control = tight)
    lr <- sapply(pool, function(v) anova(f0,
      glm(reformulate(c(cur, v), "w"), binomial, z, control = tight),
      test = "Chisq")$Deviance[2])
    b <- which.max(lr); ok <- lr[b] > thr
    steps[[length(steps) + 1]] <<- list(stage = stage, term = pool[b],
                                        lr = unname(lr[b]), entered = unname(ok))
    if (!ok) break
    cur <- c(cur, pool[b]); pool <- pool[-b]
  }
  cur
}
lin <- add("linear", cur, pool, 1)
q <- c(paste0("I(", lin, "^2)"),
       combn(lin, 2, function(v) paste(v, collapse = ":")))
invisible(add("quadratic", lin, q, 2.71))
out$ps_select <- list(steps = steps)

# ---- snaft: fitted propensity and subject-specific horizons ------------------
# What If, Program 17.5, with K a vector
set.seed(12); n <- 260
s <- data.frame(l1 = rnorm(n), l2 = rbinom(n, 1, 0.4))
s$a <- rbinom(n, 1, plogis(-0.3 + 0.6 * s$l1 - 0.4 * s$l2))
s$k <- round(runif(n, 60, 120))
t0 <- 90 * rweibull(n, 1.3) * exp(-0.3 * s$l1 - 0.2 * s$a)
s$t <- pmin(round(t0, 3) + 0.001, s$k); s$d <- as.integer(t0 + 0.001 < s$k)
s <- wr(s, "parts_m2_misc_snaft.csv")
s$p <- fitted(glm(a ~ l1 + l2, binomial, s, control = tight))
eef <- function(psi, K, d) {
  delta <- if (psi >= 0) d$a == 0 | psi <= log(K / d$t) else d$a == 1 | psi > log(d$t / K)
  v <- (delta & d$d == 1) * (d$a - d$p)
  S <- sum(v); S^2 / sum((v - S / nrow(d))^2)
}
psi <- c(-0.8, -0.5, -0.2, -0.05, 0, 0.05, 0.2, 0.4, 0.7)
fine <- seq(-1.5, 1.5, by = 5e-4)
same <- s; same$d <- as.integer(same$d == 1 & same$t <= 60); same$t <- pmin(same$t, 60)
run <- function(K, d) {
  v <- sapply(fine, eef, K = K, d = d); ins <- fine[v < qchisq(0.95, 1)]
  list(psi = psi, statistic = sapply(psi, eef, K = K, d = d), min = min(v),
       argmin = range(fine[v == min(v)]), ci = range(ins), step = 5e-4)
}
out$snaft <- list(common = run(60, same), individual = run(s$k, s))

# ---- synth_ttest(penalization > 0): quadprog, ridge on the diagonal -----------
d <- rd("dec20_synth_panel.csv")
wide <- reshape(d, idvar = "time", timevar = "unit", direction = "wide")
wide <- wide[order(wide$time), ]
Y1 <- wide[["y.T"]]; Y0 <- as.matrix(wide[, paste0("y.c", 1:8)])
sc <- function(y, X, lam) {
  J <- ncol(X); s <- 1  # min |y - X w|^2 + lam |w|^2 on the simplex
  solve.QP(2 * (crossprod(X) + lam * diag(J)), 2 * crossprod(X, y),
           cbind(rep(1, J), diag(J)), c(1, rep(0, J)), meq = 1)$solution
}
tt <- function(K, lam) {
  T0 <- 24; T1 <- 8; r <- min(floor(T0 / K), T1)
  tau <- sapply(seq_len(K), function(k) {
    H <- (T0 - K * r) + ((k - 1) * r + 1):(k * r); tr <- setdiff(1:T0, H)
    w <- sc(Y1[tr], Y0[tr, ], lam); g <- Y1 - Y0 %*% w
    mean(g[25:32]) - mean(g[H])
  })
  list(K = K, penalization = lam, att = mean(tau),
       se = sqrt(1 + K * r / T1) * sd(tau) / sqrt(K))
}
out$synth_ttest <- list(tt(2, 0), tt(2, 5), tt(3, 5), tt(3, 200))

# ---- synthdid_placebo(kind = "unit", method = "sc") ---------------------------
d$treat <- as.integer(d$unit == "T" & d$time >= 25)
s0 <- panel.matrices(d, unit = "unit", time = "time", outcome = "y", treatment = "treat")
Yc <- s0$Y[1:s0$N0, ]
out$sc_unit_placebo <- setNames(lapply(seq_len(s0$N0), function(j)
  c(sc_estimate(rbind(Yc[-j, ], Yc[j, , drop = FALSE]), s0$N0 - 1, s0$T0))), rownames(Yc))

# ---- two_stage_interference: three saturations, one of them zero --------------
set.seed(13); J <- 36
lev <- rep(c(0, 0.25, 0.75), each = J / 3)
ts <- do.call(rbind, lapply(seq_len(J), function(j) {
  nj <- sample(c(8, 12, 16), 1); z <- sample(rep(1:0, c(lev[j] * nj, (1 - lev[j]) * nj)))
  data.frame(id = j, A = lev[j], Z = z,
             Y = rnorm(1, 0, 0.5) + 0.8 * lev[j] + (1 + lev[j]) * z + rnorm(nj))
}))
ts <- wr(ts, "parts_m2_misc_twostage.csv")
gm <- function(sub) aggregate(Y ~ id + A, ts[sub, ], mean)
all_ <- gm(TRUE); un <- gm(ts$Z == 0); tr <- gm(ts$Z == 1)
# group means regressed on arm dummies; the unequal-variance (Welch) standard
# error is t.test's
wt <- function(x, y) { v <- t.test(x, y); c(unname(v$estimate[1] - v$estimate[2]), v$stderr) }
at <- function(m, a) m$Y[m$A == a]
out$two_stage <- list(
  direct_0.25 = local({ v <- t.test(at(tr, .25), at(un, .25), paired = TRUE)
                        c(unname(v$estimate), v$stderr) }),
  direct_0.75 = local({ v <- t.test(at(tr, .75), at(un, .75), paired = TRUE)
                        c(unname(v$estimate), v$stderr) }),
  indirect_0.25 = wt(at(un, .25), at(un, 0)), indirect_0.75 = wt(at(un, .75), at(un, 0)),
  total_0.25 = wt(at(tr, .25), at(un, 0)), total_0.75 = wt(at(tr, .75), at(un, 0)),
  overall_0.25 = wt(at(all_, .25), at(all_, 0)), overall_0.75 = wt(at(all_, .75), at(all_, 0)),
  overall_ref25 = wt(at(all_, .75), at(all_, .25)))

# ---- choo_siow: standard errors of the saturated surplus -----------------------
# saturated Poisson model of the household counts; car::deltaMethod of
# Phi = 2 log mu_xy - log mu_x0 - log mu_0y
mu <- matrix(c(120, 40, 15, 35, 90, 22), 2, 3, byrow = TRUE)
x0 <- c(60, 75); y0 <- c(50, 44, 81)
cnt <- data.frame(n = c(t(mu), x0, y0), cell = factor(paste0("c", 1:11), paste0("c", 1:11)))
f <- glm(n ~ 0 + cell, poisson, cnt, control = tight)
nm <- paste0("b", 1:11)
phi <- lapply(1:2, function(i) lapply(1:3, function(j)
  unname(unlist(deltaMethod(f, sprintf("2 * b%d - b%d - b%d", (i - 1) * 3 + j, 6 + i, 8 + j),
                            parameterNames = nm)[1, c("Estimate", "SE")]))))
out$choo_siow <- list(mu = mu, x0 = x0, y0 = y0, phi = phi)

# ---- ripley F: area within r of the pattern, without edge correction ------------
set.seed(14); pts <- wr(data.frame(x = runif(40), y = runif(40)), "parts_m2_misc_points.csv")
rr <- c(0.03, 0.06, 0.1, 0.15)
cover <- function(x, r) {  # length of the union of the discs' sections at x
  h <- r^2 - (x - pts$x)^2; k <- h > 0; if (!any(k)) return(0)
  lo <- pmax(pts$y[k] - sqrt(h[k]), 0); hi <- pmin(pts$y[k] + sqrt(h[k]), 1)
  o <- order(lo); lo <- lo[o]; hi <- cummax(hi[o])
  sum(pmax(hi - pmax(lo, c(-Inf, hi[-length(hi)])), 0))
}
X <- ppp(pts$x, pts$y, c(0, 1), c(0, 1))
Fe <- Fest(X, correction = "none", eps = 1 / 1000)
out$ripley_F <- list(r = rr, exact = sapply(rr, function(r)
  mean(sapply((seq_len(40000) - 0.5) / 40000, cover, r = r))),
  spatstat_raw = sapply(rr, function(r) approx(Fe$r, Fe$raw, r)$y))

# ---- bidirectional_pci: squared and mixed instruments ---------------------------
b <- rd("dec20b_proximal_bidirectional.csv")
one <- function(effect, cause, own, other, V, form) {
  inst <- cbind(if (form == "both") own * V, own^2)
  ex <- cbind(own, V)
  fit <- function(v) ivreg(v ~ ex + other | ex + inst)
  h <- fit(effect); g <- fit(cause); r <- coef(h)[[2]] / coef(g)[[2]]
  inf <- function(f) (estfun(f) %*% bread(f))[, 2]
  c(r, sqrt(sum(((inf(h) - r * inf(g)) / coef(g)[[2]])^2)) / nrow(b))
}
bi <- function(V, form) rbind(one(b$y, b$d, b$z, b$w, V, form), one(b$d, b$y, b$w, b$z, V, form))
V2 <- as.matrix(b[, c("v1", "v2")])
out$bidirectional <- list(square_none = bi(NULL, "square"), square_two = bi(V2, "square"),
                          both_two = bi(V2, "both"), both_one = bi(V2[, 1, drop = FALSE], "both"))

# ---- dml_diagnostics: summary of a given propensity vector ------------------------
set.seed(15); ps <- round(plogis(rnorm(400, 0, 1.8)), 8)
out$overlap <- list(p = ps, quantiles = quantile(ps, c(0, .01, .1, .5, .9, .99, 1), names = FALSE),
                    low = sum(ps < 0.05), high = sum(ps > 0.95))

# ---- forest_group_effects: dyadic members ------------------------------------------
# AIPW scores from grf's stored predictions (forest_ops_R.json); 1,000 rows as
# pairs of 60 members, every pair once
fo <- fromJSON(file.path(here, "forest_ops_R.json")); dd <- rd("ml_causal_cate.csv")
tau <- fo$tau_hat; e <- fo$w_hat; mm <- fo$y_hat
sc1 <- tau + (dd$w - e) / (e * (1 - e)) * (dd$y - mm - (dd$w - e) * tau)
set.seed(16); cb <- t(combn(60, 2)); cb <- cb[sample(nrow(cb), 1000), ]
# dyadRobust recodes the ids inside one mutate(); the recode is the identity
# only for ids 1..N in order of first appearance (see _generate_network_R.R)
cb[] <- match(cb, unique(c(cb)))
stopifnot(identical(unique(c(cb)), 1:60))
dy <- data.frame(s = sc1, i = cb[, 1], j = cb[, 2], id = seq_len(1000))
fd <- lm(s ~ 1, dy)
sand <- function(u, keep) {  # sum over pairs of rows that share a member
  D <- outer(cb[, 1], cb[, 1], "==") | outer(cb[, 1], cb[, 2], "==") |
    outer(cb[, 2], cb[, 1], "==") | outer(cb[, 2], cb[, 2], "==")
  drop(sqrt(t(u) %*% D %*% u))
}
lab <- fo$label
grp <- function(k) { w <- k / sum(k); est <- sum(w * sc1); c(est, sand(w * (sc1 - est))) }
dr <- dyadRobust(fd, dat = dy, dyadid = "id", egoid = "i", alterid = "j")
memb <- sapply(1:60, function(v) mean(sc1[cb[, 1] == v | cb[, 2] == v]))
out$dyadic <- list(i = cb[, 1], j = cb[, 2], all = grp(rep(1, 1000)),
  dyadRobust = as.numeric(dr$sehat),
  groups = sapply(sort(unique(lab)), function(l) grp(as.numeric(lab == l)), simplify = FALSE),
  member_mean = memb,
  member_n = sapply(1:60, function(v) sum(cb == v)),
  # a member's own rows: the standard error of their mean, and the dyadic
  # variance, which is the square of a sum that is zero (all rows share v)
  member_se = sapply(1:60, function(v) unname(t.test(sc1[cb[, 1] == v | cb[, 2] == v])$stderr)),
  member_dyadic = max(sapply(1:60, function(v) {
    s <- grp(as.numeric(cb[, 1] == v | cb[, 2] == v))[2]; if (is.nan(s)) 0 else s })))

# ---- interference_test: anonymous and higher-order nulls --------------------------
set.seed(17); N <- 30; A <- matrix(0, N, N)
hubs <- 1:6
for (h in hubs) for (q1 in 6 + (3 * h - 2):(3 * h)) A[h, q1] <- 1     # nodes 7-24
oth <- 7:30
for (r in 1:34) { u <- sample(oth, 2); A[u[1], u[2]] <- 1 }
for (q1 in 1:6) A[6 + 3 * q1, 24 + q1] <- 1   # each hub gets a second-order node
A <- (A + t(A) > 0) * 1; diag(A) <- 0
nd <- data.frame(unit = 1:N, Z = 0)
nd$Z[hubs] <- c(1, 0, 1, 0, 1, 0)
for (h in hubs) nd$Z[6 + (3 * h - 2):(3 * h)] <- sample(c(1, 0, if (h %% 2) 1 else 0))
nd$Z[25:30] <- c(1, 0, 0, 1, 1, 0)
nd$Y <- 1 + nd$Z + drop(A %*% nd$Z) / pmax(rowSums(A), 1) + rnorm(N)
nd <- wr(nd, "parts_m2_misc_net_nodes.csv")
ed <- which(A == 1 & upper.tri(A), arr.ind = TRUE)
ed <- wr(data.frame(i = ed[, 1], j = ed[, 2]), "parts_m2_misc_net_edges.csv")
deg <- rowSums(A); share <- function(Z) drop(A %*% Z) / pmax(deg, 1)
W <- sweep(A, 2, deg, "*")
second <- (A %*% A > 0) * 1; second[A == 1] <- 0; diag(second) <- 0
expo <- list(
  neighbor_share = function(Z) share(Z),
  any_neighbor = function(Z) as.numeric(A %*% Z > 0),
  weighted_share = function(Z) drop(W %*% Z) / pmax(rowSums(W), 1),
  second_order_share = function(Z) drop(second %*% Z) / pmax(rowSums(second), 1))
statf <- function(kind, foc) function(data) {
  D <- data.frame(Y = data$Y, Z = data$Z, s = share(data$Z), e = expo[[kind]](data$Z))[foc, ]
  if (diff(range(D$e)) == 0) return(0)
  fo <- if (kind %in% c("neighbor_share", "any_neighbor")) Y ~ Z + e else Y ~ Z + s + e
  unname(coef(lm(fo, D))["e"])
}
perms <- function(groups) {  # all assignments permuting Z within each group
  pm <- matrix(nd$Z, N, 1)
  for (g in groups) {
    k <- sum(nd$Z[g]); if (k == 0 || k == length(g)) next
    cc <- combn(length(g), k)
    pm <- do.call(cbind, lapply(seq_len(ncol(cc)), function(c0) {
      q <- pm; q[g, ] <- 0; q[g[cc[, c0]], ] <- 1; q }))
  }
  pm
}
decl <- declare_ra(N = N, m = sum(nd$Z))
rit <- function(kind, foc, groups) {
  r <- conduct_ri(test_function = statf(kind, foc), declaration = decl, assignment = "Z",
                  outcome = "Y", permutation_matrix = perms(groups), sharp_hypothesis = 0,
                  data = nd)
  pv <- sapply(c("two-tailed", "upper", "lower"), function(p) summary(r, p = p)[1, 3])
  list(statistic_name = kind, focal0 = foc - 1, statistic = r$sims_df$est_obs[1],
       n_assignments = nrow(r$sims_df), p = as.list(pv))
}
foc2 <- 1:6
free <- setdiff(seq_len(N), foc2); free <- free[colSums(A[foc2, free]) == 0]
foc3 <- c(1:6, 7:15, 19:24, 27, 29); fr3 <- setdiff(seq_len(N), foc3)
out$interference_test <- list(
  anonymous = rit("weighted_share", hubs, lapply(hubs, function(h) which(A[h, ] == 1))),
  no_higher_order = c(rit("second_order_share", foc2, list(free)), list(n_free = length(free))),
  any_neighbor = rit("any_neighbor", foc3, list(fr3)),
  weighted_share = rit("weighted_share", foc3, list(fr3)))

# ---- network_exposure: complete randomisation and a probability floor --------------
no <- rd("network_exposure_nodes.csv"); ne <- rd("network_exposure_edges.csv")
N1 <- nrow(no); G <- matrix(0, N1, N1)
for (i in seq_len(nrow(ne))) { G[ne$from[i], ne$to[i]] <- 1; G[ne$to[i], ne$from[i]] <- 1 }
conds <- c("no", "ind1", "isol_dir", "dir_ind1")
exact <- function(zc, floor_, p = NULL) {
  z <- no[[zc]]
  az <- if (is.null(p)) apply(combn(N1, sum(z)), 2, function(k) replace(numeric(N1), k, 1))
        else t(as.matrix(expand.grid(rep(list(0:1), N1))))
  w <- if (is.null(p)) rep(1 / ncol(az), ncol(az)) else p^colSums(az) * (1 - p)^(N1 - colSums(az))
  P <- matrix(0, N1, 4, dimnames = list(NULL, conds))
  for (r in seq_len(ncol(az)))
    P <- P + w[r] * make_exposure_map_AS(G, az[, r], hop = 1)[, conds]
  ob <- make_exposure_map_AS(G, z, hop = 1)[, conds]; el <- apply(P > floor_ + 1e-12, 1, all)
  y <- no$y[el]; H <- ob[el, ] / P[el, ]
  list(z = zc, min_prob = floor_, p = p, n_eligible = sum(el), prob_min = apply(P[el, ], 2, min),
       ht = colSums(H * y) / sum(el), hajek = colSums(H * y) / colSums(H))
}
out$network_exposure <- list(exact("z1", 0), exact("z2", 0), exact("z3", 0.12),
                             exact("z1", 0.1, 0.5), exact("z2", 0.12, 0.5))

# ---- ivmte_bounds(target = "prte"): custom weights in ivmte --------------------------
iv <- rd("ivmte_bounds_discrete.csv"); iv$cell <- iv$zb
prte <- function(shift, K, tol = 1e-4) {
  p <- ave(iv$d, iv$zb); np <- p + shift[iv$zb + 1]
  kn <- sort(unique(c(p, np)))
  mid <- (c(0, kn) + c(kn, 1)) / 2
  wt <- sapply(mid, function(u) (mean(np > u) - mean(p > u)) / mean(np - p))
  mt <- if (K == 1) ~ u else ~ u + I(u^2)
  r <- suppressWarnings(do.call(ivmte, list(data = iv, m0 = mt, m1 = mt, propensity = d ~ zb, link = "logit",
    ivlike = y ~ 0 + d:factor(cell) + I(1 - d):factor(cell), m0.lb = 0, m0.ub = 1,
    m1.lb = 0, m1.ub = 1, solver = "lpsolveapi", noisy = FALSE, point = FALSE,
    criterion.tol = tol, target.weight1 = wt, target.weight0 = -wt,
    target.knots1 = kn, target.knots0 = kn)))
  list(shift = shift, degree = K, criterion_tol = tol,
       lower = r$bounds[[1]], upper = r$bounds[[2]])
}
out$ivmte_prte <- list(prte(c(0.1, 0.05), 1), prte(c(0.1, 0.05), 2),
                       prte(c(-0.08, 0.12), 2), prte(c(0, 0.2), 2, 0.05))

# ---- marginal_policy_effect: several trajectories, a factor -------------------------
set.seed(18)
mp <- do.call(rbind, lapply(1:6, function(k) {
  Tn <- c(80, 60, 95, 70, 50, 65)[k]; x <- as.numeric(arima.sim(list(ar = 0.5), Tn))
  g <- sample(0:2, Tn, TRUE); a <- rbinom(Tn, 1, plogis(0.4 * x - 0.3 * (g == 1)))
  data.frame(id = k, t = 1:Tn, x = x, g1 = as.integer(g == 1), g2 = as.integer(g == 2), a = a,
             y = 0.5 * a + 0.3 * c(0, a[-Tn]) + 0.4 * x + 0.2 * (g == 2) + rnorm(Tn)) }))
mp <- wr(mp, "parts_m2_misc_mpe.csv"); K <- 2
mp$G <- ave(mp$y, mp$id, FUN = function(v) {
  n <- length(v); c(sapply(seq_len(n - K), function(t) sum(v[t:(t + K)])), rep(NA, K)) })
k <- mp[!is.na(mp$G), ]; k$g <- factor(k$g1 + 2 * k$g2)
e <- fitted(glm(a ~ x + g, binomial, k, control = tight))
res <- k$G - predict(lm(G ~ x + g, k[k$a == 0, ]), k)
psi_ <- k$a * res - (1 - k$a) * e / (1 - e) * res
L <- K + floor(4 * (nrow(k) / 100)^(2 / 9)); u <- psi_ - mean(psi_)
# zero rows of length L between trajectories cut the lag products at their ends;
# the variance is sandwich's on the padded series
pad <- unlist(lapply(split(u, k$id), function(v) c(v, rep(0, L))))
fit0 <- lm(pad ~ 1)
V <- NeweyWest(fit0, lag = L, prewhite = FALSE, adjust = FALSE)[1, 1] * length(pad)^2
out$mpe <- list(horizon = K, lags = L, estimate = mean(psi_), n = nrow(k),
                pad_mean = mean(pad), se = sqrt(V) / nrow(k))

# ---- identify_transport: several selection nodes, sets, latent confounders ----------
set.seed(19); nodes <- c("U", "W", "X", "M", "Y")
desc <- function(E, v) { r <- v; repeat { q <- union(r, E[E[, 1] %in% r, 2])
  if (length(q) == length(r)) return(setdiff(q, v)); r <- q } }
pairs <- t(combn(5, 2)); trans <- list()
while (length(trans) < 150) {
  E <- matrix(nodes[pairs[runif(10) < 0.5, ]], ncol = 2)
  if (!nrow(E) || !("Y" %in% desc(E, "X"))) next
  k <- length(trans); kind <- c("two_nodes", "two_outcomes", "two_treatments", "latent")[k %% 4 + 1]
  tg <- if (kind == "two_treatments") c("X", "M") else "X"
  yy <- if (kind == "two_outcomes") c("M", "Y") else "Y"
  if (kind == "two_treatments" && !("M" %in% nodes)) next
  into <- sample(setdiff(nodes, tg), 2)
  bi <- if (kind == "latent") list(sample(setdiff(nodes, tg), 2)) else list()
  ndx <- setdiff(nodes, c(tg, yy, desc(E, tg)))
  gr <- c(paste(E[, 1], "->", E[, 2]), paste(c("S1", "S2"), "->", into),
          vapply(bi, function(p) paste(p, collapse = " <-> "), ""))
  src <- sprintf("p(%s|do(%s),S1,S2)", paste(setdiff(nodes, tg), collapse = ","),
                 paste(tg, collapse = ","))
  dat <- if (length(ndx)) paste0(src, "\np(", paste(ndx, collapse = ","), ")") else src
  r <- dosearch(dat, sprintf("p(%s|do(%s))", paste(yy, collapse = ","), paste(tg, collapse = ",")),
                paste(gr, collapse = "\n"), transportability = "S1, S2",
                control = list(heuristic = FALSE))
  trans[[k + 1]] <- list(kind = kind, edges = gr, treatment = I(tg), outcome = I(yy),
                         identifiable = r$identifiable,
                         formula = if (r$identifiable) r$formula else NA)
}
out$transport <- trans

writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, na = "null", null = "null"),
           file.path(here, "parts_m2_misc_R.json"))
cat("ok\n")
