# Reference numbers for tests/reference_parity/test_dec20_graph2_parity.py.
#
# Run from the repository root (R 4.5.2):
#   R_LIBS=~/.statspai-rlib-pc-graph2 Rscript \
#     tests/reference_parity/_fixtures/_generate_dec20_graph2_R.R
#
# Packages outside base R: experiment, ri2, randomizr, pci2s (GitHub
# KenLi93/pci2s), PCL, ivreg, sandwich, pcalg, markovchain, dosearch,
# jsonlite. Versions are written into the fixture. The data files are
# written by _generate_dec20_graph2_data.py and are read here as the same
# bytes StatsPAI reads.
#
# Conventions each block depends on are stated next to it; the test's
# docstring repeats them.

suppressPackageStartupMessages({
  library(jsonlite); library(experiment); library(ri2); library(randomizr)
  library(pci2s); library(PCL); library(ivreg); library(sandwich)
  library(pcalg); library(markovchain); library(dosearch)
})
fix <- "tests/reference_parity/_fixtures"
rd <- function(f) read.csv(file.path(fix, f))
ver <- function(p) as.character(packageVersion(p))
out <- list(versions = list(R = R.version.string))
for (p in c("experiment", "ri2", "randomizr", "pci2s", "PCL", "ivreg",
            "sandwich", "pcalg", "markovchain", "dosearch"))
  out$versions[[p]] <- ver(p)
out$versions$pci2s_sha <- packageDescription("pci2s")$RemoteSha

# ---- 1. Two-stage randomized design: experiment::CADErand ---------------
# Imai, Jiang and Malani's randomization-based estimators with full
# compliance (D = Z). A = 1 is the higher saturation (0.7), A = 0 the lower
# (0.3). DEY(a) = Ybar(1; a) - Ybar(0; a); SEY(z) = Ybar(z; 1) - Ybar(z; 0).
# individual = 0 weights clusters equally, individual = 1 weights units.
ts <- rd("dec20_graph2_twostage.csv")
dd <- data.frame(Z = ts$Z, D = ts$Z, Y = ts$Y, A = as.integer(ts$A == 0.7),
                 id = factor(ts$id))
keep <- c("DEY1", "DEY0", "SEY1", "SEY0",
          "var.DEY1", "var.DEY0", "var.SEY1", "var.SEY0")
out$two_stage <- list(
  group = unclass(CADErand(dd, individual = 0))[keep],
  individual = unclass(CADErand(dd, individual = 1))[keep])

# ---- 2. Spillover contrasts by peer exposure: base R ---------------------
# No package computes the median-split contrasts; the pieces are ave() for
# the leave-one-out exposure, median() of the positive exposures and lm()
# on the three cells.
sp <- rd("dec20_graph2_spill.csv")
tot <- ave(sp$d, sp$cl, FUN = sum); size <- ave(sp$d, sp$cl, FUN = length)
peer <- tot - sp$d
expo <- list(fraction = peer / (size - 1), count = peer,
             any = as.numeric(peer > 0))
out$spillover <- lapply(expo, function(e) {
  thr <- median(e[e > 0]); hi <- e >= thr
  cell <- ifelse(sp$d == 1 & hi, "t_hi",
          ifelse(sp$d == 0 & hi, "u_hi",
          ifelse(sp$d == 0 & !hi, "u_lo", NA)))
  sub <- data.frame(y = sp$y, cell = factor(cell, levels = c("u_hi", "t_hi", "u_lo")))
  sub <- sub[!is.na(sub$cell), ]
  b <- coef(lm(y ~ cell, data = sub))
  list(threshold = thr, direct = unname(b["cellt_hi"]),
       spillover = unname(-b["cellu_lo"]),
       total = unname(b["cellt_hi"] - b["cellu_lo"]),
       n_t_hi = sum(sub$cell == "t_hi"), n_u_hi = sum(sub$cell == "u_hi"),
       n_u_lo = sum(sub$cell == "u_lo"))
})

# ---- 3. Randomization tests: ri2::conduct_ri -----------------------------
# Exact tests (every admissible assignment enumerated). ri2's p-values:
# two-tailed mean(|T_b| >= |T_obs|), upper mean(T_b >= T_obs), lower
# mean(T_b <= T_obs), the realised assignment included.
nd <- rd("dec20_graph2_net_nodes.csv"); ed <- rd("dec20_graph2_net_edges.csv")
n <- nrow(nd); A <- matrix(0, n, n)
A[cbind(ed$i + 1, ed$j + 1)] <- 1; A <- A + t(A)
decl <- declare_ra(N = n, m = sum(nd$Z))
pv <- function(r) sapply(c("two-tailed", "upper", "lower"),
                         function(p) summary(r, p = p)[1, 3])
r0 <- conduct_ri(Y ~ Z, declaration = decl, sharp_hypothesis = 0, data = nd,
                 sims = 5000)
out$ri$no_effect <- list(statistic = r0$sims_df$est_obs[1],
                         n_assignments = nrow(r0$sims_df), p = as.list(pv(r0)))
# No spillover: focal units fixed in advance (1-based below, 0-based in the
# fixture); the treatments of the other units are permuted among
# themselves. Statistic: coefficient on the share of treated neighbours in
# lm(Y ~ Z + share) on the focal units.
focal <- c(1, 3, 4, 6, 9, 12, 14); free <- setdiff(seq_len(n), focal)
k <- sum(nd$Z[free]); cmb <- combn(length(free), k)
pm <- matrix(nd$Z, n, ncol(cmb)); pm[free, ] <- 0
for (j in seq_len(ncol(cmb))) pm[free[cmb[, j]], j] <- 1
tf <- function(data) {
  share <- as.numeric(A %*% data$Z) / rowSums(A)
  unname(coef(lm(Y ~ Z + share,
                 data = data.frame(Y = data$Y, Z = data$Z, share = share)[focal, ]))["share"])
}
r1 <- conduct_ri(test_function = tf, declaration = decl, assignment = "Z",
                 outcome = "Y", permutation_matrix = pm, sharp_hypothesis = 0,
                 data = nd)
out$ri$no_spillover <- list(focal0 = focal - 1, statistic = r1$sims_df$est_obs[1],
                            n_assignments = nrow(r1$sims_df), p = as.list(pv(r1)))

# ---- 4. Proximal two-stage least squares: pci2s, PCL, ivreg --------------
# pci2s::p2sls.lm with a linear first stage W ~ 1 + A + Z + X (Xw given
# explicitly: its default adds A:Z and A:X interactions) and second stage
# Y ~ 1 + A + X + W_hat. Its standard errors are the stacked-estimating-
# equation sandwich, which equals the HC0 sandwich of 2SLS.
pc <- rd("dec20_graph2_pci.csv"); X <- as.matrix(pc[, c("x1", "x2")])
p1 <- p2sls.lm(Y = pc$y, A = pc$d, X = X, W = as.matrix(pc[, "w1", drop = FALSE]),
               Xw = cbind(1, A = pc$d, Z = pc$z1, X), nco_type = "linear")
p2 <- p2sls.lm(Y = pc$yc, A = pc$dc, X = X, W = as.matrix(pc[, c("w1", "w2")]),
               Xw = cbind(1, A = pc$dc, as.matrix(pc[, c("z1", "z2")]), X),
               nco_type = c("linear", "linear"))
p4 <- p2sls.lm(Y = pc$yc, A = pc$dc, X = X, W = as.matrix(pc[, "w1", drop = FALSE]),
               Xw = cbind(1, A = pc$dc, Z = pc$z1, X), nco_type = "linear")
p3 <- p2sls.lm(Y = pc$y, A = pc$d, X = X, W = as.matrix(pc[, c("w1", "w2")]),
               Xw = cbind(1, A = pc$d, as.matrix(pc[, c("z1", "z2")]), X),
               nco_type = c("linear", "linear"))
iv1 <- ivreg(y ~ d + w1 + x1 + x2 | d + z1 + x1 + x2, data = pc)
por <- pclfit(pcl(pc$y, pc$d, as.matrix(pc[, "z1", drop = FALSE]),
                  as.matrix(pc[, "w1", drop = FALSE]), X), method = "POR")
nm <- function(v, names) as.list(setNames(as.numeric(v), names))
out$pci <- list(
  binary_1proxy = list(
    est = nm(p1$ESTIMATE, c("intercept", "D", "x1", "x2", "W")),
    se = nm(p1$SE, c("intercept", "D", "x1", "x2", "W")),
    ivreg_D = unname(coef(iv1)["d"]), pcl_por = unname(por)),
  continuous_2proxy = list(D = p2$ESTIMATE[2], D_se = p2$SE[2]),
  continuous_1proxy = list(D = p4$ESTIMATE[2], D_se = p4$SE[2]),
  binary_2proxy = list(D = p3$ESTIMATE[2], D_se = p3$SE[2],
                       ols_D = unname(coef(lm(y ~ d + z1 + z2 + x1 + x2, data = pc))["d"])))

# Proxy screening: marginal correlations, partial correlations and the
# Fisher z test of pcalg (z = atanh(r) * sqrt(N - |S| - 3)).
cand <- c("z1", "z2", "w1", "w2")
C <- cor(pc[, c("y", "d", cand, "x1", "x2")]); N <- nrow(pc)
ss <- list(C = C, n = N)
out$proxy <- lapply(setNames(cand, cand), function(v) list(
  rho_d = C[v, "d"], rho_y = C[v, "y"],
  partial_zy = pcorOrder(match(v, colnames(C)), match("y", colnames(C)),
                         match(c("d", "x1", "x2"), colnames(C)), C),
  p_indep = gaussCItest(match(v, colnames(C)), match("y", colnames(C)),
                        match(c("d", "x1", "x2"), colnames(C)), ss),
  partial_wd = pcorOrder(match(v, colnames(C)), match("d", colnames(C)),
                         match(c("x1", "x2"), colnames(C)), C)))

# ---- 5. Surrogate index: lm, sandwich, ivreg -----------------------------
# No R or Stata package implements the estimators; the pieces are lm() on
# the observational sample, predict() on the experimental sample and, for
# the standard error of the classical index, the two-sample delta method
#   Var(h | T=1)/n1 + Var(h | T=0)/n0 + d' vcovHC(fit, "HC1") d,
# d = treated-minus-control difference in mean regressors.
ex <- rd("dec20_graph2_surr_exp.csv"); ob <- rd("dec20_graph2_surr_obs.csv")
contrast <- function(h) mean(h[ex$t == 1]) - mean(h[ex$t == 0])
f <- lm(y ~ s1 + s2 + x, data = ob); h <- predict(f, ex)
d <- c(0, sapply(c("s1", "s2", "x"), function(v) contrast(ex[[v]])))
v_exp <- var(h[ex$t == 1]) / sum(ex$t == 1) + var(h[ex$t == 0]) / sum(ex$t == 0)
v_obs <- drop(t(d) %*% vcovHC(f, type = "HC1") %*% d)
out$surrogate$index <- list(estimate = contrast(h), se = sqrt(v_exp + v_obs),
                            se_experimental_only = sqrt(v_exp))
# Two waves: f2 = E[Y | S3, X], f1 = E[f2 | S1, S2, X], both by lm().
f2 <- lm(y ~ s3 + x, data = ob); ob$f2 <- fitted(f2)
f1 <- lm(f2 ~ s1 + s2 + x, data = ob)
out$surrogate$two_wave <- list(estimate = contrast(predict(f1, ex)))
# Proximal index: 2SLS of Y on (S, X) with (W, X) as instruments; the
# bridge is evaluated at the observed surrogates of the experiment.
b <- coef(ivreg(y ~ s1 + s2 + x | w1 + w2 + w3 + x, data = ob))
out$surrogate$proximal <- list(
  estimate = contrast(b[1] + b["s1"] * ex$s1 + b["s2"] * ex$s2 + b["x"] * ex$x),
  beta = as.list(b))

# ---- 6. Dynamic systems: markovchain, sandwich::NeweyWest ----------------
# (a) With one indicator per state the doubly robust value equals the
# plug-in value: the stationary distribution of the importance-weighted
# empirical transition matrix times the weighted mean reward of each state.
md <- rd("dec20_graph2_mdp.csv"); Tn <- nrow(md); cur <- seq_len(Tn - 1)
md$pt <- ifelse(md$a == 1, md$p, 1 - md$p); nx <- md$x[-1]
plug_in <- function(target) {
  rho <- ifelse(md$a[cur] == target(md$x[cur]), 1 / md$pt[cur], 0)
  P <- matrix(0, 3, 3); r <- numeric(3)
  for (s in 0:2) {
    i <- which(md$x[cur] == s); w <- rho[i]
    r[s + 1] <- sum(w * md$y[i]) / sum(w)
    for (s2 in 0:2) P[s + 1, s2 + 1] <- sum(w[nx[i] == s2]) / sum(w)
  }
  mc <- new("markovchain", transitionMatrix = P, states = c("0", "1", "2"))
  sum(as.numeric(steadyStates(mc)) * r)
}
out$mdp$value <- list(always1 = plug_in(function(x) rep(1, length(x))),
                      always0 = plug_in(function(x) rep(0, length(x))),
                      threshold = plug_in(function(x) as.integer(x >= 1)))
# (b) Marginal policy effect, horizon K: forward sums G_t, lm() of G on x
# among untreated periods, psi = W r - (1 - W) e / (1 - e) r, and the
# Bartlett long-run variance of mean(psi) from sandwich::NeweyWest
# (weights 1 - l / (L + 1), no prewhitening, no small-sample factor).
K <- 3; G <- sapply(seq_len(Tn - K), function(t) sum(md$y[t:(t + K)]))
m <- md[seq_len(Tn - K), ]; m$G <- G; Tk <- nrow(m)
L <- K + floor(4 * (Tk / 100)^(2 / 9))
mpe <- function(e) {
  res <- m$G - predict(lm(G ~ x, data = m[m$a == 0, ]), m)
  psi <- m$a * res - (1 - m$a) * e / (1 - e) * res
  fit <- lm(psi ~ 1)
  list(estimate = mean(psi), per_treatment = mean(psi) / mean(m$a), lags = L,
       se = sqrt(NeweyWest(fit, lag = L, prewhite = FALSE, adjust = FALSE)[1, 1]))
}
out$mdp$marginal <- list(
  known = mpe(m$p),
  logit = mpe(fitted(glm(a ~ x, family = binomial, data = m,
                         control = glm.control(epsilon = 1e-14, maxit = 100)))))

# ---- 7. Transportability: dosearch ----------------------------------------
# Data design of sp.identify_transport: the source domain (S conditioned on)
# is an experiment on X observing every other variable; the target domain
# contributes the joint distribution of the non-descendants of X only.
# heuristic = FALSE makes the search exhaustive.
gs <- fromJSON(file.path(fix, "dec20_graph2_seldiag.json"), simplifyVector = FALSE)
desc <- function(edges, v) {
  res <- c(); st <- v
  while (length(st)) {
    cur1 <- st[1]; st <- st[-1]
    for (e in edges) if (e[[1]] == cur1 && !(e[[2]] %in% res)) {
      res <- c(res, e[[2]]); st <- c(st, e[[2]])
    }
  }
  res
}
out$transport <- lapply(gs, function(g) {
  nodes <- c("W", "X", "M", "Y")
  ndx <- setdiff(nodes, c("X", "Y", desc(g$edges, "X")))
  graph <- paste(sapply(g$edges, function(e) paste(e[[1]], "->", e[[2]])), collapse = "\n")
  src <- "p(W,M,Y|do(X),S)"
  data <- if (length(ndx)) paste0(src, "\np(", paste(ndx, collapse = ","), ")") else src
  r <- dosearch(data, "p(Y|do(X))", graph, transportability = "S",
                control = list(heuristic = FALSE))
  list(id = g$id, data = data, identifiable = r$identifiable,
       formula = if (r$identifiable) r$formula else NA)
})

writeLines(toJSON(out, auto_unbox = TRUE, digits = 17, pretty = TRUE, na = "null"),
           file.path(fix, "dec20_graph2_R.json"))
cat("wrote", file.path(fix, "dec20_graph2_R.json"), "\n")
