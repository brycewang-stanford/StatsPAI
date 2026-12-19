# Reference values for tests/reference_parity/test_causal_rl_core_parity.py
#
# * sp.causal_dqn: with lr = 1 its sweep is value iteration on the empirical
#   MDP of the log (cell-mean rewards, empirical transition frequencies) at
#   the discount discount * (1 - gamma_bound). MDPtoolbox (CRAN; Chades,
#   Chapron, Cros, Garcia, Sabbadin) solves that MDP: mdp_policy_iteration
#   gives the optimal value function and policy by exact policy evaluation,
#   mdp_value_iteration with max_iter = k the value function after k sweeps
#   from zero. The action values are R + discount * P V with MDPtoolbox's V.
# * sp.counterfactual_policy_optimization: least squares r ~ s + a (stats::lm),
#   then the reward each logged trajectory would have had under the target
#   action with its own residual kept (predict + residuals).
# * sp.structural_mdp: least squares without intercept of the next state and
#   of the reward on (state, action) (stats::lm with a matrix response), and
#   a rollout of the fitted system.
#
# Run from the repository root (MDPtoolbox in a private library):
#   R_LIBS=~/.statspai-rlib-pc-mlcausal1 \
#     Rscript tests/reference_parity/_fixtures/_generate_causal_rl_core_R.R

fx <- "tests/reference_parity/_fixtures"
suppressPackageStartupMessages({
  library(MDPtoolbox)
  library(jsonlite)
})
num <- function(v) format(as.numeric(v), digits = 17)
out <- list()

# ---- empirical MDP ------------------------------------------------------
m <- read.csv(file.path(fx, "causal_rl_core_mdp.csv"))
nS <- 4; nA <- 3
P <- array(0, dim = c(nS, nS, nA)); Rm <- matrix(0, nS, nA)
for (s in 0:(nS - 1)) for (a in 0:(nA - 1)) {
  d <- m[m$s == s & m$a == a, ]
  stopifnot(nrow(d) > 0)
  Rm[s + 1, a + 1] <- mean(d$r)
  P[s + 1, , a + 1] <- tabulate(d$s_next + 1, nbins = nS) / nrow(d)
}
stopifnot(mdp_check(P, Rm) == "")
solve_mdp <- function(discount, gamma_bound) {
  d <- discount * (1 - gamma_bound)
  pi_ <- mdp_policy_iteration(P, Rm, d)
  Q <- sapply(1:nA, function(a) Rm[, a] + d * P[, , a] %*% pi_$V)
  list(discount = discount, gamma_bound = gamma_bound,
       V = num(pi_$V), policy = pi_$policy - 1,
       Q = apply(Q, 2, num))
}
out$dqn <- list(
  g10 = solve_mdp(0.95, 0.10),
  g00 = solve_mdp(0.90, 0.00),
  g50 = solve_mdp(0.95, 0.50)
)
# k sweeps of value iteration from V0 = 0 (epsilon tiny so that max_iter binds)
sweeps <- function(k, d) {
  vi <- suppressWarnings(
    mdp_value_iteration(P, Rm, d, epsilon = 1e-300, max_iter = k, V0 = rep(0, nS)))
  list(k = k, iter = vi$iter, V = num(vi$V), policy = vi$policy - 1)
}
out$dqn_sweeps <- list(k3 = sweeps(3, 0.95 * 0.9), k10 = sweeps(10, 0.95 * 0.9))

# ---- counterfactual policy value ---------------------------------------
cp <- read.csv(file.path(fx, "causal_rl_core_cpo.csv"))
fit <- lm(r ~ s + a, data = cp)
cf_value <- function(a_new) {
  mean(predict(fit, newdata = data.frame(s = cp$s, a = a_new)) + residuals(fit))
}
pol <- list(linear = 0.3 + 0.5 * cp$s, zero = rep(0, nrow(cp)), logged = cp$a)
out$cpo <- lapply(pol, function(a_new) {
  list(logged = num(mean(cp$r)), target = num(cf_value(a_new)),
       improvement = num(cf_value(a_new) - mean(cp$r)))
})
out$cpo$n <- nrow(cp)

# ---- linear structural MDP ----------------------------------------------
sm <- read.csv(file.path(fx, "causal_rl_core_smdp.csv"))
fit_smdp <- function(d) {
  tr <- lm(cbind(ns1, ns2) ~ 0 + s1 + s2 + a, data = d)
  rw <- lm(r ~ 0 + s1 + s2 + a, data = d)
  C <- coef(tr)                       # rows s1, s2, a; columns ns1, ns2
  A <- t(C[c("s1", "s2"), ]); B <- t(C["a", , drop = FALSE])
  # rollout from (1, -1) under a = -0.5 s1 + 0.25 s2, horizon 6
  s <- c(1, -1); states <- list(num(s)); acts <- c(); rews <- c()
  for (h in 1:6) {
    a <- -0.5 * s[1] + 0.25 * s[2]
    rews <- c(rews, sum(coef(rw) * c(s, a)))
    s <- as.numeric(A %*% s + B * a)
    states[[h + 1]] <- num(s); acts <- c(acts, a)
  }
  list(n = nrow(d), A = apply(A, 2, num), B = num(B), reward_coef = num(coef(rw)),
       rollout = list(states = do.call(rbind, states), actions = num(acts),
                      rewards = num(rews)))
}
out$smdp_explicit <- fit_smdp(sm)
# next state derived by shifting within the trajectory (last step dropped)
so <- sm[order(sm$traj, sm$t), ]
lead <- function(v, g) ave(v, g, FUN = function(z) c(z[-1], NA))
so$ns1 <- lead(so$s1, so$traj); so$ns2 <- lead(so$s2, so$traj)
out$smdp_derived <- fit_smdp(so[!is.na(so$ns1), ])

out$versions <- list(R = R.version.string,
                     MDPtoolbox = as.character(packageVersion("MDPtoolbox")))
writeLines(toJSON(out, auto_unbox = TRUE, pretty = TRUE, digits = NA),
           file.path(fx, "causal_rl_core_R.json"))
cat("wrote causal_rl_core_R.json\n")
