# Seed-replication study of Bayesian models that no package ships, reference
# side (parity round 2 of 2026-12-20, line seed3). K = 20 runs per model on the
# committed data, seeds 1000 + 100000 k; posterior mean and sd of every
# parameter per run. The protocol and the margins are in
# _generate_bayescomp_py.py and were written before either side was run.
#
#   Rscript _generate_bayescomp_R.R [case ...]
#
# The Stan programs below were written for this study from the likelihood and
# the priors that the StatsPAI docstrings state, where possible in another
# form than the StatsPAI code: the two errors of the IV and fuzzy RD models are
# one bivariate normal, the latent U_D of the Heckman-Vytlacil model is
# integrated out by quadrature, the ARMA likelihood is a dense multivariate
# normal. The reference is the general-purpose sampler, not a packaged method.
# Only ppc and kfold use a package: rstanarm::posterior_predict and
# rstanarm::kfold under the default priors.
suppressMessages({library(jsonlite); library(rstan)})
args <- commandArgs(FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
want <- commandArgs(TRUE)
out_dir <- Sys.getenv("BAYESCOMP_OUT", here)
seeds <- 1000 + 100000 * (1:20)
if (nzchar(Sys.getenv("BAYESCOMP_SEEDS")))
  seeds <- as.numeric(strsplit(Sys.getenv("BAYESCOMP_SEEDS"), " ")[[1]])
K <- length(seeds)
# the second study of the one case whose sampler was changed (see the protocol)
seeds_of <- function(case) if (case == "nhlogit" && !nzchar(Sys.getenv("BAYESCOMP_SEEDS")))
  1000 + 100000 * (21:40) else seeds
rd <- function(name) read.csv(file.path(here, paste0("bayescomp_", name, ".csv")))
quiet <- function(e) { sink(tempfile()); on.exit(sink()); suppressWarnings(suppressMessages(e)) }

run <- function(case, draw, packages = "rstan") {
  if (length(want) && !(case %in% want)) return(invisible())
  mean <- sd <- NULL
  seeds <- seeds_of(case)
  for (k in 1:K) {
    set.seed(seeds[k])
    m <- draw(seeds[k])
    if (is.list(m)) {  # moments, sd NA where there is none
      mean <- rbind(mean, m$mean); sd <- rbind(sd, m$sd); nm <- names(m$mean)
    } else {
      mean <- rbind(mean, colMeans(m)); sd <- rbind(sd, apply(m, 2, sd)); nm <- colnames(m)
    }
  }
  out <- list(versions = c(list(R = R.version.string),
                sapply(packages, function(p) as.character(packageVersion(p)), simplify = FALSE)),
              design = list(K = K, seeds = seeds),
              names = nm, mean = unname(mean), sd = unname(sd))
  writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE, na = "null"),
             file.path(out_dir, paste0("bayescomp_", case, "_R.json")))
  cat(case, "done\n")
}

models <- new.env()
stan <- function(name, code, data, seed, pars, iter = 5000, warmup = 1000,
                 init = "random") {
  if (is.null(models[[name]])) models[[name]] <- stan_model(model_code = code)
  f <- quiet(sampling(models[[name]], data = data, chains = 1, iter = iter,
                      warmup = warmup, seed = seed, refresh = 0, pars = pars, init = init,
                      control = list(adapt_delta = 0.9)))
  if (Sys.getenv("BAYESCOMP_VERBOSE") != "") print(f, digits = 3)
  as.matrix(f)[, seq_len(ncol(as.matrix(f)) - 1), drop = FALSE]  # without lp__
}

# ---- linear IV: (v, eps) bivariate normal -----------------------------------
# cov(v, eps) = rho sigma_v^2, var(eps) = rho^2 sigma_v^2 + sigma_eps^2
pair <- "functions {  // rows of errors, mean zero, covariance L L'
  real bivariate_normal(matrix e, matrix L) {
    return -rows(e) * sum(log(diagonal(L))) - 0.5 * sum(square(mdivide_left_tri_low(L, e')));
  }
}
"
iv <- paste0(pair, "data {
  int n; int kz; int kx; int km;
  vector[n] y; vector[n] d; matrix[n, kz] Z; matrix[n, kx] X; matrix[n, km] M;
  real late0; real<lower=0> s_late; real<lower=0> s_hte;
  real<lower=0> s_first; real<lower=0> s_coef; real<lower=0> s_noise;
}
transformed data {
  matrix[n, km] Mc;
  for (j in 1:km) Mc[, j] = M[, j] - mean(M[, j]);
}
parameters {
  real pi0; vector[kz] piz; vector[kx] pix; real<lower=0> sigma_v;
  real alpha; real late; vector[km] hte; vector[kx] bx; real rho;
  real<lower=0> sigma_eps;
}
model {
  vector[n] v = d - (pi0 + Z * piz + X * pix);
  vector[n] eps = y - (alpha + (late + Mc * hte) .* d + X * bx);
  target += bivariate_normal(append_col(v, eps), [[sigma_v, 0], [rho * sigma_v, sigma_eps]]);
  pi0 ~ normal(0, s_first); piz ~ normal(0, s_first); pix ~ normal(0, s_first);
  alpha ~ normal(0, s_coef); bx ~ normal(0, s_coef); rho ~ normal(0, s_coef);
  late ~ normal(late0, s_late); hte ~ normal(0, s_hte);
  sigma_v ~ normal(0, s_noise); sigma_eps ~ normal(0, s_noise);
}")
iv_draws <- function(seed, y, z, m, prior) {
  d <- rd("endogenous"); n <- nrow(d)
  names(prior) <- c("late0", "s_late", "s_hte", "s_first", "s_coef", "s_noise")
  s <- stan("iv", iv, c(list(n = n, kz = length(z), kx = 1, km = length(m), y = d[[y]],
      d = d$d, Z = as.matrix(d[z]), X = as.matrix(d["x"]), M = as.matrix(d[m])),
      as.list(prior)), seed,
    c("pi0", "piz", "pix", "sigma_v", "alpha", "bx", "rho", "sigma_eps", "late",
      if (length(m)) "hte"))
  colnames(s) <- c("pi_intercept", paste0("pi_", z), "pi_x", "sigma_v", "alpha",
    "beta_x", "rho", "sigma_eps", "late", if (length(m)) paste0("slope_", m))
  s
}
run("iv", function(seed)
  iv_draws(seed, "y", c("z1", "z2"), character(0), c(0, 10, 1, 5, 10, 5)))
run("iv_prior", function(seed)
  iv_draws(seed, "y", "z1", character(0), c(0.5, 0.15, 1, 0.3, 0.4, 0.2)))
run("hte", function(seed)
  iv_draws(seed, "yh", c("z1", "z2"), "m", c(0.5, 0.3, 0.1, 0.8, 0.8, 0.4)))

# ---- difference in differences ----------------------------------------------
did <- "data {
  int n; int units; int times; int cohorts;
  vector[n] y; vector[n] treat; vector[n] post; vector[n] x;
  array[n] int u; array[n] int t; array[n] int g;
  int<lower=0, upper=1> effects;
  real m_tau; real<lower=0> s_tau; real<lower=0> s_u; real<lower=0> s_t;
  real<lower=0> s_coef; real<lower=0> s_noise;
}
parameters {
  real a; real b_treat; real b_post; real bx; vector[cohorts] tau;
  real<lower=0> sigma; real<lower=0> sigma_unit; real<lower=0> sigma_time;
  vector[units] zu; vector[times] zt;   // standardised random effects
}
model {
  vector[n] mu = a + b_treat * treat + bx * x + tau[g] .* treat .* post;
  if (effects) mu += sigma_unit * zu[u] + sigma_time * zt[t];
  else mu += b_post * post;
  y ~ normal(mu, sigma);
  a ~ normal(0, s_coef); b_treat ~ normal(0, s_coef); b_post ~ normal(0, s_coef);
  bx ~ normal(0, s_coef); tau ~ normal(m_tau, s_tau);
  sigma ~ normal(0, s_noise); sigma_unit ~ normal(0, s_u); sigma_time ~ normal(0, s_t);
  zu ~ std_normal(); zt ~ std_normal();
}"
did_data <- function(effects, g, prior) {
  d <- rd("panel")
  names(prior) <- c("m_tau", "s_tau", "s_u", "s_t", "s_coef", "s_noise")
  c(list(n = nrow(d), units = 24, times = 8, cohorts = max(g(d)), y = d$y,
         treat = d$treat, post = d$post, x = d$x, u = d$unit + 1, t = d$time + 1,
         g = g(d), effects = effects), as.list(prior))
}
run("did", function(seed) {
  s <- stan("did", did, did_data(0, function(d) rep(1, nrow(d)),
                                 c(0.2, 0.3, 1, 1, 0.8, 0.5)), seed,
            c("a", "b_treat", "b_post", "bx", "sigma", "tau"))
  # one cohort: a vector of length one
  colnames(s) <- c("intercept", "treat", "post", "x", "sigma", "att")
  s
})
run("did_panel", function(seed) {
  d <- rd("panel")
  s <- stan("did", did, did_data(1, function(d) match(d$cohort, c(-1, 4, 6)),
                                 c(0.2, 0.6, 0.5, 0.3, 1.5, 2)), seed,
            c("a", "b_treat", "bx", "sigma", "sigma_unit", "sigma_time", "tau"))
  colnames(s) <- c("intercept", "treat", "x", "sigma", "sigma_unit", "sigma_time",
                   "tau[-1]", "tau[4]", "tau[6]")
  w <- tapply(d$treat * d$post, d$cohort, sum)
  cbind(s, att = drop(s[, 7:9] %*% (w / sum(w))))
})

# ---- fuzzy RD: (eps_D, eps_Y) bivariate normal ------------------------------
rdd <- paste0(pair, "data {
  int n; int k;
  vector[n] y; vector[n] d; vector[n] above; matrix[n, k] P;
  real<lower=0> s_slope; real<lower=0> s_noise;
  int<lower=0, upper=1> on; real m_late; real<lower=0> s_late;
}
parameters {
  real a_Y; real itt_Y; vector[k] bY; real a_D; real itt_D; vector[k] bD;
  real lambda; real<lower=0> sigma_Y; real<lower=0> sigma_D;
}
transformed parameters { real late = itt_Y / itt_D; }
model {
  vector[n] eD = d - (a_D + itt_D * above + P * bD);
  vector[n] eY = y - (a_Y + itt_Y * above + P * bY);
  target += bivariate_normal(append_col(eD, eY), [[sigma_D, 0], [lambda * sigma_D, sigma_Y]]);
  a_Y ~ normal(0, s_slope); itt_Y ~ normal(0, s_slope); bY ~ normal(0, s_slope);
  a_D ~ normal(0, s_slope); itt_D ~ normal(0, s_slope); bD ~ normal(0, s_slope);
  lambda ~ normal(0, s_slope);
  sigma_Y ~ normal(0, s_noise); sigma_D ~ normal(0, s_noise);
  if (on) target += normal_lpdf(late | m_late, s_late);
}")
rdd_draws <- function(seed, poly, prior, on) {
  d <- rd("fuzzy"); d <- d[abs(d$x) <= 0.8, ]
  above <- as.numeric(d$x >= 0)
  P <- outer(d$x, 1:poly, "^"); P <- cbind(P, above * P)
  names(prior) <- c("s_slope", "s_noise", "m_late", "s_late")
  s <- stan("rdd", rdd, c(list(n = nrow(d), k = 2 * poly, y = d$y, d = d$d,
      above = above, P = P, on = on), as.list(prior)), seed,
    c("a_Y", "itt_Y", "a_D", "itt_D", "lambda", "sigma_Y", "sigma_D", "late", "bY", "bD"),
    # the prior on the ratio is a wall at itt_D = 0: start on the side of the data
    init = list(list(a_Y = 0, itt_Y = 0.5, bY = rep(0, 2 * poly), a_D = 0, itt_D = 0.5,
                     bD = rep(0, 2 * poly), lambda = 0, sigma_Y = 1, sigma_D = 1)))
  colnames(s) <- c("a_Y", "itt_Y", "a_D", "itt_D", "lambda", "sigma_Y", "sigma_D", "late",
                   paste0("poly_Y", 1:(2 * poly)), paste0("poly_D", 1:(2 * poly)))
  s
}
run("fuzzy", function(seed) rdd_draws(seed, 1, c(10, 5, 0, 10), 0))
run("fuzzy_prior", function(seed) rdd_draws(seed, 2, c(2, 0.2, 0.8, 0.3), 1))

# ---- marginal treatment effects ---------------------------------------------
# the average of the curve over the reporting grid, the curve, and the effects
# on the treated (U_D < p) and the untreated by numerical integration
grid <- c(0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95)
abscissa <- list(uniform = identity, normal = qnorm)
power_integral <- function(p, k, a)  # int_0^p a(u)^k du
  vapply(p, function(q) integrate(function(u) a(u)^k, 0, q, rel.tol = 1e-10)$value, 0)
effects <- function(b, p, scale) {
  a <- abscissa[[scale]]; k <- seq_len(ncol(b)) - 1
  curve <- b %*% t(outer(a(grid), k, "^"))
  h <- diff(grid)
  w <- (c(h, 0) + c(0, h)) / 2
  below <- sapply(k, function(j) mean(power_integral(p, j, a)))
  all <- sapply(k, function(j) power_integral(1, j, a))
  out <- cbind(curve %*% w / sum(w), b %*% below / mean(p),
               b %*% (all - below) / mean(1 - p), curve[, c(2, 4, 6)])
  colnames(out) <- c("ate", "att", "atu", "mte(0.1)", "mte(0.5)", "mte(0.9)")
  out
}
mte <- "data {
  int n; int k; vector[n] y; vector[n] x; matrix[n, k] W;
  real<lower=0> s_coef; real<lower=0> s_mte; real<lower=0> s_noise;
}
parameters { real alpha; real bx; vector[k] b; real<lower=0> sigma_eps; }
model {
  y ~ normal(alpha + bx * x + W * b, sigma_eps);
  alpha ~ normal(0, s_coef); bx ~ normal(0, s_coef); b ~ normal(0, s_mte);
  sigma_eps ~ normal(0, s_noise);
}"
run("mte", function(seed) {
  d <- rd("selection")
  p <- fitted(glm(d ~ z + x, binomial, d, epsilon = 1e-12))
  s <- stan("mte", mte, list(n = nrow(d), k = 3, y = d$y, x = d$x,
      W = sapply(0:2, function(j) power_integral(p, j, identity)),
      s_coef = 10, s_mte = 5, s_noise = 5), seed, c("alpha", "bx", "b", "sigma_eps"))
  colnames(s) <- c("alpha", "beta_x", "b0", "b1", "b2", "sigma_eps")
  cbind(s, effects(s[, 3:5], p, "uniform"))
})

# kind 1: local IV, linear on the probit scale; kind 2: the trivariate normal
# model given D; kind 3: the latent U_D integrated out with 8 Gauss-Legendre
# nodes on [0, p] (treated) or [p, 1] (untreated)
joint <- "data {
  int n; int kind; int q; row_vector[q] node; vector[q] weight;
  vector[n] y; array[n] int d; vector[n] z; vector[n] x;
  real<lower=0> s_coef; real<lower=0> s_mte; real<lower=0> s_noise;
}
transformed data { vector[n] D = to_vector(d); }
parameters {
  real pi0; real piz; real pix; real alpha; real bx; vector[2] b; real extra;
  real<lower=0> sigma_eps;
}
model {
  vector[n] eta = pi0 + piz * z + pix * x;
  vector[n] p = inv_logit(eta);
  vector[n] m = alpha + bx * x;
  d ~ bernoulli_logit(eta);
  if (kind < 3) {
    vector[n] f = exp(-0.5 * square(inv_Phi(p))) / sqrt(2 * pi());
    if (kind == 1) m += b[1] * p - b[2] * f;
    // b = (beta_D, sigma_1V), extra = sigma_0V
    else m += D .* (b[1] - b[2] * f ./ p) + (1 - D) .* (extra * f ./ (1 - p));
    y ~ normal(m, sigma_eps);
  } else {
    matrix[n, q] U = (D .* p) * node + (1 - D) * node + ((1 - D) .* p) * (1 - node);
    matrix[n, q] R = rep_matrix(y - m - D * b[1] + extra * 0.5, q)
                     - extra * U - b[2] * diag_pre_multiply(D, U);
    target += sum(log(exp(-0.5 * square(R / sigma_eps)) * weight)) - n * log(sigma_eps);
  }
  pi0 ~ normal(0, s_coef); piz ~ normal(0, s_coef); pix ~ normal(0, s_coef);
  alpha ~ normal(0, s_coef); bx ~ normal(0, s_coef);
  b ~ normal(0, s_mte); extra ~ normal(0, s_mte); sigma_eps ~ normal(0, s_noise);
}"
gauss <- function(q) {  # Gauss-Legendre on [0, 1], Golub and Welsch
  i <- 1:(q - 1); J <- matrix(0, q, q); off <- i / sqrt(4 * i^2 - 1)
  J[cbind(i, i + 1)] <- off; J[cbind(i + 1, i)] <- off
  e <- eigen(J, symmetric = TRUE)
  list(node = (e$values + 1) / 2, weight = e$vectors[1, ]^2)
}
joint_draws <- function(seed, kind, prior, scale) {
  d <- rd("selection"); g <- gauss(8)
  if (kind == 3) d <- d[1:200, ]
  names(prior) <- c("s_coef", "s_mte", "s_noise")
  s <- stan("joint", joint, c(list(n = nrow(d), kind = kind, q = 8, node = g$node,
      weight = g$weight, y = d$y, d = d$d, z = d$z, x = d$x), as.list(prior)), seed,
    c("alpha", "bx", "sigma_eps", "b", "pi0", "piz", "pix", "extra"),
    iter = if (kind == 3) 3500 else 5000)
  colnames(s) <- c("alpha", "beta_x", "sigma_eps", "b0", "b1", "pi_intercept", "pi_z",
                   "pi_x", "extra")
  if (kind == 2) {
    s <- cbind(s, sigma_1V = s[, "b1"], sigma_0V = s[, "extra"])
    s[, "b1"] <- s[, "sigma_1V"] - s[, "sigma_0V"]
  }
  if (kind == 3) s <- cbind(s, b_sel = s[, "extra"])
  c3 <- colMeans(s[, c("pi_intercept", "pi_z", "pi_x")])
  p <- plogis(drop(cbind(1, d$z, d$x) %*% c3))
  cbind(s[, colnames(s) != "extra"], effects(s[, c("b0", "b1")], p, scale))
}
run("mte_joint", function(seed) joint_draws(seed, 1, c(1.5, 0.8, 0.5), "normal"))
run("mte_normal", function(seed) joint_draws(seed, 2, c(2, 1, 0.5), "normal"))
run("mte_latent", function(seed) joint_draws(seed, 3, c(2, 1, 0.5), "uniform"))

# ---- ARMA(1, 1) and ARIMA(2, 1, 0): dense covariance of the series ----------
# and of the three values to forecast
arma <- "functions {
  matrix cov(int n, int ar2, real f1, real f2, real th) {
    vector[n] g;                       // autocovariances, unit innovations
    if (ar2) {
      real r1 = f1 / (1 - f2);
      real r2 = f1 * r1 + f2;
      g[1] = 1 / (1 - f1 * r1 - f2 * r2);
      g[2] = r1 * g[1];
      for (j in 3:n) g[j] = f1 * g[j - 1] + f2 * g[j - 2];
    } else {
      g[1] = (1 + 2 * f1 * th + square(th)) / (1 - square(f1));
      g[2] = (1 + f1 * th) * (f1 + th) / (1 - square(f1));
      for (j in 3:n) g[j] = f1 * g[j - 1];
    }
    matrix[n, n] C;
    for (i in 1:n) for (j in 1:n) C[i, j] = g[abs(i - j) + 1];
    return C;
  }
}
data {
  int n; vector[n] w; int<lower=0, upper=1> ar2;
  real m0; real<lower=0> s0; real<lower=0> a0; real<lower=0> b0;
}
parameters {
  real mu;
  real<lower=-1, upper=1> second;      // MA coefficient, or second AR
  real<lower=(ar2 ? second - 1 : -1), upper=(ar2 ? 1 - second : 1)> f1;
  real<lower=0> sigma2;
}
model {  // uniform over the admissible region
  w ~ multi_normal_cholesky(rep_vector(mu, n), sqrt(sigma2) *
        cholesky_decompose(cov(n, ar2, f1, ar2 ? second : 0, ar2 ? 0 : second)));
  mu ~ normal(m0, s0);
  sigma2 ~ inv_gamma(a0, b0);
}
generated quantities {
  vector[3] ahead;
  {
    matrix[n + 3, n + 3] C = cov(n + 3, ar2, f1, ar2 ? second : 0, ar2 ? 0 : second);
    matrix[3, n] B = mdivide_right_spd(C[n + 1:n + 3, 1:n], C[1:n, 1:n]);
    matrix[3, 3] V = C[n + 1:n + 3, n + 1:n + 3] - B * C[1:n, n + 1:n + 3];
    ahead = multi_normal_rng(mu + B * (w - mu), sigma2 * 0.5 * (V + V'));
  }
}"
arma_draws <- function(seed, w, ar2, prior) {
  names(prior) <- c("m0", "s0", "a0", "b0")
  stan("arma", arma, c(list(n = length(w), w = w, ar2 = ar2), as.list(prior)), seed,
       c("mu", "f1", "second", "sigma2", "ahead"), iter = 4000)
}
ahead <- paste0("forecast[", 1:3, "]")
run("arma", function(seed) {
  s <- arma_draws(seed, rd("arma")$level, 0, c(1, sqrt(0.5), 4, 2))
  colnames(s) <- c("const", "ar.L1", "ma.L1", "sigma2", ahead)
  s
})
run("arima", function(seed) {
  y <- rd("arma")$walk
  s <- arma_draws(seed, diff(y), 1, c(0, sqrt(0.1), 4, 2))
  s[, 5:7] <- tail(y, 1) + t(apply(s[, 5:7], 1, cumsum))
  colnames(s) <- c("const", "ar.L1", "ar.L2", "sigma2", ahead)
  s
})

# ---- posterior predictive p-values and K-fold: rstanarm, default priors -----
# do.call: rstanarm::kfold evaluates the stored call again for every fold
arm <- function(formula, family, d, seed, draws) quiet(do.call(rstanarm::stan_glm,
  list(formula = formula, family = family, data = d, chains = 1,
       iter = 1000 + draws, warmup = 1000, seed = seed, refresh = 0)))
statistics <- list(prop_zero = function(v) mean(v == 0), max = max, sd = sd,
  skew = function(v) mean((v - mean(v))^3) / mean((v - mean(v))^2)^1.5)
run("ppc", function(seed) {
  d <- rd("outcomes"); m <- s <- NULL
  for (y in c("count", "cont")) {
    f <- arm(reformulate(c("x", "g"), y), if (y == "count") poisson() else gaussian(),
             d, seed, 8000)
    yrep <- rstanarm::posterior_predict(f, seed = seed)
    for (nm in names(statistics)[if (y == "count") 1:4 else 2:4]) {
      r <- apply(yrep, 1, statistics[[nm]]); at <- paste0(y, ":", nm)
      m[at] <- mean(r); s[at] <- sd(r)
      m[paste0("p(", at, ")")] <- mean(r >= statistics[[nm]](d[[y]]))
      s[paste0("p(", at, ")")] <- NA
    }
  }
  list(mean = m, sd = s)
}, c("rstanarm", "rstan"))
run("kfold", function(seed) {
  d <- rd("outcomes"); m <- NULL
  for (y in c("bin", "cont")) {
    f <- arm(reformulate(c("x", "g"), y), if (y == "bin") binomial() else gaussian(),
             d, seed, 16000)
    k <- quiet(rstanarm::kfold(f, K = 5, folds = d$fold, cores = 1))
    e <- k$pointwise[, "elpd_kfold"]
    m[paste0(y, ":elpd")] <- k$estimates["elpd_kfold", "Estimate"]
    m[paste0(y, ":se")] <- k$estimates["elpd_kfold", "SE"]
    for (j in 1:5) m[paste0(y, ":fold", j)] <- sum(e[d$fold == j])
  }
  list(mean = m, sd = 0 * m + NA)
}, c("rstanarm", "loo", "rstan"))

# ---- non-homothetic logit: ln u + exp(kappa) u = c by the Lambert function --
nh <- "data {
  int n; int J; matrix[n, J] lp; vector[n] income; matrix[n, J] buy;
}
parameters { row_vector[J - 1] a; row_vector[J] kappa; real g; real ltau; }
transformed parameters { real tau = exp(ltau); }
model {
  matrix[n, J] c = rep_matrix(append_col(0, a), n) + rep_matrix(g * income, J) - lp;
  matrix[n, J] v = tau * (c - lambert_w0(exp(c + rep_matrix(kappa, n))));
  target += sum(buy .* v) - sum(log(exp(v) * rep_vector(1, J)));
  a ~ normal(0, 2); g ~ normal(0, 2);
  kappa ~ normal(-0.5, 1); ltau ~ normal(0.5, 0.5);
}"
# The posterior has a second mode (the order of the kappas and the sign of the
# income coefficient reversed) with about 0.0007 of the mass by
# importance sampling, from which a chain does not come back: start at the highest
# of twenty searches.
run("nhlogit", function(seed) {
  d <- rd("brands")
  wide <- function(v) matrix(d[[v]], ncol = 3, byrow = TRUE)
  data <- list(n = nrow(d) / 3, J = 3, lp = log(wide("price")),
               income = wide("income")[, 1], buy = wide("buy"))
  if (is.null(models$nh)) models$nh <- stan_model(model_code = nh)
  if (is.null(models$nh_start)) {
    tries <- lapply(1:20, function(s) try(quiet(optimizing(models$nh, data,
      seed = s, as_vector = FALSE)), silent = TRUE))
    tries <- Filter(is.list, tries)
    models$nh_start <- tries[[which.max(sapply(tries, `[[`, "value"))]]$par
  }
  s <- stan("nh", nh, data, seed, c("a", "kappa", "g", "tau"),
            init = list(models$nh_start[c("a", "kappa", "g", "ltau")]), iter = 6000)
  colnames(s) <- c("alpha:b", "alpha:c", "kappa:a", "kappa:b", "kappa:c", "lnE:income", "tau")
  s
})
