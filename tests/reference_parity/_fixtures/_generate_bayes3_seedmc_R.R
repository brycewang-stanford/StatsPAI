# Third Bayesian seed-replication round, R side (parity round 2026-12-20,
# package blocked). K = 20 runs per model on the committed data, seeds
# 1000 + 100000 k; posterior mean and sd of every parameter per run. The
# protocol and the margins are in _generate_bayes3_seedmc_py.py and were
# written before either side was run.
#
#   R_LIBS=~/.statspai-rlib-pc-blocked:~/.statspai-rlib-pc-bayes2:~/.statspai-rlib-pc-epi \
#     Rscript _generate_bayes3_seedmc_R.R [case ...]
#
# bsts 0.9.11, monomvn 1.9.21, bayesreg 1.3, bayesm 3.1.7, PStrata 1.0.1 and
# bsynth 1.0 are run as packages (the GPL ones as black boxes, never read).
# The two models at the bottom (JAGS and Stan) were written for this study from
# the docstrings of sp.bayes_method_comparison and sp.bayes_principal_strat:
# the reference there is the general-purpose sampler, not a packaged method.
suppressMessages(library(jsonlite))
args <- commandArgs(FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
want <- commandArgs(TRUE)
K <- as.integer(Sys.getenv("BAYES3_K", "20"))
out_dir <- Sys.getenv("BAYES3_OUT", here)
seeds <- 1000 + 100000 * (1:K)
rd <- function(name) read.csv(file.path(here, paste0("bayes3_", name, ".csv")))
quiet <- function(e) { sink(tempfile()); on.exit(sink()); suppressMessages(e) }

cell <- c("complier0", "complier1", "never", "always")
both <- function(s) as.vector(rbind(paste0(s, ":Intercept"), paste0(s, ":x")))

run <- function(case, packages, draw) {
  if (length(want) && !(case %in% want)) return(invisible())
  mean <- sd <- NULL
  for (k in 1:K) {
    set.seed(seeds[k])
    m <- draw(seeds[k])
    mean <- rbind(mean, colMeans(m)); sd <- rbind(sd, apply(m, 2, sd))
  }
  versions <- c(list(R = R.version.string),
                sapply(packages, function(p) as.character(packageVersion(p)),
                       simplify = FALSE))
  if ("rjags" %in% packages)
    versions$JAGS <- as.character(rjags::jags.version())
  out <- list(versions = versions, design = list(K = K, seeds = seeds),
              names = colnames(m), mean = unname(mean), sd = unname(sd))
  writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
             file.path(out_dir, paste0("bayes3_", case, "_R.json")))
  cat(case, "done\n")
}

# ---- local level: both variances IG(2, 2 g^2), first level N(3, 100^2) ------
# bsts puts the initial prior on the level of the first date, sp.bayes_ucm on
# the date before it: the prior variances differ by sigma_trend^2 in 10^4.
run("ucm", "bsts", function(seed) {
  y <- rd("local_level")$y
  ss <- bsts::AddLocalLevel(list(), y, sigma.prior = Boom::SdPrior(0.5, 4),
    initial.state.prior = Boom::NormalPrior(3, 100))
  f <- bsts::bsts(y, ss, prior = Boom::SdPrior(1, 4), niter = 22000, ping = 0,
                  seed = seed)
  s <- f$state.contributions[, 1, c(20, 60, 120)]
  colnames(s) <- paste0("level[", c(20, 60, 120), "]")
  cbind(sigma_irregular = f$sigma.obs, sigma_trend = f$sigma.level, s)[-(1:2000), ]
})

# ---- Bayesian lasso: monomvn scales the regressors to unit norm, so its ----
# lambda^2 is ours over n - 1, and so is its Gamma(2, rate 0.1) prior
run("lasso", "monomvn", function(seed) {
  d <- rd("regression"); n <- nrow(d)
  f <- monomvn::blasso(as.matrix(d[, 1:4]), d$y, T = 11000, thin = 1, RJ = FALSE,
    rd = c(2, 0.1 * (n - 1)), ab = c(2, 2), verb = 0)
  m <- cbind(f$mu, f$beta, f$s2, 0.5 * log(f$lambda2 * (n - 1)))
  colnames(m) <- c("Intercept", "a", "b", "c", "d", "sigma2", "log(lam)")
  m[-(1:1000), ]
})

# ---- horseshoe: p(sigma^2) = 1 / sigma^2, regressors of unit norm ----------
run("horseshoe", "bayesreg", function(seed) {
  d <- rd("regression"); n <- nrow(d)
  f <- bayesreg::bayesreg(y ~ ., d, prior = "hs", n.samples = 20000,
    burnin = 2000, thin = 1, n.cores = 1)
  m <- cbind(drop(f$beta0), t(f$beta), drop(f$sigma2),
             0.5 * log(drop(f$tau2) / (n - 1)))
  colnames(m) <- c("Intercept", "a", "b", "c", "d", "sigma2", "log(tau)")
  m
})

# ---- mixture of two normals, ordered by their means in every draw ----------
run("mixture", "bayesm", function(seed) {
  y <- rd("mixture")$y
  f <- quiet(bayesm::rnmixGibbs(Data = list(y = matrix(y)),
    Prior = list(Mubar = matrix(0), A = matrix(1 / 20), nu = 4, V = matrix(4),
                 a = c(2, 2), ncomp = 2),
    Mcmc = list(R = 11000, keep = 1, nprint = 0)))$nmix
  get <- function(h) t(sapply(f$compdraw, function(c) c(h(c[[1]]), h(c[[2]]))))
  mu <- get(function(c) c$mu); s2 <- get(function(c) 1 / c$rooti^2)
  o <- mu[, 1] <= mu[, 2]
  sorted <- function(m) cbind(ifelse(o, m[, 1], m[, 2]), ifelse(o, m[, 2], m[, 1]))
  m <- cbind(sorted(f$probdraw), sorted(mu), sorted(s2))[, c(1, 2, 3, 5, 4, 6)]
  colnames(m) <- c("weight[1]", "weight[2]", "comp1:Intercept", "comp1:sigma2",
                   "comp2:Intercept", "comp2:sigma2")
  m[-(1:1000), ]
})

# ---- principal strata, binary outcome: PStrata -----------------------------
# compliers come first, so they are the reference of the stratum logit as in
# sp.bayes_principal_strat; all coefficients N(0, 2.5^2)
run("strata_binary", c("PStrata", "rstan"), function(seed) {
  suppressMessages(library(PStrata))
  d <- rd("strata")
  if (is.null(getOption("bayes3_ps")))
    options(bayes3_ps = PStrataModel(S.formula = z + w ~ x, Y.formula = b ~ x,
      Y.family = binomial(link = "logit"),
      strata = c(c = "01", n = "00", a = "11"), ER = c("n", "a"),
      prior_intercept = prior_normal(0, 2.5),
      prior_coefficient = prior_normal(0, 2.5)))
  f <- quiet(fit(getOption("bayes3_ps"), data = d, chains = 1, iter = 4000,
                 warmup = 1000, seed = seed, refresh = 0))
  e <- estimate(f)$outcome_array
  s <- rstan::extract(f$stanfit)
  G <- s$beta_G  # draws x (complier z=0, complier z=1, never, always) x terms
  m <- cbind(e[1, 2, ] - e[1, 1, ],
             s$beta_S[, 1, ], s$beta_S[, 2, ], G[, 1, ], G[, 2, ], G[, 3, ], G[, 4, ])
  colnames(m) <- c("cace_super", both(c("never", "always")), both(paste0("y_", cell)))
  m
})

# ---- synthetic control: bsynth ---------------------------------------------
# weights uniform on the simplex, sigma ~ N+(0, 1), both for series that bsynth
# standardises by their pre-period mean and sd; the committed series already
# have mean 0 and sd 1, so its posterior is that of prior_noise = 1 here
run("synth", c("bsynth", "rstan"), function(seed) {
  suppressMessages(library(bsynth))
  d <- rd("panel")
  f <- bayesianSynth$new(data = d, time = time, id = unit, treated = d,
                         outcome = y)
  quiet(f$fit(chains = 1, iter = 6000, warmup = 1000, seed = seed, refresh = 0))
  e <- rstan::extract(f$.__enclos_env__$private$fitted)
  post <- d$y[d$unit == "TR" & d$time >= 20]
  m <- cbind(mean(post) - rowMeans(e$y_pred), e$sigma, e$beta)
  colnames(m) <- c("att", "sigma", "w1", "w2", "w3")
  m
})

# ---- two measurement methods: JAGS -----------------------------------------
compare <- "model {
  for (i in 1:N) {
    M[i, 1:2] ~ dmnorm(mu[i, 1:2], Omega)
    mu[i, 1] <- v[g[i]]
    mu[i, 2] <- t[g[i]]
  }
  # t = intercept + slope v + w, the form in which JAGS mixes
  for (s in 1:S) {
    v[s] ~ dnorm(mean_true, pv)
    t[s] ~ dnorm(intercept + slope * v[s], pw)
  }
  intercept ~ dnorm(0, 0.01)
  slope ~ dnorm(0, 0.25)
  mean_true ~ dnorm(0, 0.01)
  pv ~ dgamma(2, 1)
  pw ~ dgamma(2, 1)
  Omega ~ dwish(R, 4)
  Sigma <- inverse(Omega)
  sd_true <- 1 / sqrt(pv)
  sd_subject <- 1 / sqrt(pw)
  sd_reference <- sqrt(Sigma[1, 1])
  sd_method <- sqrt(Sigma[2, 2])
  rho <- Sigma[1, 2] / (sd_reference * sd_method)
}"
run("methods", "rjags", function(seed) {
  d <- rd("methods")
  rjags::load.module("glm", quiet = TRUE)
  j <- quiet(rjags::jags.model(textConnection(compare),
    data = list(M = cbind(d$old, d$new), g = d$id, N = nrow(d), S = 30,
                R = diag(2)),
    inits = list(.RNG.name = "base::Mersenne-Twister", .RNG.seed = seed),
    n.adapt = 1000, quiet = TRUE))
  update(j, 2000, progress.bar = "none")
  nm <- c("intercept", "slope", "mean_true", "sd_true", "sd_subject",
          "sd_reference", "sd_method", "rho")
  s <- rjags::coda.samples(j, nm, n.iter = 40000, thin = 2, progress.bar = "none")
  as.matrix(s)[, nm]
})

# ---- principal strata, normal outcome: Stan, strata summed out -------------
strata <- "data {
  int n;
  array[n] int z;
  array[n] int w;
  vector[n] x;
  vector[n] y;
}
parameters {
  vector[2] never;
  vector[2] always;
  matrix[4, 2] b;            // complier z=0, complier z=1, never, always
  vector<lower=0>[4] s2;
}
transformed parameters {
  matrix[n, 3] lp;           // log joint of stratum (c, n, a) and the data
  for (i in 1:n) {
    vector[3] eta = [0, never[1] + never[2] * x[i], always[1] + always[2] * x[i]]';
    array[3] int k = {1 + z[i], 3, 4};
    array[3] int takes = {z[i], 0, 1};
    eta = log_softmax(eta);
    for (g in 1:3)
      lp[i, g] = takes[g] == w[i]
        ? eta[g] + normal_lpdf(y[i] | b[k[g], 1] + b[k[g], 2] * x[i], sqrt(s2[k[g]]))
        : negative_infinity();
  }
}
model {
  never ~ normal(0, 2.5);
  always ~ normal(0, 2.5);
  to_vector(b) ~ normal(0, 2.5);
  s2 ~ inv_gamma(3, 1);
  for (i in 1:n) target += log_sum_exp(lp[i]);
}
generated quantities {
  real cace;
  real cace_super;
  vector[3] share = rep_vector(0, 3);
  {
    real num = 0;
    real den = 0;
    real total = 0;
    for (i in 1:n) {
      vector[3] p = softmax([0, never[1] + never[2] * x[i],
                             always[1] + always[2] * x[i]]');
      vector[2] m = b[1:2, 1] + b[1:2, 2] * x[i];
      int g = categorical_rng(softmax(lp[i]'));
      num += p[1] * (m[2] - m[1]);
      den += p[1];
      share[g] += 1.0 / n;
      if (g == 1) {
        real other = normal_rng(m[2 - z[i]], sqrt(s2[2 - z[i]]));
        total += z[i] == 1 ? y[i] - other : other - y[i];
      }
    }
    cace_super = num / den;
    cace = total / (n * share[1]);
  }
}"
run("strata_normal", "rstan", function(seed) {
  if (is.null(getOption("bayes3_sm")))
    options(bayes3_sm = rstan::stan_model(model_code = strata))
  d <- rd("strata")
  f <- rstan::sampling(getOption("bayes3_sm"),
    data = list(n = nrow(d), z = d$z, w = d$w, x = d$x, y = d$y),
    chains = 1, iter = 4000, warmup = 1000, seed = seed, refresh = 0,
    pars = c("lp"), include = FALSE)
  e <- rstan::extract(f)
  b <- e$b
  m <- cbind(e$cace, e$cace_super, e$share, e$never, e$always,
             b[, 1, ], b[, 2, ], b[, 3, ], b[, 4, ], sqrt(e$s2))
  colnames(m) <- c("cace", "cace_super", "share_complier", "share_never",
                   "share_always", both(c("never", "always")),
                   both(paste0("y_", cell)), paste0("sigma_", cell))
  m
})
