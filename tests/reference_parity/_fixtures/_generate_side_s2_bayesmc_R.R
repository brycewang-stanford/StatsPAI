# Second side (R) of Bayesian samplers whose other reference is Stata,
# 2026-12-24, line s2. rstan programs written from the likelihood and priors
# the docstrings state, and MCMCpack::MCMCmetrop1R for the user-written
# posterior; twenty seeds 1000 + 100000 k. From the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_side_s2_bayesmc_R.R case [case ...]
# Writes side_s2_bayesmc_<case>_R.csv: seed, name, posterior mean, sd.
suppressMessages(library(rstan))
fx <- "tests/reference_parity/_fixtures/"
want <- commandArgs(TRUE)
K <- as.integer(Sys.getenv("S2_RUNS", "20"))
seeds <- 1000 + 100000 * seq_len(K)
rd <- function(name) read.csv(paste0(fx, name, ".csv"))
run <- function(case, draw) {
  if (!(case %in% want)) return(invisible())
  out <- NULL
  for (s in seeds) {
    m <- draw(s)
    out <- c(out, sprintf("%d,%s,%.17g,%.17g", as.integer(s), colnames(m), colMeans(m),
                          apply(m, 2, sd)))
  }
  writeLines(c("seed,name,mean,sd", out), paste0(fx, "side_s2_bayesmc_", case, "_R.csv"))
}
models <- new.env()
stan_ <- function(name, code, data, seed, pars, names, iter = 5000) {
  if (is.null(models[[name]])) models[[name]] <- stan_model(model_code = code)
  f <- suppressWarnings(sampling(models[[name]], data = data, chains = 1, iter = iter,
         warmup = 1000, seed = seed, refresh = 0, pars = pars,
         control = list(adapt_delta = 0.9)))
  m <- as.matrix(f)
  m <- m[, colnames(m) != "lp__", drop = FALSE]
  stopifnot(ncol(m) == length(names))
  colnames(m) <- names
  m
}

# ---- sharp RD and interrupted time series: normal regressions --------------
reg <- "data { int n; int k; matrix[n, k] X; vector[n] y; }
parameters { vector[k] b; real<lower=0> sigma; }
model { y ~ normal(X * b, sigma); b ~ normal(0, 10); sigma ~ normal(0, 5); }"
b1 <- function() { d <- rd("bayes1_data"); d$t <- seq_len(nrow(d)) - 1; d }
run("rd", function(seed) {
  d <- subset(b1(), abs(x1) <= 1.5); D <- as.numeric(d$x1 >= 0)
  X <- cbind(D, 1, d$x1, D * d$x1)
  stan_("reg", reg, list(n = nrow(d), k = 4, X = X, y = d$y), seed, "b",
        c("tau", "cons", "x", "tx"))[, "tau", drop = FALSE]
})
run("its", function(seed) {
  d <- b1(); post <- as.numeric(d$t >= 35)
  X <- cbind(post, 1, d$t - mean(d$t), post * (d$t - 35))
  stan_("reg", reg, list(n = nrow(d), k = 4, X = X, y = d$y), seed, "b",
        c("level", "cons", "trend", "slope"))[, "level", drop = FALSE]
})

# ---- growth curve ------------------------------------------------------------
nl <- "data { int n; vector[n] age; vector[n] size; }
parameters { real a; real b; real<lower=0.5, upper=1> g; real<lower=0> sigma2; }
model {
  for (i in 1:n) size[i] ~ normal(a - b * pow(g, age[i]), sqrt(sigma2));
  a ~ normal(0, 10); b ~ normal(0, 10); sigma2 ~ inv_gamma(2, 0.05);
}"
run("nl", function(seed) {
  d <- rd("bayes2_seedmc_data")
  stan_("nl", nl, list(n = nrow(d), age = d$age, size = d$size), seed,
        c("a", "b", "g", "sigma2"), c("a", "b", "g", "sigma2"))
})

# ---- a user-written log posterior: MCMCpack ----------------------------------
run("custom", function(seed) {
  d <- rd("bayes2_seedmc_data")
  logpost <- function(theta) {
    eta <- theta[1] + theta[2] * d$x1 + theta[3] * d$x2
    sum(d$b * eta - log1p(exp(eta))) - sum(theta^2) / 200
  }
  sink(tempfile())
  m <- MCMCpack::MCMCmetrop1R(logpost, theta.init = c(0, 0, 0), burnin = 2500,
         mcmc = 40000, thin = 2, tune = 1.5, seed = seed, logfun = TRUE)
  sink()
  m <- as.matrix(m); colnames(m) <- c("_cons", "x1", "x2"); m
})

# ---- piecewise exponential hazards -------------------------------------------
cox <- "data { int n; int J; matrix[n, J] at_risk; matrix[n, J] died; matrix[n, 2] X; }
parameters { vector[2] b; vector<lower=0>[J] h; }
model {
  vector[n] eta = X * b;
  target += sum(died * log(h) + (died * rep_vector(1, J)) .* eta) - sum(exp(eta) .* (at_risk * h));
  b ~ normal(0, 10); h ~ gamma(2, 2);
}"
run("cox", function(seed) {
  d <- rd("bayes3_survival"); lo <- c(0, 0.4, 1); hi <- c(0.4, 1, Inf)
  risk <- sapply(1:3, function(j) pmax(pmin(d$time, hi[j]) - lo[j], 0))
  died <- sapply(1:3, function(j) d$died * (d$time > lo[j] & d$time <= hi[j]))
  stan_("cox", cox, list(n = nrow(d), J = 3, at_risk = risk, died = died,
        X = cbind(d$x, d$z)), seed, c("b", "h"), c("x", "z", "h1", "h2", "h3"))
})

# ---- repeated measures, unstructured covariance ------------------------------
mvn <- "data { int n; vector[n] x; array[n] vector[3] Y; matrix[3, 3] R; }
parameters { real b0; real b1; real b2; cov_matrix[3] S; }
model {
  array[n] vector[3] mu;
  for (i in 1:n) mu[i] = b0 + b2 * x[i] + b1 * [0, 1, 2]';
  Y ~ multi_normal(mu, S);
  S ~ inv_wishart(6, R);
  b0 ~ normal(0, 2); b1 ~ normal(0, 2); b2 ~ normal(0, 2);
}"
run("mvn", function(seed) {
  d <- rd("bayes_mvn_data")
  R <- rbind(c(1, 0.3, 0.2), c(0.3, 2, 0.5), c(0.2, 0.5, 1.5))
  m <- stan_("mvn", mvn, list(n = nrow(d), x = d$x, Y = as.matrix(d[c("y1", "y2", "y3")]),
        R = R), seed, c("b0", "b1", "b2", "S"),
        c("Intercept", "t", "x", outer(0:2, 0:2, function(i, j) paste0("S", i, j))))
  m[, c("Intercept", "t", "x", "S00", "S01", "S02", "S11", "S12", "S22")]
})

# ---- sample selection --------------------------------------------------------
# w = variance left after the projection on the selection error, g the
# covariance: w ~ IG(2, 1), g | w ~ N(0, w), sigma^2 = w + g^2
heckman <- "data { int n; int m; matrix[n, 3] Z; matrix[m, 2] X; vector[m] y;
  array[m] int on; array[n - m] int off; }
parameters { vector[2] b; vector[3] a; real<lower=0> w; real g; }
transformed parameters { real sigma = sqrt(w + square(g)); real rho = g / sigma; }
model {
  vector[m] e = (y - X * b) / sigma;
  target += normal_lpdf(e | 0, 1) - m * log(sigma);
  target += normal_lcdf((Z[on] * a + rho * e) / sqrt(1 - square(rho)) | 0, 1);
  target += normal_lcdf(-(Z[off] * a) | 0, 1);
  b ~ normal(0, 10); a ~ normal(0, 10); w ~ inv_gamma(2, 1); g ~ normal(0, sqrt(w));
}"
run("heckman", function(seed) {
  d <- rd("bayes_heckman_data"); on <- which(d$s == 1)
  stan_("heckman", heckman, list(n = nrow(d), m = length(on), Z = cbind(1, d$x, d$z),
        X = cbind(1, d$x[on]), y = d$y[on], on = on, off = which(d$s == 0)), seed,
        c("b", "a", "sigma", "rho"),
        c("Intercept", "x", "select:Intercept", "select:x", "select:z", "sigma", "rho"))
})

# ---- repeated events in gap time, Weibull hazard, normal frailty -------------
recurrent <- "data { int n; int J; array[n] int id; vector[n] x; vector[n] gap; vector[n] event; }
parameters { real b0; real b1; real<lower=0> v; real<lower=0> tau2; vector[J] r; }
model {
  vector[n] eta = b0 + b1 * x + sqrt(tau2) * r[id];
  target += sum(event .* (log(v) + (v - 1) * log(gap) + eta)) - sum(exp(eta + v * log(gap)));
  b0 ~ normal(0, sqrt(10)); b1 ~ normal(0, sqrt(10)); v ~ gamma(2, 1);
  tau2 ~ inv_gamma(2, 0.5); r ~ std_normal();
}
generated quantities { real sd_f = sqrt(tau2); }"
run("recurrent", function(seed) {
  d <- rd("bayes_recurrent_data")
  stan_("recurrent", recurrent, list(n = nrow(d), J = length(unique(d$id)),
        id = match(d$id, unique(d$id)), x = d$x, gap = d$stop - d$start, event = d$event),
        seed, c("b0", "b1", "v", "sd_f"), c("Intercept", "x", "shape", "sd:frailty"))
})

# ---- ordered treatment, ordered and continuous outcome -----------------------
ordered_y <- "data { int n; vector[n] x; vector[n] z; array[n] int d; array[n] int y; }
parameters {
  real bx; vector[2] delta; real gx; real gz; ordered[2] cd; ordered[2] cy;
  real<lower=-1, upper=1> rho; vector<lower=0, upper=1>[n] u;
}
model {
  for (i in 1:n) {   // the treatment error drawn within its interval (GHK)
    real m = gx * x[i] + gz * z[i];
    real lo = d[i] == 0 ? 0 : Phi(cd[d[i]] - m);
    real hi = d[i] == 2 ? 1 : Phi(cd[d[i] + 1] - m);
    real v = inv_Phi(lo + u[i] * (hi - lo));
    real e = bx * x[i] + (d[i] > 0 ? delta[d[i]] : 0) + rho * v;
    real s = sqrt(1 - square(rho));
    real a = y[i] == 0 ? 0 : Phi((cy[y[i]] - e) / s);
    real b = y[i] == 2 ? 1 : Phi((cy[y[i] + 1] - e) / s);
    target += log(hi - lo) + log(b - a);
  }
  bx ~ normal(0, 10); delta ~ normal(0, 10); gx ~ normal(0, 10); gz ~ normal(0, 10);
  cd ~ normal(0, 10); cy ~ normal(0, 10);
}"
ordered_n <- "data { int n; vector[n] x; vector[n] z; array[n] int d; vector[n] y; }
parameters {
  real b0; real bx; vector[2] delta; real gx; real gz; ordered[2] cd;
  real<lower=-1, upper=1> rho; real<lower=0> sigma2;
}
model {
  real s = sqrt(1 - square(rho));
  for (i in 1:n) {
    real e = (y[i] - b0 - bx * x[i] - (d[i] > 0 ? delta[d[i]] : 0)) / sqrt(sigma2);
    real m = gx * x[i] + gz * z[i] + rho * e;
    real lo = d[i] == 0 ? 0 : Phi((cd[d[i]] - m) / s);
    real hi = d[i] == 2 ? 1 : Phi((cd[d[i] + 1] - m) / s);
    target += log(hi - lo) + normal_lpdf(e | 0, 1) - 0.5 * log(sigma2);
  }
  b0 ~ normal(0, 10); bx ~ normal(0, 10); delta ~ normal(0, 10);
  gx ~ normal(0, 10); gz ~ normal(0, 10); cd ~ normal(0, 10); sigma2 ~ inv_gamma(2, 1);
}"
run("ordered", function(seed) {
  d <- rd("bayes_extensions_data")
  stan_("ordered_y", ordered_y, list(n = nrow(d), x = d$x, z = d$z, d = d$d, y = d$yo),
        seed, c("bx", "delta", "gx", "gz", "cd", "cy", "rho"),
        c("yo:x", "yo:d[1]", "yo:d[2]", "d:x", "d:z", "d:cut1", "d:cut2", "yo:cut1",
          "yo:cut2", "rho"))
})
run("ordered_normal", function(seed) {
  d <- rd("bayes_extensions_data")
  stan_("ordered_n", ordered_n, list(n = nrow(d), x = d$x, z = d$z, d = d$d, y = d$ys),
        seed, c("b0", "bx", "delta", "gx", "gz", "cd", "rho", "sigma2"),
        c("ys:Intercept", "ys:x", "ys:d[1]", "ys:d[2]", "d:x", "d:z", "d:cut1", "d:cut2",
          "rho", "sigma2"))
})
