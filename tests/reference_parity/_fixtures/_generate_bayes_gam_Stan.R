# Long NUTS runs of the additive model of sp.bayes_gam, written from its
# documentation: exponential(1) prior on the sd of the curved part, whose
# penalty is scaled to an average prior variance of one over the sample;
# N(0, 2.5^2) prior on the straight line per unit root mean square and on the
# standardised slope; flat constant.
suppressPackageStartupMessages(library(rstan))
options(mc.cores = 2)
j <- jsonlite::fromJSON("bayes_gam_data.json")
B <- j$basis; S <- crossprod(j$root); n <- nrow(B); m <- ncol(B)
ev <- eigen(S, symmetric = TRUE); r <- m - 1
U <- ev$vectors[, 1:r]; N0 <- ev$vectors[, m]
G <- U %*% diag(1 / ev$values[1:r]) %*% t(U)
avg <- mean(rowSums((B %*% G) * B))
Zr <- B %*% U %*% diag(1 / sqrt(ev$values[1:r] * avg))   # curved part: N(0, sd^2 I)
f0 <- as.vector(B %*% N0); f0 <- f0 / sqrt(mean(f0^2))   # straight line
code <- "
data { int n; int r; array[n] int y; matrix[n, r] Z; vector[n] f0; vector[n] z; real sz; int pois; }
parameters { real a; real b; real l; vector[r] e; real<lower=0> sd_s; }
model { vector[n] eta = a + b * z + l * f0 + sd_s * (Z * e);
  e ~ normal(0, 1); sd_s ~ exponential(1); l ~ normal(0, 2.5); b ~ normal(0, 2.5 / sz);
  if (pois) y ~ poisson_log(eta); else y ~ bernoulli_logit(eta); }
generated quantities { vector[n] eta = a + b * z + l * f0 + sd_s * (Z * e); }"
sm <- stan_model(model_code = code)
out <- list(versions = list(R = R.version.string, rstan = as.character(packageVersion("rstan"))))
for (fam in c("poisson", "binomial")) {
  y <- if (fam == "poisson") j$y else j$b
  f <- sampling(sm, data = list(n = n, r = r, y = y, Z = Zr, f0 = f0, z = j$z, sz = sd(j$z),
    pois = as.integer(fam == "poisson")), chains = 4, iter = 11000, warmup = 1000, seed = 11,
    refresh = 0, control = list(adapt_delta = 0.97))
  s <- summary(f, pars = c("a", "b", "sd_s", "eta[1]", "eta[2]", "eta[3]", "eta[4]", "eta[5]"),
    probs = c(0.025, 0.5, 0.975))$summary
  out[[fam]] <- list(names = rownames(s), mean = unname(s[, "mean"]), se = unname(s[, "se_mean"]),
    sd = unname(s[, "sd"]), median = unname(s[, "50%"]), neff = unname(s[, "n_eff"]))
}
writeLines(jsonlite::toJSON(out, digits = 10, auto_unbox = TRUE), "bayes_gam_Stan.json")
