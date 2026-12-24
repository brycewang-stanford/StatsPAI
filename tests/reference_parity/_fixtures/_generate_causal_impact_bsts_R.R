# sp.causal_impact(method = "bsts") against R bsts with the model
# CausalImpact 1.4.1 builds (2026-12-22). The protocol and the margins are in
# _generate_causal_impact_bsts_py.py and were written before either side was
# run.
#
#   Rscript _generate_causal_impact_bsts_R.R [pins] [study case ...] [screen]
#
# bsts 0.9.11 / Boom 0.9.17 / BoomSpikeSlab 1.2.7 (LGPL) are run as black
# boxes. CausalImpact (Apache-2.0) builds the model in ConstructModel() with
# seed = 1 hard-coded in its bsts() call, so the study rebuilds that call with
# the seed varied (Fit below) and checks first that, at seed 1, the rebuilt
# call reproduces CausalImpact() exactly. The posterior summaries are
# CausalImpact's own CompilePosteriorInferences().
suppressMessages({library(CausalImpact); library(jsonlite)})
args <- commandArgs(FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
want <- commandArgs(TRUE)
K <- as.integer(Sys.getenv("CI_BSTS_K", "20"))
seed0 <- as.integer(Sys.getenv("CI_BSTS_SEED0", "1000"))
seeds <- seed0 + 100000 * (1:K)
niter <- as.integer(Sys.getenv("CI_BSTS_NITER", "10000"))
tag <- Sys.getenv("CI_BSTS_TAG", "")
t0 <- c(ll = 61, reg2 = 71, ss6 = 71, sea7 = 85, sea4d3 = 73)
# nseasons, season.duration (added 2026-12-24)
season <- list(sea7 = c(7, 1), sea4d3 = c(4, 3))
ns <- asNamespace("CausalImpact")

rd <- function(case) {
  d <- read.csv(file.path(here, paste0("ci_bsts_", case, ".csv")))
  zoo(as.matrix(d[, -1, drop = FALSE]), d$t)
}
periods <- function(case, data) list(pre = c(1, t0[[case]] - 1),
                                     post = c(t0[[case]], nrow(data)))

# CausalImpact:::RunWithData + ConstructModel (static regression)
# with bsts's seed as an argument.
Fit <- function(case, seed, niter) {
  data <- rd(case); pp <- periods(case, data)
  time(data) <- seq_len(nrow(data))
  sd.results <- ns$StandardizeAllVariables(data, c(1, diff(pp$pre) + 1))
  dm <- sd.results$data
  window(dm[, 1], start = pp$pre[2] + 1) <- NA
  y <- dm[, 1]
  sdy <- sd(y, na.rm = TRUE)
  sd.prior <- SdPrior(sigma.guess = 0.01 * sdy, upper.limit = sdy,
                      sample.size = ns$kLocalLevelPriorSampleSize)
  ss <- AddLocalLevel(list(), y, sigma.prior = sd.prior)
  if (!is.null(season[[case]]))
    ss <- AddSeasonal(ss, y, nseasons = season[[case]][1],
                      season.duration = season[[case]][2])
  if (ncol(dm) == 1) {
    m <- bsts(y, state.specification = ss, niter = niter, seed = seed, ping = 0,
              model.options = BstsOptions(save.prediction.errors = TRUE),
              max.flips = -1)
  } else {
    m <- bsts(as.formula(paste0(names(dm)[1], " ~ .")), data = dm,
              state.specification = ss,
              expected.model.size = ns$kStaticRegressionExpectedModelSize,
              expected.r2 = ns$kStaticRegressionExpectedR2,
              prior.df = ns$kStaticRegressionPriorDf, niter = niter,
              seed = seed, ping = 0,
              model.options = BstsOptions(save.prediction.errors = TRUE),
              max.flips = -1)
    time(m$original.series) <- time(dm)
  }
  y.cf <- window(data[, 1], start = pp$pre[2] + 1)
  inf <- ns$CompilePosteriorInferences(m, y.cf, pp$post, 0.05,
                                       sd.results$UnStandardize)
  list(model = m, inf = inf, data = data, dm = dm, pp = pp)
}

Quantities <- function(case, f) {
  s <- f$inf$summary["Average", ]
  mean <- c(abs_effect = s$AbsEffect, abs_effect_lower = s$AbsEffect.lower,
            abs_effect_upper = s$AbsEffect.upper, rel_effect = s$RelEffect,
            p = s$p)
  sd <- c(abs_effect = s$AbsEffect.sd, rel_effect = s$RelEffect.sd)
  m <- f$model
  burn <- SuggestBurn(0.1, m)
  for (k in c("sigma.obs", "sigma.level")) {
    v <- m[[k]][-seq_len(burn)]
    nm <- sub(".", "_", k, fixed = TRUE)
    mean[nm] <- mean(v); sd[nm] <- sd(v)
  }
  g <- grep("^sigma.seasonal", names(m))
  if (length(g)) {
    v <- m[[g]][-seq_len(burn)]
    mean["sigma_season"] <- mean(v); sd["sigma_season"] <- sd(v)
  }
  if (!is.null(m$coefficients)) {
    b <- m$coefficients[-seq_len(burn), -1, drop = FALSE]
    for (j in colnames(b)) {
      mean[paste0("beta[", j, "]")] <- mean(b[, j])
      sd[paste0("beta[", j, "]")] <- sd(b[, j])
    }
    if (case == "ss6") for (j in colnames(b))
      mean[paste0("pip[", j, "]")] <- mean(b[, j] != 0)
  }
  list(mean = mean, sd = sd)
}

versions <- list(R = R.version.string,
                 CausalImpact = as.character(packageVersion("CausalImpact")),
                 bsts = as.character(packageVersion("bsts")),
                 Boom = as.character(packageVersion("Boom")),
                 BoomSpikeSlab = as.character(packageVersion("BoomSpikeSlab")))
out <- function(x, name)
  writeLines(toJSON(x, digits = I(17), auto_unbox = TRUE, pretty = TRUE,
                    na = "null"), file.path(here, name))

# ---- the rebuilt call is CausalImpact() at seed 1 -----------------------------
# (the seasonal cases first: bsts draws for the prior slots from R's own
# stream, so the last case sets the state the pins below start from, and the
# pins of the cases without a season stay those of 2026-12-22)
for (case in c(names(season), setdiff(names(t0), names(season)))) {
  data <- rd(case); pp <- periods(case, data)
  set.seed(7); ref <- CausalImpact(data, pp$pre, pp$post,
                                   model.args = c(list(niter = 300),
    if (!is.null(season[[case]])) list(nseasons = season[[case]][1],
                                       season.duration = season[[case]][2])))
  set.seed(7); f <- Fit(case, 1L, 300L)
  stopifnot(identical(ref$summary, f$inf$summary),
            identical(ref$model$bsts.model$sigma.obs, f$model$sigma.obs))
}
cat("rebuilt call identical to CausalImpact()\n")

# ---- deterministic pieces ----------------------------------------------------
if ("pins" %in% want) {
  pins <- season_pins <- list(versions = versions)
  for (case in c(setdiff(names(t0), names(season)), names(season))) {
    f <- Fit(case, 1L, 200L)
    m <- f$model; dm <- f$dm; n0 <- f$pp$pre[2]
    sc <- lapply(seq_len(ncol(f$data)), function(j) {
      x <- as.numeric(f$data[seq_len(n0), j]); c(mean(x), sd(x)) })
    lev <- m$state.specification[[1]]
    p <- list(standardised = unname(as.matrix(dm)), scale = sc,
              level_prior = list(guess = lev$sigma.prior$prior.guess,
                                 df = lev$sigma.prior$prior.df,
                                 upper = lev$sigma.prior$upper.limit),
              initial = list(mu = as.numeric(lev$initial.state.prior$mu),
                             sigma = lev$initial.state.prior$sigma),
              loglik = m$log.likelihood, sigma_obs = m$sigma.obs,
              sigma_level = m$sigma.level, burn = SuggestBurn(0.1, m))
    if (!is.null(season[[case]])) {
      sea <- m$state.specification[[2]]
      p$season <- list(guess = sea$sigma.prior$prior.guess,
                       df = sea$sigma.prior$prior.df,
                       upper = sea$sigma.prior$upper.limit,
                       mu = sea$initial.state.prior$mu,
                       sigma = sea$initial.state.prior$sigma,
                       draws = m[[grep("^sigma.seasonal", names(m))]])
    }
    if (is.null(m$prior$siginv)) {
      p$obs_prior <- list(guess = m$prior$prior.guess, df = m$prior$prior.df,
                          upper = m$prior$upper.limit)
    } else {
      # bsts folds the intercept into the level (.RemoveInterceptAmbiguity),
      # so the draws above cannot give the log-likelihood back; the Kalman
      # log-likelihood with a regression offset is pinned on the same data
      # without an intercept
      ni <- bsts(as.formula(paste0(names(dm)[1], " ~ . - 1")), data = dm,
                 state.specification = AddLocalLevel(list(), dm[, 1],
                                                     sigma.prior = lev$sigma.prior),
                 niter = 200, seed = 1, ping = 0)
      p$no_intercept <- list(loglik = ni$log.likelihood, sigma_obs = ni$sigma.obs,
                             sigma_level = ni$sigma.level,
                             beta = unname(ni$coefficients),
                             initial = list(
                               mu = as.numeric(ni$state.specification[[1]]$initial.state.prior$mu),
                               sigma = ni$state.specification[[1]]$initial.state.prior$sigma))
      p$sigma_obs <- p$sigma_level <- NULL
      p$prior <- list(siginv = unname(m$prior$siginv), mu = m$prior$mu,
                      guess = m$prior$sigma.guess, df = m$prior$prior.df,
                      upper = m$prior$sigma.upper.limit,
                      inclusion = m$prior$prior.inclusion.probabilities)
    }
    if (case == "reg2") {
      # summary table compiled from the posterior samples
      post <- seq(f$pp$post[1], f$pp$post[2])
      p$samples_post <- unname(f$inf$posterior.samples[, post])
      p$point_pred_post <- as.numeric(f$inf$series$point.pred[post])
      p$summary <- f$inf$summary
    }
    if (is.null(season[[case]])) pins[[case]] <- p else season_pins[[case]] <- p
  }
  out(pins, "ci_bsts_pins_R.json")
  out(season_pins, "ci_bsts_season_pins_R.json")
  cat("pins done\n")
}

# ---- seed-replication study --------------------------------------------------
for (case in intersect(want, names(t0))) {
  mean <- sd <- NULL
  for (k in seq_len(K)) {
    set.seed(seeds[k])
    q <- Quantities(case, Fit(case, seeds[k], niter))
    mean <- rbind(mean, q$mean)
    sd <- rbind(sd, q$sd[names(q$mean)])
  }
  out(list(versions = versions,
           design = list(K = K, seeds = seeds, niter = niter),
           names = colnames(mean), mean = unname(mean), sd = unname(sd)),
      paste0("ci_bsts_", case, tag, "_R.json"))
  cat(case, "done\n")
}

# ---- S screen: CausalImpact() itself at its defaults --------------------------
if ("screen" %in% want) {
  scr <- list(versions = versions)
  for (case in setdiff(names(t0), names(season))) {
    data <- rd(case); pp <- periods(case, data)
    set.seed(1); ci <- CausalImpact(data, pp$pre, pp$post)
    scr[[case]] <- ci$summary
  }
  out(scr, "ci_bsts_screen_R.json")
  cat("screen done\n")
}
