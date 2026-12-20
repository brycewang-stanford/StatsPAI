# Seed-replication study seed1, R side (2026-12-20, round 2). Protocol and
# margins: _generate_seed1_py.py, written before either side was run. K = 20
# runs per case, seeds 1000 + 100000 k, k = 101..120.
#
#   R_LIBS=~/.statspai-rlib-pc-bayes1 Rscript _generate_seed1_R.R [case ...]
#
# bayesm 3.1.7, bvarsv 1.1, dbarts 0.9.34, bartCause 1.0.10 and
# stochvol 3.2.9, all run as black boxes.
suppressMessages(library(jsonlite))
args <- commandArgs(FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
want <- commandArgs(TRUE)
env <- function(k, d) as.integer(Sys.getenv(k, d))
first <- env("SEED1_FIRST", "101"); runs <- env("SEED1_RUNS", "20")
out_dir <- Sys.getenv("SEED1_OUT", here)
seeds <- 1000 + 100000 * (first + 0:(runs - 1))
rd <- function(name) read.csv(file.path(here, paste0(name, ".csv")))
quiet <- function(e) { sink(tempfile()); on.exit(sink()); suppressWarnings(suppressMessages(e)) }
write <- function(out, name)
  writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
             file.path(out_dir, paste0("seed1_", name, ".json")))
versions <- function(packages)
  c(list(R = R.version.string),
    sapply(packages, function(p) as.character(packageVersion(p)), simplify = FALSE))
run <- function(case, package, draw) {
  if (length(want) && !(case %in% want)) return(invisible())
  mean <- sd <- NULL
  for (s in seeds) {
    set.seed(s)
    m <- quiet(draw(s))
    mean <- rbind(mean, colMeans(m)); sd <- rbind(sd, apply(m, 2, sd))
  }
  write(list(versions = versions(package), seeds = seeds, names = colnames(m),
             mean = unname(mean), sd = unname(sd)), paste0(case, "_R"))
  cat(case, "done\n")
}

# ---- conditional logit, beta ~ N(0, 100 I) ---------------------------------
panel <- function() {
  d <- rd("bayes_choice_panel")
  list(n = max(d$case) + 1, y = d$brand[d$choice == 1], i1 = which(d$brand == 1),
       X = cbind(d$price, d$feat, 1 * (d$brand == 2), 1 * (d$brand == 3)))
}
run("clogit", "bayesm", function(s) {
  d <- panel()
  o <- bayesm::rmnlIndepMetrop(Data = list(p = 3, y = d$y, X = d$X),
    Prior = list(A = 0.01 * diag(4)), Mcmc = list(R = 22000, keep = 2, nprint = 0))
  m <- unclass(o$betadraw)[-(1:1000), ]
  colnames(m) <- c("price", "feat", "2:Intercept", "3:Intercept")
  m
})

# ---- multinomial probit in differences to the first brand ------------------
run("mnprobit", "bayesm", function(s) {
  d <- panel(); n <- d$n; D <- matrix(0, 2 * n, 4)
  D[seq(1, 2 * n, 2), ] <- d$X[d$i1 + 1, ] - d$X[d$i1, ]
  D[seq(2, 2 * n, 2), ] <- d$X[d$i1 + 2, ] - d$X[d$i1, ]
  o <- bayesm::rmnpGibbs(Data = list(p = 3, y = ifelse(d$y == 1, 3, d$y - 1), X = D),
    Prior = list(A = 0.01 * diag(4), nu = 5, V = 5 * diag(2)),
    Mcmc = list(R = 44000, keep = 2, nprint = 0))
  b <- o$betadraw[-(1:2000), ]; S <- o$sigmadraw[-(1:2000), ]
  m <- cbind(b / sqrt(S[, 1]), S[, 4] / S[, 1], S[, 2] / S[, 1])
  colnames(m) <- c("price", "feat", "2:Intercept", "3:Intercept", "var(3)", "cov(2,3)")
  m
})

# ---- mixture of two bivariate normals --------------------------------------
run("mixture", "bayesm", function(s) {
  x <- as.matrix(rd("bayes_choice_mixture"))
  pts <- rbind(c(-1, .5), c(1.5, 2), c(0, 1), c(2, 1))
  o <- bayesm::rnmixGibbs(Data = list(y = x),
    Prior = list(Mubar = matrix(0, 1, 2), A = matrix(0.25), nu = 8, V = 4 * diag(2),
                 a = c(2, 2), ncomp = 2), Mcmc = list(R = 12000, keep = 1, nprint = 0))$nmix
  m <- t(sapply(2001:12000, function(r) {
    cd <- o$compdraw[[r]]; pr <- o$probdraw[r, ]; mu <- 0; M2 <- 0; f <- 0
    for (k in 1:2) {
      R <- cd[[k]]$rooti; root <- backsolve(R, diag(2))
      mu <- mu + pr[k] * cd[[k]]$mu
      M2 <- M2 + pr[k] * (crossprod(root) + tcrossprod(cd[[k]]$mu))
      u <- crossprod(R, t(pts) - cd[[k]]$mu)
      f <- f + pr[k] * exp(-colSums(u^2) / 2) * R[1, 1] * R[2, 2] / (2 * pi)
    }
    V <- M2 - tcrossprod(mu); c(mu, V[1, 1], V[2, 2], V[1, 2], f)
  }))
  colnames(m) <- c("mean(x1)", "mean(x2)", "var(x1)", "var(x2)", "cov(x1,x2)",
                   paste0("density[", 1:4, "]"))
  m
})

# ---- TVP-VAR with stochastic volatility ------------------------------------
tvp <- function(nrep, nburn, ...) bvarsv::bvar.sv.tvp(
  as.matrix(rd("tvp_var_sv")[1:141, c("x", "z")]), p = 1, tau = 40, nf = 1,
  itprint = 1e9, nrep = nrep, nburn = nburn, ...)
# The prior variance of a_21 is simulated inside bvarsv, anew in every call.
# With pS = 1e8 the posterior mean of S is k_S^2 times it.
if ("tvp_va" %in% want) {
  va <- sapply(1:400, function(k) { set.seed(77000 + k)
    as.numeric(quiet(tvp(20, 5, thinfac = 1, pS = 1e8))$S.postmean) / 0.01 })
  write(list(versions = versions("bvarsv"), va = mean(va), sd_over_calls = sd(va)), "tvp_va")
}
# pS = 1e6 holds S at its prior value (see the test module for why)
run("tvp", "bvarsv", function(s) {
  f <- tvp(30000, 3000, thinfac = 5, pQ = 40, pW = 10, pS = 1e6,
           k_Q = 0.05, k_S = 0.1, k_W = 0.1)
  at <- c(1, 25, 50, 75, 100); H <- f$H.draws
  h11 <- t(H[1, 2 * at - 1, ]); h12 <- t(H[1, 2 * at, ]); h22 <- t(H[2, 2 * at, ])
  # Beta.draws stacks the columns of [intercept, lag matrix]: row 3 is the
  # coefficient of x on its own lag
  m <- cbind(log(h11) / 2, log(h22 - h12^2 / h11) / 2, t(f$Beta.draws[3, at, ]),
             -h12 / h11)
  colnames(m) <- as.vector(outer(paste0("[", at, "]"),
    c("log_sd_x", "log_sd_z", "x_on_L1x", "a21"), function(a, b) paste0(b, a)))
  m
})

# ---- BART: 30 trees, cut points at the midpoints of the observed values ----
# dbarts' change move is switched off (0.001, zero is refused): on the one-tree
# data below birth, death and swap sample the exact posterior and the change
# move does not when the regressors have different numbers of cut points.
moves <- c(birth_death = 0.5, swap = 0.499, change = 0.001, birth = 0.5)
run("bart", "dbarts", function(s) {
  d <- rd("seed1_bart"); x <- as.matrix(d[, 1:3])
  f <- dbarts::bart(x, d$y, as.matrix(rd("seed1_bart_points")), ntree = 30,
    ndpost = 20000, nskip = 2000, usequants = TRUE, numcut = 100, k = 2,
    verbose = FALSE, keeptrainfits = FALSE, proposalprobs = moves)
  m <- cbind(f$yhat.test, f$sigma)
  colnames(m) <- c(paste0("f[", 1:8, "]"), "sigma")
  m
})
# one tree, error variance held at the residual variance of the linear fit:
# the posterior is known exactly. "tree_change" is the same with dbarts' default
# moves.
one_tree <- function(...) {
  d <- rd("seed1_tree"); x <- as.matrix(d[, 1:2]) * 1.0
  g <- as.matrix(expand.grid(x2 = 0:2, x1 = 0:5)[, 2:1]) * 1.0
  f <- dbarts::bart(x, d$y, g, ntree = 1, ndpost = 100000, nskip = 1000,
    usequants = TRUE, numcut = 100, k = 2, sigdf = 1e9, verbose = FALSE,
    keeptrainfits = FALSE, ...)
  m <- cbind(f$yhat.test, rowSums(f$varcount) + 1)
  colnames(m) <- c(paste0("f[", 1:18, "]"), "leaves")
  m
}
run("tree", "dbarts", function(s) one_tree(proposalprobs = moves))
run("tree_change", "dbarts", function(s) one_tree())

# ---- BART response surface --------------------------------------------------------
causal <- function() { d <- rd("bart_causal_data")
  list(y = d$y, z = d$z, X = as.matrix(d[, c("x1", "x2", "x3")]), pi = d$pi) }
effects <- function(tau) { m <- cbind(rowMeans(tau), tau[, 1:5])
  colnames(m) <- c("ate", paste0("cate[", 1:5, "]")); m }
run("causal_bart", c("bartCause", "dbarts"), function(s) {
  d <- causal()
  b <- bartCause::bartc(d$y, d$z, d$X, method.rsp = "bart", method.trt = d$pi,
    estimand = "ate", n.chains = 1L, n.burn = 2000L, n.samples = 20000L, seed = s,
    verbose = FALSE)
  effects(bartCause::extract(b, type = "icate"))
})

# ---- stochastic volatility, corrected for the mixture approximation --------
run("stochvol", "stochvol", function(s) {
  y <- rd("stochvol_returns")$y
  f <- stochvol::svsample(y - mean(y), draws = 40000, burnin = 3000,
    priormu = c(0, 10), priorphi = c(5, 1.5), priorsigma = 1, quiet = TRUE,
    expert = list(correct_model_misspecification = TRUE))
  m <- cbind(as.matrix(f$para[[1]])[, c("mu", "phi", "sigma")],
             as.matrix(f$latent[[1]])[, c(1, 500, 1000, 1500)])
  colnames(m)[4:7] <- paste0("h[", c(1, 500, 1000, 1500), "]")
  m
})
