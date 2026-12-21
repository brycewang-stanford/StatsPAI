# Seed-replication study dec22_mixlogit, R side (2026-12-22): bayesm 3.1.7
# rhierMnlRwMixture with one normal component, run as a black box. Protocol,
# margins and prior: _generate_dec22_mixlogit_py.py, written before either
# side was run. K = 20 runs, seeds 1000 + 100000 k, k = 101..120.
#
#   R_LIBS=~/.statspai-rlib-pc-bayes2 Rscript _generate_dec22_mixlogit_R.R
#
# Prior, stated in full although these are bayesm's defaults for two
# coefficients: ncomp = 1, mubar = 0, Amu = 0.01, nu = 5, V = 5 I.
# R = burn-in + draws iterations, every one kept (keep = 1); the first
# `burnin` are dropped. bayesm's own proposal settings (s, w) are left at
# their defaults.
suppressMessages({library(bayesm); library(jsonlite); library(coda)})
args <- commandArgs(FALSE)
here <- dirname(sub("^--file=", "", args[grep("^--file=", args)]))
env <- function(k, d) as.integer(Sys.getenv(k, d))
first <- env("DEC22_FIRST", "101"); runs <- env("DEC22_RUNS", "20")
draws <- env("DEC22_DRAWS", "20000"); burnin <- env("DEC22_BURNIN", "5000")
out_dir <- Sys.getenv("DEC22_OUT", here)
seeds <- 1000 + 100000 * (first + 0:(runs - 1))
quiet <- function(e) { sink(tempfile()); on.exit(sink()); suppressWarnings(suppressMessages(e)) }

d <- read.csv(file.path(here, "dec22_mixlogit.csv"))
N <- max(d$person) + 1
lgt <- lapply(0:(N - 1), function(i) { s <- d$person == i
  list(y = d$alt[s & d$choice == 1], X = as.matrix(d[s, c("price", "feat")])) })
names_out <- c("mean_price", "mean_feat", "sd_price", "sd_feat", "corr(price,feat)",
               "unit0:price", "unit0:feat")
mean <- sd <- ess <- NULL
t0 <- proc.time()[3]
for (s in seeds) {
  set.seed(s)
  o <- quiet(rhierMnlRwMixture(Data = list(p = 3, lgtdata = lgt),
    Prior = list(ncomp = 1, mubar = matrix(0, 1, 2), Amu = matrix(0.01), nu = 5, V = 5 * diag(2)),
    Mcmc = list(R = burnin + draws, keep = 1, nprint = 0)))
  keep <- (burnin + 1):(burnin + draws)
  m <- t(sapply(keep, function(r) { cd <- o$nmix$compdraw[[r]][[1]]
    root <- backsolve(cd$rooti, diag(2)); S <- crossprod(root); v <- sqrt(diag(S))
    c(cd$mu, v, S[1, 2] / prod(v)) }))
  m <- cbind(m, o$betadraw[1, 1, keep], o$betadraw[1, 2, keep])
  colnames(m) <- names_out
  mean <- rbind(mean, colMeans(m)); sd <- rbind(sd, apply(m, 2, sd))
  ess <- rbind(ess, unname(effectiveSize(mcmc(m))))
  cat(s, round(proc.time()[3] - t0, 1), "min ess", round(min(ess[nrow(ess), ])), "\n")
}
out <- list(versions = list(R = R.version.string, bayesm = as.character(packageVersion("bayesm"))),
            draws = draws, burnin = burnin, seeds = seeds, names = names_out,
            mean = unname(mean), sd = unname(sd), ess = unname(ess))
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           file.path(out_dir, "dec22_mixlogit_R.json"))
