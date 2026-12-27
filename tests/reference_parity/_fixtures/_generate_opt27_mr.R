# R side of test_opt27_mr_R_parity.py. Run from the repository root:
#   GRAPPLE_SRC=<mr_fun_general.R> ZUBER_SRC=<summary_mvMR_BF.R> \
#     Rscript tests/reference_parity/_fixtures/_generate_opt27_mr.R
# mr.raps, GRAPPLE, MRlap and MRPRESSO are run as black boxes: only their
# return values are used. GRAPPLE (jingshuw/GRAPPLE @ 317e837) and MR-BMA
# (verena-zuber/demo_AMD @ 4981b5a, MIT) are the published scripts, sourced
# unedited; both are downloaded when no local copy is named. The numerical
# routines mr.raps and GRAPPLE call are replaced by the stock ones at tight
# tolerances, as in _generate_mr_tight_R.R; the quadrature is split at the
# kinks of the losses, which move with the tuning constant.
suppressPackageStartupMessages({ library(mr.raps); library(jsonlite); library(combinat) })
here <- "tests/reference_parity/_fixtures"
local_copy <- function(var, url) {
  f <- Sys.getenv(var, "")
  if (nzchar(f)) return(f)
  f <- tempfile(fileext = ".R"); download.file(url, f, quiet = TRUE); f
}
raw <- "https://raw.githubusercontent.com/"
d <- read.csv(file.path(here, "mr_ldl.csv"))
KINK <- 0
tight <- list(
  integrate = function(f, lower, upper, ...) {
    cuts <- c(-KINK, 0, KINK)
    a <- c(max(lower, -40), cuts[cuts > lower & cuts < upper], min(upper, 40))
    list(value = sum(vapply(seq_len(length(a) - 1), function(i)
      stats::integrate(f, a[i], a[i + 1], rel.tol = 1e-13, abs.tol = 1e-16,
                       subdivisions = 2000L, stop.on.error = FALSE)$value, 0)))
  },
  uniroot = function(f, interval, ..., lower = min(interval), upper = max(interval),
                     tol, extendInt = "no")
    stats::uniroot(f, lower = lower, upper = upper, ..., tol = 1e-16, maxiter = 10000,
                   extendInt = extendInt),
  optimize = function(f, interval, ..., tol) stats::optimize(f, interval, ..., tol = 1e-12),
  optim = function(par, fn, gr = NULL, ..., method = "BFGS", lower = -Inf, upper = Inf,
                   control = list(), hessian = FALSE) {
    r <- stats::optim(par, fn, gr, ..., method = method, lower = lower, upper = upper,
                      control = control, hessian = hessian)
    if (length(par) == 1) {
      h <- 1e-4 * max(abs(r$par), 1e-3)
      g <- function(p) (fn(p - 2 * h, ...) - 8 * fn(p - h, ...) + 8 * fn(p + h, ...) -
                          fn(p + 2 * h, ...)) / (12 * h)
      w <- 20 * h
      if (g(r$par - w) * g(r$par + w) < 0) {
        r$par <- stats::uniroot(g, c(r$par - w, r$par + w), tol = 1e-15)$root
        r$value <- fn(r$par, ...)
      }
    }
    r
  })
imp <- parent.env(asNamespace("mr.raps"))
for (nm in names(tight)) if (exists(nm, envir = imp, inherits = FALSE)) {
  unlockBinding(nm, imp); assign(nm, tight[[nm]], envir = imp)
}
out <- list()
K <- list(huber = c(.8, 2.5), tukey = c(3, 7))
for (l in names(K)) for (k in K[[l]]) {
  KINK <- k
  r <- suppressWarnings(mr.raps.overdispersed.robust(d$bx, d$by, d$bxse, d$byse,
    loss.function = l, k = k))
  out$raps[[paste(l, k)]] <- list(loss = l, k = k, est = r$beta.hat, se = r$beta.se,
    tau2 = r$tau2.hat, tau2_se = r$tau2.se)
}
source(local_copy("GRAPPLE_SRC", paste0(raw,
  "jingshuw/GRAPPLE/317e837340a29129c52c9d9b22f5f8bae72e27d0/R/mr_fun_general.R")))
for (nm in names(tight)) assign(nm, tight[[nm]], envir = globalenv())
gd <- data.frame(SNP = paste0("v", seq_len(nrow(d))), gamma_exp1 = d$bx,
                 se_exp1 = d$bxse, gamma_out1 = d$by, se_out1 = d$byse)
for (l in names(K)) for (k in K[[l]]) {
  KINK <- k
  g <- suppressWarnings(grappleRobustEst(gd, loss.function = l, k = k, diagnosis = FALSE,
                                         plot.it = FALSE))
  out$grapple[[paste(l, k)]] <- list(loss = l, k = k, est = unname(g$beta.hat),
    tau2 = g$tau2.hat, se = sqrt(unname(g$beta.var)), tau2_se = g$tau2.se)
}
rm(list = intersect(names(tight), ls(globalenv())), envir = globalenv())

# MR-BMA: the script reads the globals bX / bY
source(local_copy("ZUBER_SRC", paste0(raw,
  "verena-zuber/demo_AMD/4981b5a56ce7ac33838d99c77af3b13d0096ff2a/summary_mvMR_BF.R")))
bX <- cbind(d$bx, d$hdl, d$tg) / d$byse; bY <- matrix(d$by / d$byse, ncol = 1)
zin <- new("mvMRInput", betaX = bX, betaY = bY, exposure = c("ldl", "hdl", "tg"), outcome = "chd")
for (s in c(.1, 2)) {
  z <- summary_mvMR_BF(zin, sigma = s, prior_prob = .3)
  out$bma[[paste0("sigma_", s)]] <- list(sigma = s, tupel = z@tupel, pp = z@pp,
    pp_marginal = z@pp_marginal, bma = z@BMAve_Estimate)
}

# MRPRESSO: one variant far off, one moderately; the level decides which leave
suppressPackageStartupMessages(library(MRPRESSO))
s <- read.csv(file.path(here, "mr_presso_sim.csv"))
s$by <- s$by_clean; s$by[1] <- s$by[1] + .3; s$by[2] <- s$by[2] - 3.5 * s$byse[2]
write.csv(s[, c("bx", "bxse", "by", "byse")], file.path(here, "opt27_mr_presso.csv"), row.names = FALSE)
s <- read.csv(file.path(here, "opt27_mr_presso.csv"))
for (level in c(.01, .5)) {
  r <- mr_presso(BetaOutcome = "by", BetaExposure = "bx", SdOutcome = "byse", SdExposure = "bxse",
    OUTLIERtest = TRUE, DISTORTIONtest = TRUE, data = s, NbDistribution = 3000,
    SignifThreshold = level, seed = 1)
  m <- r$`Main MR results`; q <- r$`MR-PRESSO results`
  out$presso[[paste0("level_", level)]] <- list(level = level, est = m$`Causal Estimate`,
    sd = m$Sd, outliers = I(q$`Distortion Test`$`Outliers Indices` - 1),
    outlier_p = as.character(q$`Outlier Test`$Pvalue))
}

# MRlap's correction step at other selection thresholds, on the instruments
# and LD-score numbers recorded in mr_lap_R.json
.libPaths(c(path.expand("~/.statspai-rlib-dec22-mr"), .libPaths()))
suppressMessages(library(MRlap))
j <- fromJSON(file.path(here, "mr_lap_R.json"))$mrlap; L <- j$LDSC
iv <- data.frame(rsid = j$ivs$rsid, std_beta.exp = j$ivs$std_beta_exp,
  std_beta.out = j$ivs$std_beta_out, std_SE.exp = 1 / sqrt(j$n_exposure),
  std_SE.out = 1 / sqrt(j$n_outcome), Z.exp = j$ivs$Z_exp, Z.out = j$ivs$Z_out,
  N.exp = j$n_exposure, N.out = j$n_outcome)
for (p in c(5e-8, 1e-6, 1e-5)) {
  set.seed(1)
  r <- suppressWarnings(asNamespace("MRlap")$get_correction(iv, L$int_crosstrait,
    L$int_crosstrait_se, L$h2_exp, L$h2_exp_se, j$observed_effect, j$observed_effect_se,
    as.numeric(j$n_exposure), as.numeric(j$n_outcome), p, FALSE))
  if (p == 5e-8) stopifnot(abs(r$alpha_corrected / j$corrected_effect - 1) < 1e-12)
  out$lap[[paste0("p_", p)]] <- list(threshold = p, alpha = r$alpha_corrected,
    pi_x = r$pi_x, sigma2_x = r$sigma2_x)
}
ver <- function(p) as.character(packageVersion(p))
out$versions <- list(R = R.version.string, mr.raps = ver("mr.raps"), GRAPPLE = "0.2.2 (317e837)",
  MRPRESSO = ver("MRPRESSO"), MRlap = ver("MRlap"), summary_mvMR_BF = "4981b5a")
write_json(out, file.path(here, "opt27_mr_R.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
