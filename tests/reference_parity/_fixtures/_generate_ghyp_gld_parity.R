# Generalised hyperbolic and generalised lambda references:
# ghyp, gld, GLDEX, lmom.
# Rscript _generate_ghyp_gld_parity.R   (writes ghyp_gld_parity.json here)
suppressMessages({
  library(ghyp); library(gld); library(GLDEX); library(lmom); library(jsonlite)
})
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(), value = TRUE)))
n <- function(v) as.numeric(unlist(v))
set.seed(2)
x <- round(rghyp(1200, ghyp.ad(lambda = .6, alpha = 1.4, delta = .9, beta = .2, mu = 0)), 6)
out <- list(x = x)
ctl <- list(maxit = 20000, reltol = 1e-15)
for (k in c("ghyp", "hyp", "NIG", "VG")) {
  fitter <- get(paste0("fit.", k, "uv"), asNamespace("ghyp"))
  f <- fitter(x, silent = TRUE, control = ctl)
  s <- fitter(x, symmetric = TRUE, silent = TRUE, control = ctl)
  out[[tolower(k)]] <- list(
    est = n(coef(f, type = "alpha.delta")),   # lambda, alpha, delta, beta, mu
    loglik = n(logLik(f)), aic = n(f@aic), loglik_sym = n(logLik(s)),
    lr_p = n(lik.ratio.test(f, s)[["p.value"]]),
    moments = c(n(mean(f)), n(vcov(f))))
}
# density, distribution function and quantiles at given parameters
q <- c(-6, -2, -.5, 0, .3, 2, 5)
at <- list(ghyp = ghyp.ad(lambda = .6, alpha = 1.4, delta = .9, beta = .2, mu = .1),
           nig = NIG.ad(alpha = 1.2, delta = .8, beta = -.3, mu = .1),
           vg = VG.ad(lambda = 1.7, alpha = 1.6, beta = .25, mu = .1))
out$q <- q
out$at <- lapply(at, function(o) list(
  pdf = dghyp(q, o),
  cdf = pghyp(q, o, subdivisions = 2000, rel.tol = 1e-12),
  es = ESghyp(.05, o, rel.tol = 1e-12)))
for (p in c("fkml", "rs")) {
  lam <- if (p == "fkml") c(.1, 1.8, -.12, .07) else c(.1, -.4, -.09, -.16)
  u <- c(.001, .05, .4, .9, .999)
  v <- qgl(u, lam, param = p)
  out[[paste0("gld_", p)]] <- list(lambda = lam, u = u, q = v, d = dgl(v, lam, param = p))
}
lm <- GLDEX::fun.data.fit.lm(x)                    # columns: RS, FMKL
out$gldex_lm_rs <- n(lm[, 1])
out$gldex_lm_fmkl <- n(lm[, 2])
ml <- gld::fit.fkml(x, method = "ML", optim.control = list(maxit = 50000, reltol = 1e-15))
out$gld_ml <- n(ml$lambda)
out$gld_ml_loglik <- sum(log(dgl(x, ml$lambda, param = "fkml")))
out$samlmu <- n(samlmu(x, 6))
out$versions <- sapply(c("ghyp", "gld", "GLDEX", "lmom"),
                       function(k) as.character(packageVersion(k)))
write_json(out, file.path(here, "ghyp_gld_parity.json"), digits = 14, auto_unbox = TRUE)
