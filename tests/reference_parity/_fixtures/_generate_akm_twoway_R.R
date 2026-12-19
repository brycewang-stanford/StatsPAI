# R lfe reference for sp.akm on the AKM fixture. Run in this folder:
#   python _generate_akm_twoway_data.py
#   Rscript _generate_akm_twoway_R.R       -> akm_twoway_R.json
# lfe::felm fits the two-way model, lfe::compfactor finds the connected sets
# and lfe::getfe (Kaczmarz, options(lfe.eps = 1e-12)) recovers the effects. The plug-in
# variance components are R's var() / cov() of the effects over the rows of
# the largest connected set (divisor n - 1).
# lfe::bccorr (the Andrews et al. bias terms) is not used: it estimates
# traces from random draws and its output moves with the seed (1e-3 relative
# at tol = 1e-4). The corrected components are compared with LeaveOutKSS
# (_generate_akm_kss_R.R).
suppressMessages({library(lfe); library(jsonlite)})
options(lfe.eps = 1e-12)
d <- read.csv("akm_twoway.csv")
d$row <- seq_len(nrow(d)) - 1L
d$worker <- factor(d$worker); d$firm <- factor(d$firm)
out <- list(versions = list(R = R.version.string, lfe = as.character(packageVersion("lfe"))))

one <- function(est) list(b = unname(coef(est)), se = unname(sqrt(diag(vcov(est)))),
                          N = est$N, df_residual = est$df.residual)
out$all <- one(felm(lnw ~ x | worker + firm, data = d))

cf <- compfactor(list(d$worker, d$firm))
out$components <- as.list(table(cf))
g <- droplevels(d[cf == 1, ])
for (spec in c("x", "none")) {
  est <- if (spec == "x") felm(lnw ~ x | worker + firm, data = g) else
    felm(lnw ~ 1 | worker + firm, data = g)
  fe <- getfe(est, ef = "ref")
  a <- fe$effect[fe$fe == "worker"]; names(a) <- fe$idx[fe$fe == "worker"]
  p <- fe$effect[fe$fe == "firm"];   names(p) <- fe$idx[fe$fe == "firm"]
  ai <- a[as.character(g$worker)]; pj <- p[as.character(g$firm)]
  r <- as.numeric(residuals(est))
  blk <- if (spec == "x") one(est) else list(N = est$N, df_residual = est$df.residual)
  blk$var_alpha <- var(ai); blk$var_psi <- var(pj); blk$cov <- cov(ai, pj)
  blk$rss <- sum(r^2)
  if (spec == "x") {
    blk$rows <- g$row; blk$alpha_i <- unname(ai); blk$psi_j <- unname(pj)
  }
  out$largest[[spec]] <- blk
}
write_json(out, "akm_twoway_R.json", auto_unbox = TRUE, digits = I(17))
