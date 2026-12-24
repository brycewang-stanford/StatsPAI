# Regenerates xtfrontier_R.json: frontier::sfa on the Track A panel, half-normal
# time-invariant inefficiency, run twice: from its own starting values, and
# from its own estimates with a smaller search step. The estimates agree; the
# covariance matrix, which FRONTIER 4.1 accumulates along the search path, does
# not. Run from this directory:  Rscript _generate_xtfrontier_R.R
suppressMessages({library(frontier); library(plm); library(jsonlite)})
d <- read.csv("../../r_parity/data/29_panel_sfa.csv")
p <- plm::pdata.frame(d, index = c("unit", "year"))
get <- function(...) {
  f <- frontier::sfa(lny ~ lnk + lnl, data = p, ineffDecrease = TRUE,
                     truncNorm = FALSE, timeEffect = FALSE, ...)
  list(names = names(coef(f)), coef = unname(coef(f)),
       se = unname(sqrt(diag(vcov(f)))), loglik = as.numeric(logLik(f)),
       iterations = f$nIter)
}
a <- get(tol = 1e-12, maxit = 5000)
s <- a$coef
b <- get(tol = 1e-12, maxit = 5000, startVal = s * c(1.02, 0.99, 1.01, 1.1, 0.98))
out <- list(frontier = as.character(packageVersion("frontier")), default = get(),
            tight = a, restarted = b)
write(toJSON(out, auto_unbox = TRUE, digits = I(17)), "xtfrontier_R.json")
