# R reference for sp.xtpoisson: pglm's gamma random-effects Poisson.
# Run in this folder:
#   Rscript _generate_xtpoisson_re_R.R     -> xtpoisson_re_R.json
# pglm(family = poisson, model = "random") maximises the same closed-form
# panel likelihood and reports sigma = 1 / alpha (Stata: /lnalpha), so
# lnalpha = -log(sigma) and se(lnalpha) = se(sigma) / sigma.
suppressMessages({library(pglm); library(jsonlite)})
# pglm re-evaluates its call for starting values, so the data frame and the
# formula have to be global objects.
pick <- function(m) {
  se <- sqrt(diag(vcov(m)))
  list(names = names(coef(m)), coef = unname(coef(m)), se = unname(se),
       ll = as.numeric(logLik(m)), gradient_max = max(abs(m$gradient)))
}
run <- function() pglm(ff, data = dd, family = poisson, model = "random",
                       index = c("id", "t"), method = "nr", print.level = 0,
                       tol = 1e-14, gradtol = 1e-12, reltol = 1e-14)
out <- list(versions = list(R = R.version.string,
                            pglm = as.character(packageVersion("pglm")),
                            maxLik = as.character(packageVersion("maxLik"))))
dd <- read.csv("../../fixtures/book_dec05r2_multilevel/xtp.csv")
dd$t <- ave(dd$id, dd$id, FUN = seq_along)
ff <- y ~ x
out$small <- pick(run())
dd <- read.csv("xtpoisson_re_panel.csv")
ff <- y ~ x1 + x2
out$panel <- pick(run())
write_json(out, "xtpoisson_re_R.json", auto_unbox = TRUE, digits = I(17), pretty = TRUE)
