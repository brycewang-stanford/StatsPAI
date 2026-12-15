# nlme reference for sp.mixed(residual_covariates=): ln sd(e) = g0 + g1 z + g2 g
# Run from this directory: Rscript _generate_mixed_hetero_R.R
suppressPackageStartupMessages({library(nlme); library(jsonlite)})
d <- read.csv("mixed_residuals_data.csv")
ctl <- lmeControl(maxIter = 500, msMaxIter = 500, tolerance = 1e-12,
                  msTol = 1e-12, niterEM = 50)
out <- list(`_R` = R.version.string, `_nlme` = as.character(packageVersion("nlme")))
wt <- varComb(varExp(form = ~z), varExp(form = ~g))
for (m in c("ML", "REML")) {
  f <- lme(yhet ~ x + t, random = ~1 | id, weights = wt, data = d,
           method = m, control = ctl)
  f2 <- lme(yhet ~ x + t, random = ~t | id, weights = varExp(form = ~z),
            data = d, method = m, control = ctl)
  f3 <- lme(yhet ~ x + t, random = ~1 | id, weights = varExp(form = ~z),
            correlation = corAR1(form = ~t | id), data = d, method = m,
            control = ctl)
  pack <- function(f) {
    cf <- unlist(coef(f$modelStruct$varStruct, unconstrained = FALSE))
    ar <- if (is.null(f$modelStruct$corStruct)) NULL else
      unname(coef(f$modelStruct$corStruct, unconstrained = FALSE))
    c(list(ll = as.numeric(logLik(f)), b = as.list(fixef(f)),
         se = as.list(sqrt(diag(f$varFix))), gamma = unname(cf), lnsigma0 = log(f$sigma),
         G = unname(as.matrix(getVarCov(f))[lower.tri(getVarCov(f), TRUE)])),
      if (is.null(ar)) NULL else list(rho = ar))
  }
  out[[paste0("ri_", m)]] <- pack(f)
  out[[paste0("rs_", m)]] <- pack(f2)
  out[[paste0("ar1_", m)]] <- pack(f3)
}
writeLines(toJSON(out, digits = 15, auto_unbox = TRUE, pretty = TRUE), "mixed_hetero_R.json")
