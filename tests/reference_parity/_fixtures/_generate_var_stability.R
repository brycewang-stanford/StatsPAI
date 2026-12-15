# Fluctuation tests of the equations of a VAR (vars::stability, every type)
# and of a VECM (the same strucchange::efp and sctest on the equations of
# urca::cajorls; vars::stability fails on a vec2var object).
# Run in this folder: Rscript _generate_var_stability.R
suppressPackageStartupMessages({library(vars); library(urca); library(strucchange); library(jsonlite)})
d <- read.csv("var_dynamic_data.csv")[1:120, ]
types <- c("OLS-CUSUM", "Rec-CUSUM", "Rec-MOSUM", "OLS-MOSUM", "RE", "ME", "Score-CUSUM", "Score-MOSUM", "fluctuation")
test <- function(e) { t <- sctest(e)
  list(stat = as.numeric(t$statistic), p = as.numeric(t$p.value)) }
v <- VAR(d[, c("a", "b")], p = 2)
out <- list(versions = list(vars = as.character(packageVersion("vars")),
  strucchange = as.character(packageVersion("strucchange")), R = R.version.string))
out$var <- lapply(setNames(types, types), function(ty)
  lapply(stability(v, type = ty, h = 0.15)$stability, test))
jo <- ca.jo(d[, c("p", "q", "r")], type = "trace", ecdet = "const", K = 3, spec = "transitory")
fit <- cajorls(jo, r = 1)$rlm
X <- model.matrix(fit); Y <- fit$residuals + fit$fitted.values
out$vec <- lapply(setNames(types, types), function(ty)
  lapply(setNames(1:3, c("D_p", "D_q", "D_r")), function(i) {
    y <- Y[, i]; test(efp(y ~ X - 1, type = ty, h = 0.15)) }))
write_json(out, "var_stability.json", digits = 17, auto_unbox = TRUE)
