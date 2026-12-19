# Reference for sp.qte_hd_panel (tests/reference_parity/
# test_qte_panel_hd_parity.py) on qte_panel_hd.csv: glmnet for the two lasso
# selections, fixest for the fixed-effects step of Canay (2011), quantreg for
# the quantile regressions. No R package wraps the whole pipeline, so the
# steps are chained here as the estimator's documentation states them.
#   Rscript _generate_qte_panel_hd_R.R <fixture dir>
suppressMessages({library(glmnet); library(fixest); library(quantreg); library(jsonlite)})
dir <- commandArgs(TRUE)[1]
d <- read.csv(file.path(dir, "qte_panel_hd.csv"))
n <- nrow(d)
cov <- paste0("x", 1:8)
taus <- c(0.1, 0.25, 0.5, 0.75, 0.9)
out <- list(versions = list(R = R.version.string, glmnet = as.character(packageVersion("glmnet")),
                            fixest = as.character(packageVersion("fixest")),
                            quantreg = as.character(packageVersion("quantreg"))),
            taus = taus)

# -- double selection: lasso of y and of d on the standardised controls ---------
X <- as.matrix(d[, cov])
sdn <- function(v) sqrt(mean((v - mean(v))^2))          # divisor n
Xs <- scale(X, center = TRUE, scale = apply(X, 2, sdn))
select <- function(lambda) {
  b <- sapply(list(d$y, d$d), function(target)
    as.numeric(coef(glmnet(Xs, target, lambda = lambda, standardize = FALSE,
                           thresh = 1e-14, maxit = 1e6))[-1]))
  list(lambda = lambda, coef_y = b[, 1], coef_d = b[, 2],
       selected = cov[abs(b[, 1]) > 1e-10 | abs(b[, 2]) > 1e-10])
}
gam <- 0.1 / log(n)
plug <- 1.1 * qnorm(1 - gam / (2 * length(cov))) / sqrt(n) * sdn(d$y)
out$selection <- list(plug_in = select(plug), loose = select(0.02), tight = select(0.5))

# -- the three estimators on a given control set ---------------------------------
fit <- function(controls) {
  rhs <- paste(c("d", controls, "factor(time)"), collapse = " + ")
  coef_d <- function(formula, data) sapply(taus, function(tau)
    unname(coef(rq(formula, tau = tau, data = data, method = "br"))["d"]))
  # Canay: unit effects from the within regression, then quantile regression
  fe <- feols(as.formula(paste("y ~", rhs, "| unit")), data = d)
  b <- coef(fe)
  M <- model.matrix(as.formula(paste("~", rhs)), data = d)[, names(b), drop = FALSE]
  alpha <- ave(d$y - as.numeric(M %*% b), d$unit)
  dd <- d; dd$y_adj <- d$y - alpha
  list(controls = controls, within_d = unname(b["d"]),
       alpha_first_units = unname(tapply(alpha, d$unit, mean)[1:5]),
       canay = coef_d(as.formula(paste("y_adj ~", rhs)), dd),
       dummy_fe = coef_d(as.formula(paste("y ~", rhs, "+ factor(unit)")), d),
       pooled = coef_d(as.formula(paste("y ~", rhs)), d))
}
out$plug_in <- fit(out$selection$plug_in$selected)
out$loose <- fit(out$selection$loose$selected)
write(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
      file.path(dir, "qte_panel_hd_R.json"))
