# Limited dependent variable models on awkward data (2026-12-27), R side.
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_limdep_R.R
suppressPackageStartupMessages({library(glmmTMB); library(jsonlite)})
fx <- Sys.getenv("FX", "tests/reference_parity/_fixtures")
d <- read.csv(file.path(fx, "opt27_limdep_data.csv"))
d$f <- factor(d$f)
out <- list(versions = list(R = as.character(getRversion())))
for (p in c("glmmTMB", "arm", "performance", "MASS"))
  out$versions[[p]] <- as.character(packageVersion(p))

# glmmTMB differentiates its likelihood automatically; nlminb stops a little
# early, so Newton steps on the package's own gradient and Hessian finish.
tmb <- function(formula, disp, family, data, weights = NULL) {
  data$w_ <- if (is.null(weights)) 1 else data[[weights]]
  fit <- suppressWarnings(glmmTMB(formula, dispformula = disp, family = family,
                                  data = data, weights = w_))
  par <- fit$fit$par
  for (i in 1:6) par <- par - solve(fit$obj$he(par), as.vector(fit$obj$gr(par)))
  stopifnot(max(abs(fit$obj$gr(par))) < 1e-8)
  se <- sqrt(diag(solve(fit$obj$he(par))))
  k <- names(par) == "beta"
  list(names = c(names(fixef(fit)$cond), paste0("disp:", names(fixef(fit)$disp))),
       b = unname(c(par[k], par[!k])), se = unname(c(se[k], se[!k])),
       ll = -fit$obj$fn(par), n = nobs(fit),
       # as glmmTMB returned them
       b0 = unname(c(fixef(fit)$cond, fixef(fit)$disp)))
}
cc <- function(...) d[complete.cases(d[c("x1", "x2", "f", ...)]), ]
run <- list()
for (o in c("expo", "off")) {
  tail <- if (o == "expo") "offset(log(expo))" else "offset(off)"
  g <- as.formula(paste("yn ~ x1 + x2 + f +", tail))
  p <- as.formula(paste("yp ~ x1 + x2 + f +", tail))
  run[[paste0("gnbreg_", o)]] <- tmb(g, ~z, nbinom2(), cc("yn", "z", o))
  run[[paste0("gnbreg_fw_", o)]] <- tmb(g, ~z, nbinom2(), cc("yn", "z", "fw", o), "fw")
  run[[paste0("gpoisson_", o)]] <- tmb(p, ~1, genpois(), cc("yp", o))
  run[[paste0("gpoisson_fw_", o)]] <- tmb(p, ~1, genpois(), cc("yp", "fw", o), "fw")
}
out$tmb <- run

# glm stops on the change of the deviance, which leaves 1e-7 in a coefficient:
# thirty more iterations from there
finish <- function(fit) suppressWarnings(
  update(fit, start = coef(fit), control = list(epsilon = 1e-300, maxit = 30)))

# deviance of a family given by its variance and its unit deviance
g <- cc("cost")
fit <- glm(cost ~ x1 + x2 + f, family = Gamma("log"), data = g,
           control = list(epsilon = 1e-15, maxit = 100))
fit <- finish(fit)
s <- summary(fit)$coefficients
out$gamma <- list(b = s[, 1], se = s[, 2], deviance = deviance(fit), null = fit$null.deviance)
v <- MASS::negative.binomial(2)
fit <- glm(yp ~ x1 + x2 + f, family = v, data = cc("yp"),
           control = list(epsilon = 1e-15, maxit = 100))
fit <- finish(fit)
s <- summary(fit)$coefficients
out$nb_fixed <- list(b = s[, 1], se = s[, 2], deviance = deviance(fit), null = fit$null.deviance)
# a power link
fit <- glm(cost ~ x1 + x2, family = Gamma(power(0.5)), data = cc("cost"),
           start = c(1.6, 0, 0), control = list(epsilon = 1e-15, maxit = 100))
fit <- finish(fit)
s <- summary(fit)$coefficients
out$gamma_sqrt <- list(b = s[, 1], se = s[, 2], deviance = deviance(fit))

# leave a binary input as it is: standardize(unchanged = )
h <- cc("cost", "z")
u <- arm::standardize(lm(cost ~ x1 + x2 + z, h), unchanged = "x2")
out$standardize <- list(b = unname(coef(u)), se = unname(sqrt(diag(vcov(u)))))

# zero inflation: the verdict at three tolerances
h <- cc("yn", "yz")
for (y in c("yn", "yz", "b2")) for (tol in c(0.01, 0.05, 0.1, 0.4)) {
  fit <- glm(as.formula(paste(y, "~ x1 + x2")), poisson, h)
  z <- performance::check_zeroinflation(fit, tolerance = tol)
  msg <- paste(capture.output(print(z), type = "message"), collapse = " ")
  out$zeros[[paste(y, tol)]] <- list(ratio = z$ratio, observed = z$observed.zeros,
    predicted = z$predicted.zeros, tolerance = z$tolerance,
    verdict = if (grepl("underfitting", msg)) "under" else if (grepl("overfitting", msg)) "over" else "ok")
}
write_json(out, file.path(fx, "opt27_limdep_R.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
