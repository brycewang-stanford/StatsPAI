# HC0-HC3 covariance of binary glms: R sandwich::vcovHC (black box).
# Data: marginaleffects_data.csv (synthetic), first 120 rows so that the
# leverage matters; k = integer weights.
suppressPackageStartupMessages({library(sandwich); library(jsonlite)})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
d <- head(read.csv(file.path(here, "marginaleffects_data.csv")), 120)
d$g <- factor(d$g)
d$k <- rep(c(1, 2, 3), 40)
tight <- glm.control(epsilon = 1e-15, maxit = 200)
# Fisher scoring stops on the deviance, which is flat at the maximum: the
# coefficients of a probit are then good to 1e-7 only. Restart it there.
polish <- function(f) {
  for (i in 1:6) f <- suppressWarnings(update(f, start = coef(f)))
  f
}
out <- list(versions = list(sandwich = as.character(packageVersion("sandwich")),
                            R = R.version.string))
for (link in c("logit", "probit", "cloglog")) {
  m <- polish(glm(y ~ x * b + z + g, data = d, family = binomial(link), control = tight))
  # prior weights in the glm sense (the score is scaled by the weight)
  mw <- polish(suppressWarnings(glm(y ~ x * b + z + g, data = d, weights = w,
    family = binomial(link), control = tight)))
  # frequency weights: the expanded rows
  me <- polish(glm(y ~ x * b + z + g, data = d[rep(seq_len(nrow(d)), d$k), ],
    family = binomial(link), control = tight))
  grab <- function(f) {
    r <- list(names = names(coef(f)), coef = unname(coef(f)))
    for (ty in c("HC0", "HC2", "HC3"))
      r[[ty]] <- unname(sqrt(diag(vcovHC(f, type = ty))))
    r$HC3_x_xb <- vcovHC(f, type = "HC3")["x", "x:b"]
    r
  }
  out[[link]] <- list(plain = grab(m), prior = grab(mw), frequency = grab(me))
}
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE), file.path(here, "glm_hc_R.json"))
