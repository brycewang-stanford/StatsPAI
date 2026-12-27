# sp.cme(covariates=...) and sp.qvf(vce="naive")
# (test_opt27_measurement_R_parity.py). Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_mismeasured.R
source("tests/reference_parity/_fixtures/_side_s3_ml.R")
suppressPackageStartupMessages({ library(statmod); library(lavaan) })
me <- read.csv(file.path(fx, "mismeasured.csv")); out <- list(cme = list(), qvf = list())
q <- gauss.quad.prob(80, "normal"); Wm <- as.matrix(me[, c("w1", "w2", "w3")])
wk <- rowSums(!is.na(Wm)); wb <- rowMeans(Wm, na.rm = TRUE); wss <- rowSums((Wm - wb)^2, na.rm = TRUE)
# the equation of the latent regressor has its own covariates T; given its
# measurements the latent regressor is normal: integrate the outcome over it
cm <- function(y, dens, T) { k <- ncol(T)
  function(p) { g <- drop(T %*% p[4:(3 + k)]); vx <- p[4 + k]; ve <- p[5 + k]
    v <- 1 / (1 / vx + wk / ve); m <- v * (g / vx + wk * wb / ve)
    lw <- -(wk - 1) / 2 * log(2 * pi * ve) - log(wk) / 2 - wss / (2 * ve) + dnorm(wb, g, sqrt(vx + ve / wk), log = TRUE)
    P <- 0; for (i in seq_along(q$nodes)) P <- P + q$weights[i] * dens(me[[y]], p[1] + p[2] * me$z + p[3] * (m + sqrt(v) * q$nodes[i]))
    lw + log(P) } }
D <- list(count = list(poisson(), function(y, e) dpois(y, exp(e))),
          bin = list(binomial(), function(y, e) plogis((2 * y - 1) * e)))
TT <- list(both = cbind(1, me$z, me$v), other = cbind(1, me$v))
for (y in names(D)) for (t in names(TT)) {
  b <- coef(glm(reformulate(c("z", "wb"), y), D[[y]][[1]], transform(me, wb = wb)))
  f <- cm(y, D[[y]][[2]], TT[[t]]); st <- c(b, coef(lm(wb ~ TT[[t]] - 1)), .3, .15)
  s0 <- optim(st, function(p) { v <- suppressWarnings(sum(f(p))); if (is.finite(v)) v else -1e10 },
    method = "BFGS", control = list(fnscale = -1, maxit = 500, reltol = 1e-14))$par
  out$cme[[paste(y, t, sep = "_")]] <- ml_ref(f, s0, me$g)
}
for (t in names(TT)) {
  sm <- sem(paste("X =~ 1*w1 + 1*w2 + 1*w3\nlin ~ X + z\nX ~", c(both = "z + v", other = "v")[[t]],
    "\nw1 ~~ v*w1\nw2 ~~ v*w2\nw3 ~~ v*w3\nw1 + w2 + w3 ~ 0*1\nX ~ 1"), me, meanstructure = TRUE,
    fixed.x = TRUE, missing = "ml", information = "observed", observed.information = "hessian",
    control = list(rel.tol = 1e-14), optim.force.converged = TRUE)
  pe <- parameterEstimates(sm)
  # lavaan's search stops up to 1e-5 standard errors short: Newton steps on
  # the same likelihood (the outcome given the measurements is normal)
  k <- ncol(TT[[t]]); T <- TT[[t]]
  ll <- function(p) { g <- drop(T %*% p[4:(3 + k)]); vx <- p[4 + k]; ve <- p[5 + k]
    v <- 1 / (1 / vx + wk / ve); m <- v * (g / vx + wk * wb / ve)
    -(wk - 1) / 2 * log(2 * pi * ve) - log(wk) / 2 - wss / (2 * ve) + dnorm(wb, g, sqrt(vx + ve / wk), log = TRUE) +
      dnorm(me$lin, p[1] + p[2] * me$z + p[3] * m, sqrt(p[3]^2 * v + p[6 + k]), log = TRUE) }
  key <- c("lin~1", "lin~z", "lin~X", "X~1", if (t == "both") "X~z", "X~v", "X~~X", "w1~~w1", "lin~~lin")
  at <- match(key, paste0(pe$lhs, pe$op, pe$rhs)); r <- ml_ref(ll, pe$est[at], me$g)
  if (max(abs(r$b - pe$est[at]) / r$se) > 1e-4 || max(abs(pe$se[at] / r$se - 1)) > 1e-4 ||
      abs(r$ll - as.numeric(logLik(sm))) > 1e-7) stop("the likelihood is not lavaan's")
  out$cme[[paste0("lin_", t)]] <- r
}
# qvf: the outcome model on the first-stage fit, its own standard errors
ctl <- glm.control(epsilon = 1e-15, maxit = 100)
d <- me[!is.na(me$w1) & !is.na(me$w2), ]; d$hat <- fitted(lm(w1 ~ w2 + v + z, d))
F <- list(lin = gaussian(), count = poisson(), bin = binomial(), pos = Gamma("log"), probit = binomial("probit"))
for (y in names(F)) {
  m <- glm(reformulate(c("hat", "z"), if (y == "probit") "bin" else y), F[[y]], d, control = ctl)
  out$qvf[[y]] <- list(b = unname(coef(m)), se = unname(sqrt(diag(vcov(m)))))
}
out$versions <- ver("lavaan", "statmod", "numDeriv")
save_ref(out, "opt27_mismeasured_R.json")
