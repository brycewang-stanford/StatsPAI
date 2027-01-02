# The data of _generate_close_regressors_R.R (regressors that differ by 1e-5
# or 1e-6, and powers of a calendar year) in the likelihood models beyond
# glm(), and quantile regression. Outcomes that the first file does not have
# are written to close_regressors_ml.csv. Each model is fitted on orthogonal
# combinations Z = (X - m) G of the regressors and mapped back, b = G c and
# V = G V_c G': the optimisers of these packages work with cross-products or
# numerical derivatives and lose the same digits as anyone else's in the raw
# columns. The fitted models are the same.
#   Rscript _generate_close_regressors_ml_R.R      (from this directory)
suppressMessages({library(MASS); library(ordinal); library(survival)
                  library(quantreg); library(nnet); library(jsonlite)})
d <- read.csv("close_regressors.csv")
n <- nrow(d)
set.seed(20270103)
out <- data.frame(
  nb = rnbinom(n, size = 2, mu = exp(0.2 + 0.3 * d$x + 0.1 * d$v)),
  o3 = findInterval(0.5 * d$x + 0.3 * d$v + rlogis(n), c(-1, 1)))
write.csv(out, "close_regressors_ml.csv", row.names = FALSE)
d <- cbind(d, read.csv("close_regressors_ml.csv"))
d$o <- factor(d$o3, ordered = TRUE); d$m3 <- factor(d$o3)
designs <- list(x5 = c("x", "x5"), x6 = c("x", "x6"),
                cubic = c("year", "year2", "year3"))
ctl <- glm.control(epsilon = 1e-14, maxit = 200)
res <- list(R = R.version.string)
for (p in c("MASS", "ordinal", "survival", "quantreg", "nnet"))
  res[[p]] <- as.character(packageVersion(p))
for (k in names(designs)) {
  raw <- as.matrix(d[designs[[k]]])
  # powers of (year - 2013) are exact; their span and the cube are the same
  X <- if (k == "cubic") outer(d$year - 2013, 1:3, `^`) else raw
  X <- sweep(X, 2, colMeans(X))
  q <- qr(X, tol = 1e-14)
  G <- backsolve(qr.R(q), diag(ncol(X))) * sqrt(n)
  Z <- X %*% G
  last <- ncol(X)
  grab <- function(b, V, at) {   # the last regressor: b = G[last, last] c
    list(b = unname(b[at]) * G[last, last],
         se = unname(sqrt(V[at, at])) * abs(G[last, last]))
  }
  one <- list()
  f <- glm.nb(d$nb ~ Z, control = glm.control(epsilon = 1e-14, maxit = 200))
  one$nbreg <- c(grab(coef(f), vcov(f), last + 1), theta = f$theta)
  f <- glm(d$b ~ Z, family = binomial("cloglog"), control = ctl)
  one$cloglog <- grab(coef(f), vcov(f), last + 1)
  f <- glm(d$b ~ Z, family = binomial("probit"), control = ctl)
  one$probit <- grab(coef(f), vcov(f), last + 1)
  for (l in c("logit", "probit")) {
    f <- clm(d$o ~ Z, link = l, control = clm.control(gradTol = 1e-11))
    one[[paste0("o", l)]] <- grab(coef(f), vcov(f), last + 2)
  }
  f <- multinom(d$m3 ~ Z, trace = FALSE, reltol = 1e-16, abstol = 1e-16,
                maxit = 2000, Hess = TRUE)
  one$mlogit <- list(b = unname(coef(f)[2, last + 1]) * G[last, last],
    se = unname(summary(f)$standard.errors[2, last + 1]) * abs(G[last, last]))
  f <- clogit(d$b ~ Z + strata(d$h), method = "exact",
              control = coxph.control(eps = 1e-14, iter.max = 100))
  one$clogit <- grab(coef(f), vcov(f), last)
  f <- rq(d$y ~ Z, tau = 0.5)
  s <- summary(f, se = "nid", covariance = TRUE)
  one$qreg <- grab(coef(f), s$cov, last + 1)
  res[[k]] <- one
}
write(toJSON(res, digits = NA, auto_unbox = TRUE, pretty = TRUE),
      "close_regressors_ml_R.json")
