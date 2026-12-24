# R reference for test_parts_m1_design_parity.py.
#   Rscript tests/reference_parity/_fixtures/_generate_parts_m1_design.R
# BLCOP 0.3.3 is archived on CRAN; set R_LIBS to the library that holds it.
suppressPackageStartupMessages({library(jsonlite); library(plm)})
fix <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fix, "parts_m1_misc.csv"))
out <- list()

# mean correlations within and between groups, unbalanced panel
u <- d[!(d$id %% 3 == 0 & d$t < 4) & !(d$id == 5 & d$t %in% 6:8), ]
p <- pdata.frame(u, index = c("id", "t"))
out$cortab <- unname(plm::cortab(p$y, grouping = findInterval(as.integer(as.character(p$id)), c(7, 14)) + 1))

# bootstrap-t from given replicates
library(boot)
b <- d[1:25, ]
RNGkind("Mersenne-Twister", "Inversion", "Rejection"); set.seed(20261224)
ratio <- function(x, i) { v <- x$yout[i]; c(mean(v), var(v) / length(v)) }
bt <- boot(b, ratio, R = 199)
ci <- boot.ci(bt, conf = 0.9, type = c("stud", "perc"))
ts <- (bt$t[, 1] - bt$t0[1]) / sqrt(bt$t[, 2])
out$boot <- list(indices = boot.array(bt, indices = TRUE) - 1, stud = ci$student[4:5],
                 perc = ci$percent[4:5],
                 stud7 = unname(bt$t0[1] - quantile(ts, c(.95, .05), type = 7) * sqrt(bt$t0[2])))

# allocation of an adaptive experiment: orthant probabilities, then the floor
arm <- d$arm; m <- as.vector(tapply(d$y, arm, mean)); n <- as.vector(tapply(d$y, arm, length)); K <- length(m)
s <- sqrt(sum((d$y - m[arm])^2) / (nrow(d) - K))
v <- s^2 / n
best <- sapply(1:K, function(k) {
  o <- setdiff(1:K, k)
  S <- diag(v[o], length(o)) + v[k]
  as.numeric(mvtnorm::pmvnorm(lower = rep(0, length(o)), mean = m[k] - m[o], sigma = S,
                              algorithm = if (K <= 4) mvtnorm::TVPACK(1e-14) else mvtnorm::Miwa(4096)))
})
# keep the proportions of the arms above the floor: the unique t with
# sum(pmax(t p, floor)) = 1
floored <- function(p, f) {
  g <- function(t) sum(pmax(t * p, f)) - 1
  pmax(uniroot(g, c(0, 1), tol = 1e-15)$root * p, f)
}
out$bandit <- list(p = best, floor = floored(best, 0.2), floor_small = floored(best, 0.05),
                   chain = floored(c(.5, .449, .051, 0), .05))

# lower-bounded mixtures: the simplex lattice in pseudo-components
low <- c(.1, .25, .05)
L <- as.matrix(mixexp::SLD(3, 3)[, 1:3])
out$mixture <- unname(sweep(L * (1 - sum(low)), 2, low, "+"))

# switchback, biased coin: probabilities of the exposures over all paths
TT <- 12; ell <- 3; q <- 0.3; carry <- 1
flips <- as.matrix(expand.grid(rep(list(0:1), TT / ell)))
paths <- flips[, rep(1:(TT / ell), each = ell)]
pw <- q^rowSums(flips) * (1 - q)^(TT / ell - rowSums(flips))
w <- c(0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0); y <- d$y[1:TT]
one <- function(t) apply(paths[, (t - carry):t], 1, min)
zero <- function(t) apply(1 - paths[, (t - carry):t], 1, min)
tau <- sapply((carry + 1):TT, function(t) y[t] * (prod(w[(t - carry):t]) / sum(pw * one(t)) -
                                                 prod(1 - w[(t - carry):t]) / sum(pw * zero(t))))
out$switchback <- list(y = y, w = w, estimate = mean(tau))

# returns implied by the market portfolio
S <- cov(d[, c("y", "x1", "x2")]); wm <- c(.5, .3, .2)
bl <- BLCOP::BLViews(P = matrix(c(1, -1, 0), 1), q = .1, confidences = 4,
                     assetNames = c("y", "x1", "x2"))
po <- BLCOP::posteriorEst(bl, mu = as.vector(2.5 * S %*% wm), tau = .05, sigma = S)
out$bl <- list(mean = unname(po@posteriorMean), prior = as.vector(2.5 * S %*% wm))

# entropy pooling, one view: exponential tilting, then the mixture
x <- d$x1[1:60]
tilt <- function(l) { e <- exp(l * (x - .4)); e / sum(e) }
l <- uniroot(function(l) sum(tilt(l) * x) - .4, c(-20, 20), tol = 1e-14)$root
out$ep <- list(p = .7 * tilt(l) + .3 / 60)

# kernel density with R's optcosine kernel, support matched to our bandwidth
h <- 0.8; a <- 1 / sqrt(1 - 8 / pi^2)
f <- density(d$y, bw = h / a, kernel = "optcosine", n = 2^19, from = -3, to = 3)
i <- round(seq(1, 2^19, length.out = 13))
out$kde <- list(x = f$x[i], y = f$y[i])

# more variables than rows
W <- d[1:6, c("x1", "x2", "y", "xneg", "yfp", "yout", "xout", "q", "yth", "yneg")]
pc <- prcomp(W, scale. = TRUE)
out$pca <- list(values = pc$sdev^2, loadings = unname(pc$rotation[, 1:5]))

# Mallows weights with the residual variance of the second candidate
fm <- list(y ~ x1, y ~ x1 + x2, y ~ x1 + x2 + xneg, y ~ x1 + q + xneg)
fits <- lapply(fm, lm, data = d)
E <- sapply(fits, resid); k <- sapply(fits, function(z) length(coef(z)))
s2 <- summary(fits[[2]])$sigma^2
qp <- quadprog::solve.QP(crossprod(E), -s2 * k, cbind(1, diag(4)), c(1, 0, 0, 0, 0), meq = 1)
out$mma <- list(weights = pmax(qp$solution, 0), criterion = colSums(E^2) + 2 * s2 * k)

# lasso and ridge with centred, unscaled predictors; lasso penalty grid
X <- as.matrix(d[, c("x1", "x2", "xneg", "q")]); N <- nrow(X)
X <- cbind(X, big = 10 * X[, 1] + d$yfp)
gl <- function(l, a, ...) glmnet::glmnet(X, d$y, alpha = a, lambda = l, thresh = 1e-20, maxit = 1e7, ...)
pen <- 60
la <- gl(pen / (2 * N), 1, standardize = FALSE)
Xc <- scale(X, scale = FALSE)
ri <- solve(crossprod(Xc) + diag(pen, 5), crossprod(Xc, d$y))
g1 <- glmnet::glmnet(X, d$y, nlambda = 100, lambda.min.ratio = 1e-3)
g0 <- glmnet::glmnet(X, d$y, nlambda = 100, lambda.min.ratio = 1e-3, standardize = FALSE)
full <- function(g, y0 = d$y) { # the path stops early; its first value fixes the grid
  g$lambda[1] * (1e-3)^((0:99) / 99) }
stopifnot(max(abs(full(g1)[seq_along(g1$lambda)] / g1$lambda - 1)) < 1e-10)
out$shrink <- list(big = X[, "big"], lasso = as.vector(coef(la)), ridge = as.vector(ri),
                   grid_std = full(g1), grid_raw = full(g0))
writeLines(toJSON(out, digits = 17, auto_unbox = TRUE), file.path(fix, "parts_m1_design_R.json"))
