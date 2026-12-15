# Reference values for sp.anova(m1, m2, ...), sp.mle(lower=, upper=) and the
# cointegrating regressions of sp.cointreg.
# R 4.5.2: stats::anova, bbmle::mle2, cointReg.
#   Rscript _generate_model_tools.R
# Reads cointreg_data.csv; writes model_tools_R.json with its synthetic data.
suppressMessages({library(bbmle); library(cointReg); library(jsonlite)})
v <- function(p) as.character(packageVersion(p))
out <- list(R = R.version.string, bbmle = v("bbmle"), cointReg = v("cointReg"))

set.seed(5); n <- 120
d <- data.frame(a = rnorm(n), b = rnorm(n), c = rnorm(n))
d$y <- 1 + d$a + .2 * d$b + rnorm(n)
d$k <- rpois(n, exp(.2 * d$a)); d$pos <- exp(.5 * d$y); d$w <- runif(n, 1, 2)
d <- round(d, 4); d$b01 <- as.integer(d$y > 1)
out$data <- d
tab <- function(a) { a <- as.data.frame(a); names(a) <- gsub("[^A-Za-z]", "", names(a)); a }
A <- list()
A$lm <- tab(anova(lm(y ~ 1, d), lm(y ~ a, d), lm(y ~ a + b + c, d)))
A$lm_chisq <- tab(anova(lm(y ~ a, d), lm(y ~ a + b + c, d), test = "Chisq"))
A$lm_weights <- tab(anova(lm(y ~ a, d, weights = w), lm(y ~ a + b + c, d, weights = w)))
fam <- list(binomial = list(binomial(), "b01"), gamma = list(Gamma("log"), "pos"),
            poisson = list(poisson(), "k"), gaussian = list(gaussian(), "y"))
for (f in names(fam)) {
  ms <- lapply(c("a", "a + b", "a + b + c"), function(r)
    glm(as.formula(paste(fam[[f]][[2]], "~", r)), family = fam[[f]][[1]],
        data = d, epsilon = 1e-14, maxit = 100))
  A[[f]] <- tab(do.call(anova, ms))
}
out$anova <- A

set.seed(1)
x <- round(rgamma(80, 2.5, 1.2), 4)
nll <- function(a, b) -sum(dgamma(x, a, b, log = TRUE))
one <- function(m) list(coef = as.list(coef(m)), se = as.list(sqrt(diag(vcov(m)))),
                        loglik = -m@min)
box <- function(hi) mle2(nll, start = list(a = 1.5, b = 1), method = "L-BFGS-B",
                         lower = c(a = .1, b = .1), upper = c(a = hi, b = 5),
                         control = list(factr = 10, pgtol = 0))
out$mle <- list(x = x, interior = one(box(10)), at_bound = as.list(coef(box(2))),
  # with a held at its bound the standard error of b is that of the fit in b
  b_given_a2 = one(mle2(function(b) nll(2, b), start = list(b = 1),
                        control = list(reltol = 1e-15))))

ci <- read.csv("cointreg_data.csv"); X <- as.matrix(ci[, 2:3]); n <- nrow(ci)
one1 <- cbind(c = rep(1, n)); tr <- cbind(c = 1, t = 1:n)
pr <- function(m) list(theta = unname(m$theta), se = unname(m$sd.theta),
                       lrse = sqrt(unname(m$omega.u.v)), bw = m$bandwidth$number)
out$cointreg <- list(
  fm = pr(cointRegFM(X, ci$y, one1, kernel = "ba", bandwidth = 5)),
  fm_trend = pr(cointRegFM(X, ci$y, tr, kernel = "ba", bandwidth = 5)),
  fm_qs_andrews = pr(cointRegFM(X, ci$y, one1, kernel = "qs", bandwidth = "and")),
  dols = pr(cointRegD(X, ci$y, one1, kernel = "ba", bandwidth = 5, n.lead = 2, n.lag = 1)))
cat(toJSON(out, digits = I(16), auto_unbox = TRUE), file = "model_tools_R.json")
