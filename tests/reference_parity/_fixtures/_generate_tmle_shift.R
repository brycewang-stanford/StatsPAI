# R txshift with nuisances given from outside, and conditional densities:
# pooled logistic hazards from glm on the long table, and the semiparametric
# density of sl3 (its kernel density is interpolated from a 512-point grid).
suppressMessages({library(txshift); library(sl3); library(data.table)})
set.seed(3)
n <- 250
w1 <- round(rnorm(n), 6); w2 <- rbinom(n, 1, .5)
A <- round(.5 * w1 + .3 * w2 + rnorm(n), 6)
Y <- rbinom(n, 1, plogis(A - w1)); Yc <- round(A + w1 + rnorm(n), 6)
W <- cbind(w1 = w1, w2 = w2)
f <- function(a) dnorm(a, .5 * w1 + .3 * w2)
out <- list()
put <- function(case, name, value)
  out[[length(out) + 1]] <<- data.frame(case = case, name = name, value = value)
for (d in c(-.4, .5)) for (outcome in c("binary", "continuous")) {
  g <- data.table(downshift = f(A - d), noshift = f(A), upshift = f(A + d),
                  upupshift = f(A + 2 * d))
  q <- if (outcome == "binary") function(a) plogis(.8 * a - .8 * w1) else
    function(a) .8 * a + .9 * w1
  y <- if (outcome == "binary") Y else Yc
  for (e in c("tmle", "onestep")) for (fl in c("standard", "weighted")) {
    # txshift takes a given Q on [0, 1] for the TMLE, as it is for the one-step
    s <- function(v) if (e == "tmle") (v - min(y)) / (max(y) - min(y)) else v
    Q <- data.table(noshift = s(q(A)), upshift = s(q(A + d)))
    r <- txshift(W = W, A = A, Y = y, delta = d, estimator = e, fluctuation = fl,
                 gps_bound = 1e-8, g_exp_fit_args = list(fit_type = "external"),
                 Q_fit_args = list(fit_type = "external"), gn_exp_fit_ext = g,
                 Qn_fit_ext = Q)
    case <- paste(outcome, d, e, fl, sep = "_")
    put(case, "psi", r$psi); put(case, "se", sqrt(r$var))
  }
}
K <- 6; br <- quantile(A, seq(0, 1, length = K + 1))
cell <- pmin(findInterval(A, br), K)
long <- do.call(rbind, lapply(1:n, function(i) {
  m <- min(cell[i], K - 1)
  data.frame(b = factor(1:m, levels = 1:K), w1 = w1[i], w2 = w2[i],
             y = as.numeric(1:m == cell[i]))}))
fit <- glm(y ~ b + w1 + w2, binomial, long, epsilon = 1e-14)
H <- cbind(sapply(1:(K - 1), function(k) predict(fit, data.frame(
  b = factor(k, levels = 1:K), w1 = w1, w2 = w2), type = "response")), 1)
S <- t(apply(1 - H, 1, cumprod))
hz <- (H * cbind(1, S[, -K]))[cbind(1:n, cell)] / diff(br)[cell]
dt <- data.table(w1 = w1, w2 = w2, A = A)
task <- sl3_Task$new(dt, covariates = c("w1", "w2"), outcome = "A")
glm_ <- function() make_learner(Lrnr_glm)
ls1 <- Lrnr_density_semiparametric$new(mean_learner = glm_())$train(task)$predict(task)
ls2 <- Lrnr_density_semiparametric$new(mean_learner = glm_(), var_learner = glm_())$
  train(task)$predict(task)
write.csv(data.frame(w1, w2, A, Y, Yc, hazard = hz, location = as.numeric(ls1),
                     location_scale = as.numeric(ls2)), "tmle_shift.csv", row.names = FALSE)
r <- do.call(rbind, out)
r$version <- paste0("txshift ", packageVersion("txshift"), ", sl3 ", packageVersion("sl3"))
write.csv(r, "tmle_shift_r.csv", row.names = FALSE)
