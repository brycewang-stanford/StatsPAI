# Options of the decompositions, the count comparison, the dose response, trees
# and weighted moments that no comparison had used (2026-12-27).
#   Rscript _generate_opt27_post.R
# Data: files already in this folder. "composed": built from standard functions.
suppressMessages({library(jsonlite); library(ddecompose); library(dineq); library(pscl); library(MASS); library(partykit); library(ivreg); library(ks); library(sandwich)})
f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
here <- dirname(normalizePath(f)); get <- function(x) read.csv(file.path(here, x)); num <- function(v) unname(as.numeric(v))
out <- list(versions = sapply(c("ddecompose", "dineq", "pscl", "MASS", "partykit", "ivreg", "ks"), function(p) as.character(packageVersion(p))))

# ---- dfl_decompose: a grid of quantiles, with weights --------------------------
d <- get("dq_wage.csv"); d$w <- round(.5 + d$educ / 10, 3); q <- c(.15, .5, .85)
for (ref in c(TRUE, FALSE)) { r <- suppressWarnings(dfl_decompose(log_wage ~ educ + exper + tenure, data = d, weights = w, group = female,
    reference_0 = ref, statistics = "quantiles", probs = q, trimming = FALSE))$decomposition_quantiles
  out$dfl[[if (ref) "ref0" else "ref1"]] <- list(gap = r[["Observed difference"]], composition = r[["Composition effect"]], structure = r[["Structure effect"]]) }

# ---- Shapley value over weighted least squares fits (composed, dineq indices) ---
x <- c("educ", "exper", "tenure")
shap <- function(ix) sapply(x, function(j) { o <- setdiff(x, j); tot <- 0
  val <- function(S) if (!length(S)) 0 else ix(fitted(lm(reformulate(S, "wage"), d, weights = w)), d$w)
  for (k in 0:2) for (S in combn(o, k, simplify = FALSE)) tot <- tot + factorial(k) * factorial(2 - k) / 6 * (val(c(S, j)) - val(S)); tot })
out$shapley <- lapply(list(theil_t = theil.wtd, theil_l = mld.wtd, gini = gini.wtd), function(g) num(shap(g)))

# ---- quantile_convention = "statspai" (composed): the type 4 quantile, the Gaussian
# kernel at it with 1.06 sd n^(-1/5) (effective n), least squares on that RIF --------
rif <- function(y, w, tau) { o <- order(y)
  q <- if (all(w == w[1])) num(quantile(y, tau, type = 4)) else approx(cumsum(w[o]) / sum(w), y[o], tau)$y
  h <- 1.06 * sqrt(cov.wt(cbind(y), w / sum(w))$cov[1]) * (sum(w)^2 / sum(w^2))^(-1 / 5)
  q + (tau - (y <= q)) / weighted.mean(dnorm(y, q, h), w) }
R2 <- function(y, w, tau) if (is.na(tau)) rif(y, w, .75) - rif(y, w, .25) else rif(y, w, tau)
reg <- function(r, D, w) num(coef(lm(reformulate(x, "r"), cbind(D[x], r = r, omega = w), weights = omega)))
A <- d$female == 0; M <- function(D, w) c(1, sapply(D[x], weighted.mean, w))
for (tau in c(.1, .5, .9, NA)) { key <- if (is.na(tau)) "iqr" else paste0("q", 100 * tau); one <- rep(1, nrow(d))
  ra <- R2(d$log_wage[A], one[A], tau); rb <- R2(d$log_wage[!A], one[!A], tau); dx <- M(d[!A, ], one[!A]) - M(d[A, ], one[A])
  out$own_rule$rif[[key]] <- list(total = mean(rb) - mean(ra), ref0 = sum(dx * reg(ra, d[A, ], one[A])), ref1 = sum(dx * reg(rb, d[!A, ], one[!A])))
  p <- fitted(suppressWarnings(glm(A ~ educ + exper + tenure, binomial, d, weights = w, control = glm.control(1e-15, 100)))); pa <- sum(d$w[A]) / sum(d$w)
  b <- function(k, w) reg(R2(d$log_wage[k], w, tau), d[k, ], w); wa <- d$w[A]; wb <- d$w[!A]
  ba <- b(A, wa); bb <- b(!A, wb); ma <- M(d[A, ], wa); mb <- M(d[!A, ], wb)
  c0 <- wb * (p / (1 - p))[!A] * (1 - pa) / pa; b0 <- b(!A, c0); m0 <- M(d[!A, ], c0)
  c1 <- wa * ((1 - p) / p)[A] * pa / (1 - pa); b1 <- b(A, c1); m1 <- M(d[A, ], c1)
  out$own_rule$ffl[[key]] <- list(ref0 = c(sum((m0 - mb) * bb), sum(ma * (ba - b0)), sum(m0 * (b0 - bb)), sum((ma - m0) * b0)),
                                  ref1 = c(sum((ma - m1) * ba), sum(mb * (b1 - bb)), sum(m1 * (ba - b1)), sum((m1 - mb) * b1))) }

# ---- predicted counts 0 to 14 of the four count models ---------------------------
k <- get("ldv_margins_counts.csv"); z <- zeroinfl.control(reltol = 1e-15, maxit = 20000, EM = FALSE)
m <- list(poisson = glm(y ~ x + f, poisson, k, control = glm.control(1e-15)), nbreg = glm.nb(y ~ x + f, k, control = glm.control(1e-15, 200)),
          zip = zeroinfl(y ~ x + f | z + x, k, control = z), zinb = zeroinfl(y ~ x + f | z + x, k, dist = "negbin", control = z))
nb <- m$nbreg; prob <- list(poisson = function(j) dpois(j, fitted(m$poisson)), nbreg = function(j) dnbinom(j, size = nb$theta, mu = fitted(nb)))
for (nm in c("poisson", "nbreg")) out$countfit[[nm]] <- sapply(0:14, function(j) mean(prob[[nm]](j)))
for (nm in c("zip", "zinb")) out$countfit[[nm]] <- num(colMeans(predprob(m[[nm]], at = 0:14)))[1:15]
out$countfit$observed <- sapply(0:14, function(j) mean(k$y == j))

# ---- Pr(y > 0) of a hurdle model: its likelihood splits, so this part is a logit ---
h <- glm((y > 0) ~ z + x + f, binomial, k, control = glm.control(1e-15)); nd <- list("richardson", r = 4, d = .01)
o <- marginaleffects::avg_predictions(h, type = "response", numderiv = nd)
A <- lapply(c(.004, .002), function(e) as.data.frame(marginaleffects::avg_slopes(h, variables = c("z", "x"), eps = e, numderiv = nd)))
rich <- function(v) (4 * A[[2]][[v]] - A[[1]][[v]]) / 3
out$positive <- list(level = c(o$estimate, o$std.error), terms = A[[1]]$term, dydx = rich("estimate"), se = rich("std.error"))

# ---- Hirano-Imbens curve after each transformation of the dose (composed) --------
g <- get("gps_hirano_imbens_data.csv"); lv <- c(.5, 1, 2, 3, 5, 8); n <- nrow(g)
skew <- function(v) { v <- (v - mean(v)) / sd(v); mean(v^3) / mean(v^2)^1.5 }
bc <- function(l) function(v) if (abs(l) < 1e-12) log(v) else (v^l - 1) / l
root <- function(h, a, b) uniroot(h, c(a, b), tol = 1e-15, maxiter = 1000)$root
X <- model.matrix(~ x1 + x2 + x3, g)
profile <- function(l) { e <- lm.fit(X, bc(l)(g$t))$residuals; -n / 2 * log(mean(e^2)) + (l - 1) * sum(log(g$t)) }
slope <- function(l) (profile(l + 1e-4) - profile(l - 1e-4)) / 2e-4
kk <- root(function(k) skew(log(g$t - k)), min(g$t) - 5, min(g$t) - 1e-6); lam <- root(function(l) skew(bc(l)(g$t)), -2, 3)
box <- root(slope, -2, 3)
maps <- list(log = log, lnskew0 = function(v) log(v - kk), bcskew0 = bc(lam), boxcox = bc(box))
for (nm in names(maps)) { h <- maps[[nm]]; e <- lm.fit(X, h(g$t)); s <- sqrt(mean(e$residuals^2)); mu <- num(X %*% e$coefficients)
  G <- function(v) dnorm(h(v), mu, s); g$r <- G(g$t); b <- coef(lm(y ~ t + I(t^2) + r + I(r^2) + I(t * r), g))
  out$dose[[nm]] <- list(par = c(lnskew0 = kk, bcskew0 = lam, boxcox = box)[nm], sigma = s,
    curve = sapply(lv, function(v) { r <- G(v); mean(b[1] + b[2] * v + b[3] * v^2 + b[4] * r + b[5] * r^2 + b[6] * v * r) })) }

# ---- a 0/1 outcome kept as a number: a regression tree ----------------------------
s <- get("ctree_small.csv"); t <- ctree(y ~ ., s, control = ctree_control(alpha = .5, minsplit = 20L, minbucket = 7L))
out$tree <- list(node = num(predict(t, type = "node")), fitted = num(predict(t, type = "response")))

# ---- 2SLS on weighted z-scores ---------------------------------------------------
p <- get("opt27_np.csv"); p <- p[complete.cases(p[, c("y", "a", "w", "z", "wt", "m")]), ]
score <- function(v) { w <- p$wt / mean(p$wt); c <- v - weighted.mean(v, w); c / sqrt(sum(w * c^2) / (length(v) - 1)) }
e <- data.frame(lapply(p[, c("y", "a", "m", "z")], score)); i <- ivreg(y ~ a + z | m + z, data = e, weights = p$wt)
out$standard <- list(b = num(coef(i)[2:3]), se = num(sqrt(diag(vcov(i)))[2:3]))

# ---- weighted kernel density (ks, exact sums) --------------------------------------
v <- seq(-3, 3, .5); wt <- p$wt / sum(p$wt) * nrow(p)
out$density <- list(at = v, h = .4, f = num(kde(p$w, h = .4, w = wt, eval.points = v, binned = FALSE)$estimate))
q <- get("opt27_np.csv"); q <- q[complete.cases(q[, c("y", "a", "w", "z", "u")]), ]; out$density$nrd0 <- bw.nrd0(q$w)

# ---- bootstrap intervals of marginaleffects: the call with each conf_type, and the
# resamples boot() draws from that seed, for the other side to refit on ---------------
b <- p; b$up <- as.integer(b$y > 1); b$sq <- b$z^2
m <- glm(up ~ a + z + sq, binomial, b, control = glm.control(1e-14, 100)); x <- marginaleffects::avg_comparisons(m, variables = list(a = "sd", z = "iqr"))
for (ty in c("perc", "norm", "basic", "bca")) { set.seed(3); r <- as.data.frame(suppressWarnings(marginaleffects::inferences(x, method = "boot", R = 119, conf_type = ty)))
  out$boot[[ty]] <- rbind(r$conf.low, r$conf.high) }
set.seed(3); out$boot$rows <- boot::boot.array(boot::boot(b, function(d, i) 0, R = 119), indices = TRUE)
out$boot$terms <- r$term; out$boot$estimate <- r$estimate

# ---- series regression, HC0 ----------------------------------------------------------
m <- lm(y ~ z + w + I(w^2) + I(w^3), q); L <- cbind(1, mean(q$z), v, v^2, v^3); V <- vcovHC(m, "HC0")
out$series <- list(b = num(coef(m)[2]), se = num(sqrt(V[2, 2])), fit = num(L %*% coef(m)), fit_se = num(sqrt(diag(L %*% V %*% t(L)))))

# ---- single index with the triangular kernel, composed: np has none ---------------------
q <- get("opt27_np.csv"); q <- q[complete.cases(q[, c("s", "a", "w", "z")]), ]
loss <- function(p, y = q$s) { v <- q$a + p[1] * q$w + p[2] * q$z; K <- pmax(1 - abs(outer(v, v, "-")) / exp(p[3]), 0); diag(K) <- 0
  r <- mean((y - K %*% y / rowSums(K))^2); if (is.finite(r)) r else 1e9 }
best <- list(value = Inf)
for (s1 in c(.6, 1.2, 2)) for (s2 in c(-1.5, -.6, 0)) for (h in c(.3, .7, 1.5)) { o <- list(par = c(s1, s2, log(h)))
  for (i in 1:6) o <- optim(o$par, loss, control = list(reltol = 1e-16, maxit = 5000)); if (o$value < best$value) best <- o }
out$index <- list(beta = best$par[1:2], bw = exp(best$par[3]), value = best$value)
write_json(out, file.path(here, "opt27_post_R.json"), auto_unbox = TRUE, digits = NA)
