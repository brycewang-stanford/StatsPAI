# Reference numbers for tests/reference_parity/test_opt27_spatial_R_parity.py.
# spatialreg, sandwich, AER and GWmodel as black boxes, on opt27_spatial.csv.
# Run from the repository root: Rscript <this file>
suppressMessages({library(spdep); library(spatialreg); library(sandwich); library(AER)
                  library(GWmodel); library(sp); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fx, "opt27_spatial.csv"))
W <- as.matrix(read.csv(file.path(fx, "opt27_spatial_W.csv"), header = FALSE))
dimnames(W) <- NULL
lw <- mat2listw(W, style = "W")
out <- list(versions = lapply(c(spatialreg = "spatialreg", sandwich = "sandwich", AER = "AER",
                                GWmodel = "GWmodel"), function(p) as.character(packageVersion(p))))
f <- y ~ x1 + x2
num <- function(b, V) list(names = names(b), b = unname(b), se = unname(sqrt(diag(V))))
# ---- generalised-moments models
for (r in c(FALSE, TRUE)) {
  m <- stsls(f, d, lw, robust = r, HC = if (r) "HC0" else NULL, legacy = FALSE, sig2n_k = FALSE)
  out[[paste0("stsls_", r)]] <- num(coef(m), m$var)
  m <- gstsls(f, d, lw, robust = r, legacy = FALSE, control = list(abs.tol = 1e-20, rel.tol = 1e-15))
  out[[paste0("gstsls_", r)]] <- c(num(coef(m)[names(coef(m)) != "lambda"], m$secstep_var),
                                   lambda = unname(m$lambda))
}
m <- stsls(f, d, lw, sig2n_k = TRUE)
out$stsls_n_k <- num(coef(m), m$var)
m <- gstsls(f, d, lw, sig2n_k = TRUE, control = list(abs.tol = 1e-20, rel.tol = 1e-15))
out$gstsls_n_k <- c(num(coef(m)[names(coef(m)) != "lambda"], m$secstep_var), lambda = unname(m$lambda))
# legacy = TRUE takes the variance from the residuals of the filtered regression
# (e'e / n), the feasible GLS formula.  The default takes another residual sum.
m <- GMerrorsar(f, d, lw, legacy = TRUE, control = list(abs.tol = 1e-20, rel.tol = 1e-15))
out$gmerror <- list(b = unname(coef(m)[c("(Intercept)", "x1", "x2")]), lambda = unname(m$lambda),
                    se = unname(m$rest.se), lambda_se = unname(m$lambda.se))
# is GMerrorsar's standard error of lambda the spread of its own estimate?
set.seed(1)
Ai <- solve(diag(nrow(d)) - 0.63 * W)
sim <- t(replicate(600, {
  s <- d
  s$y <- 1.3 + 1.4 * d$x1 - 0.23 * d$x2 + as.vector(Ai %*% rnorm(nrow(d)))
  v <- suppressWarnings(GMerrorsar(f, s, lw))
  c(v$lambda, v$lambda.se)
}))
out$gmerror_simulation <- list(sd_lambda = sd(sim[, 1]), mean_lambda_se = mean(sim[, 2]))
# composed: White's variance of the regression filtered at that lambda
A <- diag(nrow(d)) - m$lambda * W
g <- data.frame(y = A %*% d$y, c = A %*% rep(1, nrow(d)), x1 = A %*% d$x1, x2 = A %*% d$x2)
l <- lm(y ~ 0 + c + x1 + x2, g)
out$gmerror_HC0 <- list(b = unname(coef(l)), se = unname(sqrt(diag(vcovHC(l, "HC0")))))
# ---- 2SLS without the spatial lag; W X and W^2 X stay instruments
d$wx1 <- W %*% d$x1; d$wx2 <- W %*% d$x2; d$wwx1 <- W %*% d$wx1; d$wwx2 <- W %*% d$wx2
m <- ivreg(yiv ~ d1 + x1 + x2 | z + x1 + x2 + wx1 + wx2 + wwx1 + wwx2, data = d)
out$iv_nolag <- list(names = names(coef(m)), b = unname(coef(m)),
                     HC0 = unname(sqrt(diag(vcovHC(m, "HC0")))),
                     classical = unname(sqrt(diag(vcov(m)))), n = nobs(m), k = length(coef(m)))
# ---- GWR criteria at a bandwidth and GWmodel's golden section on them
s <- SpatialPointsDataFrame(cbind(d$u, d$v), d)
fit <- function(bw, kernel, adaptive) suppressWarnings(
  gwr.basic(y ~ x1 + x2, s, bw = bw, kernel = kernel, adaptive = adaptive)$GW.diagnostic)
for (kernel in c("bisquare", "gaussian")) for (adaptive in c(TRUE, FALSE)) {
  key <- paste(kernel, if (adaptive) "adaptive" else "fixed", sep = ".")
  bw <- if (adaptive) 35 else 60
  g <- fit(bw, kernel, adaptive)
  one <- list(bw = bw, AIC = g$AIC, BIC = g$BIC, AICc = g$AICc)
  top <- if (adaptive) nrow(d) else max(dist(cbind(d$u, d$v)))
  low <- if (adaptive) 20 else 25
  for (cr in c("AIC", "BIC", "AICc"))
    one[[paste0("best_", cr)]] <- gold(function(b) fit(b, kernel, adaptive)[[cr]], low, top,
                                       adapt.bw = adaptive)
  out$gwr[[key]] <- one
}
# ---- a regressor that is another one in other units: spatialreg omits it
# (stsls and gstsls do not: they return slopes of 1e16, so they are not used)
d$x3 <- 2 * d$x1 - 3
co <- list(tol.opt = 1e-12)
fits <- list(sar = lagsarlm(y ~ x1 + x2 + x3, d, lw, control = co),
             sdm = lagsarlm(y ~ x1 + x2 + x3, d, lw, Durbin = TRUE, control = co),
             sem = errorsarlm(y ~ x1 + x2 + x3, d, lw, control = co))
out$collinear <- lapply(fits, function(m) {
  t <- summary(m)$Coef
  sar <- !is.null(m$rho)
  list(names = rownames(t), b = unname(t[, 1]), se = unname(t[, 2]), ll = as.numeric(logLik(m)),
       par = unname(if (sar) m$rho else m$lambda), par_se = unname(if (sar) m$rho.se else m$lambda.se))
})
m <- GMerrorsar(y ~ x1 + x2 + x3, d, lw, legacy = TRUE)
out$collinear$sem_gmm <- list(names = names(coef(m))[1:3], b = unname(coef(m)[1:3]), se = unname(m$rest.se),
                              par = unname(m$lambda))
# ---- Moran's I of counts under a constant risk (Bivand, Pebesma and
# Gomez-Rubio 2013, ch. 9): moments of I over Poisson(r * population) draws
pop <- round(200 + 3 * d$u + 50 * abs(d$x1)); cases <- round(0.02 * pop * (1 + 0.3 * d$x2))
rate <- sum(cases) / sum(pop); s0 <- Szero(lw); set.seed(2)
stat <- function(v) moran(v, lw, length(v), s0)$I
draws <- replicate(20000, stat(rpois(length(pop), rate * pop)))
out$moran_population <- list(population = pop, cases = cases, I = stat(cases), mean = mean(draws),
                             var = var(draws), p_upper = mean(draws >= stat(cases)))
write_json(out, file.path(fx, "opt27_spatial_R.json"), digits = I(17), auto_unbox = TRUE, pretty = TRUE)
