# Reference numbers for tests/reference_parity/test_opt27_panel_tools_R_parity.py.
# splm has the standardised test of a unit effect in a balanced panel; the rest of
# the first two is composed from lm, AER::ivreg and sandwich::vcovCL.  Run from the repository root: Rscript <this file>
suppressMessages({library(AER); library(sandwich); library(fixest); library(jsonlite)
                  library(splm); library(spdep)})
fx <- "tests/reference_parity/_fixtures"
all <- read.csv(file.path(fx, "panel_ec_data.csv"))
out <- list(versions = lapply(c(AER = "AER", sandwich = "sandwich", fixest = "fixest", splm = "splm"),
                              function(p) as.character(packageVersion(p))))
# ---- standardised LM tests: d = e'De / e'e centred and scaled by its exact
# moments under normal errors (traces with the residual maker, written out)
slm <- function(d, D) {
  m <- lm(y ~ x1 + x2, d)
  X <- model.matrix(m); e <- resid(m); n <- nrow(X); p <- n - ncol(X)
  M <- diag(n) - X %*% solve(crossprod(X)) %*% t(X)
  DM <- D %*% M; t1 <- sum(diag(DM)); t2 <- sum(diag(DM %*% DM))
  z <- (sum(e * (D %*% e)) / sum(e^2) - t1 / p) / sqrt(2 * (p * t2 - t1^2) / (p^2 * (p + 2)))
  c(z = as.numeric(z), p = pnorm(as.numeric(z), lower.tail = FALSE))
}
for (key in c("balanced", "holes")) {
  d <- if (key == "holes") all[all$holes != 1, ] else all
  same <- function(v) outer(v, v, "==") * 1
  Du <- same(d$id); Dt <- same(d$t); n <- nrow(d)
  # Honda's weights: each score over its own standard deviation
  wu <- 1 / sqrt(sum(table(d$id)^2) - n); wt <- 1 / sqrt(sum(table(d$t)^2) - n)
  out$slm[[key]] <- list(individual = slm(d, Du), time = slm(d, Dt),
                         honda = slm(d, wu * Du + wt * Dt), kw = slm(d, Du + Dt))
}
# the same from a package: SLM1 of splm::bsktest (its p-value is two-sided; the
# weights matrix, here a ring, plays no part in this one)
d <- all[order(all$id, all$t), ]; N <- length(unique(d$id))
ring <- matrix(0, N, N); ring[cbind(1:N, 1:N %% N + 1)] <- 1
for (key in c("x1", "x1_x2")) {
  f <- if (key == "x1") y1 ~ x1 else y ~ x1 + x2
  m <- bsktest(f, data = d, index = c("id", "t"), listw = mat2listw(ring, style = "W"),
               test = "LM1", standardize = TRUE)
  out$slm1_splm[[key]] <- c(unname(m$statistic), unname(m$p.value))
}
# ---- Keane-Runkle: 2SLS, forward filter from its residuals, 2SLS again with
# the instruments as they are; HC0 clustered on the unit times G / (G - 1)
d <- all[order(all$id, all$t), ]
f <- y1 ~ x1 + x2 + y2 | x1 + x2 + x3 + x4 + w
e <- matrix(resid(ivreg(f, data = d)), ncol = length(unique(d$t)), byrow = TRUE)
S <- crossprod(e) / nrow(e)
P <- t(chol(solve(S)))   # lower factor; its transpose is upper triangular
filter <- kronecker(diag(nrow(e)), t(P))
g <- as.data.frame(filter %*% cbind(y = d$y1, one = 1, x1 = d$x1, x2 = d$x2, y2 = d$y2))
names(g) <- c("ys", "one", "x1s", "x2s", "y2s")
g <- cbind(g, d[, c("id", "x1", "x2", "x3", "x4", "w")])
m <- ivreg(ys ~ 0 + x1s + x2s + y2s + one | x1 + x2 + x3 + x4 + w, data = g)
G <- nrow(e)
out$keane_runkle <- list(b = unname(coef(m)),
  se_model = unname(sqrt(diag(vcov(m)) / m$sigma^2)),
  se_robust = unname(sqrt(diag(vcovCL(m, cluster = g$id, type = "HC0", cadjust = FALSE)) * G / (G - 1))))
# ---- covariates of the worker-firm model with clustered errors
k <- read.csv(file.path(fx, "parts_m1_akm.csv")); k$region <- k$worker %% 11
for (cl in c("worker", "firm", "region")) {
  m <- feols(y ~ x + i(year) | worker + firm, k, cluster = cl, fixef.tol = 1e-11)
  out$akm[[cl]] <- list(b = unname(coef(m)), se = unname(se(m)))
}
write_json(out, file.path(fx, "opt27_panel_tools_R.json"), digits = I(17),
           auto_unbox = TRUE, pretty = TRUE)
