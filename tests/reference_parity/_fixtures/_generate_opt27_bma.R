# sp.bma with a probit link and with every link written out, against BMA.
# Run from this folder: Rscript _generate_opt27_bma.R
suppressMessages({library(BMA); library(jsonlite)})
d <- read.csv("bayes_bma.csv"); xn <- paste0("x", 1:9)
rhs <- paste(xn, collapse = " + ")
pack <- function(b) list(bic = b$bic, postprob = b$postprob, deviance = b$deviance,
  which = apply(b$which, 1, function(w) paste(xn[w], collapse = " ")))
fit <- function(y, fam, OR = 20) pack(bic.glm(as.formula(paste(y, "~", rhs)), data = d, glm.family = fam, OR = OR))
# the exact average over all 512 models, each fitted by glm() to 1e-14
exact <- function(fam) {
  n <- nrow(d); m <- as.matrix(expand.grid(rep(list(c(FALSE, TRUE)), 9)))
  ctl <- glm.control(epsilon = 1e-14, maxit = 200)
  b <- matrix(0, 512, 10); v <- b; bic <- numeric(512)
  for (i in 1:512) {
    X <- cbind(1, as.matrix(d[, xn])[, m[i, ], drop = FALSE])
    f <- glm.fit(X, d$yb, family = fam, control = ctl)
    f <- glm.fit(X, d$yb, family = fam, control = ctl, start = f$coefficients)
    V <- chol2inv(f$qr$qr[seq_len(ncol(X)), seq_len(ncol(X)), drop = FALSE])
    at <- c(TRUE, m[i, ])
    b[i, at] <- f$coefficients; v[i, at] <- diag(V)
    bic[i] <- f$deviance + ncol(X) * log(n)
  }
  p <- exp(-(bic - min(bic)) / 2); p <- p / sum(p)
  mean <- colSums(p * b)
  list(pip = colSums(p * m), mean = unname(mean), sd = sqrt(unname(colSums(p * (v + b^2))) - unname(mean)^2))
}
out <- list(probit = fit("yb", binomial("probit")), probit_all = exact(binomial("probit")))
write_json(out, "opt27_bma_R.json", digits = I(17), auto_unbox = TRUE)
