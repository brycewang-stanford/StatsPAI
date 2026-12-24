# R side of sp.blp: BLPestimatoR (random coefficient on x1, one-step GMM) on the
# integration nodes sp.blp draws, and ivreg / gmm for the logit and nested logit.
# Run from the repository root: Rscript tests/reference_parity/_fixtures/_generate_side_s3_blp.R
suppressPackageStartupMessages({library(jsonlite); library(BLPestimatoR); library(ivreg)})
fix <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fix, "blp_pyblp_data.csv"))
nodes <- fromJSON(file.path(fix, "blp_pyblp.json"))$est_x1$nodes
out <- list(versions = list(R = as.character(getRversion()),
  BLPestimatoR = as.character(packageVersion("BLPestimatoR")),
  ivreg = as.character(packageVersion("ivreg"))))

mk <- unique(d$market_id)
draws <- list(x1 = data.frame(market_id = mk, matrix(nodes, length(mk), length(nodes), byrow = TRUE)))
d$start <- log(d$share) - log(1 - ave(d$share, d$market_id, FUN = sum))
b <- BLP_data(share ~ x1 + price | x1 | 0 + x1 | w1 + w2 + gh_x1 + gh_w1,
  market_identifier = "market_id", product_identifier = "product_id", par_delta = "start",
  productData = d, integration_draws = draws,
  integration_weights = rep(1 / length(nodes), length(nodes)),
  blp_inner_tol = 1e-15, blp_inner_maxit = 100000)
start <- matrix(1, 1, 1, dimnames = list("x1", "unobs_sd"))
f <- estimateBLP(b, start, solver_reltol = 1e-15, printLevel = 0)
# get_elasticities() of version 0.3.4 returns the plain logit formula when price has
# no random coefficient, so the elasticities are taken from its choice probabilities
m0 <- d$market_id == mk[1]; sij <- as.matrix(f$sij)[m0, ]; stopifnot(ncol(sij) == length(nodes))
s0 <- rowMeans(sij); own <- diag(s0) - tcrossprod(sij) / length(nodes)
el <- f$theta_lin["price", ] * sweep(own / s0, 2, d$price[m0], "*")
out$rc <- list(theta_lin = as.numeric(f$theta_lin),
  theta_rc = as.numeric(f$theta_rc), se_lin = as.numeric(f$se_lin), se_rc = as.numeric(f$se_rc),
  minimum = as.numeric(f$local_min), delta = as.numeric(f$delta), el = el)

## Berry (1994) inversion by linear instrumental variables
g <- read.csv(file.path(fix, "berry_logit_data.csv"))
ref <- fromJSON(file.path(fix, "berry_logit_pyblp.json"))$blp_instruments
z <- as.data.frame(ref); names(z) <- paste0("z", seq_along(z))
g <- cbind(g, z)
g$count <- ave(g$share, g$market_id, g$nest, FUN = length) - 1
g$y <- log(g$share) - log(1 - ave(g$share, g$market_id, FUN = sum))
g$within <- log(g$share / ave(g$share, g$market_id, g$nest, FUN = sum))
lin <- function(xn, zn) {
  X <- cbind(1, as.matrix(g[, xn])); Z <- cbind(1, as.matrix(g[, zn])); y <- g$y; n <- nrow(X)
  one <- ivreg(reformulate(xn, "y"), reformulate(zn), data = g)
  V1 <- sandwich::sandwich(one)
  e <- residuals(one)
  W <- solve(crossprod(Z * e)); A <- crossprod(Z, X)
  V <- solve(t(A) %*% W %*% A); b2 <- V %*% t(A) %*% W %*% crossprod(Z, y)
  e2 <- as.numeric(y - X %*% b2); W2 <- crossprod(Z * e2); m <- crossprod(Z, e2)
  B <- V %*% t(A) %*% W
  list(b1 = as.numeric(coef(one)), se1 = as.numeric(sqrt(diag(V1))),
    b2 = as.numeric(b2), se2 = as.numeric(sqrt(diag(B %*% W2 %*% t(B)))),
    j = as.numeric(t(m) %*% W %*% m))
}
zz <- c(names(z), "w")
out$logit <- lin(c("x1", "x2", "price"), c("x1", "x2", zz))
out$nested <- lin(c("x1", "x2", "price", "within"), c("x1", "x2", zz, "count"))
write_json(out, file.path(fix, "side_s3_blp_R.json"), digits = NA, auto_unbox = TRUE, pretty = TRUE)
