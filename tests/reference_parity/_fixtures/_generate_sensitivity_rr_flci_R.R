# HonestDiD's FLCI program for the inputs of sp.sensitivity_rr, without the
# numerical approximations of the shipped package (exact folded-normal
# quantile, ECOS at 1e-10, h by optimize; the closed form at M = 0). The
# functions are those of _generate_honest_did_options_R.R, which explains each
# substitution. Shows that the 1.2e-3 gap to the shipped FLCI is the package's
# simulated quantile and search step.
#
#   cd tests/reference_parity/_fixtures
#   Rscript _generate_sensitivity_rr_flci_R.R
suppressPackageStartupMessages({ library(HonestDiD); library(jsonlite) })

exact_q <- function(p, mu = 0, sd = 1, numSims = 10^6, seed = 0) {
  vapply(mu, function(m) {
    m <- abs(m)
    stats::uniroot(
      function(q) stats::pnorm((q - m) / sd) - stats::pnorm((-q - m) / sd) - p,
      c(0, m + 20 * sd), tol = 1e-14
    )$root
  }, numeric(1))
}
tight_psolve <- function(problem, ...) {
  value <- CVXR::psolve(problem, ..., abstol = 1e-10, reltol = 1e-10,
                        feastol = 1e-10, max_iters = 1000L)
  list(value = value, status = CVXR::status(problem),
       getValue = function(variable) CVXR::value(variable))
}
assignInNamespace(".qfoldednormal", exact_q, ns = "HonestDiD")
assignInNamespace(".psolve", tight_psolve, ns = "HonestDiD")

flci <- function(b, S, npre, npost, l, M, alpha) {
  l <- matrix(l, ncol = 1)
  h0 <- HonestDiD:::.findHForMinimumBias(S, npre, npost, l)
  hmin <- HonestDiD:::.findLowestH(S, npre, npost, l)
  f <- function(h) {
    bd <- HonestDiD:::.findWorstCaseBiasGivenH(h, S, npre, npost, l)
    exact_q(1 - alpha, M * bd$value / h) * h
  }
  hs <- stats::optimize(f, c(hmin, h0), tol = 1e-12)$minimum
  bd <- HonestDiD:::.findWorstCaseBiasGivenH(hs, S, npre, npost, l)
  centre <- sum(c(unlist(bd$optimal.l), l) * b)
  half <- exact_q(1 - alpha, M * bd$value / hs) * hs
  list(lb = centre - half, ub = centre + half, half = half, h = hs,
       status = bd$status)
}

# M = 0: min var(w'b_pre + l'b_post) s.t. w'r_pre + l'r_post = 0, where r is
# the event time relative to the omitted reference period.
flci_m0 <- function(b, S, t, l, alpha) {
  k <- sum(t < 0); r <- t + 1
  Spp <- S[1:k, 1:k, drop = FALSE]; g <- S[1:k, -(1:k), drop = FALSE] %*% l
  Si <- solve(Spp); rp <- r[1:k]
  lam <- drop((-sum(l * r[-(1:k)]) + t(rp) %*% Si %*% g) / (t(rp) %*% Si %*% rp))
  w <- drop(Si %*% (lam * rp - g))
  centre <- sum(w * b[1:k]) + sum(l * b[-(1:k)])
  sd <- sqrt(drop(t(w) %*% Spp %*% w + 2 * t(w) %*% g +
                  t(l) %*% S[-(1:k), -(1:k), drop = FALSE] %*% l))
  half <- stats::qnorm(1 - alpha / 2) * sd
  list(lb = centre - half, ub = centre + half, half = half, h = sd,
       status = "closed_form")
}

inp <- fromJSON("sensitivity_rr_inputs.json", simplifyVector = TRUE)
MSD <- c(0, 0.05, 0.1, 0.25, 0.5)
out <- list()
for (nm in setdiff(names(inp), "_provenance")) {
  cs <- inp[[nm]]
  b <- as.numeric(cs$betahat)
  S <- matrix(as.numeric(unlist(cs$sigma)), nrow = length(b), byrow = TRUE)
  l <- as.numeric(cs$l_vec)
  post <- (cs$npre + 1):length(b)
  sd_t <- sqrt(drop(t(l) %*% S[post, post, drop = FALSE] %*% l))
  t_ev <- c(-(cs$npre + 1):-2, 0:(cs$npost - 1))
  r <- lapply(sd_t * MSD, function(M)
    if (M == 0) flci_m0(b, S, t_ev, l, 0.05)
    else flci(b, S, cs$npre, cs$npost, l, M, 0.05))
  out[[nm]] <- list(M = sd_t * MSD, half = sapply(r, `[[`, "half"),
                    lb = sapply(r, `[[`, "lb"), ub = sapply(r, `[[`, "ub"),
                    status = sapply(r, `[[`, "status"))
}
out$`_provenance` <- list(HonestDiD = as.character(packageVersion("HonestDiD")),
                          CVXR = as.character(packageVersion("CVXR")),
                          R = R.version.string)
writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           "sensitivity_rr_flci_R.json")
