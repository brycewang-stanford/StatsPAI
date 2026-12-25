# Survey designs and production functions: option values
# (test_option_values_rest_parity.py)
#   Rscript tests/reference_parity/_fixtures/_generate_option_values_rest_R.R
#
# * survey: totals and regressions of a domain with the degrees of freedom of
#   the subset design, and replicate designs centred on their own mean
#   (mse = FALSE).
# * Olley-Pakes / Levinsohn-Petrin with a Markov polynomial of degree 1, 2, 4
#   (prodest has the cubic only) and the translog of Ackerberg, Caves and
#   Frazer: the two steps written out, solved on Richardson derivatives.
suppressMessages({library(survey); library(numDeriv); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
out <- list()
limits <- function(b, se, df) list(b = unname(b), se = unname(se), df = df,
  lo = unname(b - qt(.975, df) * se), hi = unname(b + qt(.975, df) * se))

d <- read.csv(file.path(fx, "survey_calib_data.csv"))
d$dom3 <- d$agegrp == "a" & d$stratum <= 2 & !(d$stratum == 1 & d$psu == 1)
des <- svydesign(~psu, strata = ~stratum, weights = ~d, data = d, nest = TRUE)
sub <- subset(des, dom3)
t3 <- svytotal(~y, sub)
out$domain$total <- limits(coef(t3), SE(t3)[1], degf(sub))
g3 <- svyglm(y ~ income + age, sub)
out$domain$glm <- limits(coef(g3), sqrt(diag(vcov(g3))), degf(sub))
m3 <- svymean(~y, sub)
out$domain$mean <- limits(coef(m3), SE(m3)[1], degf(sub))
m0 <- svymean(~ y + income, des, deff = "replace")
out$deff <- list(replace = unname(deff(m0)),
                 wor = unname(deff(svymean(~ y + income, des, deff = TRUE))))

r <- read.csv(file.path(fx, "survey_replicate_data.csv"))
lin <- svydesign(~psu, strata = ~stratum, weights = ~w, data = r, nest = TRUE)
one <- svydesign(~psu, weights = ~w, data = r, nest = FALSE)
for (mse in c(TRUE, FALSE)) {
  rep <- as.svrepdesign(lin, type = "JKn", mse = mse)
  out$replicate[[paste0("JKn_", mse)]] <- list(
    mean = unname(SE(svymean(~ y + x1, rep))), glm = unname(SE(svyglm(y ~ x1, rep))))
  rep <- as.svrepdesign(one, type = "JK1", mse = mse)
  out$replicate[[paste0("JK1_", mse)]] <- list(
    mean = unname(SE(svymean(~ y + x1, rep))),
    glm = unname(SE(svyglm(y ~ x1, rep))))
}

## ---- production functions
p <- read.csv(file.path(fx, "prodest_panel.csv"))
p <- p[order(p$id, p$year), ]
p$y <- p$y - mean(p$y)                 # moves the constant only
before <- match(paste(p$id, p$year - 1), paste(p$id, p$year))
markov <- function(omega, u, degree) {
  z <- (u - mean(u)) / sd(u)
  resid(lm(omega ~ poly(z, degree)))
}
two_step <- function(proxy, degree, start) {
  f1 <- lm(y ~ l + poly(cbind(k, p[[proxy]]), 3), p)
  bl <- coef(f1)[["l"]]
  phi <- fitted(f1) - bl * p$l
  use <- !is.na(before)
  xi <- function(b) {
    omega <- phi - b * p$k
    resid(f1)[use] + markov(omega[use], omega[before[use]], degree)
  }
  S <- function(b) sum(xi(b)^2)
  b <- optimize(S, start + c(-.3, .3), tol = 1e-10)$minimum
  for (i in 1:6) b <- b - drop(grad(S, b) / hessian(S, b))
  list(l = bl, k = b, ssr = S(b), slope = grad(S, b) / sqrt(S(b)))
}
for (proxy in c("lninv", "m")) for (degree in c(1, 2, 4))
  out$markov[[sprintf("%s_%d", proxy, degree)]] <- two_step(proxy, degree, 0.4)

tl <- function(l, k) cbind(l = l, k = k, ll = l^2 / 2, kk = k^2 / 2, lk = l * k)
acf <- function(degree, start) {
  phi <- fitted(lm(y ~ poly(cbind(l, k, m), 3), p))
  use <- !is.na(before); lag <- before[use]
  W <- tl(p$l, p$k)
  Z <- tl(p$l[lag], p$k[use])
  mom <- function(b) {
    omega <- drop(phi - W %*% b)
    drop(crossprod(scale(Z), markov(omega[use], omega[lag], degree))) / sum(use)
  }
  b <- start
  for (i in 1:30) b <- b - solve(jacobian(mom, b), mom(b))
  list(b = as.list(setNames(b, colnames(W))), moments = max(abs(mom(b))))
}
start <- as.numeric(strsplit(Sys.getenv("ACF_START", "0.6,0.3,0,0,0"), ",")[[1]])
for (degree in c(1, 3)) out$translog[[as.character(degree)]] <- acf(degree, start)
write_json(out, file.path(fx, "option_values_rest_R.json"),
           digits = I(17), auto_unbox = TRUE, pretty = TRUE)
