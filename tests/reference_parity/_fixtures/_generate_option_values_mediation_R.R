# R side of test_option_values_mediation_parity.py: the mediator and
# confounder models that cmed does not offer, from glm / MASS::polr and the
# weights of Wodtke and Zhou's estimators. The cells that cmed does offer are
# computed too, as a check of this script. Run from the repository root.
suppressMessages({library(MASS); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fx, "option_values_mediation.csv"))
ctl <- glm.control(epsilon = 1e-14, maxit = 100)
# probability of each value `at` of v under the model of v given `rhs`,
# with the data set nd
model <- function(v, kind, rhs) {
  f <- as.formula(paste(v, "~", rhs))
  if (kind == "linear") { m <- lm(f, d); s <- summary(m)$sigma
    return(function(at, nd) dnorm(at, predict(m, nd), s)) }
  if (kind == "logit") { m <- glm(f, binomial, d, control = ctl)
    return(function(at, nd) dbinom(at, 1, predict(m, nd, type = "response"))) }
  if (kind == "poisson") { m <- glm(f, poisson, d, control = ctl)
    return(function(at, nd) dpois(at, predict(m, nd, type = "response"))) }
  g <- d; g$v <- factor(g[[v]], ordered = TRUE)
  m <- polr(as.formula(paste("v ~", rhs)), g, control = list(reltol = 1e-16, maxit = 5000))
  # Newton steps on polr's solution: its optimiser stops at about 1e-6
  X <- model.matrix(as.formula(paste("~", rhs)), d)[, -1, drop = FALSE]
  th <- c(m$zeta, coef(m)); K <- length(m$zeta); y <- as.integer(g$v)
  nll <- function(p, z = X, k = y) { ze <- c(-Inf, p[1:K], Inf)
    e <- drop(z %*% p[-(1:K)]); plogis(ze[k + 1] - e) - plogis(ze[k] - e) }
  grad <- function(p) { ze <- c(-Inf, p[1:K], Inf); e <- drop(X %*% p[-(1:K)])
    pr <- nll(p); u <- dlogis(ze[y + 1] - e); l <- dlogis(ze[y] - e)
    c(sapply(1:K, function(j) sum((u * (y == j) - l * (y == j + 1)) / pr)),
      -colSums(X * ((u - l) / pr))) }
  for (it in 1:20) { h <- 1e-5
    H <- sapply(seq_along(th), function(j) { s <- replace(0 * th, j, h)
      (grad(th + s) - grad(th - s)) / (2 * h) })
    th <- th - solve(H, grad(th)) }
  lev <- as.numeric(levels(g$v))
  function(at, nd) { z <- model.matrix(as.formula(paste("~", rhs)), nd)[, -1, drop = FALSE]
    nll(th, z, match(rep_len(at, nrow(nd)), lev)) }
}
pd <- glm(d ~ x1 + x2, binomial, d, control = ctl)$fitted.values
sw <- ifelse(d$d == 1, mean(d$d) / pd, (1 - mean(d$d)) / (1 - pd))

cde <- function(M, kind, m) {
  num <- model(M, kind, "d")(d[[M]], d); den <- model(M, kind, "d + x1 + x2")(d[[M]], d)
  g <- data.frame(y = d$yc, D = d$d, M = d[[M]], w = sw * num / den)
  b <- coef(lm(y ~ D * M, g, weights = w)); unname(b["D"] + b["D:M"] * m)
}
int <- function(M, km, L, kl, support) {
  fm <- model(M, km, paste("d + x1 + x2 +", L)); fl <- model(L, kl, "d + x1 + x2")
  mix <- function(star) { nd <- d; nd$d <- star
    Reduce(`+`, lapply(support, function(l) { nd[[L]] <- l
      fm(d[[M]], nd) * fl(l, nd) })) }
  own <- fm(d[[M]], d)
  mu <- function(a, star) { w <- sw * mix(star) / own; s <- d$d == a
    weighted.mean(d$yc[s], w[s]) }
  c(OE = mu(1, 1) - mu(0, 0), IDE = mu(1, 0) - mu(0, 0), IIE = mu(1, 1) - mu(1, 0))
}
# interventional effects by linear regressions and one model per confounder
gform <- function(M, km, Ls, kls, inter) {
  mean_of <- function(v, kind, rhs, nd) {
    if (kind %in% c("logit", "poisson")) {
      m <- glm(as.formula(paste(v, "~", rhs)), if (kind == "logit") binomial else poisson,
               d, control = ctl)
      return(predict(m, nd, type = "response")) }
    if (kind == "linear") return(predict(lm(as.formula(paste(v, "~", rhs)), d), nd))
    p <- model(v, kind, rhs); l <- sort(unique(d[[v]]))
    Reduce(`+`, lapply(l, function(k) k * p(k, nd))) }
  f <- paste("yc ~", if (inter) paste0("d *", M) else paste("d +", M), "+ x1 + x2 +",
             paste(Ls, collapse = "+"))
  fit <- lm(as.formula(f), d)
  mu <- function(a, star) { nd <- d; nd$d <- star
    nm <- mean_of(M, km, "d + x1 + x2", nd); nd$d <- a
    for (j in seq_along(Ls)) nd[[Ls[j]]] <- NULL
    base <- d; base$d <- a
    for (j in seq_along(Ls)) nd[[Ls[j]]] <- mean_of(Ls[j], kls[j], "d + x1 + x2", base)
    nd[[M]] <- nm; mean(predict(fit, nd)) }
  c(total = mu(1, 1) - mu(0, 0), ide = mu(1, 0) - mu(0, 0), iie = mu(1, 1) - mu(1, 0))
}
out <- list(
  cde_logit = cde("m1", "logit", 1), cde_poisson = cde("cnt", "poisson", 1),
  cde_linear = cde("m2", "linear", 0.5), cde_ologit = cde("lo", "ologit", 1),
  int_poisson_ologit = int("cnt", "poisson", "lo", "ologit", 0:2),
  int_linear_logit = int("m2", "linear", "lb", "logit", 0:1),
  int_ologit_poisson = int("lo", "ologit", "cl", "poisson", 0:60),
  int_linear_poisson = int("m2", "linear", "cl", "poisson", 0:60),
  g_linear = gform("m2", "linear", "lo", "linear", FALSE),
  g_logit = gform("m1", "logit", c("lb", "cl"), c("logit", "poisson"), TRUE),
  g_poisson = gform("cnt", "poisson", "lo", "ologit", TRUE),
  g_ologit = gform("lo", "ologit", "m2", "linear", TRUE))
writeLines(toJSON(lapply(out, as.list), digits = NA, auto_unbox = TRUE, pretty = TRUE),
           file.path(fx, "option_values_mediation_R.json"))
