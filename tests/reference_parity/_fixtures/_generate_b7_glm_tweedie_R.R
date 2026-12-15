# References for the Tweedie and user-defined families of sp.glm, and for
# its HC2 / HC3 variances under non-canonical links.
#   Rscript _generate_b7_glm_tweedie_R.R
# Reads b7_glm_tweedie_data.csv, writes b7_glm_tweedie_R.json.
suppressMessages({library(tweedie); library(statmod); library(cplm); library(sandwich)})
d <- read.csv("b7_glm_tweedie_data.csv")
ctl <- glm.control(epsilon = 1e-14, maxit = 200)
num <- function(v) paste0("[", paste(sprintf("%.17g", as.numeric(v)), collapse = ", "), "]")
out <- list()
put <- function(name, ...) {
  a <- list(...)
  out[[name]] <<- paste0("{", paste(sprintf('"%s": %s', names(a), vapply(a, num, "")),
                                    collapse = ", "), "}")
}
fit <- function(name, form, fam, ...) {
  m <- do.call(glm, list(form, data = d, family = fam, control = ctl, ...))
  s <- summary(m)
  put(name, b = coef(m), se = s$coefficients[, 2], phi = s$dispersion,
      deviance = deviance(m), df = df.residual(m))
  m
}
m <- fit("tweedie_15", tw ~ x1 + x2, statmod::tweedie(var.power = 1.5, link.power = 0))
m <- fit("tweedie_16w", tw ~ x1 + x2, statmod::tweedie(var.power = 1.6, link.power = 0),
         weights = d$wt)
m <- fit("tweedie_id", tw ~ x1 + x2, statmod::tweedie(var.power = 1.3, link.power = 0.5))
m <- fit("tweedie_3", I(tw + 0.5) ~ x1 + x2, statmod::tweedie(var.power = 3, link.power = 0))
# density: the series and the Fourier inversion of package tweedie
yy <- c(0, 1e-3, 0.05, 0.4, 1, 3, 12, 60)
for (p in c(1.1, 1.5, 1.9)) for (phi in c(0.3, 2))
  put(sprintf("density_%g_%g", p, phi), y = yy, p = p, phi = phi, mu = 1.7,
      d = dtweedie_series(yy, power = p, mu = 1.7, phi = phi),
      d2 = dtweedie_inversion(yy, power = p, mu = 1.7, phi = phi))
# maximum likelihood over (beta, phi, p)
m <- cpglm(tw ~ x1 + x2, data = d, control = list(bound.p = c(1.01, 1.99)),
           optimizer = "bobyqa")
put("cpglm", b = coef(m), p = m$p, phi = m$phi)
ll <- function(p) {
  g <- glm(tw ~ x1 + x2, data = d, control = ctl,
           family = statmod::tweedie(var.power = p, link.power = 0))
  f <- function(l) -sum(log(dtweedie_series(d$tw, power = p, mu = fitted(g), phi = exp(l))))
  o <- optimize(f, log(c(.2, 3)), tol = 1e-10)
  c(-o$objective, exp(o$minimum))
}
o <- optimize(function(p) -ll(p)[1], c(1.2, 1.9), tol = 1e-8)
best <- ll(o$minimum)
put("profile", p = o$minimum, ll = best[1], phi = best[2])
at <- ll(1.5)
put("profile_15", ll = at[1], phi = at[2])
# quasi families: V(mu) = mu^2 (1 - mu)^2 for a proportion, sqrt link by hand
wed <- list(
  varfun = function(mu) (mu * (1 - mu))^2, validmu = function(mu) all(mu > 0 & mu < 1),
  dev.resids = function(y, mu, wt) {
    2 * wt * ((2 * y - 1) * (log(y / mu) - log((1 - y) / (1 - mu))) - 2 + y / mu +
                (1 - y) / (1 - mu))
  }, initialize = expression({n <- rep.int(1, nobs); mustart <- pmax(0.001, pmin(0.999, y))}),
  name = "wedderburn")
m <- fit("wedderburn", prop ~ x1 + x2, quasi(link = "logit", variance = wed))
m <- fit("quasi_mu", tw ~ x1 + x2, quasi(link = "log", variance = "mu"))
inv2 <- structure(list(linkfun = function(mu) sqrt(mu) * 3, linkinv = function(eta) (eta / 3)^2,
  mu.eta = function(eta) 2 * eta / 9, valideta = function(eta) all(eta > 0),
  name = "3sqrt"), class = "link-glm")
m <- fit("pois_link", wt ~ x1 + x2, poisson(link = inv2))
# leverage-adjusted sandwiches, first 60 rows so that the leverage matters
small <- head(d, 60)
hc <- function(name, form, fam, ...) {
  m <- do.call(glm, list(form, data = small, family = fam, control = ctl, ...))
  for (i in 1:4) m <- update(m, start = coef(m))
  put(name, b = coef(m), HC0 = sqrt(diag(vcovHC(m, type = "HC0"))),
      HC2 = sqrt(diag(vcovHC(m, type = "HC2"))), HC3 = sqrt(diag(vcovHC(m, type = "HC3"))))
}
hc("hc_gamma_log", I(tw + 0.5) ~ x1 + x2, Gamma(link = "log"))
hc("hc_poisson_sqrt", wt ~ x1 + x2, poisson(link = "sqrt"))
hc("hc_gaussian_log", I(tw + 0.5) ~ x1 + x2, gaussian(link = "log"), start = c(0.5, 0, 0))
ver <- vapply(c("tweedie", "statmod", "cplm", "sandwich"), function(p) as.character(packageVersion(p)), "")
ver <- c(R = as.character(getRversion()), ver)
out[["versions"]] <- paste0("{", paste(sprintf('"%s": "%s"', names(ver), ver), collapse = ", "), "}")
writeLines(paste0("{\n", paste(sprintf('"%s": %s', names(out), unlist(out)), collapse = ",\n"), "\n}"),
           "b7_glm_tweedie_R.json")
