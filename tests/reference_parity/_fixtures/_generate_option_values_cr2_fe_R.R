# Reference numbers for tests/reference_parity/test_option_values_cr2_fe_parity.py:
# CR2 / CR3 with fixed effects that are not nested in the clusters.
# clubSandwich as a black box, on plm (within), lm and AER::ivreg (dummies).
# Run from the repository root, before the .do file (it writes the data).
suppressMessages({library(clubSandwich); library(plm); library(AER); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
num <- function(x) unname(as.numeric(x))
set.seed(5)
N <- 30; T <- 6
d <- data.frame(i = rep(1:N, each = T), t = rep(1:T, N))
a <- rnorm(N)[d$i]
d$x <- rnorm(N * T) + 0.3 * d$t
d$z <- rnorm(N * T) + d$i / 20
d$q <- d$x + runif(N * T)
d$y <- d$x + 0.5 * d$z + a + 0.2 * d$t + (1 + 0.5 * abs(d$x)) * rnorm(N * T)
d$s <- d$i %% 8
d$w <- runif(N * T, 0.5, 2)
d <- d[runif(N * T) > 0.1, ]
for (v in c("x", "z", "q", "y", "w")) d[[v]] <- signif(d[[v]], 12)
write.csv(d, file.path(fx, "option_values_cr2_fe.csv"), row.names = FALSE)
d <- read.csv(file.path(fx, "option_values_cr2_fe.csv"))
out <- list(versions = lapply(c(clubSandwich = "clubSandwich", plm = "plm", AER = "AER"),
                              function(p) as.character(packageVersion(p))))
se <- function(m, g, type, k) num(sqrt(diag(vcovCR(m, cluster = d[[g]], type = type)))[k])
fe <- c(individual = "i", twoways = "i + t")
for (e in names(fe)) {
  p <- plm(y ~ x + z, d, index = c("i", "t"), model = "within", effect = e)
  l <- if (e == "twoways") lm(y ~ x + z + factor(i) + factor(t), d) else
    lm(y ~ x + z + factor(i), d)
  out$plm_CR2[[fe[[e]]]] <- sapply(c("i", "s", "t"), function(g) se(p, g, "CR2", 1:2), simplify = FALSE)
  out$lm_CR2[[fe[[e]]]] <- sapply(c("i", "s", "t"), function(g) se(l, g, "CR2", 2:3), simplify = FALSE)
}
# lm's CR3 exists only when deleting a cluster deletes no dummy
out$lm_CR3 <- se(lm(y ~ x + z + factor(i), d), "t", "CR3", 2:3)
m <- ivreg(y ~ x + z + factor(i) | q + z + factor(i), data = d)
out$ivreg <- sapply(c("CR2", "CR3"), function(v) se(m, "t", v, 2:3), simplify = FALSE)
write_json(out, file.path(fx, "option_values_cr2_fe_R.json"), auto_unbox = TRUE, digits = NA, pretty = TRUE)
