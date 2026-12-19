# References for sp.npindep_test, sp.npsym_test, sp.nphet_test and
# sp.npdens_test (tests/reference_parity/test_np_density_tests_parity.py) on
# np_semi_data.csv. np and GoFKernel are run as black boxes; entries under
# "definition" are the integral of the paper by stats::integrate.
#   R_LIBS=~/.statspai-rlib-pc-nonpar2 Rscript _generate_np_density_tests_R.R <fixture dir>
suppressMessages({library(np); library(GoFKernel); library(jsonlite)})
options(np.messages = FALSE)
dir <- commandArgs(TRUE)[1]
d <- read.csv(file.path(dir, "np_semi_data.csv"))
n <- nrow(d)
out <- list(versions = list(R = R.version.string, np = as.character(packageVersion("np")),
                            GoFKernel = as.character(packageVersion("GoFKernel"))))
kde <- function(u, x, h) sapply(u, function(t) mean(dnorm((t - x) / h)) / h)

# -- independence: metric entropy, np::npdeptest --------------------------------
dep <- function(x, y) {
  r <- npdeptest(x, y, boot.num = 9)
  list(Srho = r$Srho, bw_x = r$bw.data.x, bw_y = r$bw.data.y, bw_joint = r$bw.joint)
}
out$dep <- list(a_w = dep(d$a, d$w), z_y = dep(d$z, d$y), a_inst = dep(d$a, d$inst))

# -- symmetry: metric entropy, np::npsymtest ------------------------------------
hell <- function(a, b, h) integrate(function(u) 0.5 * (sqrt(kde(u, a, h)) - sqrt(kde(u, b, h)))^2,
                                    -Inf, Inf, rel.tol = 1e-12, subdivisions = 5000)$value
sym <- function(x, bw) {
  r <- if (is.null(bw)) npsymtest(x, boot.num = 9) else npsymtest(x, boot.num = 9, bw = bw)
  # np standardises the data: data.rotate is -(x - mean) / sd
  list(Srho = r$Srho, bw = r$bw, sd = sd(x),
       rotate_gap = max(abs(r$data.rotate + (x - mean(x)) / sd(x))),
       definition_mean = hell(x, 2 * mean(x) - x, r$bw * sd(x)),
       definition_median = hell(x, 2 * median(x) - x, r$bw * sd(x)))
}
out$sym <- list(w_half = sym(d$w, 0.5), m_03 = sym(d$m, 0.3), w_default = sym(d$w, NULL),
                a_default = sym(d$a, NULL))

# -- homoskedasticity: Zheng's moment test of u^2 - s^2, np::npcmstest ----------
het <- function(u, x) {
  aux <- data.frame(u2 = u^2)
  m <- lm(u2 ~ 1, data = aux, x = TRUE, y = TRUE)
  r <- npcmstest(model = m, xdat = x, ydat = aux$u2, distribution = "asymptotic")
  list(Jn = r$Jn, In = r$In, bw = r$bws$bw, sigma2 = mean(u^2))
}
out$het <- list(
  y_on_a_w = het(residuals(lm(y ~ a + w, data = d)), d[, c("a", "w")]),
  s_on_a_b = het(residuals(lm(s ~ a + b, data = d)), d[, c("a", "b")]),
  p_on_z = het(residuals(lm(p ~ z, data = d)), d["z"]))

# -- parametric density: definition, and GoFKernel::fan.test for the record -----
fan_def <- function(x, h) {
  m <- mean(x); s <- sd(x)
  ise <- integrate(function(u) (kde(u, x, h) - dnorm(u, m, sqrt(s^2 + h^2)))^2, -Inf, Inf,
                   rel.tol = 1e-12, subdivisions = 5000)$value
  list(h = h, ise = ise)
}
out$fan <- list(definition = list(a = fan_def(d$a, 0.4), w = fan_def(d$w, 0.6)),
  gofkernel = list(a = unname(fan.test(d$a, dnorm, par = list(mean = mean(d$a), sd = sd(d$a)),
                                       bw = 0.4)$statistic)))
# fan.test under a true simple null, N(0, 1) samples against dnorm: a statistic
# that is N(0, 1) under the null would average about 0
set.seed(11)
out$fan$gofkernel$null <- lapply(c(100, 400), function(k) {
  s <- sapply(1:40, function(i) { x <- rnorm(k)
    fan.test(x, dnorm, bw = 1.06 * sd(x) * k^(-0.2))$statistic })
  list(n = k, reps = 40, mean = mean(s), sd = sd(s), reject_5pct = mean(s > qnorm(0.95)))
})
write(toJSON(out, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
      file.path(dir, "np_density_tests_R.json"))
