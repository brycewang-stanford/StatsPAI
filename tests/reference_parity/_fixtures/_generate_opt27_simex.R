# Prior weights and robust naive covariances of sp.simex
# (test_opt27_measurement_R_parity.py). Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_simex.R
# R simex 1.8 with weighted lm / glm fits, fed the committed draws through a
# replaced rnorm as in _generate_option_values_simex_R.R. simex takes the
# model-based covariance of each fit, so the robust one is composed: the same
# loop with sandwich's HC0 covariance; with the model-based covariance that
# loop must give simex's own numbers (stop() below).
suppressMessages({library(simex); library(sandwich); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
df <- read.csv(file.path(fx, "simex_det_data.csv"))
draws <- as.matrix(read.csv(gzfile(file.path(fx, "simex_det_draws.csv.gz"))))
n <- nrow(df)
df$pw <- round(.4 + 1.7 * abs(sin(seq_len(n))), 4)  # non-integer
df$fw <- as.numeric(seq_len(n) %% 4)                 # zeros: every fourth row
write.csv(df[, c("pw", "fw")], file.path(fx, "opt27_simex_weights.csv"), row.names = FALSE)
pw <- df$pw; fw <- df$fw                              # simex refits without these columns
ctl <- glm.control(epsilon = 1e-16, maxit = 100)
counter <- 0L
imp <- parent.env(asNamespace("simex")); unlockBinding("rnorm", imp)
assign("rnorm", function(n, mean = 0, sd = 1) { counter <<- counter + 1L; draws[, counter] }, envir = imp)
lam <- c(.5, 1, 1.5, 2); B <- 20
FAM <- list(gaussian = NULL, logit = binomial(), probit = binomial("probit"), poisson = poisson())
Y <- c(gaussian = "y", logit = "d", probit = "d", poisson = "cnt")
fit <- function(fam, wt, data) suppressWarnings(eval(bquote(
  if (fam == "gaussian") lm(.(reformulate(c("w", "z"), Y[[fam]])), data, weights = .(as.name(wt)), x = TRUE, y = TRUE)
  else glm(.(reformulate(c("w", "z"), Y[[fam]])), FAM[[fam]], data, weights = .(as.name(wt)), control = ctl, x = TRUE, y = TRUE))))
compose <- function(fam, wt, V) {
  m0 <- fit(fam, wt, df); P <- coef(m0); W <- c(V(m0)); i <- 0
  for (l in lam) { b <- c(); v <- 0
    for (r in 1:B) { i <- i + 1; d <- df; d$w <- d$w + sqrt(l) * .5 * draws[, i]
      m <- fit(fam, wt, d); b <- rbind(b, coef(m)); v <- v + V(m) / B }
    P <- rbind(P, colMeans(b)); W <- rbind(W, c(v - cov(b))) }
  g <- c(0, lam); to <- function(M) apply(M, 2, function(v) sum(coef(lm(v ~ g + I(g^2))) * c(1, -1, 1)))
  list(b = unname(to(P)), se = unname(sqrt(diag(matrix(to(W), 3))))) }
out <- list(); hc0 <- function(m) vcovHC(m, type = "HC0"); df$one <- 1
for (fam in names(FAM)) for (wt in c("pw", "fw", "one")) {
  key <- paste(fam, wt, sep = "_")
  if (wt != "one") {
    counter <- 0L; data <- df
    m <- eval(bquote(if (fam == "gaussian") lm(.(reformulate(c("w", "z"), Y[[fam]])), df, weights = .(as.name(wt)), x = TRUE, y = TRUE)
      else glm(.(reformulate(c("w", "z"), Y[[fam]])), family = .(FAM[[fam]]), data = df, weights = .(as.name(wt)), control = ctl, x = TRUE, y = TRUE)))
    s <- suppressWarnings(simex(m, "w", measurement.error = .5, lambda = lam, B = B, fitting.method = "quadratic",
      jackknife.estimation = "quadratic", asymptotic = FALSE))
    out[[key]] <- list(b = unname(coef(s)), se = unname(sqrt(diag(s$variance.jackknife))))
    own <- compose(fam, wt, vcov)
    print(c(key, max(abs(own$b / out[[key]]$b - 1)), max(abs(own$se / out[[key]]$se - 1))))
    if (max(abs(own$b / out[[key]]$b - 1), abs(own$se / out[[key]]$se - 1)) > 1e-7) stop("composed simex differs from simex")
  }
  if (wt != "fw") out[[paste0(key, "_hc0")]] <- compose(fam, wt, hc0)
}
out$versions <- list(simex = as.character(packageVersion("simex")), sandwich = as.character(packageVersion("sandwich")))
write_json(out, file.path(fx, "opt27_simex_R.json"), digits = I(17), auto_unbox = TRUE, pretty = TRUE)
