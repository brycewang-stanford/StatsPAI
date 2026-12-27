# Several cutoffs or boundary points, and the kink design: options without a number
# of R next to them.
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_rd_multi.R
# Data: option_values_rd.csv with rows made missing by the rule below.
suppressMessages({
  library(jsonlite); library(sandwich); library(rdmulti); library(rdrobust)
})
fx <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fx, "option_values_rd.csv"))
i <- seq_len(nrow(d))
d$y[i %% 19 == 0] <- NA
w <- 1 + (i %% 4) / 2  # rdms() looks weightsvec up by name
d$tr <- as.numeric(d$x >= 0 & d$x2 >= 0)
quiet <- function(e) { r <- NULL; invisible(capture.output(r <- suppressWarnings(suppressMessages(e)))); r }
num <- function(v) unname(as.numeric(v))
out <- list()

# composed: sp.rdmc(cutoffs=, kernel="gaussian"), lm() with vcovHC(HC1)
out$shared_gaussian <- lapply(c(-0.3, 0.2), function(c) {
  s <- d[!is.na(d$y), ]; s$r <- s$x - c; s$t <- as.numeric(s$r >= 0); s$k <- dnorm(s$r / 0.25)
  m <- lm(y ~ r * t, data = s, weights = k)
  c(coef(m)["t"], sqrt(diag(vcovHC(m, type = "HC1")))["t"])
})
out$shared_gaussian <- lapply(out$shared_gaussian, num)

# rdmulti 2.0.0
pick <- function(r, k) list(conv = num(r$Coefs)[1:k], bc = num(r$B)[1:k], v = num(r$V)[1:k], h = num(r$H[1, 1:k]))
two <- function(...) pick(quiet(rdms(Y = d$y, X = d$x, X2 = d$x2, zvar = d$tr, C = c(0, 0), C2 = c(0.2, 0.5), ...)), 2)
out$points <- list(
  cluster = two(cluster = d$g, vcevec = c("cr1", "cr1")),
  covs = two(covs_mat = d$z), weights = two(weightsvec = c("w", "w")),
  hc2 = two(vcevec = c("hc2", "hc2")))
one <- function(...) pick(quiet(rdms(Y = d$y, X = d$x, C = c(-0.3, 0.2), ...)), 2)
out$cumulative <- list(cluster = one(cluster = d$g, vcevec = c("cr1", "cr1")),
                       hc3_epa = one(vcevec = c("hc3", "hc3"), kernelvec = c("epa", "epa")))
unit <- function(...) pick(quiet(rdmc(Y = d$y, X = d$x, C = d$cut, ...)), 2)
out$unit <- list(cluster = unit(cluster = d$g, vcevec = c("cr1", "cr1")),
                 hc2_p2 = unit(vcevec = c("hc2", "hc2"), pvec = c(2, 2)))

# the kink at a cutoff of 0.1: rdrobust(deriv = 1)
rk <- function(...) { r <- quiet(rdrobust(d$y, d$x, c = 0.1, deriv = 1, vce = "hc1", ...))
  list(coef = num(r$coef[, 1]), se = num(r$se[, 1]), h = num(r$bws[1, 1])) }
out$rkd <- list(auto = rk(), h = rk(h = 0.6), cluster = rk(cluster = d$g),
                epa_p2 = rk(kernel = "epa", p = 2, h = 0.7))

# with every unit its own cluster the network variance of sp.rd_interference
# is HC0, and its own-score effect is rdrobust's
out$own_score <- lapply(2:3, function(q) {
  r <- quiet(rdrobust(d$y, d$x, h = 0.5, b = 0.7, q = q, vce = "hc0", masspoints = "off"))
  list(q = q, est = num(r$coef[2, 1]), se = num(r$se[3, 1]))
})
out$meta <- c(list(R = R.version.string), sapply(c("rdmulti", "rdrobust", "sandwich"),
  function(p) as.character(packageVersion(p)), simplify = FALSE))
write_json(out, file.path(fx, "opt27_rd_multi_R.json"), digits = I(17), auto_unbox = TRUE)
