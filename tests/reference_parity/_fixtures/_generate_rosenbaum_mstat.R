# M-statistic sensitivity analysis: sensitivitymult (senm, senmCI),
# sensitivitymw (senmw), sensitivitymv (senmv), sensitivityfull (senfm).
#   Rscript _generate_rosenbaum_mstat.R   (in this folder)
suppressMessages({library(sensitivitymult); library(sensitivitymw)
  library(sensitivitymv); library(sensitivityfull); library(jsonlite)})
set.seed(9)
size <- sample(2:5, 60, TRUE); mset <- rep(1:60, size)
z <- unlist(lapply(size, function(s) c(1, rep(0, s - 1))))
y <- round(rt(length(z), 4) + .8 * z + rnorm(60)[mset], 3)
one <- data.frame(design = "sets", y, z, mset)
m <- matrix(round(rt(80 * 3, 4), 3), 80, 3); m[, 1] <- m[, 1] + .8
two <- data.frame(design = "triples", y = c(t(m)), z = rep(c(1, 0, 0), 80),
                  mset = rep(1:80, each = 3))
# full match: the first 30 sets have one treated, the others one control
size <- sample(2:4, 50, TRUE); f <- matrix(NA, 50, 4)
for (i in 1:50) {
  f[i, 1:size[i]] <- round(rnorm(size[i]), 3)
  up <- if (i <= 30) 1 else 2:size[i]
  f[i, up] <- f[i, up] + .7
}
full <- do.call(rbind, lapply(1:50, function(i) data.frame(
  design = "full", y = f[i, 1:size[i]],
  z = if (i <= 30) c(1, rep(0, size[i] - 1)) else c(0, rep(1, size[i] - 1)),
  mset = i)))
write.csv(rbind(one, two, full), "rosenbaum_mstat_data.csv", row.names = FALSE)

v <- function(r) as.numeric(unlist(r))
s <- function(...) v(senm(y, z, mset, ...))
ci <- function(...) { r <- senmCI(y, z, mset, ...)
  list(estimate = v(r$PointEstimates), ci = format(v(r$ConfidenceInterval), digits = 15)) }
mw <- function(method) v(senmw(m, gamma = 1.8, method = method))
out <- list(
  senm = list(plain = s(), g2 = s(gamma = 2), inner = s(gamma = 2, inner = .5, trim = 2.5),
    lam = s(gamma = 1.5, trim = 1, lambda = .9), tont = s(gamma = 1.5, trim = Inf, TonT = TRUE),
    raw = s(gamma = 1.5, trim = Inf), tau = s(gamma = 1.5, tau = .3),
    less = s(gamma = 1.5, tau = 2, alternative = "less")),
  ci = list(g1 = ci(), inner = ci(gamma = 1.5, inner = .5),
    upper = ci(gamma = 1.5, twosided = FALSE, upper = TRUE),
    lower = ci(gamma = 1.5, twosided = FALSE, upper = FALSE)),
  senmw = sapply(c("h", "w", "f", "s", "l", "q", "t"), mw, simplify = FALSE),
  senmv = v(senmv(m, gamma = 1.8)),
  senfm = list(g1 = v(senfm(f, c(rep(TRUE, 30), rep(FALSE, 20)))),
    g2 = v(senfm(f, c(rep(TRUE, 30), rep(FALSE, 20)), gamma = 1.6, inner = .2))),
  versions = sapply(c("sensitivitymult", "sensitivitymw", "sensitivitymv",
    "sensitivityfull"), function(p) format(packageVersion(p)), simplify = FALSE))
out$versions$R <- R.version.string
writeLines(toJSON(out, digits = 15, auto_unbox = TRUE, pretty = TRUE),
           "rosenbaum_mstat_R.json")
