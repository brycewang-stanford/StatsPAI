# Panel estimators: option values (2026-12-25). Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_option_values_panel_R.R
# plm 2.6.7, clubSandwich, and formulas written out here.
suppressMessages({library(plm); library(jsonlite); library(clubSandwich)})
fx <- "tests/reference_parity/_fixtures"
out <- list()

## ---- fixed-effects Tobit, trimmed LAD: plm's search tightened and restarted,
## then the vertex next to its answer (the objective is piecewise linear)
d <- read.csv(file.path(fx, "xttobit_fe_data.csv"))
pairs_of <- function(dd, all = FALSE) {
  dd <- dd[order(dd$id, dd$t), ]
  dd$k <- ave(dd$t, dd$id, FUN = seq_along)
  i <- split(seq_len(nrow(dd)), dd$id)
  m <- do.call(rbind, lapply(i, function(r) {
    n <- length(r); if (n < 2) return(NULL)
    if (all) { g <- t(combn(n, 2)); cbind(r[g[, 2]], r[g[, 1]]) } else cbind(r[-1], r[-n])
  }))
  list(y1 = dd$y[m[, 1]], y2 = dd$y[m[, 2]], id = dd$id[m[, 1]],
       dx = as.matrix(dd[m[, 1], c("k", "x1", "x2")] - dd[m[, 2], c("k", "x1", "x2")]))
}
lad <- function(p, b, s) {
  u <- as.vector(p$dx %*% b); r <- p$y1 - p$y2 - u
  if (s == "trunc") return(sum(ifelse(u >= p$y1, p$y2, ifelse(u <= -p$y2, p$y1, abs(r)))))
  sum(ifelse(p$y1 > 0 & p$y2 > 0, abs(r), (p$y1 > 0) * pmax(p$y1 - u, 0) + (p$y2 > 0) * pmax(p$y2 + u, 0)))
}
tobit_lad <- function(dd, s) {
  b <- NULL
  for (i in 1:20) {
    a <- list(y ~ x1 + x2, pdata.frame(dd, index = c("id", "t")), model = "fd",
              objfun = "lad", sample = s, method = "nm", reltol = 1e-16, iterlim = 20000)
    if (!is.null(b)) a$start <- b
    n <- coef(do.call(pldv, a))
    if (!is.null(b) && max(abs(n - b)) < 1e-13) break
    b <- n
  }
  p <- pairs_of(dd); r <- abs(p$y1 - p$y2 - as.vector(p$dx %*% n))
  near <- order(r)[1:8]; best <- n; f <- lad(p, n, s)
  for (j in combn(8, 3, simplify = FALSE)) {
    g <- near[j]; v <- tryCatch(solve(p$dx[g, ], (p$y1 - p$y2)[g]), error = function(e) NULL)
    if (!is.null(v) && lad(p, v, s) < f) { best <- v; f <- lad(p, v, s) }
  }
  list(plm = unname(n), coef = unname(best), objective = c(lad(p, n, s), f))
}
out$tobit$lad_cens <- tobit_lad(d, "cens")
out$tobit$lad_trunc <- tobit_lad(d[d$y > 0, ], "trunc")
## trimmed least squares and its clustered sandwich, adjacent and all pairs
for (all in c(FALSE, TRUE)) {
  p <- pairs_of(d, all); keep <- p$y1 > 0 | p$y2 > 0
  p <- list(y1 = p$y1[keep], y2 = p$y2[keep], id = p$id[keep], dx = p$dx[keep, ])
  b <- out$tobit$lad_cens$coef
  for (i in 1:200) {
    u <- as.vector(p$dx %*% b); r <- pmin(pmax(p$y1 - p$y2 - u, -p$y2), p$y1)
    inside <- u > -p$y2 & u < p$y1
    H <- crossprod(p$dx[inside, ]); step <- solve(H, colSums(p$dx * r))
    b <- b + step
    if (max(abs(step)) < 1e-15) break
  }
  g <- rowsum(p$dx * r, p$id); G <- nrow(g)
  V <- solve(H) %*% crossprod(g) %*% solve(H) * G / (G - 1)
  out$tobit[[if (all) "lsq_all" else "lsq_adjacent"]] <-
    list(coef = unname(b), se = unname(sqrt(diag(V))), steps = i)
}

## ---- systems of panel equations: components from pooled and within residuals
e <- read.csv(file.path(fx, "panel_ec_data.csv"))
pack <- function(m) list(coef = unname(coef(m)), se = unname(sqrt(diag(vcov(m)))),
                         id = unname(m$vcovsys$id), idios = unname(m$vcovsys$idios))
for (rm in c("walhus", "amemiya"))
  out$system[[rm]] <- pack(eval(bquote(plm(list(a = y1 ~ x1 + x2, b = y2 ~ x3 + x4),
    data = e, index = c("id", "t"), model = "random", random.method = .(rm)))))
one <- function(rm, im) {
  m <- plm(y1 ~ y2 + x1 + x2 | x1 + x2 + x3 + x4, data = e, index = c("id", "t"),
           model = "random", random.method = rm, inst.method = im)
  list(coef = unname(coef(m)), se = unname(sqrt(diag(vcov(m)))), sigma2 = unname(ercomp(m)$sigma2[1:2]))
}
for (rm in c("swar", "walhus", "amemiya")) for (im in c("baltagi", "bvk", "am", "bms"))
  out$single[[paste(rm, im)]] <- one(rm, im)
## the covariance matrices of the residual parts, from single regressions
N <- length(unique(e$id)); n <- nrow(e); T <- n / N
parts <- function(U) {
  W <- U - apply(U, 2, function(u) ave(u, e$id)); B <- U - W
  Se <- crossprod(W) / (n - N); list(e = unname(Se), u = unname((crossprod(B) / N - Se) / T))
}
U <- cbind(resid(lm(y1 ~ x1 + x2, e)), resid(lm(y2 ~ x3 + x4, e)))
out$components$walhus <- parts(U)
w <- function(f) { m <- plm(f, e, index = c("id", "t"), model = "within")
  X <- model.matrix(update(f, . ~ . - 1), e); y <- e[[all.vars(f)[1]]]
  u <- y - as.vector(X %*% coef(m)); u - mean(u) }
out$components$amemiya <- parts(cbind(w(y1 ~ x1 + x2), w(y2 ~ x3 + x4)))

## ---- one-way absorbed regression: bias-reduced and uncorrected variances
a <- read.csv(file.path(fx, "absorb_ols_data.csv"))
a <- a[a$firm %in% names(which(table(a$firm) > 1)), ]
f <- lm(y ~ x1 + x2 + factor(firm), a)
m <- plm(y ~ x1 + x2, a, index = "firm", model = "within")
for (k in c("CR2", "CR3"))
  out$absorbed[[k]] <- unname(sqrt(diag(vcovCR(m, cluster = a$firm, type = k)))[1:2])
X <- model.matrix(f); XX <- solve(crossprod(X))
out$absorbed$hc0 <- unname(sqrt(diag(XX %*% crossprod(X * resid(f)) %*% XX))[2:3])
out$absorbed$coef <- unname(coef(f)[2:3])

## ---- two-way sorts with percentiles for the control variable
s <- read.csv(file.path(fx, "portfolio_sort_data.csv"))
## quantile() misses an observation by one unit in the last place when a
## breakpoint falls on it: 13 digits put it back
group <- function(x, use, pr) 1 + rowSums(outer(x, signif(quantile(x[use], pr, type = 7), 13), ">"))
cell <- function(x, sample, dependent) {
  use <- if (sample) x$exchcd == 1 else rep(TRUE, nrow(x))
  g <- group(x$size, use, c(.3, .7)); h <- integer(nrow(x))
  if (dependent) for (k in 1:3) h[g == k] <- group(x$signal[g == k], use[g == k], c(.2, .5, .8))
  else h <- group(x$signal, use, c(.2, .5, .8))
  ## over the control groups that hold a stock
  sapply(1:4, function(j) mean(sapply(1:3, function(k) mean(x$ret[h == j & g == k])), na.rm = TRUE))
}
for (sample in c(FALSE, TRUE)) for (dep in c(FALSE, TRUE))
  out$sorts[[paste(if (sample) "nyse" else "all", if (dep) "dependent" else "independent")]] <-
    unname(t(sapply(split(s, s$month), cell, sample = sample, dependent = dep)))
write_json(out, file.path(fx, "option_values_panel_R.json"), digits = I(17), auto_unbox = TRUE, pretty = TRUE)
