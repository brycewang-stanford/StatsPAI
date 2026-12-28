# Chamberlain's correlated random effects: data and R references for
# tests/reference_parity/test_chamberlain_parity.py.
#   Rscript _generate_chamberlain.R     (then stata -b do _generate_chamberlain.do)
# plm::piest is the minimum-distance estimator; plm(model = "random") with the
# regressors of every period added by hand is the GLS one. Output of plm only.
suppressMessages({library(plm); library(jsonlite); library(lmtest)})

set.seed(20261228)
N <- 150; TT <- 5
d <- expand.grid(t = 2001:(2000 + TT), id = 1:N)
a <- rnorm(N)
d$st <- (d$id - 1) %% 30 + 1
shock <- rnorm(30)[d$st]
d$z <- (rnorm(N) + 0.5 * a > 0)[d$id] * 1
d$x1 <- rnorm(N * TT) + 0.6 * a[d$id]
d$x2 <- rexp(N * TT) - 0.3 * a[d$id] + 0.3 * d$x1 + 0.1 * (d$t - 2001)
d$h <- (rnorm(N * TT) + 0.7 * a[d$id] > 0) * 1
u <- numeric(N * TT)
for (i in 1:N) {
  e <- rnorm(TT); w <- e
  for (s in 2:TT) w[s] <- 0.5 * w[s - 1] + e[s]
  u[d$id == i] <- w
}
d$y <- 1 + 0.5 * d$x1 - 0.3 * d$x2 + 0.4 * d$h + 0.2 * d$z + a[d$id] +
  0.4 * shock + 0.15 * (d$t - 2001) + u * exp(0.25 * d$x1)
d$x2m <- d$x2
d$x2m[sample(nrow(d), 12)] <- NA
d <- d[sample(nrow(d)), c("id", "t", "st", "y", "x1", "x2", "h", "z", "x2m")]
write.table(format(d, digits = 17, trim = TRUE), "chamberlain_data.csv", sep = ",",
            row.names = FALSE, quote = FALSE, na = "")
system("sed -i.bak 's/NA$//' chamberlain_data.csv && rm chamberlain_data.csv.bak")
d <- read.csv("chamberlain_data.csv")

out <- list()
put <- function(b, se, ...) list(b = as.list(b), se = as.list(se), ...)
md <- function(f, data, robust) {
  m <- piest(f, data = data, index = c("id", "t"), robust = robust)
  put(m$coefficients, setNames(sqrt(diag(m$vcov)), names(m$coefficients)),
      p = as.list(setNames(coef(summary(m))[, 4], names(m$coefficients))),
      pi = unname(m$pi), chi2 = unname(m$pitest$statistic),
      df = unname(m$pitest$parameter), pvalue = unname(m$pitest$p.value))
}
full <- d[!(d$id %in% d$id[is.na(d$x2m)]), ]
for (rb in c(TRUE, FALSE)) {
  tag <- if (rb) "robust" else "nonrobust"
  out[[paste0("md_", tag)]] <- md(y ~ x1 + x2 + h, d, rb)
  out[[paste0("md_one_", tag)]] <- md(y ~ x1, d, rb)
  out[[paste0("md_complete_", tag)]] <- md(y ~ x1 + x2m, full, rb)
}
out$n_complete <- length(unique(full$id))
out$unbalanced <- tryCatch({
  piest(y ~ x1, data = d[-1, ], index = c("id", "t")); "accepted"
}, error = conditionMessage)

# GLS: random effects with x of every period as time-invariant columns
wide <- d
lam <- c()
for (v in c("x1", "x2", "h")) for (s in 2001:(2000 + TT)) {
  at <- d[d$t == s, c("id", v)]
  nm <- paste0(v, "_t", s); lam <- c(lam, nm)
  wide[[nm]] <- at[[v]][match(d$id, at$id)]
}
p <- pdata.frame(wide, index = c("id", "t"))
f <- as.formula(paste("y ~ x1 + x2 + h + z +", paste(lam, collapse = " + ")))
g <- plm(f, data = p, model = "random")
out$gls <- put(coef(g), sqrt(diag(vcov(g))), p = as.list(coef(summary(g))[, 4]),
               sigma2_e = ercomp(g)$sigma2[["idios"]],
               sigma2_u = ercomp(g)$sigma2[["id"]])
V <- vcovHC(g, method = "arellano", type = "HC0")
out$gls_cr0 <- put(coef(g), sqrt(diag(V)))
w <- plm(y ~ x1 + x2 + h, data = p, model = "within")
out$within <- put(coef(w), sqrt(diag(vcov(w))))
out$meta <- list(plm = as.character(packageVersion("plm")), R = R.version.string)
write_json(out, "chamberlain_R.json", digits = I(17), auto_unbox = TRUE, pretty = TRUE)
