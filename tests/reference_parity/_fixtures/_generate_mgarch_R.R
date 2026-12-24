# Reference values for sp.mgarch, sp.mgarch_diag and sp.common_volatility from
# rmgarch, MTS and mgarchBEKK, on mgarch_data.csv (same folder).
# Run in this folder: Rscript _generate_mgarch_R.R  (writes mgarch_R.csv)
suppressMessages({library(rmgarch); library(MTS); library(mgarchBEKK)})
options(digits = 15)
d <- read.csv("mgarch_data.csv")
Y <- as.matrix(d[, c("r1", "r2", "r3")])
n <- nrow(Y)
out <- list()
put <- function(case, kind, value) {
  v <- as.numeric(value)
  out[[length(out) + 1]] <<- data.frame(
    case = case, kind = kind, i = seq_along(v),
    value = formatC(v, digits = 17, format = "g"))
}
quiet <- function(e) { sink(tempfile()); on.exit(sink()); force(e) }
dates <- c(1, 2, 3, 50, 400, 799, 800)
low <- function(M) M[lower.tri(M, diag = TRUE)]
paths <- function(case, H) put(case, "H", sapply(dates, function(t) low(H[, , t])))
flat <- function(S) array(t(S), c(ncol(Y), ncol(Y), nrow(S)))

us <- ugarchspec(variance.model = list(model = "sGARCH", garchOrder = c(1, 1)),
                 mean.model = list(armaOrder = c(0, 0)))
ut <- ugarchspec(variance.model = list(model = "sGARCH", garchOrder = c(1, 1)),
                 mean.model = list(armaOrder = c(0, 0)), distribution.model = "std")
ctl <- list(rel.tol = 1e-14, x.tol = 1e-12)

# 1. DCC, two steps
f <- dccfit(dccspec(multispec(replicate(3, us)), dccOrder = c(1, 1),
                    distribution = "mvnorm"), data = Y,
            fit.control = list(eval.se = TRUE))
put("rm_dcc", "b", f@mfit$coef); put("rm_dcc", "se", f@mfit$matcoef[, 2])
put("rm_dcc", "ll", likelihood(f)); paths("rm_dcc", rcov(f))
fc <- dccforecast(f, n.ahead = 5)
put("rm_dcc", "fc", sapply(c(1, 2, 5), function(h) low(rcov(fc)[[1]][, , h])))

# 2. t copula with DCC correlations and t margins
for (m in c("ML", "Kendall")) {
  cs <- cgarchspec(multispec(replicate(3, ut)), dccOrder = c(1, 1),
    distribution.model = list(copula = "mvt", method = m, time.varying = TRUE,
                              transformation = "parametric"))
  cf <- cgarchfit(cs, data = Y, fit.control = list(eval.se = FALSE))
  case <- paste0("rm_copula_", m)
  put(case, "b", cf@mfit$coef); put(case, "ll", likelihood(cf))
  paths(case, rcov(cf)); put(case, "Qbar", low(cf@mfit$Qbar))
}

# 3. GO-GARCH, fastICA rotation
set.seed(1)
gf <- gogarchfit(gogarchspec(mean.model = list(model = "constant"),
  variance.model = list(model = "sGARCH", garchOrder = c(1, 1)),
  distribution.model = "mvnorm", ica = "fastica"), data = Y)
put("rm_gogarch", "A", gf@mfit$A); put("rm_gogarch", "U", gf@mfit$U)
put("rm_gogarch", "b", coef(gf)); put("rm_gogarch", "ll", likelihood(gf))
paths("rm_gogarch", rcov(gf))
put("rm_gogarch", "factor_mean", colMeans(gf@mfit$Y))
gc <- gogarchforecast(gf, n.ahead = 5)
put("rm_gogarch", "fc", sapply(c(1, 2, 5), function(h) low(rcov(gc)[[1]][, , h])))

# 4. MTS
e <- scale(Y, scale = FALSE)
w <- quiet(EWMAvol(Y, lambda = -0.1)); w9 <- quiet(EWMAvol(Y, lambda = 0.96))
paths("mts_ewma96", flat(w9$Sigma.t))
print(names(w)); if (!is.null(w$lambda)) put("mts_ewma", "lambda", w$lambda)
paths("mts_ewma", flat(w$Sigma.t))
put("mts_ewma", "nrow", nrow(w$Sigma.t))
ch <- quiet(MCholV(Y))
put("mts_chol", "nrow", nrow(ch$Sigma.t))
S <- flat(ch$Sigma.t); nc <- dim(S)[3]
put("mts_chol", "H", sapply(c(1, 2, 50, nc), function(t) low(S[, , t])))
put("mts_chol", "bt", ch$bt[c(1, 2, 50, nrow(ch$bt)), ])
put("mts_chol", "betat", ch$betat[c(1, 2, 50, nrow(ch$betat)), ])
# the component GARCH fits behind it (fGarch), to locate where they stopped
for (i in 1:3) put("mts_chol", "b", quiet(suppressWarnings(fGarch::garchFit(
  ~garch(1, 1), data = ch$bt[, i], include.mean = FALSE, trace = FALSE)))@fit$par)
put("mts_chol", "vol", ch$Vol[c(1, 2, 50, nrow(ch$Vol)), ])
pre <- quiet(dccPre(Y, include.mean = TRUE, p = 0))
put("mts_pre", "b", t(pre$est)); put("mts_pre", "se", t(pre$se.coef))
z <- pre$sresi
for (ty in c("TseTsui", "Engle")) {
  m <- quiet(dccFit(z, type = ty))
  case <- paste0("mts_", tolower(ty))
  put(case, "b", m$estimates); put(case, "se", sqrt(diag(solve(m$Hessian))))
  put(case, "R", sapply(c(10, 400, 800), function(t) m$rho.t[t, ]))
}
mt <- quiet(mtCopula(z, 0.8, 0.04))
put("mts_copula", "b", mt$estimates)
put("mts_copula", "se", sqrt(diag(solve(mt$Hessian))))
put("mts_copula", "R", sapply(c(10, 400, 800), function(t) mt$rho.t[t, ]))
put("mts_copula", "theta", sapply(c(10, 400, 800), function(t) mt$theta.t[t, ]))
print(dim(mt$rho.t))
cv <- quiet(comVol(Y, m = 10, p = 1))
put("mts_comvol", "values", cv$values); put("mts_comvol", "M", cv$M)
cv0 <- quiet(comVol(Y, m = 5, p = 0))
put("mts_comvol0", "values", cv0$values); put("mts_comvol0", "M", cv0$M)
# MCHdiag prints its statistics; the covariance path is the EWMA one
txt <- capture.output(MCHdiag(e, w9$Sigma.t, m = 10)); print(txt)
num <- function(s) as.numeric(strsplit(trimws(sub(".*p-value:", "", s)), " +")[[1]])
put("mts_diag", "stat", sapply(grep("p-value", txt, value = TRUE),
                               function(s) num(s)[1]))

# 5. mgarchBEKK on two demeaned series (no constant mean of its own)
set.seed(1)
bk <- quiet(BEKK(e[, 1:2], order = c(1, 1)))
print(names(bk))
for (j in seq_along(bk$est.params)) put("bekk", paste0("par", j), bk$est.params[[j]])
for (j in seq_along(bk$asy.se.coef)) put("bekk", paste0("se", j), bk$asy.se.coef[[j]])
put("bekk", "aic", bk$aic)
put("bekk", "H", sapply(dates, function(t) low(bk$H.estimated[[t]])))

write.csv(do.call(rbind, out), "mgarch_R.csv", row.names = FALSE, quote = FALSE)
for (p in c("rmgarch", "rugarch", "MTS", "mgarchBEKK", "fGarch", "fastICA"))
  cat(p, as.character(tryCatch(packageVersion(p), error = function(e) "-")), "\n")
cat(R.version.string, "\n")
