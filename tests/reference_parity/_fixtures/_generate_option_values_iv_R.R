# Reference numbers for tests/reference_parity/test_option_values_iv_R_parity.py.
# hdm, ivreg, sandwich and ivmodel as black boxes. Run from the repository root.
suppressMessages({library(hdm); library(ivreg); library(sandwich)
  library(ivmodel); library(jsonlite)})
fx <- "tests/reference_parity/_fixtures"
rd <- function(f) read.csv(file.path(fx, f))
num <- function(x) unname(as.numeric(x))
cols <- function(d, p) as.matrix(d[grep(paste0("^", p, "[0-9]+$"), names(d))])
out <- list(versions = lapply(
  c(hdm = "hdm", ivreg = "ivreg", sandwich = "sandwich", ivmodel = "ivmodel"),
  function(p) as.character(packageVersion(p))))

## one treatment, many controls
e <- rd("rlasso_effect.csv"); X <- cols(e, "x")
i3 <- rep(FALSE, ncol(X)); i3[c(5, 9, 17)] <- TRUE
one <- function(...) { r <- rlassoEffect(X, e$y, e$d, ...)
  list(alpha = num(r$alpha), se = num(r$se)) }
out$effect <- list(
  partialling_out_post = one(method = "partialling out", post = TRUE),
  partialling_out_lasso = one(method = "partialling out", post = FALSE),
  double_selection_post = one(method = "double selection", post = TRUE),
  double_selection_lasso = one(method = "double selection", post = FALSE),
  double_selection_I3 = one(method = "double selection", I3 = i3))
many <- function(...) { r <- rlassoEffects(X, e$y, index = 1:4, ...)
  list(alpha = num(r$coefficients), se = num(r$se)) }
out$effects <- list(
  partialling_out_lasso = many(method = "partialling out", post = FALSE),
  double_selection_lasso = many(method = "double selection", post = FALSE))

## logit
l <- rd("hdm_rlassologit_effect_data.csv"); XL <- cols(l, "x")
i3l <- rep(FALSE, ncol(XL)); i3l[c(4, 11)] <- TRUE
r <- rlassologitEffect(XL, l$y, l$d, I3 = i3l, post = TRUE)
out$logit_I3 <- list(alpha = num(r$alpha), se = num(r$se))
r <- rlassologitEffects(XL, l$y, index = 1:3, post = FALSE)
out$logit_effects_lasso <- list(alpha = num(r$coefficients), se = num(r$se))
i3m <- rep(FALSE, ncol(XL)); i3m[c(7, 12)] <- TRUE
r <- rlassologitEffects(XL, l$y, index = 1:3, I3 = i3m)
out$logit_effects_I3 <- list(alpha = num(r$coefficients), se = num(r$se))

## instruments and controls
v <- rd("rlasso_iv_synth.csv"); XV <- cols(v, "x"); Z <- cols(v, "z")
iv <- function(sz, sx, post) { r <- rlassoIV(x = XV, d = v$d, y = v$y, z = Z,
    select.Z = sz, select.X = sx, post = post)
  list(coef = num(r$coefficients), se = num(r$se)) }
out$iv <- list(both_lasso = iv(TRUE, TRUE, FALSE),
               both_post = iv(TRUE, TRUE, TRUE))
r <- rlassoIV(x = XV, d = v$d, y = v$y, z = Z[, 1, drop = FALSE],
              select.Z = FALSE, select.X = TRUE, post = FALSE)
out$iv$selectX_lasso <- list(coef = num(r$coefficients), se = num(r$se))
# the classical and the heteroskedasticity-robust variance of the same fit,
# on the partialled-out series
u <- function(w) rlasso(XV, w, post = TRUE)$residuals
yr <- u(v$y); dr <- u(v$d); zr <- u(Z[, 1])
for (h in c(TRUE, FALSE)) {
  r <- tsls(y = yr, d = dr, x = NULL, z = zr, intercept = FALSE, homoscedastic = h)
  out$iv[[if (h) "selectX_classical" else "selectX_robust"]] <-
    list(coef = num(r$coefficients), se = num(r$se))
}

## recentered instrument: every variance of the 2SLS fit
d <- rd("option_values_iv.csv")
rec <- list()
for (m in c("recenter", "control")) for (w in c("unweighted", "weighted")) {
  d$zz <- if (m == "recenter") d$z - d$mu else d$z
  f <- if (m == "recenter") y ~ x + c1 | zz + c1 else y ~ x + c1 + mu | zz + c1 + mu
  fit <- if (w == "weighted") ivreg(f, data = d, weights = w) else ivreg(f, data = d)
  se <- list(nonrobust = num(sqrt(vcov(fit)["x", "x"])))
  for (h in c("HC0", "HC1", "HC2", "HC3"))
    se[[tolower(h)]] <- num(sqrt(vcovHC(fit, type = h)["x", "x"]))
  rec[[paste(m, w, sep = "_")]] <- list(coef = num(coef(fit)["x"]), se = se)
}
out$recentered <- rec

## weak-instrument sets without a constant
Zs <- as.matrix(d[c("z", "z2")])
k <- ivmodel(Y = d$y, D = d$x, Z = Zs, X = as.matrix(d["c1"]), intercept = FALSE)
k1 <- ivmodel(Y = d$y, D = d$x, Z = Zs, X = as.matrix(d["c1"]), intercept = TRUE)
out$weak <- list(
  ar = num(AR.test(k)$ci), clr = num(CLR(k)$ci),
  ar_const = num(AR.test(k1)$ci), clr_const = num(CLR(k1)$ci))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
           file.path(fx, "option_values_iv_R.json"))
