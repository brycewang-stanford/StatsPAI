# Reference numbers for tests/reference_parity/test_discrete_choice_parity.py
# Run from this folder after _generate_b7_discrete_data.py:
#   Rscript _generate_b7_discrete_R.R
# Writes b7_discrete_r.txt, one "name value" pair per line.
suppressMessages({library(ordinal); library(VGAM)})
out <- file("b7_discrete_r.txt", "w")
emit <- function(name, v) writeLines(sprintf("%s %.17g", name, as.numeric(v)), out)
emitv <- function(tag, v) for (i in seq_along(v)) emit(sprintf("%s%d", tag, i), v[i])
writeLines(sprintf("R.version %s", getRversion()), out)
for (p in c("ordinal", "VGAM")) writeLines(sprintf("%s.version %s", p, packageVersion(p)), out)
d <- read.csv("b7_discrete.csv"); d$of <- factor(d$o, ordered = TRUE)
ctl <- clm.control(gradTol = 1e-11, maxIter = 200)
for (l in c("logit", "probit", "cloglog", "loglog", "cauchit")) {
  m <- clm(of ~ x1 + x2 + b, data = d, link = l, control = ctl)
  emitv(paste0("clm.", l, ".b"), c(m$beta, m$alpha))
  V <- vcov(m); ord <- c(names(m$beta), names(m$alpha))
  emitv(paste0("clm.", l, ".se"), sqrt(diag(V))[ord]); emit(paste0("clm.", l, ".ll"), logLik(m))
  m <- clm(of ~ x1 + x2 + b, scale = ~ x2, data = d, link = l, control = ctl)
  emitv(paste0("clm.", l, "_scale.b"), c(m$beta, m$alpha, m$zeta))
  emitv(paste0("clm.", l, "_scale.se"), sqrt(diag(solve(m$Hessian)))[c(4:6, 1:3, 7)])
  emit(paste0("clm.", l, "_scale.ll"), logLik(m))
}
# the change of the coefficients, not of the deviance, decides when to stop
vc <- vglm.control(criterion = "coefficients", epsilon = 1e-12, maxit = 500)
fam <- list(cratio = cratio, sratio = sratio, acat = acat)
for (f in names(fam)) for (p in c(TRUE, FALSE)) {
  m <- vglm(of ~ x1 + x2 + b, family = fam[[f]](parallel = p), data = d, control = vc)
  tag <- paste0("vgam.", f, if (p) "" else "_free")
  emitv(paste0(tag, ".b"), coef(m)); emitv(paste0(tag, ".se"), sqrt(diag(vcov(m))))
  emit(paste0(tag, ".ll"), logLik(m))
}
for (l in c("cloglog", "probit")) for (f in c("cratio", "sratio")) {
  lk <- if (l == "cloglog") "clogloglink" else "probitlink"
  m <- vglm(of ~ x1 + x2 + b, family = fam[[f]](link = lk, parallel = TRUE), data = d, control = vc)
  tag <- paste0("vgam.", f, "_", l)
  emitv(paste0(tag, ".b"), coef(m)); emit(paste0(tag, ".ll"), logLik(m))
}
# one regressor parallel, the others free
m <- vglm(of ~ x1 + x2 + b, family = cratio(parallel = TRUE ~ x1 - 1), data = d, control = vc)
emitv("vgam.cratio_x1.b", coef(m)); emitv("vgam.cratio_x1.se", sqrt(diag(vcov(m)))); emit("vgam.cratio_x1.ll", logLik(m))
writeLines(paste("vgam.cratio_x1.names", paste(names(coef(m)), collapse = " ")), out)
close(out)
