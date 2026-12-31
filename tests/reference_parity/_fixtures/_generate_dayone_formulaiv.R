# R side of recentered_iv: package formulaiv 0.1.0 (Borusyak-Hull formula
# instruments), eps = 1 (the shocks that occurred have the same weight as the
# counterfactual ones), equal probabilities. From the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_dayone_formulaiv.R [src]
# src: folder of the package source, if it is not installed.
a <- commandArgs(TRUE)
if (length(a)) { library(lpSolve); source(file.path(a[1], "R", "formulaiv.R")) } else library(formulaiv)
fix <- "tests/reference_parity/_fixtures/"
d <- read.csv(paste0(fix, "dayone_fiv.csv"))
f <- as.matrix(d[, grep("^f[0-9]+$", names(d))]); S <- ncol(f)
cons <- list(name = "joint", pbar = rep(1 / S, S))
b0 <- formulaiv(d$y, d$x, d$z, f, eps = 1, cons = cons)$beta
b1 <- formulaiv(d$y, d$x, d$z, f, eps = 1, cons = cons, controls = data.frame(w = d$w))$beta
out <- data.frame(key = c("beta", "beta_w"), value = sprintf("%.17g", c(b0$lb, b1$lb)))
write.csv(out, paste0(fix, "dayone_formulaiv_R.csv"), row.names = FALSE, quote = FALSE)
print(out)
