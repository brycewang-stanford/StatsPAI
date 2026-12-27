# Effective F of the ivDiag installed in the default library (1.0.6 here), on the over-identified Card model:
# with the controls passed as controls, and with the controls partialled out first. The two should agree.
suppressPackageStartupMessages(library(ivDiag))
c <- read.csv(file.path(commandArgs(trailingOnly = TRUE)[1], "card.csv"))
xs <- c("exper", "expersq", "black", "south", "smsa"); z <- c("nearc2", "nearc4")
cat("VERSION ivDiag", as.character(packageVersion("ivDiag")), "\n")
cat("RESULT over Feff_ivDiag_controls", eff_F(c, "lwage", "educ", z, controls = xs, prec = 10), "\n")
for (v in c(z, "educ", "lwage")) c[[paste0("r_", v)]] <- resid(lm(reformulate(xs, v), c))
cat("RESULT over Feff_ivDiag_partialled", eff_F(c, "r_lwage", "r_educ", paste0("r_", z), prec = 10), "\n")
