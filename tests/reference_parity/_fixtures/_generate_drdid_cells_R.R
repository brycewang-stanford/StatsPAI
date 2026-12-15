# R reference for sp.drdid(est_method = "ipw_cells"): causalweight::didweight.
# Run from this folder. causalweight is called as a black box.
suppressMessages(library(causalweight))
options(digits = 16)
df <- read.csv("drdid_rc_cluster.csv")
x <- cbind(df$x1, df$x2)
rows <- list()
for (tr in c(0, .05, .1, .3)) {
  o <- didweight(df$y, df$d, df$t, x = x, boot = 2, trim = tr)
  rows[[length(rows) + 1]] <- data.frame(what = "effect", trim = tr, value = o$eff)
}
o <- didweight(df$y, df$d, df$t, boot = 2)
rows[[length(rows) + 1]] <- data.frame(what = "effect_nox", trim = .05, value = o$eff)
set.seed(1)
o <- didweight(df$y, df$d, df$t, x = x, boot = 1999, trim = .05)
rows[[length(rows) + 1]] <- data.frame(what = "boot_se", trim = .05, value = o$se)
set.seed(1)
o <- didweight(df$y, df$d, df$t, x = x, boot = 1999, trim = .05, cluster = df$cl)
rows[[length(rows) + 1]] <- data.frame(what = "boot_se_cluster", trim = .05, value = o$se)
write.csv(do.call(rbind, rows), "drdid_cells_R.csv", row.names = FALSE)
cat("causalweight", as.character(packageVersion("causalweight")), R.version.string, "\n")
