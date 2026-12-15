# R DIDmultiplegtDYN on panels with holes, as a black box. Reference for
# sp.did_multiplegt_dyn(parity = "r"). Run from tests/reference_parity/_fixtures.
suppressMessages({library(polars); library(DIDmultiplegtDYN)})
d <- read.csv("dcdh_holes.csv")
out <- NULL
for (s in 1:3) {
  m <- did_multiplegt_dyn(subset(d, panel == s), "y", "g", "t", "d",
                          effects = 2, placebo = 2, graph_off = TRUE)
  e <- rbind(m$results$Effects, m$results$Placebos)
  out <- rbind(out, data.frame(panel = s, name = trimws(rownames(e)),
    b = e[, "Estimate"], se = e[, "SE"], n_switchers = e[, "Switchers"]))
}
cat("# DIDmultiplegtDYN", as.character(packageVersion("DIDmultiplegtDYN")), "\n")
out$b <- sprintf("%.17g", out$b); out$se <- sprintf("%.17g", out$se)
write.csv(out, "dcdh_holes_R.csv", row.names = FALSE, quote = FALSE)
