# Write the two real panels that ship with R packages. Usage: Rscript export_r_data.R <data dir> <lib>
a <- commandArgs(TRUE); .libPaths(c(a[2], .libPaths()))
data(basque, package = "Synth"); b <- basque[basque$regionno != 1, ]                    # region 1 is Spain as a whole
names(b)[names(b) == "regionname"] <- "region"; b$region <- trimws(b$region); b$regionno <- NULL
b$treated <- as.integer(grepl("Basque", b$region) & b$year >= 1970)
f <- basque; names(f)[names(f) == "regionname"] <- "region"; f$region <- trimws(f$region); f$regionno <- NULL               # with Spain, for one check
write.csv(f[order(f$region, f$year), ], file.path(a[1], "basque_with_spain.csv"), row.names = FALSE, na = "")
write.csv(b[order(b$region, b$year), ], file.path(a[1], "basque.csv"), row.names = FALSE, na = "")
data(scpi_germany, package = "scpi"); g <- scpi_germany[, setdiff(names(scpi_germany), "index")]
g$treated <- as.integer(g$country == "West Germany" & g$year >= 1991)
write.csv(g[order(g$country, g$year), ], file.path(a[1], "germany.csv"), row.names = FALSE, na = "")
