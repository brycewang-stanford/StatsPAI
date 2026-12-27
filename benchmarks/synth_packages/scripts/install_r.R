# Install the R references into a private library. Usage: Rscript install_r.R <lib>
a <- commandArgs(TRUE); lib <- a[1]
options(repos = "https://cloud.r-project.org", timeout = 600); .libPaths(c(lib, .libPaths()))
need <- c("Synth", "MSCMT", "tidysynth", "scpi", "CVXR", "gsynth", "remotes")
type <- if (Sys.info()[["sysname"]] == "Linux") "source" else "binary"
for (p in need) if (!requireNamespace(p, quietly = TRUE)) install.packages(p, lib = lib, type = type)
if (!requireNamespace("scpi", quietly = TRUE)) install.packages(c("CVXR", "scpi"), lib = lib, type = type)   # scpi 4.0.1 needs CVXR > 1.9
if (!requireNamespace("synthdid", quietly = TRUE)) remotes::install_github("synth-inference/synthdid", lib = lib, upgrade = "never")
if (!requireNamespace("augsynth", quietly = TRUE)) remotes::install_github("ebenmichael/augsynth", lib = lib, upgrade = "never")
