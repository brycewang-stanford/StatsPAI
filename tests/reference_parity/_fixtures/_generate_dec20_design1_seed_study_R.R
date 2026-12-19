# R side of the seed-replication study (protocol in
# _generate_dec20_design1_seed_study.py, fixed before either side was run).
#
#   R_LIBS=~/.statspai-rlib-pc-design1 \
#     Rscript tests/reference_parity/_fixtures/_generate_dec20_design1_seed_study_R.R
#
# SFDesign and twinning from CRAN; support 0.1.7 from the CRAN archive.
suppressMessages({library(jsonlite); library(SFDesign); library(support); library(twinning)})
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(sub("--file=", "", args[grep("--file=", args)]))
D <- as.matrix(read.csv(file.path(here, "dec20_design1_support_sample.csv")))
seeds <- 1:40
maxpro <- sapply(seeds, function(s) {
  set.seed(s); maxpro.crit(maxpro.optim(maxproLHD(20, 3)$design)$design)
})
# a random Latin hypercube, for scale
random_lhd <- sapply(seeds, function(s) { set.seed(s); maxpro.crit(randomLHD(20, 3)) })
sink(tempfile())
energy <- sapply(seeds, function(s) { set.seed(s); energy(D, sp(25, 2, dist.samp = D)$sp) })
random_points <- sapply(seeds, function(s) { set.seed(s); energy(D, D[sample(nrow(D), 25), ]) })
sink()
pk <- c("SFDesign", "support", "twinning")
out <- list(seeds = seeds, space_filling_maxpro_20_3 = maxpro,
            random_lhd_maxpro_20_3 = random_lhd,
            support_points_energy_25 = energy, random_subsample_energy_25 = random_points,
            versions = c(list(R = R.version.string),
                         setNames(lapply(pk, function(p) as.character(packageVersion(p))), pk)))
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
           file.path(here, "dec20_design1_seed_study_R.json"))
cat("wrote dec20_design1_seed_study_R.json\n")
