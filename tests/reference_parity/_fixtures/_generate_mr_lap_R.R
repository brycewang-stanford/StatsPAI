# R MRlap 0.0.3.3 (Mounier and Kutalik; github.com/n-mounier/MRlap, GPL-2,
# run as a black box; its source was not read) for sp.mr_lap(method="mrlap").
#
#   python tests/reference_parity/_fixtures/_generate_mr_lap_data.py
#   cd tests/reference_parity/_fixtures && Rscript _generate_mr_lap_R.R
#
# (about 5 minutes).  MRlap, GenomicSEM 0.0.5, TwoSampleMR 0.7.9 and
# ieugwasr 1.1.0 were installed into ~/.statspai-rlib-dec22-mr; MRlap from the
# GitHub tarball (codeload.github.com/n-mounier/MRlap/tar.gz/master).
#
# The genome-wide input folder (~2 MB, not committed) comes from
# _generate_mr_lap_data.py; its MD5 sums are recorded here so a rerun can
# check that it read the same bytes.
#
# What is recorded, and why:
# * `mrlap`: one full MRlap() run (set.seed(1)): the LD-score regressions it
#   runs through GenomicSEM (h2, intercepts, their SEs), the IVs it keeps
#   (p < 5e-8, reverse filter, 500 kb pruning) with their Z and N, the
#   observed IVW, the genetic architecture and the corrected effect.  StatsPAI
#   does not run LD-score regression: the Python test passes these LDSC
#   numbers and IVs to sp.mr_lap(method="mrlap").
# * `get_correction`: MRlap's internal correction step (the one function after
#   the LDSC and IV selection) on the same inputs under ten seeds: the
#   corrected effect is deterministic, its bootstrap SE and covariance are
#   random (one distribution to compare with).  A seed whose call fails
#   records the error message instead.
# * `h2_grid`: the same step at other exposure heritabilities, so pi_x and
#   the corrected effect are compared at several genetic architectures.
# * `observed_se`: run_MR() on two small hand-built GWAS pairs, residual SE
#   0.76 and 2.8, to show the observed IVW SE is the fixed-effect SE
#   times max(1, residual SE).
.libPaths(c(path.expand("~/.statspai-rlib-dec22-mr"), .libPaths()))
suppressMessages(library(MRlap))
ns <- asNamespace("MRlap")

gw <- Sys.getenv("MRLAP_GW", path.expand("~/.cache/statspai/mrlap/mr_lap_gw"))
files <- sort(list.files(gw))
md5 <- as.list(unname(tools::md5sum(file.path(gw, files))))
names(md5) <- files

work <- tempfile("mrlap")
dir.create(work)
old <- setwd(work)
set.seed(1)
A <- suppressWarnings(MRlap(
  exposure = file.path(gw, "exposure.tsv.gz"), exposure_name = "exp",
  outcome = file.path(gw, "outcome.tsv.gz"), outcome_name = "out",
  ld = gw, hm3 = file.path(gw, "w_hm3.snplist"), save_logfiles = FALSE,
  verbose = FALSE
))
setwd(old)

ivs <- A$harmonised_mr_data  # passed to get_correction as MRlap returns it
d <- as.data.frame(ivs)
L <- A$LDSC
Mc <- A$MRcorrection
# as.numeric: get_correction multiplies the two sample sizes, which overflows
# (NA, then "missing value where TRUE/FALSE needed") for integer inputs.
n_exp <- as.numeric(unique(d$N.exp))
n_out <- as.numeric(unique(d$N.out))
stopifnot(length(n_exp) == 1, length(n_out) == 1)

gc <- function(h2, seed) {
  set.seed(seed)
  r <- tryCatch(suppressWarnings(ns$get_correction(
    ivs, L$int_crosstrait, L$int_crosstrait_se, h2, L$h2_exp_se,
    Mc$observed_effect, Mc$observed_effect_se, n_exp, n_out, 5e-8, FALSE
  )), error = function(e) list(error = conditionMessage(e)))
  if (!is.null(r$error)) return(r)
  r[c("alpha_corrected", "alpha_corrected_se", "cov_obs_corrected",
      "test_diff", "p_diff", "pi_x", "sigma2_x")]
}

seeds <- 1:10
by_seed <- lapply(seeds, function(s) c(list(seed = s), gc(L$h2_exp, s)))
h2s <- c(0.1, 0.15, 0.3, 0.4)
h2_grid <- lapply(h2s, function(h) c(list(h2 = h), gc(h, 1)))

probe <- function(het) {
  set.seed(3)
  m <- 40
  zx <- rnorm(m, 8, 1.5) * sample(c(-1, 1), m, TRUE)
  zy <- 0.2 * zx * sqrt(80000 / 100000) + rnorm(m, 0, 1)
  zy <- zy + het * rnorm(m)
  mk <- function(z, n) data.frame(rsid = sprintf("rs%d", 1:m), chr = 1,
                                  pos = (1:m) * 2e6, alt = "A", ref = "G",
                                  Z = z, N = n)
  E <- ns$tidy_inputGWAS(mk(zx, 100000), verbose = FALSE)
  O <- ns$tidy_inputGWAS(mk(zy, 80000), verbose = FALSE)
  r <- ns$run_MR(E, O, verbose = FALSE, MR_reverse = 1e-3)
  p <- as.data.frame(r$data_pruned)
  list(het = het, Z_exp = p$Z.exp, N_exp = p$N.exp[1], Z_out = p$Z.out,
       N_out = p$N.out[1], alpha_obs = r$alpha_obs,
       alpha_obs_se = r$alpha_obs_se)
}

res <- list(
  meta = list(R = R.version.string,
              MRlap = as.character(packageVersion("MRlap")),
              GenomicSEM = as.character(packageVersion("GenomicSEM")),
              TwoSampleMR = as.character(packageVersion("TwoSampleMR")),
              input_md5 = md5),
  mrlap = list(
    n_exposure = n_exp, n_outcome = n_out,
    LDSC = L[c("h2_exp", "h2_exp_se", "int_exp", "h2_out", "h2_out_se",
               "int_out", "gcov", "gcov_se", "rg", "int_crosstrait",
               "int_crosstrait_se")],
    ivs = list(rsid = d$rsid, Z_exp = d$Z.exp, Z_out = d$Z.out,
               std_beta_exp = d$std_beta.exp, std_beta_out = d$std_beta.out),
    observed_effect = Mc$observed_effect,
    observed_effect_se = Mc$observed_effect_se,
    corrected_effect = Mc$corrected_effect,
    corrected_effect_se = Mc$corrected_effect_se,
    test_difference = Mc$test_difference,
    p_difference = Mc$p_difference,
    polygenicity = A$GeneticArchitecture$polygenicity,
    perSNP_heritability = A$GeneticArchitecture$perSNP_heritability
  ),
  get_correction = by_seed,
  h2_grid = h2_grid,
  observed_se = lapply(c(0, 3), probe)
)
writeLines(jsonlite::toJSON(res, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           "mr_lap_R.json")
