# The inverse-variance-weighted core of sp.mr_lap against R
# MendelianRandomization::mr_ivw (Yavorska, Burgess and Staley; GPL, run as
# a black box) on mr_clust_data.csv.
#   cd tests/reference_parity/_fixtures && Rscript _generate_mr_lap_core_R.R
# model = "fixed": first-order weights 1 / se_y^2 and no overdispersion
# scaling, which is the IVW that sp.mr_lap corrects. The overlap correction
# itself has no R counterpart on summary statistics of this kind (MRlap
# needs genome-wide statistics and LD scores).
suppressMessages(library(MendelianRandomization))
d <- read.csv("mr_clust_data.csv")
inp <- mr_input(bx = d$bx, bxse = d$bxse, by = d$by, byse = d$byse)
one <- function(alpha) {
  f <- mr_ivw(inp, model = "fixed", alpha = alpha)
  list(alpha = alpha, estimate = f@Estimate, se = f@StdError, ci_lower = f@CILower,
       ci_upper = f@CIUpper, p_value = f@Pvalue, n_snps = f@SNPs)
}
res <- list(meta = list(R = R.version.string,
                        MendelianRandomization =
                          as.character(packageVersion("MendelianRandomization"))),
            a05 = one(0.05), a10 = one(0.10))
writeLines(jsonlite::toJSON(res, digits = I(17), auto_unbox = TRUE, pretty = TRUE),
           "mr_lap_core_R.json")
