# R reference for sp.yun_nonlinear (= sp.bauer_sinning): the aggregate
# two-fold Bauer-Sinning decomposition of GeneralOaxaca::GeneralOaxaca on
# decomp_stata.csv (the data of the mvdcmp fixture decomp_Stata.json).
#   cd tests/reference_parity/_fixtures
#   R_LIBS=~/.statspai-rlib-pc-nonpar1 Rscript _generate_nonpar1_decomp_R.R
# Writes nonpar1_decomp_R.json. The package (GPL) is run as a black box.
# * Its standard errors are bootstrap ones and are not recorded (B = 2).
# * It fits the two models with glm() at R's default tolerance, whatever is
#   passed in control= (the coefficients below equal glm()'s defaults and
#   not those of glm(control = list(epsilon = 1e-14))). glm() stops on the
#   relative change of the deviance, which for the probit link leaves the
#   coefficients about 4e-7 short of the maximum; coef_A / coef_B record
#   the fits the decomposition was computed from.
# * Its three-fold table is not recorded: the three terms do not add up to
#   the gap, and sp.yun_nonlinear has no three-fold form.
suppressMessages({library(GeneralOaxaca); library(jsonlite)})
options(digits = 17, warn = 1)
d <- read.csv("decomp_stata.csv")
run <- function(link, ref) {
  set.seed(1)
  r <- GeneralOaxaca(union ~ education + experience, family = binomial(link = link),
                     data = d, groupInd = d$female == 0, groupRef = ref, B = 2)
  list(char = r$twofold["char", 1], coeff = r$twofold["coeff", 1],
       diff = r$twofold["diff tot", 1], n = as.list(r$n),
       coef_A = unname(coef(r$regoutput$GroupA)),
       coef_B = unname(coef(r$regoutput$GroupB)))
}
out <- list(
  logit_refA = run("logit", "A"), logit_refB = run("logit", "B"),
  probit_refA = run("probit", "A"), probit_refB = run("probit", "B"),
  versions = list(R = R.version.string,
                  GeneralOaxaca = as.character(packageVersion("GeneralOaxaca"))))
write(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE), "nonpar1_decomp_R.json")
