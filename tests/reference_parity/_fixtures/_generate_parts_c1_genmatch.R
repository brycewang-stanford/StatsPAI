# R reference for sp.genmatch at a fixed weight matrix with tied controls.
#   Rscript tests/reference_parity/_fixtures/_generate_parts_c1_genmatch.R
suppressMessages({library(Matching); library(jsonlite)})
fix <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fix, "matching_lalonde.csv"))
# few distinct values, so that most treated units have tied controls
d$ageband <- floor(d$age / 5); d$educband <- floor(d$educ / 3)
X <- as.matrix(d[, c("ageband", "educband", "married", "black")]); W <- c(2, 1, 3, 5)
out <- lapply(c(1, 3), function(M) {
  m <- Match(Y = d$re78, Tr = d$treat, X = X, M = M, Weight = 3, Weight.matrix = diag(W))
  list(M = M, w = W, est = m$est[1], pairs = length(m$weights), se_standard = m$se.standard,
       treated = m$index.treated, control = m$index.control, weight = m$weights)
})
writeLines(toJSON(out, digits = 17, auto_unbox = TRUE), file.path(fix, "parts_c1_genmatch_R.json"))
