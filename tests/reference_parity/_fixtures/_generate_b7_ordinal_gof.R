# Reference values of tests/reference_parity/test_ordinal_gof_parity.py
# R 4.5.2, generalhoslem 1.3.4, ordinal 2025.12-29 (versions are in the file).
#     Rscript _generate_b7_ordinal_gof.R > b7_ordinal_gof.csv
# b7_discrete.csv comes from _generate_b7_discrete_data.py.
.libPaths(c(path.expand("~/.cache/statspai-refs/Rlib"), .libPaths()))
suppressMessages({library(generalhoslem); library(ordinal)})
d <- read.csv("b7_discrete.csv")
d$of <- factor(d$o); d$c3 <- factor(d$g %% 3)
cat("model,test,groups,statistic,df,pvalue\n")
p <- function(model, t, g, x)
  cat(model, t, g, format(unname(x$statistic), digits = 15), x$parameter,
      format(unname(x$p.value), digits = 15), sep = ",", fill = TRUE)
tight <- clm.control(gradTol = 1e-11)
quiet <- suppressWarnings  # "cells with expected count below 1/5"
m <- clm(of ~ x1 + x2 + b, data = d, control = tight)
pr <- predict(m, newdata = d[c("x1", "x2", "b")], type = "prob")$fit
for (g in c(10, 6)) {
  p("logit", "hosmer", g, quiet(logitgof(d$of, pr, g = g, ord = TRUE)))
  p("logit", "lipsitz", g, quiet(lipsitz.test(m, g = g)))
}
p("logit", "pulkstenis_chi2", 0, quiet(pulkrob.chisq(m, "b")))
p("logit", "pulkstenis_deviance", 0, quiet(pulkrob.deviance(m, "b")))
m <- clm(of ~ x1 + x2 + b + c3, data = d, control = tight)
p("factor", "pulkstenis_chi2", 0, quiet(pulkrob.chisq(m, c("b", "c3"))))
p("factor", "pulkstenis_deviance", 0, quiet(pulkrob.deviance(m, c("b", "c3"))))
m <- clm(of ~ x1 + x2 + b, data = d, link = "cloglog", control = tight)
p("cloglog", "lipsitz", 10, quiet(lipsitz.test(m)))
cat("version,generalhoslem", as.character(packageVersion("generalhoslem")), "0,0,0\n", sep = ",")
cat("version,ordinal", as.character(packageVersion("ordinal")), "0,0,0\n", sep = ",")
