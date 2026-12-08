# R 4.5.2, gmm 1.9.1: Hansen's J after two-step GMM, linear IV.
# Rscript tests/fixtures/book_dec08b_gmm/gmm_jtest.R
suppressMessages(library(gmm))
d <- read.csv("tests/fixtures/book_dec08b_gmm/gmm_jtest.csv")
f <- gmm(y ~ x, ~ z1 + z2 + z3, data = d, type = "twoStep", vcov = "MDS")
print(specTest(f)$test, digits = 15)  # J 2.64229250805665, p 0.266829272477139
print(coef(f), digits = 15)           # 1.074627064782444, 0.881484277847612
