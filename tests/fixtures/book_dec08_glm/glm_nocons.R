# R 4.5.2, 2026-12-08: null deviances of GLMs without a constant
# (R's null model is linkinv(offset): the offset alone, no intercept).
d <- read.csv("glm_nocons.csv")
m1 <- glm(cnt ~ 0 + x, family = poisson, data = d)
m2 <- glm(b ~ 0 + x, family = binomial, data = d)
m3 <- glm(g ~ 0 + x + z, family = gaussian, data = d)
m4 <- glm(cnt ~ 1 + x, family = poisson, data = d)
for (m in list(m1, m2, m3, m4))
  cat(sprintf("%.15g %.15g\n", m$null.deviance, m$deviance))
# 88.3312452850868 54.5987238284036
# 83.1776616671934 75.4316376288668
# 122.433 59.1663831293984
# 65.1345024520167 43.135948627704
