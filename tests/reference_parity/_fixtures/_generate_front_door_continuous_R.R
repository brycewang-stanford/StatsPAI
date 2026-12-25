# The front-door formula with a binary treatment and a continuous mediator,
# evaluated in base R (lm, glm). No R package estimates it; the outcome models
# are linear in the mediator, so the integral over it is its mean.
#   Rscript _generate_front_door_continuous_R.R      (from this directory)
suppressMessages(library(jsonlite))
set.seed(20261227)
n <- 700
u <- rnorm(n); x <- rnorm(n); w <- rbinom(n, 1, 0.4)
d <- rbinom(n, 1, plogis(u + 0.5 * x - 0.3 * w))
m <- 0.8 * d + 0.3 * x + 0.2 * d * x + rnorm(n, sd = 0.7)
y <- 1.4 * m + 0.5 * d * m + u + 0.3 * x - 0.2 * w + rnorm(n)
write.csv(data.frame(y, d, m, x, w), "front_door_continuous.csv", row.names = FALSE)
f <- read.csv("front_door_continuous.csv")
effect <- function(rhs, additive) {
  one <- f[f$d == 1, ]; zero <- f[f$d == 0, ]
  shift <- predict(lm(paste("m ~", rhs), one), f) - predict(lm(paste("m ~", rhs), zero), f)
  share <- predict(glm(paste("d ~", rhs), binomial, f, epsilon = 1e-14), type = "response")
  out <- paste("y ~ m +", rhs)
  t1 <- coef(lm(out, one))[["m"]]; t0 <- coef(lm(out, zero))[["m"]]
  if (additive) t1 <- t0 <- coef(lm(paste("y ~ d + m +", rhs), f))[["m"]]
  mean(shift * ((1 - share) * t0 + share * t1))
}
out <- list(R = R.version.string,
  none_by_arm = effect("1", FALSE), none_additive = effect("1", TRUE),
  x_by_arm = effect("x", FALSE), x_additive = effect("x", TRUE),
  xw_by_arm = effect("x + w", FALSE), xw_additive = effect("x + w", TRUE))
write(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE), "front_door_continuous_R.json")
print(out)
