# R survtmle (hazard-based TMLE) with logits saturated in the arm and the
# period, which is the by-arm fit of sp.survival_tmle(..., 'linear').
suppressMessages(library(survtmle))
set.seed(2)
n <- 400
w1 <- round(rnorm(n), 4); w2 <- rbinom(n, 1, .5); a <- rbinom(n, 1, plogis(.4 * w1))
haz <- function(t, j) plogis(-2.2 + .1 * t - .5 * a * (j == 1) + .5 * w1 + .3 * w2)
cens <- plogis(-2.5 + .3 * w1 + .2 * a)
K <- 5
draw <- function(causes) {
  T <- C <- rep(99, n); J <- rep(0, n)
  for (t in K:1) {
    C[runif(n) < cens] <- t
    for (j in causes) { hit <- runif(n) < haz(t, j) / length(causes) ^ .5
      T[hit] <- t; J[hit] <- j }
  }
  ftime <- pmin(T, C, K)
  data.frame(ftime = ftime, ftype = ifelse(T <= pmin(C, K), J, 0))
}
one <- draw(1); two <- draw(1:2)
write.csv(data.frame(w1, w2, a, t1 = one$ftime, e1 = one$ftype, t2 = two$ftime,
                     e2 = two$ftype), "survival_tmle.csv", row.names = FALSE)
out <- list()
for (case in c("one", "two")) for (t0 in c(1, 3, 5)) {
  d <- get(case)
  # later periods are cut off, so that t0 is the last one on both sides
  d$ftype[d$ftime > t0] <- 0; d$ftime <- pmin(d$ftime, t0)
  time <- if (t0 > 1) paste0(paste0("I(t==", 2:t0, ")", collapse = "+"), "+") else ""
  form <- paste0("trt*(", time, "w1+w2)")
  r <- suppressWarnings(survtmle(ftime = d$ftime, ftype = d$ftype, trt = a,
    adjustVars = data.frame(w1, w2), t0 = t0, glm.trt = "w1+w2",
    glm.ftime = form, glm.ctime = form, method = "hazard", returnIC = TRUE,
    maxIter = 40, tol = 1e-9, gtol = 1e-3))
  se <- sqrt(diag(r$var))
  key <- strsplit(rownames(r$est), " ")
  # With two event types survtmle 1.1.3.9000 returns the variances by arm and
  # then type under labels by type and then arm. At t0 = 1 nobody is censored
  # and the standard error must be near sqrt(p (1 - p) / n_arm): .0205 for arm
  # 0, type 2, which is the second entry (.0218), not the third (.0141).
  if (case == "two") se <- se[c(1, 3, 2, 4)]
  for (i in seq_along(key))
    out[[length(out) + 1]] <- data.frame(case = case, t0 = t0,
      arm = key[[i]][1], cause = key[[i]][2], est = r$est[i, 1], se = se[i])
}
r <- do.call(rbind, out); r$version <- paste0("survtmle ", packageVersion("survtmle"))
write.csv(r, "survival_tmle_r.csv", row.names = FALSE)
