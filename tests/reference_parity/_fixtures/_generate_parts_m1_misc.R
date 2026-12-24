# R reference for test_parts_m1_misc_parity.py.
#   Rscript tests/reference_parity/_fixtures/_generate_parts_m1_misc.R
suppressPackageStartupMessages({library(jsonlite); library(plm)})
fix <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fix, "parts_m1_misc.csv"))
out <- list()

# kappa: asymptotic standard errors and intervals
tab <- table(factor(d$rater_a), factor(d$rater_b))
kp <- function(w) {
  k <- vcd::Kappa(tab, weights = if (w == "unweighted") "Equal-Spacing" else w)
  row <- if (w == "unweighted") "Unweighted" else "Weighted"
  list(kappa = unname(k[[row]][1]), se = unname(k[[row]][2]),
       ci = unname(confint(k)[row, ]))
}
out$kappa <- list(unweighted = kp("unweighted"),
                  linear = kp("Equal-Spacing"), quadratic = kp("Fleiss-Cohen"))

# Fisher interval of a partial correlation
r <- psych::partial.r(d[, c("y", "x1", "x2")], c(1, 2), 3)[1, 2]
out$partial <- list(r = r, ci = psych::r.con(r, nrow(d) - 1))

# Honda with a negative within-group correlation
p <- plm::pdata.frame(d, index = c("id", "t"))
h <- plm::plmtest(yneg ~ x1, data = p, effect = "individual", type = "honda")
out$honda <- list(statistic = unname(h$statistic), p = unname(h$p.value))

# Moulton factor with Moulton's own intraclass correlation, summed pair by pair
icc <- function(v, g, s2) {
  num <- 0; den <- 0
  for (k in unique(g)) {
    u <- v[g == k]
    o <- outer(u, u); diag(o) <- 0
    num <- num + sum(o); den <- den + length(u) * (length(u) - 1)
  }
  min(max(num / (s2 * den), 0), 1)
}
e <- d[d$keep == 1, ]
fit <- lm(y ~ xout + x2, data = e)
g <- e$id; n <- table(g); df <- fit$df.residual
infl <- var(as.numeric(n)) / mean(n) + mean(n) - 1
re <- icc(resid(fit), g, sum(resid(fit)^2) / df)
rx <- c(1, sapply(list(lm(xout ~ x2, e), lm(x2 ~ xout, e)),
                  function(f) icc(resid(f), g, sum(resid(f)^2) / df)))
out$moulton <- list(rho_e = re, rho_x = rx, sizes = as.numeric(n),
                    se = unname(sqrt(diag(vcov(fit)) * (1 + infl * re * rx))))

# Shapiro-Wilk in small samples: R's own coefficients
out$swilk <- lapply(c(4, 5, 7, 10, 11, 12, 20), function(m) {
  s <- shapiro.test(d$y[1:m]); list(n = m, W = unname(s$statistic), p = s$p.value)
})

# exact test of a constant effect, inverted over all assignments
z <- c(1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0); y <- d$y[1:11] + 1.5 * z
A <- combn(11, 5)
pv <- function(tau) {
  y0 <- y - tau * z
  s <- apply(A, 2, function(i) mean(y0[i]) - mean(y0[-i]))
  obs <- mean(y0[z == 1]) - mean(y0[z == 0])
  mean(abs(s) >= abs(obs) - 1e-12)
}
edge <- function(lo, hi) {                    # pv(lo) > alpha >= pv(hi)
  for (k in 1:80) { m <- (lo + hi) / 2; if (pv(m) > 0.1) lo <- m else hi <- m }
  c(lo, hi)
}
ate <- mean(y[z == 1]) - mean(y[z == 0])
L <- edge(ate, ate - 20); U <- edge(ate, ate + 20)
library(ri2)
dd <- data.frame(Y = y, Z = z)
decl <- randomizr::declare_ra(N = 11, m = 5)
ri <- function(tau) summary(conduct_ri(Y ~ Z, declaration = decl, sharp_hypothesis = tau,
                                       data = dd, sims = 1000, progress_bar = FALSE))
r0 <- ri(0)
out$fisher <- list(y = y, z = z, ate = ate, p0 = pv(0), ci = c(L[1], U[1]),
                   ri2_p0 = r0[["two_tailed_p_value"]],
                   ri2_inside = c(ri(L[1] + 1e-6)[["two_tailed_p_value"]],
                                  ri(U[1] - 1e-6)[["two_tailed_p_value"]]),
                   ri2_outside = c(ri(L[1] - 1e-6)[["two_tailed_p_value"]],
                                   ri(U[1] + 1e-6)[["two_tailed_p_value"]]))
print(r0)

# prediction-powered mean at the tuned weight
i <- 1:80; j <- 81:300; f <- d$x1 + 0.2 * d$x2
lam <- cov(d$y[i], f[i]) / ((1 + 80 / 220) * var(f[i]))
est <- lam * mean(f[j]) + mean(d$y[i] - lam * f[i])
se <- sqrt(lam^2 * var(f[j]) / 220 + var(d$y[i] - lam * f[i]) / 80)
out$ppi <- list(lambda = lam, estimate = est, se = se,
                ci = est + c(-1, 1) * qnorm(.975) * se)
# the same variance from a regression-free route: two independent means
tt <- t.test(d$y[i] - lam * f[i], -lam * f[j], var.equal = FALSE)
out$ppi$welch <- list(estimate = unname(tt$estimate[1] - tt$estimate[2]), se = tt$stderr)

# overdispersion after a fit with an offset
gl <- glm(q3 ~ x1 + offset(log(expo)), family = poisson,
          data = transform(d, q3 = round(exp(d$q) * 2), expo = exp(d$x2 / 2)))
for (tr in 1:2) {
  t_ <- AER::dispersiontest(gl, trafo = tr)
  out[[paste0("disp", tr)]] <- list(z = unname(t_$statistic), alpha = unname(t_$estimate), p = t_$p.value)
}
t_ <- AER::dispersiontest(gl)
out$disp0 <- list(z = unname(t_$statistic), alpha = unname(t_$estimate), p = t_$p.value)

# with prior weights AER uses fitted values and responses of the weighted fit
dw <- transform(d, q3 = round(exp(d$q) * 2), w3 = 1 + (d$id %% 3))
t_ <- AER::dispersiontest(glm(q3 ~ x1, family = poisson, weights = w3, data = dw))
out$dispw <- list(z = unname(t_$statistic), alpha = unname(t_$estimate), p = t_$p.value)
# the same frequency weights as repeated rows: AER's answer changes
t_ <- AER::dispersiontest(glm(q3 ~ x1, family = poisson,
                              data = dw[rep(seq_len(nrow(dw)), dw$w3), ]))
out$dispw_rows <- list(z = unname(t_$statistic), alpha = unname(t_$estimate), p = t_$p.value)

writeLines(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE),
           file.path(fix, "parts_m1_misc_R.json"))
