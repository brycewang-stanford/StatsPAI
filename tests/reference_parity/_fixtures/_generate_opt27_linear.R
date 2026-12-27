# Reference numbers for test_opt27_linear_R_parity.py (data: opt27_linear.csv).
#   Rscript _generate_opt27_linear.R <this folder>
suppressMessages({library(sandwich); library(clubSandwich); library(fixest)
  library(interflex); library(AIPW); library(SuperLearner); library(sensemakr)
  library(jsonlite)})
fx <- commandArgs(TRUE)[1]; if (is.na(fx)) fx <- "."
d <- read.csv(file.path(fx, "opt27_linear.csv")); d$grp[!is.na(d$grp) & d$grp == ""] <- NA
out <- list()
ck <- function(m, term, V) unname(c(coef(m)[term], sqrt(V[term, term])))

## ---- ANCOVA / non-equivalent groups: every named covariance, a missing group
sets <- list(ancova = list(y ~ T + x1 + x2, "treated"), level_b = list(y ~ T + x1 + x2, "b"),
  negd_ancova = list(y ~ T + pre + x1 + x2, "treated"), negd_gain = list(I(y - pre) ~ T + x1 + x2, "treated"))
for (nm in names(sets)) {
  a <- d; if (nm == "level_b") a <- a[is.na(a$grp) | a$grp != "treated", ]
  a <- a[!is.na(a$grp) & !is.na(a$x2) & !is.na(a$y), ]; a$T <- as.numeric(a$grp == sets[[nm]][[2]])
  m <- lm(sets[[nm]][[1]], a); r <- list(n = nrow(a), nonrobust = ck(m, "T", vcov(m)))
  for (k in c("HC0", "HC1", "HC2", "HC3", "HC4")) r[[tolower(k)]] <- ck(m, "T", vcovHC(m, type = k))
  r$cr0 <- ck(m, "T", vcovCL(m, ~g, type = "HC0", cadjust = FALSE))
  r$cr1 <- ck(m, "T", vcovCL(m, ~g, type = "HC1", cadjust = TRUE))
  r$cr2 <- ck(m, "T", clubSandwich::vcovCR(m, a$g, type = "CR2"))
  r$cr3 <- ck(m, "T", clubSandwich::vcovCR(m, a$g, type = "CR3"))
  out$groups[[nm]] <- r
}

## ---- pyfixest / fixest spellings of vcov= in one least squares fit
a <- d[complete.cases(d[, c("y", "x1", "x2")]), ]; m <- lm(y ~ t + x1 + x2, a)
two <- function(V) list(unname(coef(m)), unname(sqrt(diag(V))))
out$vcov <- list(iid = two(vcov(m)), HC0 = two(vcovHC(m, type = "HC0")), HC3 = two(vcovHC(m, type = "HC3")),
  CRV1 = two(vcov(feols(y ~ t + x1 + x2, a, cluster = ~g))))

## ---- propensity score given: Hajek means are a weighted regression on t
a <- d[complete.cases(d[, c("y", "x1", "x2")]), ]
for (e in c("ATE", "ATT", "ATC")) for (sw in c("none", "w")) {
  b <- if (sw == "w") a[!is.na(a$w), ] else a; s <- if (sw == "w") b$w else 1
  b$W <- s * switch(e, ATE = b$t / b$p + (1 - b$t) / (1 - b$p), ATT = b$t + (1 - b$t) * b$p / (1 - b$p),
    ATC = b$t * (1 - b$p) / b$p + 1 - b$t)
  mw <- lm(y ~ t, b, weights = W); out$known[[paste(e, sw)]] <- c(ck(mw, "t", vcovHC(mw, type = "HC0")), nrow(b))
}

## ---- AIPW with the nuisances supplied, by the AIPW package
nuis <- function(p, m0, m1) { o <- AIPW_nuis$new(Y = a$y, A = a$t, mu0 = m0, mu1 = m1, raw_p_score = p, verbose = FALSE)
  invisible(capture.output(o$summary(g.bound = 0))); o$result }
arm <- function(k, tr, te) predict(lm(y ~ x1 + x2, tr[tr$t == k, ]), te)
row <- function(r) r[rownames(r) %in% c("Mean Difference", "Risk Difference"), ]
out$aipw$known <- row(nuis(a$p, arm(0, a, a), arm(1, a, a))); ctl <- glm.control(epsilon = 1e-15, maxit = 100)
hajek <- function(p) unname(coef(lm(a$y ~ a$t, weights = a$t / p + (1 - a$t) / (1 - p)))[2])
out$ipw$whole <- hajek(fitted(glm(t ~ x1 + x2, binomial, a, control = ctl)))
for (f in c("f5", "f3", "r5", "r3")) { e <- m0 <- m1 <- numeric(nrow(a))
  for (k in unique(a[[f]])) { te <- a[[f]] == k; tr <- a[!te, ]
    e[te] <- predict(glm(t ~ x1 + x2, binomial, tr, control = ctl), a[te, ], type = "response")
    m0[te] <- arm(0, tr, a[te, ]); m1[te] <- arm(1, tr, a[te, ]) }
  out$aipw[[f]] <- row(nuis(e, m0, m1)); out$aipw[[paste0("known_", f)]] <- row(nuis(a$p, m0, m1))
  out$ipw[[f]] <- hajek(e) }

## ---- randomisation test with absorbed effects: every refit by fixest
a <- d[complete.cases(d[, c("y", "x1", "x2")]), ]; set.seed(5)
P <- replicate(60, sample(a$t)); out$ri$perms <- unname(P); out$ri$rows <- a$i
f <- function(tt, stat) { a$z <- tt; m <- feols(y ~ z + x1 | block, a, notes = FALSE, vcov = "hetero", fixef.tol = 3e-12)
  if (stat == "ols") coef(m)[["z"]] else tstat(m)[["z"]] }
z <- data.frame(g = sort(unique(a$g))); z$e <- cos(z$g); a$dose <- z$e[match(a$g, z$g)] * a$x2 # by cluster, times x2
a$exposure <- z$e[match(a$g, z$g)]; m <- feols(y ~ dose + x1 | block, a, notes = FALSE, cluster = ~g, fixef.tol = 3e-12)
out$ri$interacted <- unname(c(coef(m)["dose"], tstat(m)["dose"]))
for (s in c("ols", "ols_t")) out$ri[[s]] <- list(obs = f(a$t, s), draws = apply(P, 2, f, stat = s))

## ---- effect moved to a target sample: participation clipped at trim
a <- d[d$s == 1 & complete.cases(d[, c("y", "x1", "x2")]), ]; b <- d[d$s == 0 & !is.na(d$x2), ]
z <- rbind(data.frame(S = 1, a[, c("x1", "x2")]), data.frame(S = 0, b[, c("x1", "x2")]))
ps <- fitted(glm(S ~ x1 + x2, binomial, z, control = ctl))[seq_len(nrow(a))]
for (tr in c(0, 0.3, 0.45)) { q <- pmin(pmax(ps, tr), 1 - tr); W <- (1 - q) / q
  o <- lm(y ~ t * (x1 + x2), a); pr <- function(nd, k) predict(o, transform(nd, t = k))
  h <- function(v) weighted.mean(v[a$t == 1], W[a$t == 1]) - weighted.mean(v[a$t == 0], W[a$t == 0])
  aug <- weighted.mean((a$y - pr(a, 1))[a$t == 1], W[a$t == 1]) - weighted.mean((a$y - pr(a, 0))[a$t == 0], W[a$t == 0])
  out$pate[[as.character(tr)]] <- c(h(a$y), mean(pr(b, 1) - pr(b, 0)) + aug, sum(ps < tr | ps > 1 - tr)) }

## ---- interflex with weights
a <- d[complete.cases(d[, c("y", "x1", "x2", "w")]), ]; a$t <- as.integer(a$t); grDevices::pdf(NULL)
ifx <- function(...) suppressWarnings(suppressMessages(interflex(data = a, Y = "y", D = "t", X = "x1", Z = "x2",
  weights = "w", treat.type = "discrete", vcov.type = "robust", figure = FALSE, ...)))
avg <- function(r) as.numeric(unlist(r$Avg.estimate))[1:2]  # printed with three decimals: y is in millionths here
r <- ifx(estimator = "binning", vartype = "delta", nbins = 3); out$interflex$binning <- unname(as.matrix(r$est.bin[[1]]))[, 1:3]
r <- ifx(estimator = "linear", vartype = "delta"); out$interflex$linear <- unname(as.matrix(r$est.lin[[1]]))[, 1:3]
r <- ifx(estimator = "kernel", vartype = "delta", bw = 1.2); out$interflex$kernel <- unname(as.matrix(r$est.kernel[[1]]))[, 1:3]
a$y <- a$y * 1e6; out$interflex$linear_avg <- avg(ifx(estimator = "linear", vartype = "delta")) / 1e6
out$interflex$kernel_avg <- avg(ifx(estimator = "kernel", vartype = "delta", bw = 1.2)) / 1e6

## ---- how strong a confounder must be to bring the estimate to a target
a <- d[complete.cases(d[, c("y", "x1", "x2")]), ]; m <- lm(y ~ t + x1 + x2, a); ks <- seq(0.05, 1.5, by = 0.05)
bn <- sensemakr::ovb_bounds(m, treatment = "t", benchmark_covariates = "x1", kd = ks, ky = ks)
out$sense <- list(est = summary(m)$coef["t", 1:2], dof = df.residual(m), k = ks,
  r2 = unname(c(sensemakr::partial_r2(m, "x1"), sensemakr::partial_r2(lm(t ~ x1 + x2, a), "x1"))),
  adj = bn$adjusted_estimate, lo = bn$adjusted_lower_CI, hi = bn$adjusted_upper_CI)

## ---- randomisation test on residualised outcomes: every assignment of 12 rows
a <- d[complete.cases(d[, c("y", "x1", "x2")]), ][1:12, ]; k <- sum(a$t); r <- resid(lm(y ~ x1 + x2, a))
cb <- combn(12, k); df <- function(i) mean(r[i]) - mean(r[-i]); all <- apply(cb, 2, df); o <- df(which(a$t == 1))
out$fisher <- c(o, mean(abs(all) >= abs(o) - 1e-12), mean(all >= o - 1e-12), ncol(cb))

## ---- group-by-group t test; a specification in logs
a <- d[complete.cases(d[, c("y", "x1")]) & d$g %in% names(which(table(d$g[complete.cases(d[, c("y", "x1")])]) >= 8)), ]
tt <- t.test(sapply(split(a, a$g), function(q) coef(lm(y ~ x1, q))[["x1"]]))
out$im <- unname(c(tt$estimate, tt$stderr, tt$conf.int, tt$p.value, tt$parameter + 1))
out$logs <- lapply(list(level = pos ~ x1 + x2, log = log(pos) ~ x1 + x2, sqrt = sqrt(pos) ~ x1 + x2), function(f) {
  m <- lm(f, d); ck(m, "x1", vcovHC(m, type = "HC1")) })

## ---- dose response: predictions of one regression averaged over the sample
a <- d[complete.cases(d[, c("y", "x1", "x2")]), ]; m <- lm(y ~ cnt + x1 + x2, a)
out$dose <- sapply(c(0, 1, 3, 6), function(k) mean(predict(m, transform(a, cnt = k))))

writeLines(toJSON(out, digits = I(17), auto_unbox = TRUE), file.path(fx, "opt27_linear_R.json"))
