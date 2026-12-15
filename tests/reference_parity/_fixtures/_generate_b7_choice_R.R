# Reference numbers for tests/reference_parity/test_choice_models_parity.py
# Run from this folder after _generate_b7_choice_data.py:
#     Rscript _generate_b7_choice_R.R [library folder]
# It writes b7_choice_r.txt: one "name value" pair per line.
args <- commandArgs(TRUE)
if (length(args)) .libPaths(c(path.expand(args[1]), .libPaths()))
suppressMessages({library(mlogit); library(gmnl); library(apollo)})
out <- file("b7_choice_r.txt", "w")
emit <- function(tag, x) for (i in seq_along(x))
  writeLines(sprintf("%s%s %.17g", tag, if (length(x) > 1) i else "", x[[i]]), out)
writeLines(paste("version.", c("R", "mlogit", "gmnl", "apollo", "dfidx"), " ",
  c(as.character(getRversion()), sapply(c("mlogit", "gmnl", "apollo", "dfidx"),
    function(p) as.character(packageVersion(p)))), sep = ""), out)
emit_fit <- function(tag, m) {
  emit(paste0(tag, ".b"), unname(coef(m)))
  emit(paste0(tag, ".se"), unname(sqrt(diag(vcov(m)))))
  emit(paste0(tag, ".ll"), as.numeric(logLik(m)))
}
tight <- list(tol = 1e-13, ftol = 1e-15, steptol = 1e-13, iterlim = 500)
fit <- function(...) do.call(mlogit, c(list(...), tight))

# ---- heteroskedastic logit (40 Gauss-Laguerre points) and score tests
d <- read.csv("b7_choice.csv")
D <- dfidx(d, idx = list(c("case", "pid"), "alt"), choice = "choice")
emit_fit("hev", fit(choice ~ price + time | income | 0, D, heterosc = TRUE))
m <- fit(choice ~ price + time | income | 0, D)
m0 <- fit(choice ~ price | 1 | 0, D)
m1 <- fit(choice ~ price + time | 0 | 0, D)
st <- function(tag, x) emit(paste0("score.", tag), unname(x$statistic))
st("het", scoretest(m, heterosc = TRUE))
st("add", scoretest(m0, choice ~ price + time | income | 0))
nests <- list(x = c("a", "b"), y = c("c", "d"))
st("nests", scoretest(m, nests = nests))
st("common_nest", scoretest(m, nests = nests, un.nest.el = TRUE))
for (panel in c(FALSE, TRUE)) for (cor in c(FALSE, TRUE))
  st(paste0("random_panel", +panel, "_cor", +cor),
     scoretest(m1, rpar = c(price = "n", time = "n"), R = 40, halton = NA,
               panel = panel, correlation = cor))

# ---- mixed logit
d <- read.csv("b7_mixed.csv"); d$b3 <- 3 * d$b
D <- dfidx(d, idx = list(c("case", "pid"), "alt"), choice = "choice")
for (panel in c(FALSE, TRUE)) {
  m <- fit(choice ~ c + a + b | 0 | 0, D, rpar = c(a = "n", b = "n"), R = 40,
           halton = NA, panel = panel)
  st(paste0("mixed_cor_panel", +panel), scoretest(m, correlation = TRUE))
}
# mlogit 2.0.0 stops with an error on rpar = "tn"; gmnl: n, ln, cn, t, u, sb
DD <- suppressWarnings(mlogit.data(d, choice = "choice", shape = "long",
  alt.var = "alt", chid.var = "case", id.var = "pid"))
gm <- function(tag, f, ranp, ...) {
  # twice: with two normals a second call started at the estimates of the
  # first does not reproduce the first one's log likelihood; from then on it
  # does
  one <- function(...) suppressMessages(gmnl(f, DD, model = "mixl", ranp = ranp,
    R = 40, panel = TRUE, haltons = NA, reltol = 1e-15, tol = 1e-12, ...))
  g <- one(...)
  g <- one(..., start = coef(g))
  emit_fit(paste0("gmnl.", tag), g)
}
gm("n", choice ~ c + a + b | 0, c(a = "n", b = "n"))
gm("cn", choice ~ c + a + b | 0, c(a = "cn", b = "n"))
gm("sb", choice ~ c + a + b3 | 0, c(a = "n", b3 = "sb"))
gm("cor_cn_ln", choice ~ c + a + b | 0, c(a = "cn", b = "ln"), correlation = TRUE)

# ---- apollo, with the coefficient written out and our Halton points given
halton <- function(n, base, drop) {
  i <- drop + seq_len(n); r <- numeric(n); f <- 1 / base
  while (any(i > 0)) { r <- r + f * (i %% base); i <- i %/% base; f <- f / base }
  r
}
suppressMessages(apollo_initialise())
N <- 200; R <- 40
database <- reshape(d[c("case", "pid", "alt", "a", "b", "c", "choice")],
  idvar = c("case", "pid"), timevar = "alt", direction = "wide")
database$pick <- database$choice.1 + 2 * database$choice.2 + 3 * database$choice.3
ap <- function(tag, beta, rc, primes) {
  apollo_control <<- list(modelName = tag, modelDescr = tag, indivID = "pid",
    mixing = TRUE, nCores = 1, noValidation = TRUE, noDiagnostics = TRUE,
    outputDirectory = tempdir())
  apollo_beta <<- beta; apollo_fixed <<- c()
  mydraws <- lapply(primes, function(p) matrix(halton(N * R, p, 15), N, R, byrow = TRUE))
  names(mydraws) <- paste0("U", seq_along(primes)); mydraws <<- mydraws
  apollo_draws <<- list(interDrawsType = "mydraws", interNDraws = R,
    interUnifDraws = names(mydraws), interNormDraws = c(), intraDrawsType = "halton",
    intraNDraws = 0, intraUnifDraws = c(), intraNormDraws = c())
  apollo_randCoeff <<- rc
  apollo_inputs <- apollo_validateInputs(silent = TRUE)
  probabilities <- function(apollo_beta, apollo_inputs, functionality = "estimate") {
    apollo_attach(apollo_beta, apollo_inputs)
    on.exit(apollo_detach(apollo_beta, apollo_inputs))
    P <- list(); V <- list()
    V[["x"]] <- bc * c.1 + ba * a.1 + bb * b.1
    V[["y"]] <- bc * c.2 + ba * a.2 + bb * b.2
    V[["z"]] <- bc * c.3 + ba * a.3 + bb * b.3 + bk
    P[["model"]] <- apollo_mnl(list(alternatives = c(x = 1, y = 2, z = 3), avail = 1,
      choiceVar = pick, utilities = V), functionality)
    P <- apollo_panelProd(P, apollo_inputs, functionality)
    P <- apollo_avgInterDraws(P, apollo_inputs, functionality)
    P <- apollo_prepareProb(P, apollo_inputs, functionality)
    return(P)
  }
  m <- apollo_estimate(beta, c(), probabilities, apollo_inputs, estimate_settings =
    list(silent = TRUE, writeIter = FALSE, hessianRoutine = "analytic"))
  emit(paste0("apollo.", tag, ".b"), unname(m$estimate))
  emit(paste0("apollo.", tag, ".se"), unname(m$se))
  emit(paste0("apollo.", tag, ".ll"), m$maximum)
}
# order: c, mean_a, mean_b, sd_a, sd_b
ap("truncated", c(mc = -.4, ma = .2, mb = 1, sa = 1, sb = .5),
  function(apollo_beta, apollo_inputs) {
    r <- list()
    r[["ba"]] <- ma + sa * qnorm(pnorm(-ma / sa) + U1 * (1 - pnorm(-ma / sa)))
    r[["bb"]] <- mb + sb * qnorm(U2)
    r[["bk"]] <- 0 * U1
    r[["bc"]] <- mc + 0 * U1
    return(r)
  }, c(2, 3))
# c triangular, (a lognormal, b normal) correlated, an error component on the
# third alternative; order: mean_c, mean_a, mean_b, L00, L10, L11, sd_c, sd_k
ap("mixture", c(mc = -.4, ma = 0, mb = 1, l11 = 1, l21 = .5, l22 = .5, sc = 1, sk = .5),
  function(apollo_beta, apollo_inputs) {
    r <- list()
    r[["bc"]] <- mc + sc * (U1 < .5) * (sqrt(2 * U1) - 1) +
      sc * (U1 >= .5) * (1 - sqrt(2 * (1 - U1)))
    r[["ba"]] <- exp(ma + l11 * qnorm(U2))
    r[["bb"]] <- mb + l21 * qnorm(U2) + l22 * qnorm(U3)
    r[["bk"]] <- sk * qnorm(U4)
    return(r)
  }, c(2, 3, 5, 7))
close(out)
