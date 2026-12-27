# The model behind sp.mice(method="logreg") and "polyreg"
# (test_opt27_mice_R_parity.py). Run from the repository root:
#   Rscript tests/reference_parity/_fixtures/_generate_opt27_mice.R
# One incomplete variable each: the parameters are drawn from the normal
# distribution at the maximum-likelihood fit on the rows where it is observed
# (glm; VGAM multinomial), and the categories from the probabilities at the
# draw. The probabilities at the fitted values are kept too.
suppressMessages({ library(VGAM); library(jsonlite) })
fx <- "tests/reference_parity/_fixtures"; set.seed(2727); n <- 260
d <- data.frame(x = round(rnorm(n), 3), h = sample(c("u", "v", "w"), n, TRUE))
eta <- .2 + .8 * d$x - .7 * (d$h == "v")
d$b <- ifelse(runif(n) < plogis(eta), "yes", "no")
d$g <- c("a", "k", "z")[1 + (runif(n) < plogis(eta)) + (runif(n) < .4)]
d$b[seq(5, n, 9)] <- NA; d$g[seq(3, n, 7)] <- NA
write.csv(d, file.path(fx, "opt27_mice.csv"), row.names = FALSE)
d <- read.csv(file.path(fx, "opt27_mice.csv"))
one <- function(m, P) list(b = unname(as.vector(m$b)), V = unname(m$V), p = unname(P))
f <- glm(I(b == "yes") ~ x + h, binomial, d[!is.na(d$b), ], control = glm.control(epsilon = 1e-15, maxit = 100))
out <- list(logreg = one(list(b = coef(f), V = vcov(f)), predict(f, d[is.na(d$b), ], type = "response")))
v <- vglm(factor(g) ~ x + h, multinomial(refLevel = 1), d[!is.na(d$g), ], epsilon = 1e-14, maxit = 100)
# VGAM lists the equations within a coefficient; sp.mice the reverse
o <- c(seq(1, 8, 2), seq(2, 8, 2))
out$polyreg <- one(list(b = coef(v)[o], V = vcov(v)[o, o]), predict(v, d[is.na(d$g), ], type = "response"))
out$versions <- list(R = R.version.string, VGAM = as.character(packageVersion("VGAM")))
write_json(out, file.path(fx, "opt27_mice_R.json"), digits = I(17), auto_unbox = TRUE)
