# R reference for sp.anova type II with collinear covariates (car::Anova).
#   Rscript tests/reference_parity/_fixtures/_generate_parts_c1_anova.R
suppressMessages({library(car); library(jsonlite)})
fix <- "tests/reference_parity/_fixtures"
d <- read.csv(file.path(fix, "parts_m1_anova.csv"))
d$x2 <- 2 * d$x; d$xw <- d$x + d$w; d$c <- factor(d$c)
f <- c("y ~ c + x + x2", "y ~ c + x + x2 + w", "y ~ c + x + w + xw", "y ~ c * x + x2")
out <- lapply(f, function(s) {
  m <- lm(as.formula(s), d); a <- as.data.frame(Anova(m, type = 2))
  refused <- tryCatch({Anova(m, type = 3); ""}, error = conditionMessage)
  q <- as.data.frame(anova(m))   # leaves an aliased term out of the table
  list(term = rownames(a), ss = a[["Sum Sq"]], df = a$Df, type3 = refused,
       seq = list(term = rownames(q), ss = q[["Sum Sq"]], df = q$Df))
})
names(out) <- f
writeLines(toJSON(out, digits = 17, auto_unbox = TRUE, pretty = TRUE, na = "null"), file.path(fix, "parts_c1_anova_R.json"))
