# wilcox.test with its exact, continuity and zero rules, for sp.ranksum and
# sp.signrank. Writes the data (rank_options_data.csv) read by the Stata file too.
set.seed(20261229)
make <- function(id, n1, n2, digits, shift)
  data.frame(id = id, g = rep(0:1, c(n1, n2)),
             y = round(c(rnorm(n1), rnorm(n2, shift)), digits))
two <- rbind(make("small", 12, 9, 6, 0.8), make("ties", 14, 11, 0, 0.7),
             make("wide", 70, 55, 6, 0.3), make("mid", 49, 30, 6, 0.4),
             make("tiesmid", 40, 45, 1, 0.5))
two$x <- NA
pair <- function(id, n, digits, shift) {
  x <- rnorm(n); y <- x + rnorm(n, shift)
  data.frame(id = id, g = NA, y = round(y, digits), x = round(x, digits))
}
prs <- rbind(pair("psmall", 13, 6, 0.6), pair("pties", 22, 0, 0.6),
             pair("pwide", 90, 6, 0.2), pair("pmid", 49, 6, 0.3),
             pair("pones", 30, 1, 0.3))
write.csv(rbind(two, prs), "rank_options_data.csv", row.names = FALSE, na = "")
out <- data.frame()
add <- function(id, what, m)
  out[nrow(out) + 1, c("id", "call", "stat", "p")] <<-
    list(id, what, unname(m$statistic), m$p.value)
q <- suppressWarnings
for (id in unique(two$id)) {
  d <- two[two$id == id, ]
  add(id, "default", q(wilcox.test(y ~ g, d)))
  add(id, "normal", q(wilcox.test(y ~ g, d, exact = FALSE, correct = FALSE)))
  add(id, "corrected", q(wilcox.test(y ~ g, d, exact = FALSE)))
  if (!anyDuplicated(d$y)) {
    add(id, "exact", wilcox.test(y ~ g, d, exact = TRUE))
    add(id, "less", wilcox.test(y ~ g, d, exact = TRUE, alternative = "less"))
    add(id, "greater", wilcox.test(y ~ g, d, exact = TRUE, alternative = "greater"))
  }
}
for (id in unique(prs$id)) {
  d <- prs[prs$id == id, ]
  add(id, "default", q(wilcox.test(d$y, d$x, paired = TRUE)))
  add(id, "normal", q(wilcox.test(d$y, d$x, paired = TRUE, exact = FALSE, correct = FALSE)))
  add(id, "corrected", q(wilcox.test(d$y, d$x, paired = TRUE, exact = FALSE)))
  if (!anyDuplicated(abs(d$y - d$x))) {
    add(id, "exact", wilcox.test(d$y, d$x, paired = TRUE, exact = TRUE))
    add(id, "less", wilcox.test(d$y, d$x, paired = TRUE, exact = TRUE, alternative = "less"))
    add(id, "greater", wilcox.test(d$y, d$x, paired = TRUE, exact = TRUE, alternative = "greater"))
  }
}
out$stat <- formatC(out$stat, digits = 17, format = "g")
out$p <- formatC(out$p, digits = 17, format = "g")
write.csv(out, "rank_options_R.csv", row.names = FALSE)
cat(R.version.string, "\n")
