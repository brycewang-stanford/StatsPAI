# iv_dump(): coefficient, standard error, p-value and the 95% and 90% limits
# an R fit reports, as rows of one data frame. Sourced by the
# _generate_intervals_*.R scripts.
#
#   iv_row(spec, term, b, se, p, lo95, hi95, lo90, hi90, df)   raw numbers
#   iv_wald(spec, b, se, p, ci95, ci90, df)                    named vectors
#   iv_write(file)
.iv_rows <- list()
iv_row <- function(spec, term, b, se, p = NA, lo95 = NA, hi95 = NA,
                   lo90 = NA, hi90 = NA, df = NA) {
  .iv_rows[[length(.iv_rows) + 1L]] <<- data.frame(
    spec = spec, term = term, b = unname(b), se = unname(se), p = unname(p),
    lo95 = unname(lo95), hi95 = unname(hi95), lo90 = unname(lo90),
    hi90 = unname(hi90), df = unname(df), stringsAsFactors = FALSE
  )
}
iv_wald <- function(spec, b, se, p, ci95 = NULL, ci90 = NULL, df = NA) {
  ci95 <- if (is.null(ci95)) NULL else as.matrix(ci95)
  ci90 <- if (is.null(ci90)) NULL else as.matrix(ci90)
  for (i in seq_along(b)) {
    if (is.na(se[i]) || se[i] <= 0) next
    iv_row(spec, names(b)[i], b[i], se[i], p[i],
           if (is.null(ci95)) NA else ci95[i, 1],
           if (is.null(ci95)) NA else ci95[i, 2],
           if (is.null(ci90)) NA else ci90[i, 1],
           if (is.null(ci90)) NA else ci90[i, 2],
           if (length(df) > 1) df[i] else df)
  }
}
iv_write <- function(file) {
  out <- do.call(rbind, .iv_rows)
  num <- vapply(out, is.numeric, logical(1))
  out[num] <- lapply(out[num], function(v) {
    ifelse(is.na(v) | is.infinite(v), "", formatC(v, digits = 17, format = "e"))
  })
  write.csv(out, file, row.names = FALSE, quote = FALSE, eol = "\n")
  cat("wrote", file, "with", nrow(out), "rows\n")
}
