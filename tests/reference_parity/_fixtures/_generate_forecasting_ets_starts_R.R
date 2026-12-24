# Regenerates forecasting_ets_starts_R.json: what stops forecast::ets below the
# maximum of its own likelihood. For every model of forecasting_sp_ets.json:
#   loglik       ets(y, model)
#   given        ets() with the smoothing parameters held at sp.ets's estimates
#                (alpha=, beta=, gamma=, phi=): only the initial states are free
#   from_sp      forecast's own likelihood code maximised by optim() from
#                sp.ets's point, inside ets()'s default bounds
#   from_r       the same search from the point ets() returned, restarted
#                until it stops rising
# Run from this directory:  Rscript _generate_forecasting_ets_starts_R.R
suppressMessages({library(forecast); library(jsonlite)})
s <- read.csv("forecasting_series.csv")
fits <- fromJSON("forecasting_sp_ets.json", simplifyVector = FALSE)
old <- fromJSON("forecasting_R.json", simplifyVector = FALSE)$ets
out <- list(forecast = as.character(packageVersion("forecast")))
lower <- c(1e-4, 1e-4, 1e-4, 0.8); upper <- c(0.9999, 0.9999, 0.9999, 0.98)
for (tag in names(fits)) {
  f <- fits[[tag]]; r <- old[[tag]]
  one <- s[s$series == f$series, ]; m <- one$period[1]
  y <- ts(one$y, frequency = m)
  et <- substr(f$model, 1, 1); tt <- substr(f$model, 2, 2); st <- substr(f$model, 3, 3)
  damped <- isTRUE(f$damped)
  sm <- f$params[c("alpha", "beta", "gamma", "phi")]
  sm <- unlist(sm[!vapply(sm, is.null, TRUE)])
  k <- length(sm)
  # the last seasonal state follows from the others: free states only
  free <- function(init) { init <- as.numeric(unlist(init)); if (st == "N") init else head(init, -1) }
  whole <- function(v) if (st == "N") v else c(v, (if (st == "A") 0 else m) -
                                                 sum(tail(v, m - 1)))
  ll <- function(v) {
    p <- as.list(v[seq_len(k)]); names(p) <- names(sm)
    e <- forecast:::pegelsresid.C(y, m, whole(v[-seq_len(k)]), et, tt, st, damped,
      p$alpha, p$beta, p$gamma, p$phi, 3)
    -0.5 * e$lik
  }
  # the region of ets() (beta < alpha, gamma < 1 - alpha) as a box: beta and
  # gamma become shares of what alpha leaves them
  lo <- lower[match(names(sm), c("alpha", "beta", "gamma", "phi"))]
  up <- upper[match(names(sm), c("alpha", "beta", "gamma", "phi"))]
  ib <- match("beta", names(sm)); ig <- match("gamma", names(sm))
  if (!is.na(ib)) { lo[ib] <- 0; up[ib] <- 1 }
  if (!is.na(ig)) { lo[ig] <- 0; up[ig] <- 1 }
  to_v <- function(w) {
    a <- w[1]
    if (!is.na(ib)) w[ib] <- 1e-4 + w[ib] * (a - 1e-4)
    if (!is.na(ig)) w[ig] <- 1e-4 + w[ig] * (1 - a - 1e-4)
    w
  }
  to_w <- function(v) {
    a <- v[1]
    if (!is.na(ib)) v[ib] <- if (a > 1e-4 + 1e-12) (v[ib] - 1e-4) / (a - 1e-4) else 0
    if (!is.na(ig)) v[ig] <- (v[ig] - 1e-4) / (1 - a - 1e-4)
    v[seq_len(k)] <- pmin(pmax(v[seq_len(k)], lo), up)
    v
  }
  free_states <- length(free(f$initial_state))
  climb <- function(v, rounds) {
    w <- to_w(v); best <- ll(to_v(w))
    neg <- function(w) { q <- -ll(to_v(w)); if (is.finite(q)) q else 1e10 }
    for (i in seq_len(rounds)) {
      from <- best
      o <- nlminb(w, neg, lower = c(lo, rep(-Inf, free_states)),
        upper = c(up, rep(Inf, free_states)), scale = 1 / pmax(abs(w), 1e-2),
        control = list(iter.max = 2000, eval.max = 20000, rel.tol = 1e-15, x.tol = 1e-13))
      if (-o$objective > best) { w <- o$par; best <- -o$objective }
      box <- function(w) if (any(w[seq_len(k)] < lo | w[seq_len(k)] > up)) 1e10 else neg(w)
      o <- optim(w, box, control = list(maxit = 20000, reltol = 1e-15,
                                       parscale = pmax(abs(w), 1e-2)))
      if (-o$value > best) { w <- o$par; best <- -o$value }
      if (best - from < 1e-9) break
    }
    list(v = to_v(w), ll = best)
  }
  mine <- c(sm, free(f$initial_state))
  theirs <- c(unlist(r$par[names(sm)]), free(r$init_state))
  given <- try(do.call(ets, c(list(y, model = f$model,
    damped = if (tt == "N") NULL else damped), as.list(sm))), silent = TRUE)
  a <- climb(mine, 5); b <- climb(theirs, 60)
  out[[tag]] <- list(loglik = r$loglik, at_sp = ll(mine), at_r = ll(theirs),
    given = if (inherits(given, "try-error")) NA else given$loglik,
    sp = unname(mine), from_sp = unname(a$v), from_sp_loglik = a$ll,
    from_r = unname(b$v), from_r_loglik = b$ll)
  cat(sprintf("%-16s r-sp %9.2e at_r %8.1e given-sp %9.2e from_sp gain %8.1e move %8.1e  from_r-sp %9.2e\n",
    tag, r$loglik - ll(mine), ll(theirs) - r$loglik, out[[tag]]$given - ll(mine),
    a$ll - ll(mine), max(abs(a$v / mine - 1)[abs(mine) > 1e-6]), b$ll - ll(mine)))
}
write(toJSON(out, auto_unbox = TRUE, digits = I(17), na = "null"), "forecasting_ets_starts_R.json")
