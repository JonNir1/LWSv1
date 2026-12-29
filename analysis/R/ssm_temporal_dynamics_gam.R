#' === LWS PROBABILITY OVER TIME/FIXATIONS SINCE THE MOST RECENT HIT (Q2, Adamo et al. 2013 replication) ===
#'
#' Sourced via rpy2 (analysis/helpers/r_bridge.py::source_r), not run via Rscript - no CSV I/O here. The
#' caller builds `dat` (subject, trial, trial_uid, trial_category, time_since_recent_find,
#' fixations_since_last_hit, is_lws) via r_bridge.py::to_r_dataframe(build_trial_uid = TRUE) before sourcing
#' this file - `trial_uid` (subject:trial) is needed because, unlike lme4's `(1 | subject/trial)`, mgcv's
#' `s(x, bs = "re")` has no nested-random-effect shorthand (CODE_REVIEW.md M10).
#'
#' Two parallel smooths, fit and read back independently, since they test different accounts of the effect:
#' raw elapsed time (the literal attentional-blink lag) vs. number of intervening fixations (a fixation-lag
#' alternative robust to time/fixation-rate confounds). `dat` is already restricted to
#' `num_targets_found_before > 0` by the caller (the predictor is undefined otherwise).
#'
#' model_*_flat_slope adds a per-subject factor-smooth (`bs="fs"`) for the model's own smooth term - the GAM
#' analogue of a by-subject random slope (per the project decision to retire the nested-RE comparison).
#' model_*_nested are kept below for the record but are no longer the live comparison; see the notebook's
#' retired-models appendix.

library(mgcv)

K <- 10

# --- time_since_recent_find (ms) ---
t0 <- Sys.time()
model_time_flat <- bam(
  is_lws ~ trial_category + s(time_since_recent_find, k = K, bs = "tp") + s(subject, bs = "re"),
  data = dat, family = binomial(), method = "fREML",
  discrete = TRUE, nthreads = 1  # discrete=TRUE's OpenMP threading segfaults when embedded via rpy2 - see r_bridge.py
)
model_time_flat_fit_seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
t0 <- Sys.time()
model_time_flat_slope <- bam(
  is_lws ~ trial_category + s(time_since_recent_find, k = K, bs = "tp") + s(subject, bs = "re") +
    s(time_since_recent_find, subject, k = K, bs = "fs"),
  data = dat, family = binomial(), method = "fREML",
  discrete = TRUE, nthreads = 1
)
model_time_flat_slope_fit_seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

# --- fixations_since_last_hit (count) ---
t0 <- Sys.time()
model_fix_flat <- bam(
  is_lws ~ trial_category + s(fixations_since_last_hit, k = K, bs = "tp") + s(subject, bs = "re"),
  data = dat, family = binomial(), method = "fREML",
  discrete = TRUE, nthreads = 1
)
model_fix_flat_fit_seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
t0 <- Sys.time()
model_fix_flat_slope <- bam(
  is_lws ~ trial_category + s(fixations_since_last_hit, k = K, bs = "tp") + s(subject, bs = "re") +
    s(fixations_since_last_hit, subject, k = K, bs = "fs"),
  data = dat, family = binomial(), method = "fREML",
  discrete = TRUE, nthreads = 1
)
model_fix_flat_slope_fit_seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

# === Retired: superseded by the flat_slope models above (see the notebook's retired-models appendix) ===

model_time_nested <- bam(
  is_lws ~ trial_category + s(time_since_recent_find, k = K, bs = "tp") + s(subject, bs = "re") + s(trial_uid, bs = "re"),
  data = dat, family = binomial(), method = "fREML",
  discrete = TRUE, nthreads = 1
)
model_fix_nested <- bam(
  is_lws ~ trial_category + s(fixations_since_last_hit, k = K, bs = "tp") + s(subject, bs = "re") + s(trial_uid, bs = "re"),
  data = dat, family = binomial(), method = "fREML",
  discrete = TRUE, nthreads = 1
)
