
#' === LWS PROBABILITY OVER TIME IN TRIAL ===
#'
#' Sourced via rpy2 (analysis/helpers/r_bridge.py::source_r), not run via Rscript - no CSV I/O here. The
#' caller builds `dat` (subject, trial, trial_category, trial_uid, start_time, is_lws) in R via
#' r_bridge.py::to_r_dataframe() before sourcing this file, and reads `model_flat`/`model_flat_slope` back
#' out afterward via r_bridge.py::get_r_object().
#'
#' model_flat_slope adds a per-subject factor-smooth (`bs="fs"`) for `start_time` - the GAM analogue of a
#' by-subject random slope, matching the one smooth term in the fixed-effects formula (per the project
#' decision to retire the nested-RE comparison). model_nested is kept below for the record but is no
#' longer the live comparison; see the notebook's retired-models appendix.


library(mgcv)

K <- 10

# model_flat: s(subject, bs="re") only - the live baseline for the intercept-only vs. intercept+slope
# comparison. nthreads=1: discrete=TRUE's OpenMP threading segfaults this embedded-R-via-rpy2 session when
# fitting more than one model per session - see r_bridge.py.
t0 <- Sys.time()
model_flat <- bam(
  is_lws ~ trial_category + s(start_time, k = K, bs = "tp") + s(subject, bs = "re"),
  data = dat,
  family = binomial(),
  method = "fREML",
  discrete = TRUE, nthreads = 1
)
model_flat_fit_seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

# model_flat_slope: adds a per-subject factor-smooth for start_time.
t0 <- Sys.time()
model_flat_slope <- bam(
  is_lws ~ trial_category + s(start_time, k = K, bs = "tp") + s(subject, bs = "re") +
    s(start_time, subject, k = K, bs = "fs"),
  data = dat,
  family = binomial(),
  method = "fREML",
  discrete = TRUE, nthreads = 1
)
model_flat_slope_fit_seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

# === Retired: superseded by model_flat_slope above (see the notebook's retired-models appendix) ===

# CODE_REVIEW.md M10, fixed: s(trial_uid, bs="re") (trial_uid = subject:trial, built by
# to_r_dataframe()) absorbs the visit-within-trial-within-subject nesting alongside the subject-level
# random intercept, so the smooth's p-value is no longer anti-conservative.
model_nested <- bam(
  is_lws ~ trial_category + s(start_time, k = K, bs = "tp") + s(subject, bs = "re") + s(trial_uid, bs = "re"),
  data = dat,
  family = binomial(),
  method = "fREML",
  discrete = TRUE, nthreads = 1
)
