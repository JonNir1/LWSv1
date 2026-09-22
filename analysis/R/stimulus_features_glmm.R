
#' === M10 SEVERITY AUDIT: LWS AGAINST STIMULUS FEATURES ===
#'
#' stimulus_features.ipynb's existing `freq_model` (`is_lws ~ trial_category * target_category *
#' centered_abs_target_angle + (1 | subject)`, fit via pymer4/glmer) converged, but only with a non-default
#' optimizer, and its own data-prep cell was stale/unexecuted in the saved notebook - not a trustworthy flat
#' baseline to pair against a new nested model. Refit both here via plain lme4::glmer(), fresh from
#' `funnel_results`, for a clean, directly-comparable coefficient/AIC/BIC/R^2 table.
#'
#' Sourced via rpy2 (analysis/helpers/r_bridge.py::source_r), not run via Rscript - no CSV I/O here. The
#' caller builds `dat` (subject, trial, trial_category, target_category, centered_abs_target_angle, is_lws)
#' in R via r_bridge.py::to_r_dataframe() before sourcing this file, and reads `model_flat`/`model_flat_slope`
#' back out afterward via r_bridge.py::get_r_object(). `trial` is a real column here (not a funnel_uid
#' workaround), so lme4's native `(1 | subject/trial)` shorthand needs no extra construction.
#'
#' model_flat_slope adds a by-subject random slope for every fixed-effect term, including the 3-way
#' interaction (full maximal, per the project decision to retire the nested-RE comparison in favor of
#' intercept-only vs. intercept+slope). As parameter-heavy as hit_rate_glmm.R's equivalent (~35 fixed-effect
#' terms -> 600+ free covariance parameters against 28 subjects, not identifiable in principle). Capped at
#' FULL_MAXIMAL_TIMEOUT_SECONDS via R's setTimeLimit(): if it doesn't finish in time, falls back to a
#' main-effects-only slope (`model_flat_slope_is_full_maximal` records which one actually got fit).
#' model_nested is kept below for the record but is no longer the live comparison; see the notebook's
#' retired-models appendix.


library(lme4)

GLMER_CONTROL <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
FULL_MAXIMAL_TIMEOUT_SECONDS <- 6.5 * 3600

# model_flat: (1|subject) only - the live baseline for the intercept-only vs. intercept+slope comparison.
t0 <- Sys.time()
model_flat <- glmer(
  is_lws ~ trial_category * target_category * centered_abs_target_angle + (1 | subject),
  data = dat,
  family = binomial(),
  control = GLMER_CONTROL
)
model_flat_fit_seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

# model_flat_slope: full-maximal by-subject random slopes, matching every fixed-effect term above, capped
# and falling back to main-effects-only slopes if it doesn't finish in time (see module docstring).
t0 <- Sys.time()
model_flat_slope_is_full_maximal <- TRUE
model_flat_slope <- tryCatch({
  setTimeLimit(elapsed = FULL_MAXIMAL_TIMEOUT_SECONDS, transient = TRUE)
  glmer(
    is_lws ~ trial_category * target_category * centered_abs_target_angle +
      (1 + trial_category * target_category * centered_abs_target_angle | subject),
    data = dat,
    family = binomial(),
    control = GLMER_CONTROL
  )
}, error = function(e) {
  message(
    "model_flat_slope: full-maximal fit did not finish within ", FULL_MAXIMAL_TIMEOUT_SECONDS,
    "s (", conditionMessage(e), ") - falling back to main-effects-only slopes."
  )
  model_flat_slope_is_full_maximal <<- FALSE
  setTimeLimit(elapsed = Inf, transient = FALSE)
  glmer(
    is_lws ~ trial_category * target_category * centered_abs_target_angle +
      (1 + trial_category + target_category + centered_abs_target_angle | subject),
    data = dat,
    family = binomial(),
    control = GLMER_CONTROL
  )
})
setTimeLimit(elapsed = Inf, transient = FALSE)
model_flat_slope_fit_seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

# === Retired: superseded by model_flat_slope above (see the notebook's retired-models appendix) ===

# CODE_REVIEW.md M10, fixed via lme4's native nested-random-effect shorthand: (1 | subject/trial) builds
# the subject:trial interaction internally, absorbing the visit-within-trial-within-subject nesting.
model_nested <- glmer(
  is_lws ~ trial_category * target_category * centered_abs_target_angle + (1 | subject/trial),
  data = dat,
  family = binomial(),
  control = GLMER_CONTROL
)
