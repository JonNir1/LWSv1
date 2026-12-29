
#' === M10 SEVERITY AUDIT: HIT RATE AGAINST STIMULUS FEATURES ===
#'
#' hit_rate.ipynb's existing model (`is_hit ~ abs_target_angle * trial_category * target_category +
#' (1 | subject)`, fit via pymer4/glmer) never converged (see the notebook's own saved output:
#' `Convergence status: [1] FALSE`). Refit here via plain lme4::glmer(), for a clean, directly-comparable
#' coefficient/AIC/BIC/R^2 table (the original pymer4 fit isn't easily re-extracted the same way), also
#' switching `abs_target_angle` -> `centered_abs_target_angle` since we're refitting anyway and every other
#' analysis in this repo already centers it (mean-centering interaction terms reduces collinearity between
#' main effects and interactions, which may also help the convergence problem).
#'
#' Sourced via rpy2 (analysis/helpers/r_bridge.py::source_r), not run via Rscript - no CSV I/O here. The
#' caller builds `dat` (subject, trial, trial_category, target_category, centered_abs_target_angle, is_hit)
#' in R via r_bridge.py::to_r_dataframe() before sourcing this file, and reads `model_flat`/`model_flat_slope`
#' back out afterward via r_bridge.py::get_r_object(). `trial` is already a real column in `dat` (unlike the
#' funnel-derived analyses), so lme4's native `(1 | subject/trial)` shorthand needs no `trial_uid` workaround.
#'
#' model_flat_slope adds a by-subject random slope for every fixed-effect term, including the 3-way
#' interaction (full maximal, per the project decision to retire the nested-RE comparison in favor of
#' intercept-only vs. intercept+slope). With ~35 fixed-effect terms, the full-maximal covariance matrix has
#' 600+ free parameters against only 28 subjects - not identifiable in principle, and empirically confirmed
#' slow even for a 4-term model elsewhere in this rollout (~20 min). Capped at FULL_MAXIMAL_TIMEOUT_SECONDS
#' via R's setTimeLimit(): if it doesn't finish in time, falls back to a main-effects-only slope
#' (`model_flat_slope_is_full_maximal` records which one actually got fit). model_nested is kept below for
#' the record but is no longer the live comparison; see the notebook's retired-models appendix.


library(lme4)

GLMER_CONTROL <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
FULL_MAXIMAL_TIMEOUT_SECONDS <- 6.5 * 3600

# model_flat: (1|subject) only - the live baseline for the intercept-only vs. intercept+slope comparison.
t0 <- Sys.time()
model_flat <- glmer(
  is_hit ~ centered_abs_target_angle * trial_category * target_category + (1 | subject),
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
    is_hit ~ centered_abs_target_angle * trial_category * target_category +
      (1 + centered_abs_target_angle * trial_category * target_category | subject),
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
    is_hit ~ centered_abs_target_angle * trial_category * target_category +
      (1 + centered_abs_target_angle + trial_category + target_category | subject),
    data = dat,
    family = binomial(),
    control = GLMER_CONTROL
  )
})
setTimeLimit(elapsed = Inf, transient = FALSE)
model_flat_slope_fit_seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

# === Retired: superseded by model_flat_slope above (see the notebook's retired-models appendix) ===

# CODE_REVIEW.md M10, fixed via lme4's native nested-random-effect shorthand: (1 | subject/trial) builds
# the subject:trial interaction internally, absorbing the identification-within-trial-within-subject nesting.
model_nested <- glmer(
  is_hit ~ centered_abs_target_angle * trial_category * target_category + (1 | subject/trial),
  data = dat,
  family = binomial(),
  control = GLMER_CONTROL
)
