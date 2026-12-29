#' === SAME-EXEMPLAR-DIFFERENT-LOCATION EFFECT ON LWS PROBABILITY (Q5) ===
#'
#' Sourced via rpy2 (analysis/helpers/r_bridge.py::source_r), not run via Rscript - no CSV I/O here. The
#' caller builds `dat` (subject, trial, trial_category, same_exemplar_as_last_hit, is_lws), restricted to
#' `num_targets_found_before > 0`. Returns to identified targets are already dropped by ssm.py, so a
#' `same_exemplar_as_last_hit` match is always at a different array position. Passed in via
#' r_bridge.py::to_r_dataframe() before sourcing this file. `trial` is a real column, so lme4's native
#' `(1 | subject/trial)` shorthand needs no `trial_uid` workaround.
#'
#' model_flat_slope adds a by-subject random slope for both fixed-effect terms (full maximal, per the
#' project decision to retire the nested-RE comparison). model_nested is kept below for the record but is
#' no longer the live comparison; see the notebook's retired-models appendix.

library(lme4)

GLMER_CONTROL <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

t0 <- Sys.time()
model_flat <- glmer(
  is_lws ~ same_exemplar_as_last_hit + trial_category + (1 | subject),
  data = dat, family = binomial(), control = GLMER_CONTROL
)
model_flat_fit_seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

t0 <- Sys.time()
model_flat_slope <- glmer(
  is_lws ~ same_exemplar_as_last_hit + trial_category +
    (1 + same_exemplar_as_last_hit + trial_category | subject),
  data = dat, family = binomial(), control = GLMER_CONTROL
)
model_flat_slope_fit_seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

# === Retired: superseded by model_flat_slope above (see the notebook's retired-models appendix) ===

model_nested <- glmer(
  is_lws ~ same_exemplar_as_last_hit + trial_category + (1 | subject/trial),
  data = dat, family = binomial(), control = GLMER_CONTROL
)
