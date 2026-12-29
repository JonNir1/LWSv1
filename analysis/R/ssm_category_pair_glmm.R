#' === HIT-CATEGORY x MISS-CATEGORY EFFECT ON LWS PROBABILITY (Q6) ===
#'
#' Sourced via rpy2 (analysis/helpers/r_bridge.py::source_r), not run via Rscript - no CSV I/O here. The
#' caller builds `dat` (subject, trial, hit_category, miss_category, is_lws), restricted to
#' `num_targets_found_before == 1` AND `sufficient_n` cells only (see ssm.py::build_category_pair_table -
#' N >= 10 visits per (hit_category, miss_category) cell), via r_bridge.py::to_r_dataframe() before sourcing
#' this file. Main effects only - no hit_category:miss_category interaction (36 cells is not supportable
#' at this sample size, see the plan doc).
#'
#' model_flat_slope adds a by-subject random slope for both fixed-effect terms (full maximal, per the
#' project decision to retire the nested-RE comparison). model_nested is kept below for the record but is
#' no longer the live comparison; see the notebook's retired-models appendix.

library(lme4)

GLMER_CONTROL <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

t0 <- Sys.time()
model_flat <- glmer(
  is_lws ~ hit_category + miss_category + (1 | subject),
  data = dat, family = binomial(), control = GLMER_CONTROL
)
model_flat_fit_seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

t0 <- Sys.time()
model_flat_slope <- glmer(
  is_lws ~ hit_category + miss_category + (1 + hit_category + miss_category | subject),
  data = dat, family = binomial(), control = GLMER_CONTROL
)
model_flat_slope_fit_seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

# === Retired: superseded by model_flat_slope above (see the notebook's retired-models appendix) ===

model_nested <- glmer(
  is_lws ~ hit_category + miss_category + (1 | subject/trial),
  data = dat, family = binomial(), control = GLMER_CONTROL
)
