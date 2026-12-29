
#' === PARAMETRIC (LOG-LINEAR) ROBUSTNESS CHECK FOR THE ECCENTRICITY GAM ===
#'
#' spatial_polar_gam.R's eccentricity model found s(r) non-linear (edf ~= 2.9). This script fits a genuine
#' parametric restriction of that smooth - ln(r) instead of s(r), sin(theta)/cos(theta) (a single-harmonic
#' Fourier term) instead of s(theta) - as a robustness check: does a principled, monotonic parametric shape
#' corroborate the GAM's finding, or was the GAM's significance an artefact of its flexibility?
#'
#' Sourced via rpy2 (analysis/helpers/r_bridge.py::source_r), not run via Rscript - no CSV I/O here (fit
#' via plain lme4::glmer(), matching this directory's *_gam.R architecture but with no spline terms, so no
#' `discrete=TRUE`/`nthreads` concern here - lme4 has no such threading issue). The caller builds `dat`
#' (subject, trial, trial_category, trial_uid, x, y, is_lws) in R via r_bridge.py::to_r_dataframe() before
#' sourcing this file, and reads `model_flat`/`model_nested` back out afterward via
#' r_bridge.py::get_r_object().
#'
#' model_flat_slope adds a by-subject random slope for every fixed-effect term (full maximal, per the
#' project decision to retire the nested-RE comparison in favor of intercept-only vs. intercept+slope) -
#' (1 + trial_category + log_r + sin_theta + cos_theta | subject). The nested models below are kept for
#' the record but are no longer the live comparison; see the notebook's retired-models appendix.


library(lme4)

CENTER_X <- 960
CENTER_Y <- 540

dat$r <- sqrt((dat$x - CENTER_X)^2 + (dat$y - CENTER_Y)^2)
theta_rad <- atan2(-(dat$y - CENTER_Y), dat$x - CENTER_X)
dat$log_r <- log(dat$r)
dat$sin_theta <- sin(theta_rad)
dat$cos_theta <- cos(theta_rad)

GLMER_CONTROL <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

# model_flat: (1|subject) only - the live baseline for the intercept-only vs. intercept+slope comparison.
t0 <- Sys.time()
model_flat <- glmer(
  is_lws ~ trial_category + log_r + sin_theta + cos_theta + (1 | subject),
  data = dat,
  family = binomial(),
  control = GLMER_CONTROL
)
model_flat_fit_seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

# model_flat_slope: full-maximal by-subject random slopes, matching every fixed-effect term above.
t0 <- Sys.time()
model_flat_slope <- glmer(
  is_lws ~ trial_category + log_r + sin_theta + cos_theta +
    (1 + trial_category + log_r + sin_theta + cos_theta | subject),
  data = dat,
  family = binomial(),
  control = GLMER_CONTROL
)
model_flat_slope_fit_seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

# === Retired: superseded by flat+slope models above (see the notebook's retired-models appendix) ===

# CODE_REVIEW.md M10, fixed via lme4's native nested-random-effect shorthand: (1 | subject/trial) builds
# the subject:trial interaction internally, absorbing the visit-within-trial-within-subject nesting.
model_nested <- glmer(
  is_lws ~ trial_category + log_r + sin_theta + cos_theta + (1 | subject/trial),
  data = dat,
  family = binomial(),
  control = GLMER_CONTROL
)

# Earlier random-slopes pilot: a by-subject slope for log_r only, layered onto model_nested's structure -
# superseded by the full-maximal model_flat_slope above.
model_nested_slope <- glmer(
  is_lws ~ trial_category + log_r + sin_theta + cos_theta + (1 + log_r | subject) + (1 | subject:trial),
  data = dat,
  family = binomial(),
  control = GLMER_CONTROL
)
