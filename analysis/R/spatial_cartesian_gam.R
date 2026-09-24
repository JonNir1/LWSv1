
#' === LWS PROBABILITY OVER SCREEN POSITION (CARTESIAN) ===
#'
#' Does LWS probability vary with where on the screen the target sits, and does that pattern differ by
#' trial type? Sourced via rpy2 (analysis/helpers/r_bridge.py::source_r), not run via Rscript - no CSV I/O
#' here. The caller builds `dat` (subject, trial, trial_category, trial_uid, x, y, is_lws) in R via
#' r_bridge.py::to_r_dataframe() before sourcing this file, and reads `simple_model_flat`/
#' `simple_model_flat_slope`/`interaction_model` back out afterward via r_bridge.py::get_r_object().
#' See analysis/R/spatial_polar_gam.R for the eccentricity/polar-coordinates counterpart.
#'
#' simple_model_flat_slope adds a per-subject smooth SURFACE over (x, y) - the 2-D analogue of a by-subject
#' random slope, matching te(x, y) above. `bs="fs"` is implemented as a single wrapped basis (set here via
#' `xt=list(bs="tp")`) replicated per subject, not a tensor product, so this is `s(x, y, subject, bs="fs")`
#' rather than a `te(...)`-based factor-smooth - "fs"'s wrapped `"tp"` basis already handles 2 continuous
#' covariates natively, giving an equivalent by-subject surface without te()'s marginal-basis machinery.
#' simple_model_nested is kept below for the record but is no longer the live comparison; see the
#' notebook's retired-models appendix.


library(mgcv)

K <- 8  # per *marginal* basis in te(), so the tensor holds ~K^2 basis functions
K_SLOPE <- 6  # basis size of the per-subject (x, y) surface: 28 subjects x K_SLOPE coefficients each, kept small so the non-discretized fit stays tractable

# simple_model_flat: s(subject, bs="re") only - the live baseline for the intercept-only vs.
# intercept+slope comparison. nthreads=1: discrete=TRUE's OpenMP threading segfaults this
# embedded-R-via-rpy2 session when fitting more than one model per session - see r_bridge.py.
t0 <- Sys.time()
simple_model_flat <- bam(
  is_lws ~ trial_category + te(x, y, k = K, bs = "tp") + s(subject, bs = "re"),
  data = dat,
  family = binomial(),
  method = "fREML",
  discrete = TRUE, nthreads = 1
)
simple_model_flat_fit_seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

# simple_model_flat_slope: adds a per-subject (x, y) smooth surface (see module docstring for why this is
# s(x, y, subject, bs="fs") rather than a te()-based factor smooth).
t0 <- Sys.time()
simple_model_flat_slope <- bam(
  is_lws ~ trial_category + te(x, y, k = K, bs = "tp") + s(subject, bs = "re") +
    s(x, y, subject, k = K_SLOPE, bs = "fs", xt = list(bs = "tp")),
  data = dat,
  family = binomial(),
  method = "fREML",
  discrete = FALSE  # mgcv: "fs smooth not suitable for discretisation with more than one metric predictor"
)
simple_model_flat_slope_fit_seconds <- as.numeric(difftime(Sys.time(), t0, units = "secs"))

# === Retired: superseded by simple_model_flat_slope above (see the notebook's retired-models appendix) ===

# CODE_REVIEW.md M10, fixed: s(trial_uid, bs="re") absorbs the visit-within-trial-within-subject nesting
# alongside the subject-level random intercept, so the smooth's p-value is no longer anti-conservative.
simple_model_nested <- bam(
  is_lws ~ trial_category + te(x, y, k = K, bs = "tp") + s(subject, bs = "re") + s(trial_uid, bs = "re"),
  data = dat,
  family = binomial(),
  method = "fREML",
  discrete = TRUE, nthreads = 1
)

# Does the spatial pattern differ by trial type? Kept from the original M10/M11 fix session as-is (nested
# only - see CODE_REVIEW.md and this session's M10-audit report for why it doesn't get its own flat/nested
# pair: it's a secondary decomposition of the same te(x,y) main effect simple_model already tests, and a
# separate pair would very likely just re-demonstrate the same M10 effect a third time).
#
# CODE_REVIEW.md M11, fixed - but not the way first proposed: anova() needs likelihoods comparable across
# the two models' differing smooth structure, which fREML fits are not, and the textbook fix (refit under
# method="ML") isn't reachable here (discrete=TRUE only supports fREML/NCV; the non-discretized ML refit
# did not finish in 5+ hours of CPU time). Instead: mgcv's `by`-factor smooth already gives a valid
# within-fit test of "does trial type change the spatial pattern" - each level of te(x, y, by=trial_category)
# is fit and tested (edf, p-value) inside this model's own fREML fit, no second model or refit needed.
interaction_model <- bam(
  is_lws ~ trial_category +
    te(x, y, k = K, bs = "tp") +
    te(x, y, k = K, bs = "tp", by = trial_category) +
    s(subject, bs = "re") +
    s(trial_uid, bs = "re"),
  data = dat,
  family = binomial(),
  method = "fREML",
  discrete = TRUE, nthreads = 1
)
