# Time course within a trial for one quality measure. Sourced via rpy2 by analysis/tracking_quality/run_stats.py,
# which puts `dat` (subject, t = bin midpoint in s, y) in R's global env.
# Assigns `curve` (population smooth with standard errors) and `slope` (linear change per second).
library(mgcv)
library(lme4)

# nthreads = 1: see analysis/helpers/r_bridge.py
model <- bam(y ~ s(t, k = 10) + s(t, subject, bs = "fs", k = 5, m = 1), data = dat, discrete = TRUE, nthreads = 1)
grid <- data.frame(t = seq(min(dat$t), max(dat$t), by = 0.5), subject = factor(levels(dat$subject)[1],
                                                                             levels = levels(dat$subject)))
smooth_terms <- "s(t,subject)"
pred <- predict(model, newdata = grid, exclude = smooth_terms, se.fit = TRUE)
curve <- data.frame(t = grid$t, fit = as.numeric(pred$fit), se = as.numeric(pred$se.fit))

linear <- lmer(y ~ t + (1 + t | subject), data = dat)
coefs <- summary(linear)$coefficients
slope <- data.frame(estimate = coefs["t", "Estimate"], se = coefs["t", "Std. Error"], singular = isSingular(linear))
