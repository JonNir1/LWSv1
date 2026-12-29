# Mixed models for one eye-tracking quality measure. Sourced via rpy2 by
# analysis/tracking_quality/run_stats.py, which puts `dat` (subject, block, trial_in_block, ecc, y) in R's global env.
# Assigns `variance` (share of variance per level) and `trends` (linear change per trial and per block).
library(lme4)

dat$block_id <- interaction(dat$subject, dat$block, drop = TRUE)
dat$trial_c <- dat$trial_in_block - mean(dat$trial_in_block)
dat$block_c <- dat$block - mean(dat$block)
dat$ecc_c <- dat$ecc - mean(dat$ecc)

# variance components: subject, block within subject, and what is left (trial within block)
null_model <- lmer(y ~ 1 + (1 | subject) + (1 | block_id), data = dat)
vc <- as.data.frame(VarCorr(null_model))
variance <- data.frame(level = vc$grp, sd = vc$sdcor, share = vc$vcov / sum(vc$vcov))

control <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 1e5))
trend_model <- lmer(y ~ trial_c + block_c + ecc_c + (1 + trial_c + block_c | subject) + (1 | block_id),
                    data = dat, control = control)
coefs <- summary(trend_model)$coefficients
trends <- data.frame(
  term = rownames(coefs), estimate = coefs[, "Estimate"], se = coefs[, "Std. Error"],
  singular = isSingular(trend_model)
)
