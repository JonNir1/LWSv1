# Clutter as a Predictor of LWS: Analysis Plan

This is a follow-up to [the first plan](research_questions_and_analysis_plan.md). The background, the task, the visit
classes and the data tables are described there and are not repeated here.

## Research Question

Is a target more likely to be missed, the first time you look at it, when it is surrounded by more clutter?

We measure **clutter** as the number of icons within a radius $R$ of the target, in two separate versions:

- **All icons:** every other icon within $R$ (including other targets).
- **Same category:** only the icons within $R$ that share the target's `category`.

The target itself is never counted. $R$ is fixed in advance:

| $R$ (DVA) | Role | Why |
|---|---|---|
| 3.5 | primary | about one ring of neighbours (about 9 icons, 1.5 of the same category) |
| 7 | sensitivity | about 34 icons, so it is closer to "global density and position" than to local clutter |
| 1.75 | not used | same-category counts are almost always 0 |

## Trials

Use valid trials only (`metadata.is_valid_trial`), and **exclude grayscale** (`metadata.trial_category == "BW"`).
Grayscale is known to increase LWS probability and to interact with target category. This applies to every step
below, including the artifact controls.

## Computing Clutter

No new preprocessing is needed. You need `icons`, `visits` and `metadata`.

- Compute pixel distances between each target and all other icons of the same `(subject, trial)`.
- Convert to DVA with `metadata.px2deg` (degrees per pixel): `distance_dva = distance_px * px2deg`. This differs
  between subjects, because they sat at different distances from the screen.

Before going further, plot a few targets with their counted neighbours and check the counts by eye.

## Step 1: Artifact Controls (before the main tests)

If clutter differs systematically with something else that affects LWS, a "clutter effect" may not be about clutter.

### 1a. Does clutter differ between target categories?

For each of the four combinations (all / same category, $R$ = 3.5 / 7):

1. For each target, count its neighbours.
2. Average within each subject, per target category (a table of 28 subjects x 6 categories).
3. Compare the six categories with a **Friedman test** (`scipy.stats.friedmanchisquare`). The same subjects
   contribute to all six categories, so Kruskal-Wallis, which assumes independent groups, does not apply.
4. Correct the four p-values with Holm. Report the uncorrected values too, together with an effect size
   (Kendall's $W$). Here we hope for *no* difference, so a correction makes that easier to claim.
5. If you follow up with pairwise tests (15 per combination), correct those with Holm as well.

The grand means across subjects are for the figure only, not for the test.

This test asks whether the clutter **subjects were exposed to** differs between categories. To ask whether the
**stimuli** differ, compare the distinct target positions instead (one row per position, one nominal `px2deg`).
There the groups are independent, and Kruskal-Wallis is appropriate.

### 1b. What does the predictor look like?

Plot histograms of the counts (all / same category, both radii). Note the spread: a predictor that barely varies
cannot explain anything.

### What to do with the results

Same-category counts appear to differ somewhat between categories. So for the same-category measure, subtract from
each count the mean count of that target category (per subject). Do the same for all-icons if 1a shows a difference
there.

## Step 2: Outcome

The unit of analysis is a target in a trial.

1. For each `(subject, trial, target)`, take the **first** visit (smallest `start_time` in `visits`).
2. Code it: `first_visit_is_lws = 1` if `is_lws`, `0` if `is_identification`.
3. Drop targets whose first visit is neither. Do **not** move on to the next visit. Count how many were dropped and
   why, as far as you can tell.

Report the number of targets per subject, how many were missed or identified on the first visit, and how many were
never visited.

## Step 3: Main Analysis

### Primary: logistic regression per subject

For each subject, and separately for each clutter measure:

```python
smf.logit("first_visit_is_lws ~ clutter", data=subject_df).fit()
```

Then test the subjects' slopes against 0 with a Wilcoxon signed-rank test (`scipy.stats.wilcoxon`).

- Use `statsmodels`, not `scikit-learn`, which regularizes by default and would shrink the slopes.
- The intercept is added automatically.
- Include a subject only with a minimum of `k` first-visit misses and `m` first-visit identifications. You choose `k`
  and `m`: look at the counts per subject (not at clutter), fix the values before fitting, justify them, and report
  who is excluded.
- The two primary tests are all-icons and same-category at $R$ = 3.5. Correct them with Holm.
- Report the median slope (and as an odds ratio per extra neighbour), its spread, and the number of subjects with a
  positive slope.

### Secondary: is it similarity that matters?

For each subject, put both counts in one model, where `n_other` counts the neighbours from all *other* categories:

```python
smf.logit("first_visit_is_lws ~ n_same + n_other", data=subject_df).fit()
```

- The `n_same` slope is the effect of one more same-category neighbour, holding the others fixed, and likewise for
  `n_other`.
- Centre both `n_same` and `n_other` within target category (per subject), as in Step 1. Since `n_other` is all icons
  minus `n_same`, it can differ between categories even when the all-icons count does not.
- Test each set of slopes against 0, and compare the two with a paired Wilcoxon signed-rank test. Correct these
  three tests with Holm.
- This model has one more parameter than the primary one, so check that your `k` and `m` are still enough.

### Robustness: missed vs. identified

For each subject, average the clutter of targets missed on the first visit and of targets identified on it. Compare
the two with a paired Wilcoxon signed-rank test. This fits no model, so if it disagrees with the regression, be
suspicious of the regression.

### Sensitivity

Repeat all three analyses at $R$ = 7 and report the results, whatever they are.

### Figure

Mean proportion of first-visit misses per clutter level, averaged across subjects, with 95% CIs. Merge sparse levels.

## Order of Work

1. Compute clutter and verify it by eye.
2. Artifact controls (Step 1). Discuss them with me before looking at the outcome.
3. Build the outcome table (Step 2) and describe it.
4. Primary, secondary, robustness and sensitivity analyses.
5. Write-up.

A null result is a valid result. Don't change $R$ or the definitions until something becomes significant.

## Open Ends (optional)

- **Finding vs. recognizing:** does clutter affect whether a target is visited at all, or how soon?
- **Persistence:** how many LWS visits precede identification? Describe never-identified targets separately.
- Weight neighbours by their distance, or measure visual rather than semantic similarity.
- Scale $R$ with eccentricity (look up *Bouma's law*).
- Which category of neighbour matters for which target category? This has too many parameters to fit per subject, and
  needs a pooled mixed model. Talk to me first.
