# Pre-Visit Gaze Dynamics in LWS: Research Questions & Analysis Plan

First, a quick note: this is a menu, a proposal. Some of these questions you'll narrow down, others you'll
drop, and you'll probably add questions of your own once you start playing with the data. That's expected and it's part
of the process.<br>
This document is here to give you an outline, not a step-by-step solution. It's also here to stop you from re-inventing
the wheel, by re-deriving things that are already implemented.
<br><br>
Read the whole thing once before touching the data. Then come back to relevant sections when you have the data at hand.

---
## Background
(this is adapted from [the on-boarding document](https://docs.google.com/document/d/1nh09q4bknMQpifj-ST4ShfRLbbeQbfCUn4pVqP2WfOU/edit?usp=sharing))

### 1. Research Questions
Our overarching research goal is to examine the extent of _unconscious processing_ - how much information about a
stimulus can the brain process without us being consciously aware of it? (see for example
[Spering & Carrasco, 2015](https://doi.org/10.1016/j.tins.2015.02.002))<br>
In this project, we focus on a specific phenomenon called **Looked but Failed to See** (LBFS), or **Looking without
Seeing** (LWS): instances where people look directly at a target, but fail to respond to it, probably because they did
not consciously perceive it. Our goal is to identify the behavioral and cognitive mechanisms that lead to LWS misses,
by comparing them to instances of conscious identification of the same target.<br>
For more information on LBFS, see [Wolfe et al., 2022](https://doi.org/10.1016/j.tics.2022.06.006) and [Nartker et al.,
2023](https://doi.org/10.1177/20416695231198762).

### 2. The Visual Search Task
A group of $N=27$ subjects performed a visual search task, where they were asked to find two targets in an array of
small images (icons). Each target image was present 0-2 times in the array, and subjects were instructed to find and
mark each target they found (using a keyboard press). Eye movements were recorded as subjects performed the task.<br>
Each array was presented in one of three conditions: grayscale, color, or noise. Icons belonged to one of six
categories, organized in a hierarchical order: animate-human-face / animate-human-body / animate-animal-face /
animate-animal-body / inanimate-handmade / inanimate-natural.
<br><br>
A video example of a trial with overlaid eye movements is [available here](https://youtu.be/AA8_5NtFtEU?si=F2ap5guf7QxlLyBF).

### 3. Eye-Movement Preprocessing
The raw eye-tracking data is a time series of pixel coordinates, representing where the subject was looking on the
screen at each time point (sampled at $600Hz$). This data is hard to analyze, so instead we segment it into discrete
eye-movement events (EMs):
- **Fixations**: periods of time when the gaze is relatively stable, indicating that the subject is looking at a
  specific location.
- **Saccades**: rapid eye movements between fixations, indicating that the subject is shifting their gaze from one
  location to another.
- **Blinks**: periods of time when eye-tracking data is lost, indicating that the eye is closed or the subject is
  looking away from the screen.
- Additional information on eye movements, how to segment them and what features can be extracted from them is
  available in [this tutorial article](https://doi.org/10.3389/fphys.2025.1661026).

Fixations often cluster around the same icon(s) in the array, especially when the subject suspects an icon
is a target. In that case, we merge consecutive fixations on the same target into a single **target-visit** event. This
is useful because it allows us to analyze the subject's behavior at the level of target encounters, rather than
individual fixations.

### 4. Event Classification
Once EMs are detected, we can align them with target locations and subject responses to classify each target encounter
(i.e., a fixation/visit on a target) as one of three classes:
1. **Identification**: the subject fixated on a target and marked it for the first time (a _hit_).
2. **LWS Miss**: the subject fixated on a target but did not mark it (a _miss_).
3. **Target-Return**: the subject returned to a target that was already identified earlier in the trial.

> Note: a different type of _miss_ exists for targets that are never fixated at all, but those are not the focus of
> this project.

This classification lets us analyze the subset of events (fixations/visits) that are located **on a target**, and 
compare behaviors (and in the future, neural responses) that lead up to conscious identification, LWS misses, and
target-returns. To do so, we can look at the event features themselves (e.g., fixation duration, number of fixations in
a visit), or we can look at the gaze dynamics leading up to the event (e.g., saccade amplitude, scanpath entropy, 
exploration/exploitation search strategy, etc.).<br>
This is what your project will focus on.

### 5. Additional Reading
Here's a short (and not exhaustive) list of relevant literature to get you started.<br>
I don't expect you to read all of these papers, but you should skim through their abstracts just to get a "feel" of
what the research on the topic looks like. This is just a stepping stone to help you find your own literature.
- [Nodine & Kundle, 1987](https://doi.org/10.1148/radiographics.7.6.3423330) - a seminal paper on visual search miss
  errors in radiology.
- [Godwin et al., 2015](https://doi.org/10.3758/s13423-014-0686-2) - measures LWS probability for different target
  prevalences, and shows that LWS is not just a low-prevalence effect.
- [Watson et al., 2010](https://doi.org/10.3758/PBR.17.4.543) - search strategies (exploration vs. exploitation) and
  eye movements in visual search.
- [Cain et al., 2013](https://doi.org/10.1080/13506285.2013.843627) and [Adamo et al., 2013](https://doi.org/10.1177/0956797613497970) -
  two papers on the "Satisfaction of Search" phenomenon, which is related to LWS misses.

> Note: most of the existing literature on visual search misses examines target-fixations _given_ a miss
> (in mathematical notation, $P[\text{fixation}|\text{miss}]$). This is a different question than what we are asking
> here, which is to examine the behavioral outcome _given_ a target-fixation ($P[\text{miss}|\text{fixation}]$).
> When reading a paper, pay attention to which of these two questions it is addressing, because they are not equivalent,
> though they are related through [Bayes' theorem](https://en.wikipedia.org/wiki/Bayes%27_theorem).

---

## Your Project
The goal of your project is to identify behavioral signatures that differentiate conscious and unconscious
target-perception. In other words, you will compare eye-movement features between _identification_, _LWS_ and
_target-return_ events (target-fixations/visits).<br>
The project is divided into three tiers of research questions, with increasing complexity and ambition.


### Tier 1: Single Eye-Movement Features
The first tier is to examine whether there are significant differences in single eye-movement features between the
three event classes. This is a relatively straightforward analysis, and will help you get familiar with the data and the
analysis pipeline. You will need to decide which features to examine, and which statistical tests to use. Here are some
features to start with (you can think of more/others based on your literature review):
- Saccade amplitude/direction (for the saccade leading up to the target-fixation/visit)
- Fixation/visit duration
- Number of fixations in a visit
- Pupil-size
- Micro-saccade rate

A follow-up question is whether any of these differences are modulated by target-category (e.g. animate vs. inanimate)
or trial type (grayscale/color/noise).<br>

> Note: because subjects are required to press a key to mark a target, the identification visit as a whole is
> contaminated by motor preparation and execution. Its first fixation likely still predates that motor preparation,
> so it may be usable — but its later fixations, closer to the keypress, are the risky ones. When in doubt, use the
> saccade leading into the visit, or the visit's first fixation, rather than the visit as a whole.<br>
> Comparing LWS misses to target-returns is valid, because neither is confounded by the motor act of marking.


### Tier 2: EM-Dynamics Preceding a Visit
The second tier is to examine whether there are differences in the temporal sequence of eye movements before a target
is fixated (or visited). A possible approach is to look at the search-strategy ("exploration" vs. "exploitation") subjects were using in the
moments leading up to the visit, and see if that strategy predicts how the visit turns out. Alternatively, you can use
scan-path analysis to examine the pre-visit gaze behavior and see if there are systematic differences between visit
classes.<br>

This section is a lot more open-ended than Tier 1. You will genuinely need to make a lot of decisions that could
affect the outcome of the analysis, so they should be well documented and justified by prior literature and/or the data
itself.<br>
Example of (some) decisions you'll need to make:
- How to define the pre-visit window (e.g., last 3 fixations, last 500ms, etc.)
- Which features to extract from the pre-visit window (e.g., fixation duration, saccade amplitude, etc.)
- How to discriminate between "exploration" and "exploitation" scanning strategies (e.g., threshold on saccade
amplitude, hidden Markov model, etc.)
- Which scan-path model to use
- Should comparison be done within-subject or across-subjects, and how to handle repeated measures


### Tier 3: A Predictive ML Model (stretch goal)
Build, fit and benchmark a classifier able to predict visit classification (or just _is-lws_). Ideally, the classifier 
works online (as samples accumulate), which means it can be applied during data collection rather than post-hoc, though
this is not a mandatory requirement.<br>
**This is a stretch goal.** It's more than okay if you don't get to work on this.


### Suggested Phasing for ~270 Hours
Rough, not a contract — adjust as you learn how fast things actually go.

| Tier   | Phase                 | Hours (approx.) | What                                                                                                                                                                                                                                                                                                                                                                  |
|--------|-----------------------|-----------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Pre    | Orientation           | 25-30           | Finish reading the literature packet; load the pickled dataframes and just look at them (value counts, distributions, etc.) before writing any analysis code.                                                                                                                                                                                                         |
| Tier 1 | feature pipeline (Q1) | 30-40           | Decide up front which features are safe to compare (and among which classes). Build the visit-level/within-visit feature extraction across the three classes.                                                                                                                                                                                                         |
| Tier 1 | analysis              | 20-25           | Decide on the statistical models and tests and run them.                                                                                                                                                                                                                                                                                                              |
| Tier 1 | write-up              | 10-15           | Rough-form write-up of your results — it clarifies what's actually working and lets us gate decisions for the next phase.                                                                                                                                                                                                                                             |
| Tier 2 | Literature deep-dive  | 20-30           | Pre-visit scanpath analysis and/or foraging exploration-exploitation literature, specifically for visual search (not general reinforcement-learning foraging) if possible.                                                                                                                                                                                            |
| Tier 2 | feature pipeline      | 40-50           | Build the pre-visit window extraction + feature set. If you go with the exploration/exploitation framing, build + sanity-check the state segmentation against raw scanpaths visually before trusting the numbers. This is the part most worth getting right slowly — it's the most open-ended piece and everything downstream of it depends on the choices made here. |
| Tier 2 | analysis              | 20-25           | Decide on the statistical models and tests and run them.                                                                                                                                                                                                                                                                                                              |
| Tier 2 | write-up (Q2)         | 20-25           | Rough-form write-up of your results                                                                                                                                                                                                                                                                                                                                   |
| Post   | Writing               | 15-20           | Don't leave this all to the end — draft methods sections as you go, while the decisions are fresh.                                                                                                                                                                                                                                                                    |
| Post   | Buffer                | 10              |                                                                                                                                                                                                                                                                                                                                                                       |
| Post   | follow-up tasks       | remainder       | Whatever's left to do                                                                                                                                                                                                                                                                                                                                                 |
| Tier 3 | ML prediction model   | remainder       | stretch goal                                                                                                                                                                                                                                                                                                                                                          |


### A Note on Scope
If, after reading and playing with the data, Tier 1 turns out to not show anything, that's a valid outcome
to write up - this is **not a failure**! A null result here (no measurable gaze difference between misses, hits, and
returns) is itself informative about where the LWS effect actually originates (e.g., pointing more toward
recognition/decision-level factors than pre-attentive scanning or scan-path dynamics). Don't panic and start
ad-hoc fishing across every feature if the first analysis is null; go back to the literature and pick the next
feature deliberately.

---

## Existing Data
The raw data has already been pre-processed, so you don't need to touch the eye-movement detection pipeline or the
fixation-to-visit merging logic. If you find yourself needing to re-run the pipeline or touch the raw gaze data -
stop and ask first. That almost certainly means you're solving a problem that's already solved upstream, and I can
provide the data you need without you having to re-run the pipeline.<br>

You'll get five pickled `pandas.DataFrame`s, listed below, in a `data_snapshot/` folder alongside a
`student_loader.py` (read them with `load_snapshot("path/to/data_snapshot")`, no other dependency needed) and a
`PROVENANCE.md` recording exactly how the snapshot was built. `icons` and `eye_movements` are the lab's standard
pipeline output (stage 1), already concatenated across subjects/trials and pre-filtered to the dominant eye and
non-outlier events (the lab's own default view — you don't need to filter either of these yourself).
`identifications`, `visits`, and `metadata` are **not** part of that standard output — they're computed fresh from
`icons`/`eye_movements` in under a minute, using researcher-chosen thresholds (mainly how close a fixation must be
to a target to count as "on it," how big a time gap is allowed before two on-target fixations count as separate
visits, and what counts as a usable trial). Rather than have you regenerate them yourself, I'll hand you a
**one-time frozen snapshot** of all three, built with fixed threshold values (`thesis/scripts/build_snapshot.py`,
committed alongside this doc) so your numbers stay reproducible across your whole thesis.

> Note to future-me / whoever reads this later: this is a deliberate simplicity-over-correctness call, not an
> oversight. The downside is that her `identifications.pkl`/`visits.pkl`/`metadata.pkl` won't automatically pick up
> any future pipeline bugfix (see `CODE_REVIEW.md`, which is actively tracking open issues) or threshold change —
> they're a snapshot, not a live view. If something upstream changes in a way that matters for her results, I'll
> re-run `build_snapshot.py` and hand her a fresh folder; she shouldn't need to do this herself, and doesn't need
> to know how.

Join keys are noted per table — nothing needs a custom merge function, plain `pd.merge` on the listed columns is
enough.

### icons.pkl
One row per icon per trial — **all 180 grid positions**, not just the targets. Use this instead of filtering to
targets yourself: it also gives you distractor icon locations/categories, which you may want for features like
"how many icons did the subject scan."
- `subject`, `trial`: as elsewhere
- `icon`: str; stable identifier (`"icon37"`, etc.) — a flat row-major index into the 10x18 grid. This is the same
  identifier used as `target` everywhere else (`icons.loc[icons.is_target]`, renamed).
- `x`, `y`: float; pixel location of the icon's center
- `angle`: float; the image's jitter angle, in degrees
- `category`: str; one of the six icon categories (§2 of the Background)
- `sub_path`: str; path to the icon image file, relative to the images directory — probably not useful to you
- `is_target`: bool; whether this icon is one of the trial's targets

### eye_movements.pkl
One row per detected eye-movement event (fixation, saccade, or blink), per `(subject, trial, eye)`, in
chronological order. This is what makes Tier 1's "saccade leading up to a visit" and Tier 2's pre-visit window
analyses possible without you re-deriving saccade geometry from raw gaze coordinates yourself.
- `subject`, `trial`: as above
- `eye`: str; `left` or `right`
- `event`: int; running index of the event among **all** events (fixations + saccades + blinks interleaved) from
  this eye during the trial. Consecutive events are (almost always) adjacent `event` ids — e.g. the saccade landing
  on a fixation is usually at `event - 1`.
- `event_type`: categorical; `FIXATION` / `SACCADE` / `BLINK` — filter to what you need. **Anything that counts
  fixations must filter on this first**: the table is roughly 2x the row count fixation-only tables used to be.
- `start_time`, `end_time`, `duration`, `to_trial_end`: float; ms, relative to trial onset (`to_trial_end` is time
  remaining, not elapsed)
- `x`, `y`: float; the position the eye was holding — **fixations only**, NaN otherwise. A saccade's mean position
  is a point crossed at speed, not held, so it isn't written here.
- `start_x`, `start_y`, `end_x`, `end_y`: float; pixel coordinates of the event's start/end — present for every
  row, only meaningful for saccades (a saccade's actual geometry; use these for "where did this saccade land")
- `std_x`, `std_y`, `dispersion`, `ellipse_area`: float; spatial spread of the event — present for every row,
  interpretable mainly for fixations (for a saccade these describe the movement, not stability)
- `distance`, `amplitude`: float; straight-line start-to-end displacement of the event, in px and DVA respectively.
  Near-zero for fixations; this is the saccade's amplitude for saccade rows.
- `azimuth`: float; direction of that displacement, in degrees
- `cumulative_distance`, `cumulative_amplitude`: float; total path length traveled during the event (px / DVA) —
  differs from `distance`/`amplitude` only if the path curves
- `peak_velocity`, `median_velocity`, `min_velocity`: float; deg/s
- `is_outlier`, `outlier_reasons`: bool / list[str]
- `num_fixs_to_strip`: int/float; fixations from this event until the next visit to the target-exemplar strip —
  **fixations only**, NaN otherwise, `inf` if the strip is never revisited again in the trial

Note there is **no target-distance column here** — target distances aren't computed at this stage (they depend on
the on-target threshold, a stage-2 research decision). They're what `identifications`/`visits` below already used
to compute `distance_dva`/`weighted_distance_dva` for you.

### identifications.pkl (frozen snapshot)
One row per target per trial — a real identification, or a synthetic row for a target never identified.
- `subject`, `trial`, `target`: as above (`target` is the same `icon{i}` identifier as `icons.icon`)
- `identification_category`: str; `hit`, `repeated_hit`, `false_alarm`, or `miss`
- `time`, `to_trial_end`: float; ms — `time` is `inf` for `miss` rows (the target was never identified; this is
  guaranteed, not just the common case, so `inf` reliably means "never")
- `distance_px`, `distance_dva`: float; gaze-to-target distance at the moment of identification (`inf` for misses)

### visits.pkl (frozen snapshot)
One row per target-visit (a run of consecutive on-target fixations from one eye), per `(subject, trial, target)`.
- `subject`, `trial`, `eye`, `target`: as above
- `visit`: int; visit id, unique within `(subject, trial, eye, target)`
- `event`: list[int]; the `eye_movements` event ids of the fixations that make up this visit
- `start_time`, `end_time`, `duration`, `to_trial_end`: float; ms
- `x`, `y`: float; duration-weighted center of the visit, in pixels
- `min_distance_dva`, `max_distance_dva`, `weighted_distance_dva`: float; distance from the visit's fixations to
  its target
- `num_fixs_to_strip`: int/float; as above, evaluated at the visit's last fixation
- `num_fixations`, `num_outlier_fixations`: int; how many fixations make up the visit, and how many of those are
  flagged as outliers
- `is_lws`, `is_target_return`, `is_identification`: bool; this is §4's classification, computed for you.
  `is_identification` is the one label that doesn't exist natively in the pipeline (only `is_lws`/`is_target_return`
  do) — it's derived as "the visit's time span contains its target's identification moment, in a valid trial, on
  target" (i.e. neither `is_lws`-eligible-before nor a target-return-after). All three are mutually exclusive for a
  valid, on-target visit; a visit can be none of the three (e.g. `is_lws`'s extra criteria — not too close to
  trial end, not right after glancing at the exemplar strip — excluded it, or the trial itself isn't valid).

Worth knowing: fixation-level and visit-level versions of this classification can genuinely disagree for a fixation
sitting right at the boundary of a visit — this is a real property of the data (see `CODE_REVIEW.md` M18), not
something you're doing wrong. It doesn't affect this table (everything here is visit-grain), but matters if you
ever pull in fixation-level classification separately.

### metadata.pkl (frozen snapshot)
One row per trial.
- `subject`, `trial`, `block`: as above
- `trial_category`: str; `COLOR` / `BW` / `NOISE`
- `duration`: float; ms
- `num_targets`, `num_distractors`, `num_actions`: int
- `bad_actions`: bool
- `gaze_coverage`: float; % valid samples for the dominant eye
- `px2deg`: float; this subject's pixel-to-degrees-of-visual-angle conversion factor
- `sex`, `hand`, `dominant_eye`: subject-level fields, repeated per trial
- `is_valid_trial`: bool; the trial-inclusion verdict (gaze coverage, fixation rate, no disqualifying actions).
  Only the bottom line is included, not the individual criteria — filter on this before drawing conclusions from
  any trial-level aggregate, the same way `is_lws`/`is_target_return`/`is_identification` above already do
  internally.
