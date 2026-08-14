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

> Note: There's a different type of _miss_ - targets that were never fixated (and obviously, weren't identified) -
> but those are not the focus of this project.

This classification lets us analyze the subset of events (fixations/visits) that are located **on a target**, and 
compare behaviors (and in the future, neural responses) that lead up to conscious identification, LWS misses, and
target-returns. To do so, we can look at the event features themselves (e.g., fixation duration, number of fixations in
a visit), or we can look at the gaze dynamics leading up to the event (e.g., saccade amplitude, scanpath entropy, 
exploration/exploitation search strategy, etc.).<br>
**This** is the focus of your project.

### 5. Additional Reading
Here's a short (and not exhaustive) list of relevant literature to get you started.<br>
I don't expect you to read all of these papers, but you should skim through their abstracts just to get a "feel" of
what the research on the topic looks like. This is just a stepping stone to help you find your own literature.
- [Nodine & Kundle, 1987](https://doi.org/10.1148/radiographics.7.6.3423330) - a seminal paper on visual search miss errors in radiology.
- [Godwin et al., 2015](https://doi.org/10.3758/s13423-014-0686-2) - measures LWS probability for different target prevalences, and shows that LWS
  is not just a low-prevalence effect.
- [Watson et al., 2010](https://doi.org/10.3758/PBR.17.4.543) - search strategies (exploration vs. exploitation) and eye movements in visual search.
- [Cain et al., 2013](https://doi.org/10.1080/13506285.2013.843627) and [Adamo et al., 2013](https://doi.org/10.1177/0956797613497970) - two papers on the "Satisfaction of Search" phenomenon,
  which is related to LWS misses.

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
If, after reading and playing with the data, Tier 1/2 turn out to not show anything, that's a valid outcome
to write up - this is **not a failure**! A null result here (no measurable gaze difference between misses, hits, and
returns) is itself informative about where the LWS effect actually originates (e.g., pointing more toward
recognition/decision-level factors than pre-attentive scanning or scan-path dynamics). Don't panic and start
ad-hoc fishing across every feature if the first analysis is null; we'll go back to the literature/sketchpad and pick
the next feature deliberately.

---

## Existing Data
The raw data has already been pre-processed, so you don't need to touch the eye-movement detection pipeline or the
fixation-to-visit merging logic. If you find yourself missing some data, let me know - I might have already extracted
it, or otherwise I'll explain how you can derive it yourself.

### Generating the Data
You will get five tables (`pandas.DataFrame`s) generated using a Python script (`build_snapshot.py`). Each table is
stored in its own `.pkl` file, under the `data_snapshot/` directory. To load the tables, simply use the Python script
`student_loader.py` (call it be running `loat_snapshot(path/to/data_snapshot`)), which reads the files and loads the
data into memory.<br>
The `PROVENANCE.md` file lists the parameters used to generate those tables, so we can re-derive them whenever we need.
It also includes very basic summary of the data tables, so you can verify the loaded tables match the expected size/shape.<br>
Each table holds information about a different aspect of the experiment (see details below). However, all of them are
concatenated across subjects and trials (`subject` and `trial` accessor, respectively). This makes it simple to get
cross-table information for a specific $(\text{subject}_{i}, \text{trial}_{j})$ pair (using `pd.merge` or `pd.join`).
Other selectors are listed below for each table.

> Note: because these tables are a _frozen_ snapshot of the data, any changes to the pre-processing pipeline will not
> affect these files. This means important changes made upstream need to be followed by re-deriving the tables using
> a fresh `build_snapshot.py` call.




<br><br>
All of the tables are concatenated across subjects and trials (`subject` and `trial` accessor, respectively). I also
filtered out data from subjects' non-dominant eye (we record both eye, but only process data from a subject's "better"
eye). Let me know if you want these data as well.
Join keys are noted per table — nothing needs a custom merge function, plain `pd.merge` on the listed columns is
enough.

### metadata.pkl (frozen snapshot)
One row per `(subject, trial)`.<br>
Table columns:
- `subject`, `trial`: as above
- `block`: int; trials are divided to blocks of 10, each block shares the `trial_category`
- `trial_category`: str; `COLOR` / `BW` / `NOISE`
- `duration`: float; ms
- `num_targets`, `num_distractors`, `num_actions`: int
- `bad_actions`: bool; whether the subject performed a "bad" action during the trial (indicates a possible technical error)
- `gaze_coverage`: float; % valid samples for the dominant eye
- `px2deg`: float; this subject's pixel-to-DVA conversion factor
- `sex`, `hand`, `dominant_eye`: subject-level fields, repeated per trial
- `is_valid_trial`: bool; the trial-inclusion verdict (gaze coverage, fixation rate, no disqualifying actions).

### icons.pkl
One row per `(subject, trial, icon)` listing all 180 grid positions, not just the trial's targets.<br>
Table columns:
- `subject`, `trial`: as elsewhere
- `icon`: str; stable identifier (`"icon37"`, etc.) — a flat row-major index into the 10x18 grid.
- `x`, `y`: float; pixel location of the icon's center
- `angle`: float; the image's jitter angle, in degrees
- `category`: str; one of the six icon categories (§2 of the Background)
- `sub_path`: str; path to the icon image file, relative to the images directory — probably not useful to you
- `is_target`: bool; whether this icon is one of the trial's targets

### eye_movements.pkl
One row per `(subject, trial, eye, event)` listing the detected eye-movement events in chronological order. Note that
we recorded both subjects' eyes, but here I filtered out data from the non-dominant eyes (let me know if you want it).<br>
Table columns:
- `subject`, `trial`: as above
- `eye`: str; `left` or `right` - each subject should have only one eye (their dominant one)
- `event`: int; running index of the event among **all** events (fixations + saccades + blinks interleaved) from
  this eye during the trial. Consecutive events are (almost always) adjacent `event` ids — e.g. the saccade landing
  on a fixation is usually at the fixation's `event - 1`
- `event_type`: categorical; `FIXATION` / `SACCADE` / `BLINK` — filter to what you nee.
- `start_time`, `end_time`: float; ms, time from experiment onset
- `duration`: float; ms, time from trial onset
- `to_trial_end`: float; ms, time remaining until the end of the trial
- `x`, `y`: float; the position the eye was holding — **fixations only**, NaN otherwise
- `std_x`, `std_y`, `dispersion`, `ellipse_area`: float; spatial spread of the event — present for every row,
  interpretable mainly for fixations (for a saccade these describe the movement, not stability)
- `start_x`, `start_y`, `end_x`, `end_y`: float; pixel coordinates of the event's start/end — present for every
  row, only meaningful for saccades (a saccade's actual geometry; use these for "where did this saccade land")
- `distance`, `amplitude`: float; straight-line start-to-end displacement of the event, in px and DVA respectively.
  Near-zero for fixations; this is the saccade's amplitude for saccade rows.
- `azimuth`: float; direction of that displacement, in degrees
- `cumulative_distance`, `cumulative_amplitude`: float; total path length traveled during the event (px / DVA) —
  differs from `distance`/`amplitude` only if the path curves
- `peak_velocity`, `median_velocity`, `min_velocity`: float; DVA/s
- `is_outlier`, `outlier_reasons`: bool / list[str]
- `num_fixs_to_strip`: int/float; fixations from this event until the next visit to the target-exemplar strip —
  **fixations only**, NaN otherwise, `inf` if the strip is never revisited again in the trial

### identifications.pkl (frozen snapshot)
One row per `(subject, trial, target)` — a real identification (a _hit_), or a synthetic row for a target never
identified (a _miss_).<br>
Table columns:
- `subject`, `trial`, `target`: as above
- `target`: the same `icon{i}` identifier from the `icons.icon` column
- `identification_category`: str; `hit`, `repeated_hit`, `miss` or `false_alarm` (confusing a distractor as a target)
- `time`: float; ms, time of identification from trial onset (`inf` for misses)
- `to_trial_end`: float; ms, time remaining from identification to trial offset (`inf` for misses)
- `distance_px`, `distance_dva`: float; distance between the target and the fixation at the moment of identification (`inf` for misses)

### visits.pkl (frozen snapshot)
One row per `(subject, trial, target, visit)`.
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
- `is_lws`, `is_target_return`, `is_identification`: bool; this is §4's classification, computed for you. All three are
  mutually exclusive, and a visit can be none of the three (e.g. `is_lws`'s extra criteria — not too close to trial end,
  not right after glancing at the exemplar strip — excluded it).

**Some notes:**
1. You are given data from all trials. use `metadata.is_valid` to determine if a trial is valid or not. For some
    analyses you may want to include invalid trials too (for example, when identifying exploration/exploitation
    thresholds per-subject, it helps to have as much data as possible).
2. Fixations are not classified as `identification`/`lws`/`target-return`, because there are two ways to apply this
    classification: either we assign the same class a visit has to all its underlying classifications; or we apply the
    same classification process we use for visits, to the individual fixation level. These two classification methods
    _could disagree_, so we need to justify which one we use if we want to run any analysis on the fixation granularity.
