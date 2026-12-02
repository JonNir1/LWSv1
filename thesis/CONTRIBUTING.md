# Working with this repository (BSc thesis track)

This file is for the thesis student and for any AI agent working on her behalf. Read it fully before your first commit.

## TL;DR

1. Work in **your own fork** of `JonNir1/LWSv1` (not `huji-hcnl/LWSv1`), never directly in the maintainer's repo.
2. Start every piece of work from `upstream/bsc-thesis`, on its own topic branch (one topic per branch).
3. Open pull requests against **`JonNir1/LWSv1`, base branch `bsc-thesis`**. Never target `main` or `dev`.
4. Stay inside your area (see "What you may change"). Everything else is read-only unless agreed beforehand.
5. Never commit data and never commit notebook outputs.
6. The maintainer reviews and merges. You never merge into the maintainer's repo yourself.

## Branches

| Branch | Whose | What you do with it |
| --- | --- | --- |
| `main` | maintainer | Never touch. |
| `dev` | maintainer | The lab's integration branch. Never target it; the maintainer promotes reviewed work from `bsc-thesis` to `dev` selectively. |
| `bsc-thesis` | shared | Your base and your PR target. Kept up to date with `dev` by the maintainer. |
| your topic branches | you | All your work. Live in your fork (`origin`), one per topic. |

Remotes in your clone: `origin` = your fork, `upstream` = `JonNir1/LWSv1`.

## One-time setup

```bash
gh repo fork JonNir1/LWSv1 --clone      # or fork in the web UI, then git clone your fork
cd LWSv1
git remote -v                           # origin = your fork, upstream = JonNir1/LWSv1
git remote add upstream https://github.com/JonNir1/LWSv1.git   # only if upstream is missing
gh repo set-default JonNir1/LWSv1       # so gh never opens PRs against the wrong repo
pip install nbstripout && nbstripout --install   # strips notebook outputs on commit (see "Notebooks")
```

`JonNir1/LWSv1` is itself a fork of `huji-hcnl/LWSv1`. Check the base repository on every PR (see below).

## Day-to-day workflow

```bash
git fetch upstream
git switch -c <short-topic> upstream/bsc-thesis     # new topic branch
# ... work, commit small and often ...
git fetch upstream && git rebase upstream/bsc-thesis   # before opening or updating a PR
git push -u origin <short-topic>                       # after a rebase: git push --force-with-lease origin <short-topic>
gh pr create --repo JonNir1/LWSv1 --base bsc-thesis --head <your-github-username>:<short-topic>
```

- **One topic per branch and per PR.** A reviewer should be able to read it in about 20 to 30 minutes (rough guide:
  under ~400 changed lines, not counting generated files).
- **Small, atomic commits.** One logical change per commit, with a prefix as in `git log` (`feat:`, `fix:`, `docs:`,
  `refactor:`, `test:`).
- **Rebase, do not merge** `upstream/bsc-thesis` into your branch. Force-push (`--force-with-lease`) only your own topic branches.
- If you use the GitHub web UI to open a PR, it defaults to base `main`: change it to `bsc-thesis`, and confirm the
  base repository is `JonNir1/LWSv1`.
- Answer review comments with new commits. After the PR is merged, delete the topic branch and start the next one from a fresh `upstream/bsc-thesis`.

## What you may change

**Your area, and where things go.** The maintainer promotes reviewed work from `bsc-thesis` to `dev` by cherry-picking
your commits, so anything meant for `dev` must already sit at its final location. Choose where each file goes:

| What | Where | Reaches `dev`? |
| --- | --- | --- |
| Analyses (modules, notebooks) that may become part of the lab's code | a **new** directory `analysis/<topic>/` | possibly, after review |
| Tests for those modules | **new** files `tests/test_<module>.py` (never edit existing test files) | together with the module |
| Thesis-only material (writing, drafts, scratch work, anything specific to your thesis) | `thesis/` (outside the maintainer-owned files below) | never |

Keep each topic's promotable files in one PR, so the maintainer can take them as a unit. A PR should not mix promotable
files with thesis-only ones. If you are unsure which category something belongs to, ask.

**Read-only unless agreed beforehand** (importing from them is fine, editing is not): `pipeline/`, `data_models/`,
`config.py`, `constants.py`, `utils/`, `visualizer/`, existing files in `tests/`, existing notebooks and helpers under
`analysis/`, `_publications_/`, `CLAUDE.md`, `CODE_REVIEW.md`, `README.md`, `plans.md`, `.gitignore`, `pyproject.toml`.

**Maintainer-owned inside `thesis/`:** `thesis/scripts/` (data snapshot scripts and loader), `thesis/data_snapshot/PROVENANCE.md`,
and the tiers and scope in `thesis/research_questions_and_analysis_plan.md`. Propose changes to these in the PR description or ask first.

If your work needs a change outside your area (a bug in a helper, a new column in the snapshot), do not make it
yourself: describe it in a draft PR or message the maintainer. The repository has GitHub Issues disabled.

## Data

- You work from the frozen snapshot in `thesis/data_snapshot/` (load it with `thesis/scripts/student_loader.py`).
  `thesis/data_snapshot/PROVENANCE.md` says exactly how it was built.
- **Never commit data**: pickles, CSVs, parquet, raw gaze, images of raw data. `*.pkl` and `*.csv` are gitignored;
  never use `git add -f`.
- The pipeline (`pipeline/`) needs raw data that is not on your machine. Do not try to run or recreate it. If you need
  a new column or table, ask the maintainer, who regenerates the snapshot.
- Say in every analysis which snapshot it ran on (build date and commit from `PROVENANCE.md`).

## Notebooks

- Commit notebooks **without outputs** (the `nbstripout` setup above does this). Outputs embed thousands of lines of
  plotly.js and images, and make review impossible.
- Use `pio.renderers.default = "notebook_connected"` so figures do not embed plotly.js.
- Keep reusable logic out of notebooks: put functions in `.py` modules and import them.

## Code and tests

- Run code with the **repo root as the working directory** (there is no installable package; imports look like
  `from analysis.helpers... import ...`).
- Python style: type hints on function arguments and return values, return early instead of nested `else`, few and short
  inline comments, `plotly` for figures. Column and key names come from `constants.py` (`cnst.X`) where a constant exists.
- Tests are for **shared, reusable module code only**, never for notebooks or one-off analyses. They must be
  self-contained (small synthetic DataFrames or `tmp_path`), and never read real data. They go in new `tests/test_<module>.py`
  files; extend your own test file rather than adding a near-duplicate. Keep new tests few and purposeful (rule of thumb: at
  most ~10 per PR, one-line justification each).
- Run the tests for what you touched (`pytest tests/test_<module>.py`) before opening a PR, and say what you ran.
- Need a new dependency? Do not add it to `pyproject.toml`. List it in the PR description.

## A reviewable analysis PR

Copy this into the PR description and fill it in:

```markdown
## What and why
(The question, in 2-3 lines. Link to the relevant tier/question in the research plan.)

## Method
(Features, tests, and exactly which comparisons are one-sided vs two-sided, and why. Default to two-sided and state the
hypothesis direction before the results. State the family of tests your multiple-comparison correction covers.)

## Data
- Snapshot used (PROVENANCE build date and commit):
- Exclusions and cleaning, with counts at each step (subjects, trials, visits):

## Results
(Effect sizes in real units with confidence intervals, n per group, and the figures. Note near-duplicate features
and anything that depends on a single subject or on one-sided testing.)

## Checklist
- [ ] Rebased on the latest `upstream/bsc-thesis`, no merge commits
- [ ] One topic, small atomic commits
- [ ] Only touched my area (exceptions listed above, with reasons)
- [ ] Promotable files (`analysis/<topic>/`, new `tests/` files) are not mixed with thesis-only files
- [ ] No data files, no notebook outputs
- [ ] Tests for shared code added or updated (synthetic data only); ran: ...
- [ ] New dependencies, if any, listed
```

## Notes for AI agents

You act on behalf of the student. Follow `CLAUDE.md` for architecture, conventions and data notes, **except its "Git
workflow" section**: that section describes the maintainer's personal flow (merging into `dev`, pushing to `origin/dev`)
and does not apply here. This file overrides it. Concretely:

- `origin` is the student's fork and `upstream` is the maintainer's repo. Never push to `upstream`. Push only topic
  branches to `origin`. Never push to, merge into, or reset `main`, `dev` or `bsc-thesis`.
- Do not open, update, merge or close a pull request unless the student asks for it in the current session. Show her the
  diff summary and the PR text first.
- No history-rewriting or discarding commands (`reset --hard`, `clean -f`, `checkout .`, `restore .`, `push --force`),
  except `--force-with-lease` on her own topic branch after a rebase. Run `git status` before anything that could discard work.
- Stage files by name. Never `git add -A`, `git add .`, or `git add -f`. Check `git status` for data files and notebook outputs before every commit.
- Do not run `pipeline/`, `thesis/scripts/build_snapshot.py` or `thesis/scripts/extract_raw_pupil.py` (they need the
  maintainer's raw data), and do not try to recreate the data.
- Do not install packages or edit `pyproject.toml` without telling the student; list new dependencies in the PR.
- Stay inside the student's area. If a task needs an edit elsewhere, stop and tell her to ask the maintainer.
- Report honestly what was run: which tests, which analyses, on which snapshot. Do not claim a result you did not execute.

## Unsure?

Ask before you build. A short message or a draft PR with a question is cheaper than a large PR that goes in the wrong direction.
