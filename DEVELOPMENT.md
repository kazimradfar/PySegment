# PySegment — development guide

Open-source desktop workstation for PET/CT segmentation, radiomics, image registration and radionuclide dosimetry,
validated module by module against public reference data. Author: Kazim Radfar (Medical Physics, TUMS). MIT licence.
**Research use only**: not a medical device. Users are students and researchers.

## Every session
1. **Start:** read this file and the last 3 entries of `DEVLOG.md`. Once per clone:
   `git config user.name "Kazim Radfar"`, `git config user.email "kazim.radfar7@gmail.com"`,
   `git config core.hooksPath .githooks` (the commit guard keeps commit messages in the author's own words).
2. **Work** on a branch, in small commits.
3. **Before every commit or pull request:** `python tools/check.py` (`--fast` while iterating). It runs the tests and
   the rule checks below; only "OK" counts as done.
4. **End:** add a `DEVLOG.md` entry (date, what changed, files, test result, open problems), push the branch and give
   the author a prefilled pull-request link
   (`https://github.com/kazimradfar/PySegment/compare/main...BRANCH?quick_pull=1&title=...&body=...`).
   The author opens, reviews and merges pull requests himself.

## Rules for every change
- Every commit is authored and committed by **Kazim Radfar <kazim.radfar7@gmail.com>**; no tool-added trailer lines,
  no tool footers in pull requests. Releases come only from the build.
- **No patient data** in the repository, tests, screenshots or logs: synthetic or public reference data only.
- **Tests are the contract:** never delete or weaken a test to make it pass. Every change adds or updates tests.
- **Builds and releases are started only by the author** (GitHub Actions > Run workflow). Never trigger one yourself.
- Keep the existing layout, names and style; propose larger changes in the pull request instead of making them.
- Interface text in plain language; keep the user manual and README in step with the program.
- **Validation is the product.** Any change to a module that produces a number (radiomics, SUV, registration,
  quantification, dosimetry, agreement metrics) must be re-checked with its script in `tools/validate_*.py`; update
  `validation/<step>/` and the README table only from those results. A found error gets a regression test.
- **Standards stay explicit:** keep both radiomics options (PyRadiomics default and IBSI-compliant) and say where a
  library departs from a standard.
- **No silent failures:** bad registrations, leaking regions and non-decay-corrected PET are reported or refused.
- **Version** lives in `rsw/__init__.py` (`APP_VERSION`) and `CITATION.cff`: change both together (the check compares
  them). Zenodo archives every published release, so publish only real versions, never test builds.

## Layout
```
rsw/              computing modules (no user interface): io, dicomtools, seg, roi, radiomics, registration,
                  registration_elastix, suv, measure, metrics, dosimetry, calibration, project, session, ...
rsw/gui/          Qt windows (PySide6 + pyqtgraph); rsw/__main__.py starts the program and the self-test
tests/            automated tests, synthetic data only
tools/            validation scripts (public data sets, see README "Reproducing the validation")
validation/       validation plan, results and per-step READMEs
docs/manual/      user manual (PDF); rsw/README.md and rsw/README_FA.md: short references (keep both in step)
installer/, rsw.spec   Windows installer (Inno Setup) and PyInstaller specification
```

## Running
- Python 3.13. `pip install -r requirements-desktop.txt`, then
  `pip install --no-deps "pyradiomics @ git+https://github.com/AIM-Harvard/pyradiomics.git"` (the PyPI build is broken).
- Start: `python -m rsw`. Self-test: `python -m rsw --self-test result.json`.
- Tests: `python tools/check.py` (all) or `python tools/check.py --fast`.
- Build (author only): GitHub Actions `build.yml` builds, drives the window, self-tests, installs and uninstalls.
