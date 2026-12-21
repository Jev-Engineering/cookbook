# Development

Python 3.10 or newer (the floor of `typesafe-sdk`). Committable notebook outputs are the one
exception: they are produced on Python 3.14 with `.github/constraints-notebooks.txt`, because that
file cannot be installed on the floor (`numpy==2.5.3` needs Python 3.12 or newer) — see "Running CI
on one recipe".

## The three commands

```bash
# 1. Install (from a fresh virtual environment)
python -m venv .venv
# Activate it, depending on your shell:
#   Linux / macOS:        . .venv/bin/activate
#   Windows, Git Bash:    source .venv/Scripts/activate
#   Windows, PowerShell:  .venv\Scripts\Activate.ps1
#   Windows, cmd:         .venv\Scripts\activate.bat
pip install -e ".[dev,ml]"
#    ml is scikit-learn: CI installs it, and pytest below collects every recipe's helpers.py,
#    which may import it. Add ,live to also run tests/test_live_sdk.py (CI does on Python 3.14).
#    The `optional live extra` block is printed after the failure and warning sections and before
#    pytest's short test summary and its totals line. It says which set was measured; see
#    "Comparing runs with and without the live extra" below.

# 2. Lint and format check
ruff check .
ruff format --check .

# 3. Test
pytest
```

`ruff format .` fixes formatting. Ruff also covers notebooks. On Debian or Ubuntu you may
need `python3` instead of `python`, and the `python3-venv` package for `python3 -m venv`.

`pytest` runs `tests/` and `recipes/` with `--import-mode=importlib`, so a recipe folder can
carry its own `tests/`, and test files with the same name in different folders do not clash.
How a recipe's tests import its `helpers.py` is defined in #68 (every recipe has a top-level
`helpers` module, so that convention must avoid name collisions).

`catalog/recipes.json` contains the original track (ranks 01–60) and the multimodal track
(61–100). In paths such as `recipes/NN-slug/`, the prefix is zero-padded through `99` and is
three digits for `100`. `python tools/new_recipe.py NN` accepts ranks 1–100 and uses the catalog
slug. A rank is not an issue number: the `issue` field records the assigned repository issue.
The multimodal entries record their recipe issues ([multimodal-track.md](multimodal-track.md#before-a-recipe-is-ready)); for an entry with `issue: null` the
scaffolder prints a notice and creates a local skeleton, but opening a recipe pull request must
wait for a real issue assignment in the trusted base catalog. See [recipe-template.md](recipe-template.md) for the workflow.

The README tables are generated: after a catalog change run
`python tools/render_catalog.py`, and `python tools/render_catalog.py --check` to verify.

Never edit the generated regions by hand. A recipe pull request that adds
`recipes/NN-slug/notebook.ipynb` changes what the renderer produces, so the README must be
regenerated in that same pull request. The recipe builder does not do this: a designated
integration worker does, serially, after the branch is handed over to it (one worker at a time, each
handover recorded on the pull request), updating the branch against current `main`, running the
renderer, committing only the generated README regions and confirming `--check`, before the final
review and CI run (see "The generated-README exception" in
[CONTRIBUTING.md](../CONTRIBUTING.md)). `--check` stays strict and fails on any stale
content, so on a recipe pull request that adds a notebook the `Catalog` check is expected to be
red until the integration stage has run; the builder does not fix it. The scope check
(`tools/check_recipe_scope.py`, CI check `Scope (recipe pull requests)`) enforces the allowlist
mechanically on every pull request; reviewers can run the same command locally, and the rule is
in [CONTRIBUTING.md](../CONTRIBUTING.md) and [notebook-ci.md](notebook-ci.md).

## Continuous integration

`.github/workflows/ci.yml` (workflow `CI`) runs on every pull request and every push to
`main`. It uses no secrets and makes no live API calls. These job names are stable so they
can be made required checks; change one only deliberately, and add new jobs under new names.
Notebook execution and fixture validation are in a second workflow, `Notebooks`
(`.github/workflows/notebooks.yml`), and the scope check is in a third, `Scope`
(`.github/workflows/scope.yml`, which also re-runs when a pull request description is edited).
Both are described below and in [notebook-ci.md](notebook-ci.md).

| Check name | What it runs |
| --- | --- |
| `Lint (ruff)` | `ruff check .` and `ruff format --check .` |
| `Catalog (README is current)` | `python tools/render_catalog.py --check` |
| `Tests shard 1 (py3.10)` to `Tests shard 2 (py3.10)` | One of two `pytest` shards on Python 3.10, the package floor (see "Test shards") |
| `Tests shard 1 (py3.14)` to `Tests shard 2 (py3.14)` | One of two `pytest` shards on Python 3.14, the newest interpreter contributors use |
| `Tests (py3.10)` | Aggregate job that installs nothing and succeeds only if every test shard succeeded |
| `Tests (py3.14)` | Aggregate job that installs nothing and succeeds only if every test shard succeeded |
| `Hygiene (secrets and notebook outputs)` | `python tools/check_hygiene.py` and `python tools/check_recipe_assets.py` (workflow `Hygiene`, `.github/workflows/hygiene.yml`) |

A fourth workflow, `Windows soak` (`.github/workflows/windows-soak.yml`), is manual only. It runs on
`workflow_dispatch`, never on a push or pull request, and none of its jobs is a required check. It
runs the full `pytest` suite on `windows-latest` `runs` times (default 10, at most 20), with one job
at a time and a fresh runner for each job. Each job installs the `dev`, `ml` and `live` extras in
editable mode and runs plain `pytest`. The py3.14 test shards of `ci.yml` install the same extras
together with `pytest-xdist` in one `pip` command and run `pytest -n logical` with at most four
workers on one of two shards, so this job is neither the same install nor the same command. Each
job is stopped after 80 minutes (4800 s).

The Windows figures are calibrated on their own and are independent of the Linux ones, so the two
need not be equal. Run 50594516904 is the one batch of ten consecutive complete successful jobs
that they use, on `main` at `9454b17d268016a63983510c8928a5e28b50ac40` (2026-12-20, hosted
`windows-latest`, Python 3.14.11). The slowest was
[job 4](https://github.com/Jev-Engineering/cookbook/actions/runs/50594516904/job/156115503451).
It took 3553 s from job start to completion, and the ten took 2022 to 3553 s. That outer time
includes setup, cleanup and reporting, and it is the only duration used. Jobs 155945760173 and
155945760340 of run 50540081877 hit the 40-minute limit at 92% and 93% and never completed, so they
are history and not measurements.

The longest subprocess hang guard is 525 s, which leaves 4800 - 3553 - 525 = 722 s after the
measurement. Half of it, 361 s, is ordinary variation added to the measurement, so the suite
reserve is 3914 s. The other half stays free after the guard. This is a choice informed by ten
runs, and a job may take longer. The job limit minus the reserve leaves 886 s for any one guard.
The reserve plus the largest guard of 525 s is 4439 s, so 361 s of the job stay free after that
guard. `tests/executor_budget.py` has the figures, and `tests/test_executor_budget.py` checks them
(#117, #328, #849).

To recalibrate the Windows budget, take a new batch of complete jobs and change
`WINDOWS_MEASURED_JOB_SECONDS` and `WINDOWS_SUITE_SECONDS` together, or raise `timeout-minutes` in
the soak job. In the same change, update the literals and arithmetic that
`tests/test_executor_budget.py` restates for Windows, the figures in this passage and the comments
of the soak job. The tests restate them on purpose, so that no constant, limit or guard changes
unnoticed. Use only the new evidence and never edit a test only to silence a failure.

The Linux budget is independent. Its 80-minute timeout applies to each `test` shard that runs
pytest. Its 3300 s measurement and 4030 s reserve are an existing conservative whole-suite estimate
that each shard uses on its own, not a current shard timing. They leave 770 s for one guard and,
with the largest guard of 525 s, a sum of 4555 s that leaves 245 s. A change to its measurement,
reserve, timeout or largest guard needs a fresh measurement of green jobs and the matching literals
and arithmetic in `tests/test_executor_budget.py`, and never an edit only to silence a failure.

Each job summary records the commit, outcome, and pytest summary. Dispatch it with
`gh workflow run windows-soak.yml --ref main` and record the run URL and the individual results
on #328. The hosted soak measures repeated clean
Windows starts. To reproduce the original Windows development-machine contention, run the full suite
on that machine while the other suites are active and record that separately.

The two test suites differ on purpose. Each `Tests (pyX.Y)` check names the suite for that
interpreter. The check itself is an aggregate job that installs nothing, and the install happens in
that interpreter's `Tests shard N (pyX.Y)` jobs.
`Tests shard 1 (py3.14)` to `Tests shard 2 (py3.14)` install `.[dev,ml,live]` so the SDK-backed
tests in `tests/test_live_sdk.py` run.
`Tests shard 1 (py3.10)` to `Tests shard 2 (py3.10)` install `.[dev,ml]` and show that
the package and every offline test work with the SDK absent. There the SDK-backed tests are
skipped one by one, and each test and each parametrized case counts as a skip of its own. The
`-rs` short summary folds skips that share a location and reason into one
line, so take the skip count from the totals or the `skipped=` figure. One more
SDK-backed test, in `tests/test_notebook_ci_netguard.py`, carries the same `live_sdk` marker and
is skipped on the same condition. The two `Tests` legs also differ by interpreter and by the
resolved package versions, because other tests skip depending on those. Compare runs on the same
interpreter for a like-for-like pair.

Both install the `ml` extra, because the test jobs import every recipe's `helpers.py` and
`tests/`, and `ml` is the extra a recipe is told it may use. Neither applies
`.github/constraints-notebooks.txt`, and no single pin could serve both legs: `numpy==2.5.3` and
`scipy==1.18.1` need Python 3.12 or newer and `scikit-learn==1.9.1` needs 3.11 or newer, so none of
them installs on the 3.10 floor. Each leg takes the newest release its interpreter supports,
within the `ml` extra's bound in `pyproject.toml`, `scikit-learn>=1.7.2,<2`: the lower bound is
what the 3.10 leg resolves, and the upper bound is the next major after the notebook pin's.
Today the 3.14 leg gets scikit-learn 1.9.1, the release the notebook job pins, but the bound only
keeps it inside the pin's major version, so it moves when a newer 1.x release is published. Each
test leg also resolves a supported NumPy version, which may differ from the notebook pin. The
3.10 leg gets 1.7.2, an older release than the other leg, and will always lag it. Raise the lower
bound when the 3.10 floor goes, and the upper bound when the notebook pin moves to a new major.
A recipe test that exercises a trained model therefore asserts properties that hold on every
version (the shape of the output, that it beats the baseline, determinism under a fixed seed) and
never a trained number or a printed `repr` that depends on the scikit-learn version; those belong
in the notebook, whose outputs the pinned `Notebook (<recipe>)` job checks. The package itself
never imports scikit-learn, SciPy or the SDK at import time: `tests/test_import.py` imports
every `jev_cookbook` module with all three blocked.

Run the lint, test and hygiene commands from this document locally before opening a pull
request. Third-party actions are pinned to full commit SHAs with the version in a
comment; bump them deliberately, and keep the permissions at `contents: read`.

`pytest` above does not run every test in `tests/test_recipe_guard.py`: `pyproject.toml`'s
`addopts` deselects the `catalog_audit` marker by default. The one test carrying that marker,
`test_every_recipe_is_linked_from_some_other_recipes_next_steps`, checks that every published
recipe is the target of at least one other recipe's Next steps link; a new recipe's own pull
request can never satisfy it, because no recipe on `main` may link forward to one that is not
yet published and a recipe pull request may change only its own folder when editing notebook
links. Run it by hand at each [wave close-out](#wave-close-out). A node ID alone still applies
the default marker filter. For example,
`pytest tests/test_recipe_guard.py::test_every_recipe_is_linked_from_some_other_recipes_next_steps`
runs no tests (`N deselected`, zero selected, exit status 5). Include `-m catalog_audit` even
when you target the test by node ID.

### Test shards

Each `Tests` leg runs as two shards in parallel on `ubuntu-latest`. A shard installs what its leg
installs, as described above, and runs
`pytest -n logical --maxprocesses=4 --dist=worksteal` with its own index and a count of 2.
That starts up to four logical CPU workers, and the actual count may vary with the runner. The
`test` job is a matrix of interpreter and shard, and each shard's check is named
`Tests shard N (pyX.Y)`, with N from 1 to 2. The matrix and the count in the command change
together.

A hosted comparison needs two measures. *Aggregate runner time* is the sum of every job's whole
duration, setup included. *Elapsed time* runs from the first job's start to the last job's finish.
They are different measures.

Each shard installs in one `pip install --no-compile` command that holds the editable extras and
`pytest-xdist`, so pip resolves them together. The flag makes pip defer bytecode compilation at
install time. Python still writes bytecode in the normal way when it imports a module.

After the install and before pytest, each shard runs one small Python step named `Verify the
interpreter, the encoder and the SDK`. Shards install on separate runners and can resolve different
wheels, so the one test that guards the canonical Pillow encoder protects only the shard it runs
on. The step reads the matrix version and fails unless the running interpreter matches it. On
Python 3.10 it also requires `jev_cookbook.synthetic_images.bytes_are_canonical()` to be true, so
both 3.10 shards keep the floor coverage. An incompatible encoder on 3.10 therefore fails both 3.10
shards and turns `Tests (py3.10)` red, while the 3.14 shards are unaffected. The Python 3.14
encoder is not pinned. The step uses
`importlib.util.find_spec` to require that `typesafe_sdk` and `httpx2` are both found on 3.14 and
both absent on 3.10, and it imports neither. It fails closed with a line for each problem. It adds
no job, install, permission, token or network use and does not change which tests pytest selects.
`tests/test_ci_shard.py` runs the step's script offline with controlled lookups.

`tools/pytest_plugins/cookbook_ci_shard.py` is the pytest plugin that picks each shard's tests. It
exists only when `-p cookbook_ci_shard` is given, so a plain `pytest` is unchanged. After `-k`, `-m`
and `--deselect` have chosen the tests, it keeps those whose node ID hashes to the shard and reports
the rest as deselected. The shard is `1 + value * count // 2**64`, where `value` is the first eight bytes of the
node ID's SHA-256 read as an unsigned integer. That cuts the range into equal-width parts using
integers only. A test's shard depends only on its own node ID, so adding or removing tests moves no
other test. The plugin partitions by test count and does not guarantee equal durations, so shard
sizes are close but not equal and run times can differ. Fixtures and the optional SDK are
untouched. The workflow supplies the two required arguments, `--ci-shard-index` and
`--ci-shard-count`. The plugin exits with a usage error (status 4) if either is missing or is not a
plain positive integer, if the index is above the count, if the count is above 64, if no tests are
selected at all, or if the shard ends up empty.

A separate job, `tests-complete`, is named `Tests (py3.10)` and `Tests (py3.14)`, so the required
check names are unchanged. It installs nothing. It runs even when a shard failed, was skipped or
was cancelled, and succeeds only if the whole `test` matrix succeeded. GitHub gives that matrix one
result, so one failed shard turns both aggregate checks red. The shard's own check names the
interpreter that failed. The aggregate step is a small `shell: python` script that behaves the same
on every platform. It prints a summary line such as `Shards (py3.10): success` and fails on any
result other than `success`, including `failure`, `cancelled`, `skipped` and an empty result.

The plugin sits alone in `tools/pytest_plugins/`, a directory with no `__init__.py` and no other
module. The command adds only that directory to the import path with
`-o pythonpath=tools/pytest_plugins` and loads the plugin from it with `-p cookbook_ci_shard`. It
uses the plain `pytest` launcher, which does not put the repository root or `tools` on `sys.path`.
Neither the controller nor the pytest-xdist workers can import a root-level module or another module
of `tools` by its bare name. The command sets no `PYTHONPATH`, and it writes nothing to the Python
installation or to the shipped package. The path is relative to the repository root.

To run one shard locally, run this command from the repository root.

```bash
pytest -o pythonpath=tools/pytest_plugins -p cookbook_ci_shard --ci-shard-index=1 --ci-shard-count=2
```

Add `--collect-only -q` to list a shard's tests. Running it for every index gives lists that do not
overlap and together equal the plain `pytest --collect-only -q` list. `tests/test_ci_shard.py`
checks that partition, the option errors, real runs of the active interpreter's `pytest` launcher
(serial, and with xdist when it is installed) and the workflow wiring. Those runs use canary modules
to show that the controller, the workers and a test's subprocess cannot import the project root or
`tools`. A shard's `live extra` summary line describes that shard only.
Without xdist its `deselected` figure also counts SDK-gated tests that belong to other shards.

### Wave close-out

The primary orchestrator owns the close-out and runs the audit manually. The trigger is the
publication of the wave's last recipe. A timed run or manual Actions dispatch would sample a
repository state without establishing that the wave's publications and any repairs had landed.

1. After the last recipe in the wave merges, use a clean checkout of `main` at the full commit
   SHA being audited. From the repository root, run `python tools/render_catalog.py --check`
   and verify the wave's recipe counts and links in the README against the published catalog.
2. Run the inbound-link audit in the offline development environment. The command selects one
   case per published recipe across the catalog, with the other recipe-guard tests deselected.
   Expect every selected case to pass for close-out. Run the block below in Bash to retain the
   full output and pytest's exit status together.

   ```bash
   (
     closeout_sha=$(git rev-parse --verify HEAD) || exit
     audit_log=$(mktemp -t cookbook-catalog-audit.XXXXXX) || exit
     printf 'Commit: %s\nCommand: pytest -m catalog_audit tests/test_recipe_guard.py\n' \
       "$closeout_sha" > "$audit_log" || exit
     audit_status=0
     pytest -m catalog_audit tests/test_recipe_guard.py >> "$audit_log" 2>&1 || audit_status=$?
     printf '\npytest exit: %s\n' "$audit_status" >> "$audit_log" || exit
     cat "$audit_log" || exit
     printf 'Audit log: %s\n' "$audit_log"
     exit "$audit_status"
   )
   ```

3. Each missing-backlink failure identifies a published recipe that needs an inbound link. The
   primary assigns a reviewed sweep pull request to add `](../NN-slug/)` links in the Next steps
   sections of other published notebooks, choosing related recipes that give readers a reason
   to follow each link. Use the actual failed slugs from the audit. New publications can leave
   a new recipe uncovered and can also give an older recipe its first inbound link. Follow the
   usual review and offline notebook checks for the sweep. After it merges, repeat the catalog
   check and audit on the resulting exact `main` commit. Keep the output from failed runs as
   evidence. Only a full passing selection with exit status 0 satisfies the audit gate.
4. Have an independent Opus reviewer read the wave's notebooks side by side for terminology,
   section order, chart style, run-mode headers, evidence quality, and the learner experience.
   Track real findings through the usual review process.
5. Run the catalog check and audit again if more changes land before close-out. Paste the passing
   audit's commit SHA, command, exit status, and pytest summary into the wave's tracking issue
   (#75–#79), and retain the full log with the close-out evidence. Close the tracking issue once
   the audit and the other wave criteria are met. Record what merged, blockers, evidence, live
   spending, and lessons for the next wave in the #80 progress report.

### Comparing runs with and without the live extra

Two honest runs of the same tree can differ in their passed and skipped totals, depending on
whether the `live` extra (`typesafe_sdk` and `httpx2`) is installed. Neither total is wrong, so
never quote a pytest total without the summary line described below.

Every run that collects `tests/` says which case it is. `tests/conftest.py` prints a header line,
either `live extra (typesafe_sdk, httpx2): INSTALLED ...` or `NOT INSTALLED (missing: ...)`, which
`-q` hides. It also always prints one summary line, in a block headed `optional live extra`, even
under `-q`, after the failure and warning sections and before pytest's short test summary and its
totals line. With the extra it reads `live extra INSTALLED: SDK-gated tests in this
run: ran=N skipped=0 deselected=0`. Without it it reads `live extra NOT INSTALLED (missing:
typesafe_sdk, httpx2): SDK-gated tests in this run: ran=0 skipped=M deselected=0 -- install with
pip install -e ".[live]" to run them; counts are not comparable with a run that has it`. A run of a
recipe's own tests directory (for example `pytest recipes/<slug>/tests`) does not load
`tests/conftest.py`, so it prints neither the header nor the summary line.

Each dynamic count has the same scope, and none of them is a whole-suite total. It is counted
per test node id, so a parametrized case is its own test, and it covers only the SDK-gated
tests of this one invocation. A test is SDK-gated if it carries the `live_sdk` marker or is
skipped with a reason that names `typesafe_sdk` or `httpx2`. `ran` counts the gated tests
executed (passed, failed, errored, xfailed or xpassed), `skipped` counts the gated tests
skipped, and `deselected` counts the gated tests removed by `-k`, `-m` or `--deselect`. Under
pytest-xdist, deselection happens on the workers, so `deselected` can read 0 even when tests were
deselected (xdist is not a project dependency). A test's setup, call and teardown reports are
counted once. The counts move with every test
added and with the SDK version, so none of them is frozen in the repository.

The skip is per test. The `live_sdk` marker is applied by `pytestmark` in
`tests/test_live_sdk.py` and on the one SDK-backed test in `tests/test_notebook_ci_netguard.py`,
and registered in `tests/conftest.py`. Both files use the same module list and import check from
`tests/conftest.py`. A genuinely missing `typesafe_sdk` or `httpx2` causes a per-test skip
before the test body runs. An installed module with an import error, including a missing submodule
of its own, stops collection when the run includes `tests/test_live_sdk.py`. When the
SDK-backed netguard test runs without that file, its setup fails with the original import error.

To compare two runs, run the same command, with the same paths and the same `-k` or `-m`, once
with `pip install -e ".[dev,ml]"` and once with `pip install -e ".[dev,ml,live]"`. In a
like-for-like pair, `skipped` in the run without the extra equals `ran` in the run with it.
pytest's own `passed` and `skipped` totals then differ by that same number, in opposite
directions, as long as every SDK-gated test that runs passes: `passed` is higher with the extra
and `skipped` is lower. A difference beyond that is a real difference, not the extra. CI's two
`Tests` legs also differ by interpreter and by the resolved package versions, because other tests
skip depending on those, so their totals are not a like-for-like pair; compare runs on the same
interpreter. For example, measured on the CI of pull request #385, the two legs reported 7843
passed and 7791 passed, a difference of 52 rather than the 63 the extra accounted for then. That
is one measurement, not an expected baseline.

To run only the SDK-backed tests, use `pytest -m live_sdk`. To leave them out, use
`pytest -m "not live_sdk and not catalog_audit"`. A command-line `-m` replaces the
`-m 'not catalog_audit'` in `addopts`, so keep `and not catalog_audit` whenever you exclude
by marker, or the `catalog_audit` test runs too.

### Notebook checks (workflow `Notebooks`)

| Check name | What it runs |
| --- | --- |
| `Notebooks (execute)` | The one stable name to require: green when every selected notebook passed. |
| `Notebook (<recipe>)` | One job per recipe folder: installs `.[ml]` under the CI constraints, executes `notebook.ipynb` offline in a scratch copy with no key and no network (a network namespace with `no_new_privs`), `check_notebook_fresh.py` against the committed file, `check_hygiene.py` on the fresh copy. |
| `Notebooks (discover)` | Chooses the recipes to run (a push to `main` runs the folders changed since the previous tip and a pull request runs the folders it changes, either of them all when anything but `recipes/<folder>/`, `README.md` and content-only edits of existing top-level test modules changed, and such an edit adds the `_template` run). |
| `Fixtures (validate)` | `python tools/notebook_ci.py fixtures`: every folder under `recipes/` has `fixtures/` and validates. |
| `Scope (recipe pull requests)` | `tools/check_recipe_scope.py` (workflow `Scope`, `pull_request_target`, so the base branch's copy judges), on pull requests only, and again when the description or base is edited. |

### Running CI on one recipe

To run what the notebook job runs on one recipe, from the repository root (Git Bash on Windows,
or Linux). CI copies to a folder that keeps the recipe's name, so do the same:

```bash
set -e   # #108 fix round 7, B8 suggestion 4: without this, a failed execute_notebook.py run
         # leaves /tmp/run/NN-slug/notebook.ipynb equal to the committed file (it is a copy, and
         # the executor never wrote a result), so the freshness check below would trivially pass
         # on a notebook that never actually ran -- the same shape as the execute step's own `|
         # tee` exit-masking gap in .github/workflows/notebooks.yml, in a shell with no pipe
         # involved at all.
# CI's install, Python 3.14 only: the constraints pin numpy==2.5.3, which needs Python >= 3.12,
# so this line cannot be used on the Python 3.10 floor (pip fails to resolve it there).
pip install -e ".[ml]" -c .github/constraints-notebooks.txt
BEFORE=$(git status --porcelain)   # see below for why this is a snapshot, not just "is it clean"
# #108 fix round 8, B9 M1: rm -rf first. /tmp/run/NN-slug survives between runs (nothing in this
# block ever removes it), and `cp -R src dst` copies INTO an existing dst rather than replacing
# it, so a second run nests a fresh, unused copy at dst/NN-slug and re-executes the first run's
# stale copy -- its old helpers.py, its old fixtures/ -- and the freshness check below then
# reports that stale copy as "a fresh offline run", which it is not. rm -rf before cp -R works
# the same way under GNU coreutils (Linux) and Git Bash's MSYS2 coreutils (Windows), so it is
# used here rather than the GNU-only `cp -RT`.
rm -rf /tmp/run/NN-slug
mkdir -p /tmp/run && cp -R recipes/NN-slug /tmp/run/NN-slug
PYTHONPATH="$PWD/tools/netguard" python tools/execute_notebook.py /tmp/run/NN-slug
[ "$BEFORE" = "$(git status --porcelain)" ] || { echo "the run wrote into the checkout"; git status --porcelain; exit 1; }
python tools/check_notebook_fresh.py recipes/NN-slug/notebook.ipynb /tmp/run/NN-slug/notebook.ipynb
python tools/check_hygiene.py /tmp/run/NN-slug/notebook.ipynb
python tools/notebook_ci.py fixtures
```

**The check above compares a before/after snapshot, not `test -z "$(git status --porcelain)"`**
(#108 fix round 5, B5 review): while you are writing a recipe, `recipes/NN-slug/` itself is
uncommitted — a fresh scaffold's `README.md`, `build_fixtures.py`, `fixtures/`, `tests/` and
`notebook.ipynb` are all untracked until you commit them, so a bare "is the tree clean" check
reports your own new files as if the run had written into the checkout, on every single run, for
every recipe author. Comparing `git status --porcelain` before and after instead only flags a
change the *run itself* caused, whatever the tree looked like beforehand. CI's own copy of this
assertion (`.github/workflows/notebooks.yml`, "The checkout is untouched after execution") can stay
a bare "is it clean" check, because CI always starts from a fresh checkout with nothing uncommitted
to begin with.

The constraints pin the plotting stack and the kernel stack to the versions CI uses (see
[notebook-ci.md](notebook-ci.md#pinned-plotting-stack)). **Committable outputs require Python 3.14
with the constraints file**, not just the same `pip install`: text output is compared byte for byte
against CI's pinned stack, and the floor, Python 3.10, cannot even install the file (`numpy==2.5.3`
needs Python 3.12 or newer). This is not permission to skip the pins on a newer interpreter either;
only figures tolerate a different version (they are compared by what they show, not by bytes).
Install with the same file before you execute a notebook whose outputs you will commit.

**This is the weaker, no-`sudo` variant, and it is honest about why.** The kernel above runs as
your own user, who already owns the checkout that `tools/check_notebook_fresh.py`,
`tools/check_hygiene.py` and the committed notebook are read from — there is no boundary here
stopping a cell from writing any of them, only the before/after `git status --porcelain` comparison
detecting changes in the reported status afterwards. Further edits to a file that was already
modified can leave that status unchanged, so this comparison does not detect every checkout
write. CI does not rely on a backstop alone; it runs the kernel as a
separate, unprivileged user who cannot write the checkout, the interpreter's site-packages or the
runner's `$HOME` at all — see "Protecting the checks from the notebook under test" in
[notebook-ci.md](notebook-ci.md). To reproduce that boundary locally rather than only its
backstop, on Linux, with `sudo` and a spare system user:

```bash
set -e   # same reason as the simpler block above: a failed execute_notebook.py run here would
         # otherwise leave /tmp/run/NN-slug/notebook.ipynb equal to the committed file, and every
         # command after it would keep running and end by reporting a fresh, matching notebook
sudo useradd -M -s /usr/sbin/nologin nbrunner_local   # once; pick a name that cannot collide
sudo mkdir -p /tmp/nbrunner-home
sudo chown nbrunner_local:nbrunner_local /tmp/nbrunner-home
sudo chmod 700 /tmp/nbrunner-home   # /tmp is world-writable; do not leave this readable by anyone else

BEFORE=$(git status --porcelain)
# #108 fix round 8, B9 M1: same reason as the simpler block, and here a stale /tmp/run/NN-slug
# fails loudly rather than silently on its own -- it is nbrunner_local-owned, mode 700, after the
# chown/chmod below, so a plain `cp -R` cannot write into it on the next run -- but that is still
# not what this block claims to do, so remove it first, as root, since your own user cannot.
sudo rm -rf /tmp/run/NN-slug
mkdir -p /tmp/run && cp -R recipes/NN-slug /tmp/run/NN-slug
sudo chown -R nbrunner_local:nbrunner_local /tmp/run/NN-slug
sudo chmod -R u+rwX,go-rwx /tmp/run/NN-slug   # nbrunner_local's only writable location

# -u unsets the five XDG_* variables CI also unsets: left set, they point at paths under *your*
# $HOME (not nbrunner_local's), which nbrunner_local cannot write, and a library that honours them
# (matplotlib, found live in CI) then warns on stderr and fails the run for a reason that has
# nothing to do with the notebook itself.
sudo env -u XDG_CONFIG_HOME -u XDG_CACHE_HOME -u XDG_DATA_HOME -u XDG_STATE_HOME -u XDG_RUNTIME_DIR \
  "PATH=$PATH" "HOME=/tmp/nbrunner-home" "PYTHONPATH=$PWD/tools/netguard" \
  "PYTHONNOUSERSITE=1" setpriv --no-new-privs --reuid=nbrunner_local --regid=nbrunner_local \
  --clear-groups -- python -s tools/execute_notebook.py /tmp/run/NN-slug

# A cell could have started a process that outlives the kernel (setsid, a double fork, & disown);
# end every nbrunner_local process before trusting anything it could still touch. This is CI's
# backstop, reproduced locally; CI's actual defence against this is a PID namespace around the
# execution itself (see "Protecting the checks from the notebook under test" in notebook-ci.md),
# which a one-shot `sudo setpriv` like this does not reproduce.
sudo pkill -9 -u nbrunner_local || true
sleep 1
if sudo pgrep -u nbrunner_local; then echo "a detached process survived pkill"; exit 1; fi
# (#108 fix round 8, A9 S1: an `if` condition, kept for clarity, not
# `pgrep ... && { ...; exit 1; }`. The `&&` form would not abort under `set -e` here: `set -e`
# only turns a list's own nonzero status into the script's when that list is the last command run,
# and this one is not the last line of the block. `if` says what is meant either way, so it is the
# clearer choice regardless.)

sudo install -m 0644 -o "$(id -u)" -g "$(id -g)" /tmp/run/NN-slug/notebook.ipynb /tmp/fresh.ipynb

[ "$BEFORE" = "$(git status --porcelain)" ] || { echo "the run wrote into the checkout"; exit 1; }
git show HEAD:recipes/NN-slug/notebook.ipynb > /tmp/committed.ipynb
python tools/check_notebook_fresh.py /tmp/committed.ipynb /tmp/fresh.ipynb
python tools/check_hygiene.py /tmp/fresh.ipynb
python tools/notebook_ci.py fixtures

sudo userdel nbrunner_local   # tidy up afterwards; the home and scratch directories are in /tmp
```

This reproduces the uid boundary around the checkout, site-packages and `$HOME`, and the
leftover-process kill; it does not also reproduce CI's network namespace (`unshare --net`) or its
PID namespace (`unshare --pid --fork --mount-proc`), both of which need root for the whole duration
rather than one dropped-privilege command; the network namespace is demonstrated separately below.
`/tmp` itself is usually world-writable (sticky bit aside, other users on a shared machine can still
create their own files there): the `chmod 700` above on `/tmp/nbrunner-home` matters for the same
reason CI's own scratch directory lives outside the runner's `$HOME` rather than relying on `/tmp`'s
default mode (see "Protecting the checks from the notebook under test" in notebook-ci.md).

`PYTHONPATH="$PWD/tools/netguard"` loads the Python-level network guard, as in CI. The path must be
absolute: the executor starts the kernel with the recipe folder as its working directory, so a
relative `PYTHONPATH` resolves against `/tmp/run/NN-slug`, finds nothing, and the notebook runs
unguarded without a word. To see that the guard reached the kernel, run a probe cell (a cell that
prints `socket.socket.connect.__module__` must print `sitecustomize`, and one that calls
`socket.create_connection(("example.com", 80))` must raise `NetworkBlocked`). The guard is a
readable error for an honest mistake, not a sandbox. On Linux the enforcing layer can be tried the
way CI does it. The values that must belong to you (`id -u`, `id -g`, `PATH`) are expanded by your
shell, outside the quotes, and passed in as arguments; inside the single-quoted script they would
expand as root:

```bash
sudo env "PATH=$PATH" unshare --net -- sh -c \
  'ip link set lo up && exec setpriv --no-new-privs --reuid="$1" --regid="$2" --clear-groups -- \
   python -c "import socket; socket.create_connection((\"1.1.1.1\", 53), timeout=5)"' \
  sh "$(id -u)" "$(id -g)"
```

which must fail with an `OSError` (`Network is unreachable`), as your user and with your `python`
(add `import os; print(os.getuid())` to the payload to check). `sudo -n true` run from inside it
must fail too. To check a pull
request description and diff against the allowlist, put the description in a file. This example
uses recipe 01's assigned issue 1; substitute the actual slug and its assigned positive `issue`
from `origin/main:catalog/recipes.json`, never a number inferred from the recipe rank:

```bash
printf 'Closes #1\n' > /tmp/pr-body.txt
python tools/check_recipe_scope.py --base origin/main --head HEAD \
    --branch recipe/01-sentiment-classification --body-file /tmp/pr-body.txt
```

The scope check resolves recipe identities from the trusted base catalog. An unknown slug or an
entry with `issue: null` fails closed on a `recipe/` branch; editing the head catalog cannot
supply the missing assignment. The description must close that one assigned issue of this
repository and no other.

A fresh scaffold has no `fixtures/` folder until you run `python recipes/NN-slug/build_fixtures.py`,
and `Fixtures (validate)` fails a recipe folder without one.

To refresh a stale notebook, run `python tools/execute_notebook.py recipes/NN-slug` and commit
the result. Everything about these checks, including how the figure comparison works and what
it cannot see, is in [notebook-ci.md](notebook-ci.md).

## Repository hygiene

`python tools/check_hygiene.py` scans every tracked file (or only the files you name) in a
few seconds, with the standard library only. Run it before pushing a notebook. It skips image
files; a recipe's images (location, format, size, metadata) are checked by the sibling
`python tools/check_recipe_assets.py`, described in [fixtures.md](fixtures.md#image-fixtures).

It covers, in every text file and in every notebook string (source, markdown, all text
outputs such as stream, `text/plain`, `text/html`, error values and tracebacks, and
metadata):

- private-key blocks, well-known vendor key prefixes (`sk-`, GitHub, AWS, Slack, Google),
  JWTs, `Authorization` header values, `Bearer` tokens, `name = value` assignments for
  key, token, secret and password names (including `TYPESAFE_API_KEY=...`), tracked `.env`
  files (`.env.example` is allowed), and long high-entropy tokens;
- in notebook outputs and metadata only (source cells, Markdown and plain text files may
  mention paths): Windows, Linux and macOS home-directory paths, absolute drive paths with
  either slash (`C:\x`, `D:/work/x`), WSL `/mnt/x/` paths, username-bearing temp paths
  (`/tmp/pytest-of-<user>/`), machine-local roots (`/opt/conda*`, `/opt/mambaforge`, `/opt/homebrew`,
  `/private/var/folders/`, `/Volumes/`), `os.environ` dumps, and the name of the account
  running the check (see below).

Placeholders such as `<API_KEY>`, `{key}`, `$KEY` and `your-key-here` are accepted, as are
the bare words `TYPESAFE_API_KEY` and `JEV_COOKBOOK_LIVE`. Findings print the file, the
cell and output location, the rule, and a masked snippet, never the whole value.

Usernames: a bare username cannot be told from an ordinary word, so names are not treated as
secrets in general. A name is caught when it sits in one of the path rules above and, as a
best effort, when it is the account that runs the check (`USER`, `USERNAME`, `LOGNAME` or the
OS account) as a whole word in an output or metadata. That is reported as `local-username`
without echoing the name. It helps local and pre-commit runs and leaves CI (account
`runner`) unaffected. Account names shorter than 4 characters, generic ones (`root`,
`runner`, `admin`, `ubuntu`, `vscode`, ...) and a short list of ordinary words that are also
account names (`hello`, `will`, `mark`, `page`, `grant`, `data`, `test`, ...) are not checked
by name, because that would reject plain prose. The list is not exhaustive: if your account
name is another common word, expect a local `local-username` finding on any output that
contains it. Reword that output (the finding gives its cell and line); CI never runs this
rule, and the path rules still catch the name inside a path. Other people's bare
names, system library paths (`/usr/lib/python3...`), UNC paths other than WSL, and a lone
one-letter `x:/` that is not a drive are not told apart from prose and are out of scope.

Notebook structure: a cell, worksheet or `cells` value that nbformat does not allow (for
example a bare string where a cell object belongs, or a `source` that is not text) is a
`malformed-notebook-node` finding with its location and the Python type. Its strings are
still scanned for secrets, so the output stays masked and short. This covers a cell's `id`
(1-64 letters, digits, `-`, `_`), `cell_type` (code, markdown, raw, heading),
`execution_count` and `prompt_number` (integer or null). Only a known cell type is ever
printed in a location. Both `cells` and nbformat 3 `worksheets` are read when both are
present, including each worksheet's other keys such as `metadata`.

Dictionary keys are scanned like values (`<key name>` in the location), so a secret used as a
JSON key is a finding. A key is printed in a finding location only when it is short and
ordinary (such as `text/plain`) and trips no rule that applies there (secret, local path,
account name); any other key is shown as `<key>`, so a finding never echoes a secret, path or
account name that sits in a key. A cell that has both `source` and `input` has both scanned.

Arguments: name files, or give none to scan every tracked file. A directory, or a path that
does not exist, is rejected with exit status 2 and a message. It is never counted as scanned
and never scanned implicitly; expand a directory yourself (`git ls-files dir`) if you need it.

It does not cover: a TypeSafe key by prefix (the documentation shows no fixed prefix, so
only the generic rules apply), short or low-entropy secrets, encoded or line-split secrets,
image and PDF output payloads, or git history. No hex token of any length is caught by
the entropy rule (hex cannot reach its threshold), so a hex-format key is caught only by the
header, bearer and assignment rules. Notebooks of any size are parsed, ANSI colour codes in
tracebacks are stripped, UTF-16 files are decoded, and a file that cannot be scanned (an
unknown notebook layout, an undecodable or oversized non-image file) is reported as an
`unscanned-file` or `unrecognized-notebook-layout` finding, never skipped silently. Git SHAs, content hashes, URL and
file-path segments, `data:` URIs, and a bare `name=VALUE` assignment (both sides runs joined by `_`, the value also by `.`, where a run is letters of one case optionally followed by digits, as in `STAGE1` or `SHA256`, or digits alone; no quotes, and a name that does not contain api key, secret, token, password, access key or credential, read with its digits and underscores removed and with any letters allowed between `api` or `access` and `key`, so `api1_key`, `api__key`, `api_v2_key` and `pass_word` still name a secret; bare `key`, `key_id`, `signature`, `session`, `nonce` and `salt` do not), such as the keyword arguments `startup_timeout=KERNEL_START_TIMEOUT` and `instructions=_STAGE1_INSTRUCTIONS`, are not treated as entropy findings. If a real credential
is ever committed, revoke it; removing it from the branch is not enough.

The fixture validator (#65) checks fixtures separately; this scan also reads fixture files
as plain text, so a key-like string in a fixture fails here too. The validator carries a copy
of the secret rules only (`src/jev_cookbook/fixtures/_scan.py`), not the notebook-output path,
account-name and notebook-layout rules, which have no meaning in fixture text. A test in
`tests/test_fixtures.py` compares the copied rule definitions and functions with
`tools/check_hygiene.py`, so changing a secret rule there without the copy fails the tests.

### Optional pre-commit

`.pre-commit-config.yaml` mirrors the CI checks (`ruff check`, `ruff format --check`, the
hygiene script, the recipe image-asset check, the catalog check). `pytest` runs only at push time, so commits stay fast.
`ruff format --check` also covers Python code blocks in `*.md` files, as in CI. `ruff check`
does not lint Markdown, so that hook is unchanged, and `.markdown` and `.mdx` files are left
out because `ruff format .` ignores them. It is optional:

```bash
pip install pre-commit      # in the same virtual environment as pip install -e ".[dev]"
pre-commit install --hook-type pre-commit --hook-type pre-push
pre-commit run --all-files  # run the commit checks once, now
pre-commit run --all-files --hook-stage pre-push   # include pytest
```

The hooks are local (`language: system`) and use the tools from your virtual environment,
so the pinned ruff version is the one CI uses. Run `pre-commit` with the project virtual
environment activated so the ruff pinned in `pyproject.toml` (the `dev` extra, the single source of
that version) is first on `PATH`: a stale global ruff (0.14.0 was
seen) reports `Failed to parse <file>.md` on Markdown files and, when run on `.`, silently skips
Markdown altogether, which gives a false pass. CI is unaffected because it installs the pinned ruff.

Dependabot (`.github/dependabot.yml`) checks Python dependencies and GitHub Actions weekly,
with at most three of its update pull requests open at once for each.

## Dependency policy

- **Core** (`dependencies`): only what every offline notebook run needs. Currently
  `numpy`, `matplotlib`, and `nbclient`, `nbformat`, `ipykernel` for executing notebooks.
  A new core dependency needs a reason in its pull request.
- **Extras** (`optional-dependencies`): anything only some recipes or contributors need.
  - `live`: `typesafe-sdk`, for opt-in live inference (`JEV_COOKBOOK_LIVE=1`).
  - `ml`: `scikit-learn` (bounded `scikit-learn>=1.7.2,<2`, see [Continuous integration](#continuous-integration)), for recipes that train baselines.
  - `dev`: `ruff` (pinned exactly, so new rules or formatter changes cannot break `main`
    without a code change; bump it deliberately in its own pull request), `pytest`, and
    `markdown-it-py` (pinned for the CommonMark docs-link checks and the recipe guard's fence reader).
- **No import-time side effects.** Importing `jev_cookbook` never touches the network,
  never reads an API key, and never imports `typesafe-sdk`. Code that needs the SDK
  imports it lazily, inside the live backend, and fails with a clear message when the
  `live` extra is not installed. A test enforces this for the package import.
- Recipes run offline with the core dependencies and the `ml` extra. CI installs `.[ml]` in the
  notebook job (before the network is cut), with the plotting stack pinned by
  `.github/constraints-notebooks.txt`; the `live` extra is never installed there. The `Tests` jobs
  install `ml` too (bounded, not pinned), so `helpers.py`, `build_fixtures.py` and a recipe's `tests/` may
  import scikit-learn, and `pytest` on a checkout needs `pip install -e ".[dev,ml]"` for the
  recipes that do. A recipe that needs any other extra needs the workflow's install line changed
  first (a foundation change; a
  recipe pull request cannot touch `.github/`). Bumping the constraints is a foundation change
  that re-executes every notebook ([notebook-ci.md](notebook-ci.md#pinned-plotting-stack)).
