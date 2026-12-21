# Notebook CI

What the `Notebooks` workflow (`.github/workflows/notebooks.yml`) and the `Scope` workflow
(`.github/workflows/scope.yml`) check on every pull request and every push to `main`, how, and
what they cannot see. It uses no secrets and never reaches the
TypeSafe API. Setup and the other checks are in [development.md](development.md); the recipe
contract is [CONTRIBUTING.md](../CONTRIBUTING.md).

## The checks

| Check name | Required | What it does |
| --- | :---: | --- |
| `Notebooks (execute)` | yes | One stable name that summarises the per-recipe jobs: green when discovery succeeded and every selected notebook passed (or none was selected). |
| `Notebook (<recipe>)` | no | One job per recipe folder (the names change with the recipes, so they cannot be required one by one). Executes the notebook offline, compares it with the committed one, scans the fresh copy. |
| `Notebooks (discover)` | no | Chooses the recipes to run and passes them on as a matrix. |
| `Fixtures (validate)` | yes | Every folder under `recipes/` must have a `fixtures/` folder and must pass the fixture validator. |
| `Scope (recipe pull requests)` | yes | The allowlist for recipe pull requests, in its own workflow (`scope.yml`). It runs on `pull_request_target` (opened, synchronize, reopened, edited), so the workflow file and the script both come from the base branch, and **re-runs when the description or the base branch is edited**, because it classifies a pull request by its closing references: a result that survived a later `Closes #N` would be stale. The `Notebooks` workflow does not re-run on edits. See "The scope check". |

Require all three named ones in branch protection, but they are not equivalent for a tool that also
judges current `main`: `Notebooks (execute)` and `Fixtures (validate)` have `push: branches:
[main]`, so they do appear, and must be `success`, on both a pull request head and on current
`main`. `Scope (recipe pull requests)` runs on `pull_request_target` only (see "The scope check")
and by design never appears on a commit of `main` — a commit lands on `main` only by merging a
pull request, and `pull_request_target` does not fire for a push. Treat it as required on the pull
request head only: pass `Notebooks (execute)` and `Fixtures (validate)` to
`tools/check_merge_readiness.py --require-check` (see [merge-readiness.md](merge-readiness.md)),
and pass `Scope (recipe pull requests)` to `--require-head-check "Scope (recipe pull requests)"`
instead — repeatable, judged on the PR head only, and fail-closed on anything other than a single
successful result there. Never pass `Scope` to `--require-check`, which also judges current `main`
and would fail forever. Reading the pull request head's own `statusCheckRollup` directly remains a
useful cross-check, not the only way to verify `Scope`. The other check names (`Lint
(ruff)`, `Catalog (README is current)`, `Tests (py3.10)`, `Tests (py3.14)`, `Hygiene (secrets and
notebook outputs)`) are unchanged.

### Verifying a change to `scope.yml`

An un-dispatched `pull_request_target` workflow is silent, not red: GitHub simply never creates a
run, so a broken trigger shows as a missing check rather than a failing one. `scope.yml` runs on
`pull_request_target` *from `main`* (see "The scope check" below), so any pull request that changes
it is judged by the base's old copy and cannot exercise its own change: a change to `scope.yml` is
only ever exercised once it is merged. That makes the check below standing, not one-time — it is
owed after every later change to this file, not only the first one.

The one-time bootstrap that this check replaces ran for #69. Points 1, 2 and 4 were observed on
**#123**, not #108: #108's own head (`7858419061573e451b421db2aa8aa2f03c16e5ab`) carries nine checks
in `statusCheckRollup` and no `Scope (recipe pull requests)`, and the only `Scope`-workflow runs from
#108's era (`37587384928`, `37587983071`) are `event: pull_request`, not `pull_request_target` — the
`pull_request_target` variant could only first dispatch once #108 merged. Points 1, 2 and 4 were
observed on #123's head `e4749b0ece56dfbe2f2cc726048f16cdee0abcb7` (runs `37764311231` and
`37764605320`, both `pull_request_target`, `SUCCESS`, the second a description-edit re-run) and again
on its final head `de70694a56920b55d2407e887631bf02a35c9fd8` (run `37774598404`). Point 3, as
written — a path rejected on a pull request's own `Scope` check — has **not** been observed on any
`pull_request_target` run: every `Scope` run on a #123 head printed `scope ok: ...`, and the only
`REJECT:` a `Scope` check has ever printed is a classification rejection with no path in it, on
throwaway PR #111 (run `37587738356`, `event: pull_request`, pre-#122 design). The only
`REJECT: <path>` lines in this repository's history come from a `push`-event run of the `Notebooks`
workflow's own scratch demo step (run `37581785708`, branch `scratch/ci-69-scope-demo`), not from a
`Scope` check on a pull request. Point 3 is therefore still to be observed on a real recipe pull
request.

1. a `Scope` run exists with `event: pull_request_target` (`gh run list --workflow Scope`);
2. that run's check appears on the pull request's **head commit**, under exactly the name `Scope
   (recipe pull requests)`, in `statusCheckRollup`;
3. a path outside the allowlist on that pull request is rejected (`REJECT:` with the path);
4. editing the pull request's description re-runs the check.

After any later change to `scope.yml` merges, the next recipe pull request's own `statusCheckRollup`
and its `Scope` run's log must be read directly — not the summary of the pull request that changed
`scope.yml`, and not that pull request's own `Scope` run, which (judged by the base's old copy) never
exercised the change at all:

1. a `Scope (recipe pull requests)` run exists on that recipe pull request's own head commit,
   `event: pull_request_target`, conclusion `SUCCESS`;
2. the `Fetch the pull request head (objects only)` step's log shows the fetch line as `scope.yml`
   reads it after the change — today that is
   `git --config-env=http.https://github.com/.extraheader=AUTH_HEADER` — and not the line it read
   before. This is what tells "the change is live" apart from "`main` had not updated yet when this
   recipe pull request ran"; a green check alone does not, since the base's old copy prints a green
   check too;
3. that same step actually fetched the pull request head — a `* [new ref] refs/pull/<N>/head ->
   pull/head` line, no `could not read Username`, no `403`/`Authentication failed` — rather than
   merely exiting 0, and the following `git cat-file -e "$HEAD_SHA^{commit}"` did not print
   `head ... is not fetchable`;
4. the `Check the allowlist` step then printed a real verdict computed from those objects (`scope
   ok: ...` or `REJECT: <path>`), not a skip, confirming the fetched objects were actually there to
   classify rather than the step having been short-circuited.

Until all four are observed for a given change, the allowlist is enforced by review only, exactly
as before any of this ran: a reviewer rejects a `.github/` or out-of-scope change in a recipe pull
request by hand, the same backstop named above for the allowlist generally.

## Which notebooks run

`python tools/notebook_ci.py matrix` lists the folders with a `notebook.ipynb`, `_template`
included. Planned catalog entries without a notebook add no matrix job, in either the original
track (01–60) or the multimodal track (61–100).

- **A push to `main`** runs the recipe folders changed since the previous tip of `main`
  (`github.event.before`) when the push touches nothing outside `recipes/<folder>/`, `README.md`
  and the test-module edits below (a recipe merge runs one notebook). It runs every notebook when
  anything else changed (shared code, tools, workflows, docs, the constraints file, anything a
  recipe reads). The diff is
  two-dot (`before..after`, the two trees). **A forced push is not trusted to say what changed**:
  GitHub sends the old tip as `before` (not zeros) and a three-dot diff would start from the merge
  base, so a rewound `main` selects nothing and a rewritten one selects the wrong folders. The
  workflow therefore runs every notebook when `github.event.forced` is true, and
  `matrix --push` also falls back to every notebook when `before` is not a commit in the clone (a
  first push) or is not an ancestor of the new tip (a rewind or a rewrite that `forced` somehow did
  not flag). `tests/test_notebook_ci_gates.py` pins a rewound and a rewritten `before`.
- **A weekly scheduled run** (Mondays, 04:17 UTC, on the default branch) runs every notebook. It
  exists so that a `main` run that was skipped, cancelled or lost, whose recipes the push selection
  would never revisit, is found within a week.
- **A manual run** (`workflow_dispatch`) has a `full` input. Left true (the default) it runs every
  notebook; false runs the recipe folders changed by the latest commit, by the same rule.
- **A pull request** runs only the recipe folders it changes, provided every changed path is inside
  a `recipes/<folder>/`, is exactly `README.md` or is a test-module edit (below). A recipe pull
  request is limited to that by the scope check, so one recipe's pull request does not re-run every
  published notebook. **The diff
  is taken against the first parent of the pull request's merge commit, not against
  `pull_request.base.sha`** (`matrix --merge-ref`, #248). `actions/checkout` on a `pull_request`
  event checks out `refs/pull/N/merge`; `base.sha` is the tip of the base branch from when the pull
  request was *opened*, so once the base branch has moved on it is an ancestor of the merge commit
  and `base.sha...merge` degenerates into "everything the base branch gained since": a recipe that
  merged meanwhile was re-executed on every later push (a `Notebook (<other recipe>)` row the
  branch does not contain), and a single later commit to `src/`, `tools/`, `tests/`, `docs/` or
  `pyproject.toml` selected every notebook on every open pull request. The first parent is the
  base the tree on disk was actually built on, so the diff is exactly what the pull request
  changes, and every rule above (shared code selects everything, `README.md` is exempt, a deleted
  notebook runs nothing) applies to that diff unchanged. `--merge-ref` always comes with
  `--pr-head` (the event's `pull_request.head.sha`), and `--head` is trusted to be the merge commit
  only if it has exactly two parents **and its second parent is that commit** (#316); for anything
  else the tool keeps `--base` and says why on stderr (that can select more than needed, never
  less). An empty `--pr-head` is a usage error (exit 2), and a `--pr-head` the clone does not have
  is reported as exactly that ("is not a commit in this clone"), not as a merge ref of the wrong
  shape: a shallow clone is the realistic way this optimisation would stop applying unnoticed. Two parents alone would not do: a pull request branch whose tip merged `main` into it has
  two as well, and its first parent is the branch's own previous commit, so the diff would leave
  out most of the change. This is also why the discover job's checkout names no `ref:` (it gets the
  merge ref), which `tests/test_notebook_ci_workflows.py` pins. To reproduce a selection locally,
  rebuild the merge: from a clone, `git checkout --detach origin/main && git merge --no-ff
  <pr-head>`, then `python tools/notebook_ci.py matrix --base <the PR's base.sha> --head HEAD
  --merge-ref --pr-head <pr-head>`;
  `tests/test_notebook_ci_gates.py` does exactly this against a temporary repository.
- **Test-module edits** are the one exception for repository code. A path counts only when it is
  `tests/test_<identifier>.py` (ASCII letters, digits and underscores, not starting with a digit) or
  exactly `tests/executor_budget.py`, and
  `git diff --raw --no-abbrev --no-renames --ignore-submodules=none -z` records it as `M` with mode 100644 on both sides and two non-zero object names of one full width.
  That diff must list exactly the paths of the name-only diff. Anything else selects every
  notebook: additions, deletions, renames, nested paths, other names under `tests/`, symlinks, mode
  or type changes, a record that does not parse and any disagreement between the two diffs. A diff
  that fails is still an error. Such an edit selects `_template` besides any changed recipes, as a
  smoke run of the executor and the template, and selects every notebook if `_template` has no
  notebook. The rule rests on the notebooks and the package not importing these modules, and
  does not check that. The exception covers test file paths only. It does not skip any other
  check, so the pytest jobs and the fixtures gate still run in full.
- A pull request that changes anything else (shared code, tools, docs, workflows, the template's
  neighbours) runs every notebook, because shared code can change any recipe's result. **That
  includes a docs-only foundation pull request**: any other path outside `recipes/` and `README.md`
  selects every notebook, `docs/**` included. This is an accepted cost (see "Run time and scaling"),
  because telling which documents a notebook reads would be a second source of truth to maintain.
- A change that only regenerates `README.md` still runs none, with no `_template` smoke run, and
  `Notebooks (execute)` is green.

Runs on `main` are never cancelled or replaced by a newer push (each push has its own concurrency
group), because the selection is relative to the previous tip: a dropped run would leave its recipes
unverified. A new push to a pull request cancels that pull request's older run.

A folder name that is not `NN-slug` or `_template` stops discovery: names go into a matrix and a
command line. The numeric prefix is zero-padded through `99`; `100-slug` uses three digits.

## Offline, with no key and no network

Each job installs the package with the `ml` extra (core dependencies plus scikit-learn, for the
recipes that train a baseline; Python 3.14) under `.github/constraints-notebooks.txt`, and then runs
`tools/execute_notebook.py` on a copy of the recipe folder, so the committed file is never
rewritten. Installation is the last step that may use the network, so installing an extra does not
weaken the sandbox. The `Tests shard N (py3.10)` and `Tests shard N (py3.14)` jobs install the
same `ml` extra (without the constraints, which the 3.10 floor cannot install), so a recipe's
`helpers.py` and `tests/` may import scikit-learn too;
[development.md](development.md#continuous-integration) says what the test jobs install and what
that means for a test's assertions. The `live` extra is never installed in a notebook job: a recipe
runs offline. A recipe whose README names any other
extra needs a foundation change to the install line first, because a recipe pull request cannot
touch `.github/`. Three layers keep the run offline, and the third is the one that
enforces it:

1. **No key, no live switch.** The executor strips every `JEV_COOKBOOK_*` and `TYPESAFE_*` variable
   from the kernel environment (case-insensitively), and CI sets none. This alone is not a network
   guard: a cell can set the variables itself.
2. **Python-level guard** (`tools/netguard/sitecustomize.py`, put on `PYTHONPATH`). Python imports
   it at start-up, in the kernel too. Any `connect`, `connect_ex` or `sendto` to a non-loopback
   address, and any name resolution of anything but `localhost` and loopback addresses, fails at
   once with `NetworkBlocked` (an `OSError`) saying that a recipe must run offline. Loopback and
   Unix sockets stay open because the kernel talks to the runner over loopback. **It is a readable
   error for an honest mistake, not a sandbox.** It is bypassable: `_socket.socket` used directly,
   `importlib.reload(socket)`, calling the unpatched method through `super()`, `sendmsg`,
   `getnameinfo`, native code that opens its own sockets, and a child process started without
   `PYTHONPATH` (or with `python -I`) all go past it. Do not rely on it for anything.
3. **OS-level guard: the enforcement.** The execute step runs inside a Linux network namespace
   (`unshare --net`) that has a loopback interface and nothing else, and drops root privileges
   inside it with `setpriv --no-new-privs`. The runner user has passwordless `sudo`, and without
   `no_new_privs` a cell could `sudo nsenter` back into the host's network namespace; with it `sudo`
   cannot gain root, so the cell has no way out. The namespace, not the Python guard, is what stops
   a cell from reaching the network: it stops every route above, `curl`, child processes and native
   code alike. The guard self-test step asserts that `no_new_privs` is set and that `sudo -n true`
   fails from inside the sandbox. The step before it runs a self-test in the same kind of namespace (an IPv4 connect, an
   IPv6 connect and a name lookup must all fail, loopback must work) and fails the job if the
   namespace is not isolating, so a guard that silently does nothing cannot pass.

The guard applies to replay, scripted and simulator recipes alike. The tests in
`tests/test_notebook_ci_netguard.py` run notebooks through the executor with the guard and show
the blocked attempts: a raw `urllib` call to `https://api.typesafe.ai/`, `socket.create_connection`
after the cell has set `JEV_COOKBOOK_LIVE=1` itself, and (when the optional SDK is installed) a
real `LiveBackend.decide` call. Each ends the executor with exit status 1 and the message
`network access is blocked while cookbook notebooks run in CI`.

The executor runs with the recipe folder as the working directory, as `execute_notebook.py` always
does.

## Protecting the checks from the notebook under test

The network guards stop a cell reaching the outside world; they say nothing about the checkout the
job runs in. Fix round 2 made the matching argument for the scope check ("a pull request cannot
edit the rule that judges it"); the notebook job has the same hole, by accident as much as on
purpose (a cell that saves a file with a relative path climbing out of the recipe folder silently
rewrites whatever it lands on).

Fix round 3 tried to close it by copying `tools/check_notebook_fresh.py`, `tools/check_hygiene.py`
and the committed notebook out of the checkout before execution, and running the checks against
those copies afterwards. **That did not hold.** The kernel still ran as the runner user (`setpriv
--reuid="$(id -u)"` only drops privileges inside the network namespace, not filesystem
permissions), which owns `$RUNNER_TEMP`, the checkout and the interpreter's site-packages alike,
and the kernel's working directory was a sibling of the frozen copies under `$RUNNER_TEMP`, so a
cell could reach them with no environment variable needed — `pathlib.Path.cwd().parents[1] /
"frozen"` — and overwrite either script or heal the committed notebook before it was compared.
`git status --porcelain` only ever looked at the checkout, so none of that was visible to it. The
fix round 4 review reproduced the whole bypass end to end.

**The enforcement is a uid boundary, not a copy.** The `Notebook (<recipe>)` job creates a
dedicated, unprivileged user, `nbrunner` (`sudo useradd -M -s /usr/sbin/nologin nbrunner`), and
runs the kernel as that user inside the existing network namespace (`setpriv --no-new-privs
--reuid=nbrunner --regid=nbrunner --clear-groups`), with `python -s` (no user site-packages) and
`PYTHONNOUSERSITE=1` in its environment (belt and braces: `-s` does not reach the separate
`ipykernel` subprocess the kernel spawns, but the environment variable does). `nbrunner`'s own
`$HOME` and its scratch copy of the recipe both live under `/srv/nbrun`, outside the runner's own
`$HOME` entirely (fix round 5, A5 suggestion 2) — the earlier shape put them under `$RUNNER_TEMP`,
a child of the runner's `$HOME`, which bought `nbrunner` traversal into it with `chmod o+x "$HOME"`
for that one subdirectory alone, plus `chmod o+rx "$RUNNER_TEMP"` besides; moving the scratch tree
outside `$HOME` narrows what that one remaining `chmod o+x "$HOME"` is for down to the checkout
alone (`$GITHUB_WORKSPACE` is itself a child of `$HOME` on a hosted runner, which `nbrunner` must
still be able to *read*, so that traversal cannot be removed, only narrowed). What `nbrunner` can
and cannot write:

* **Can write:** only its own copy of the recipe folder (`/srv/nbrun/run/<recipe>`), created and
  `chown`-ed to it before execution, mode `700` so nothing else — the runner user included — can
  read or write it either.
* **Cannot write:** the checkout (`$GITHUB_WORKSPACE`, so neither `tools/check_notebook_fresh.py`,
  `tools/check_hygiene.py` nor the committed `recipes/<recipe>/notebook.ipynb`), the interpreter's
  site-packages (so it cannot drop a `sitecustomize.py` that every later `python` would import,
  including the checks run after it), or anything under the runner's own `$HOME` (so it cannot
  drop a `usercustomize.py` there either — its own `$HOME` is `/srv/nbrun/nbrunner-home`, a
  separate, empty directory it owns, passed explicitly, never the runner's).

A self-test step proves this before the notebook runs, rather than assuming it: as `nbrunner`, it
asserts (`test -w`) that site-packages, the checkout (including `tools/`), the committed notebook
and the pinned constraints file are **not** writable, and that the recipe copy **is**. The checks
afterwards read the checkout directly — no copy is needed any more, because the checkout is
unwritable by the kernel by construction, not merely by a freeze step's foresight.

**A detached process is a second route to the same place, and the uid boundary alone does not
close it.** A cell can start a process that outlives the kernel (`setsid`, a double fork, `&
disown`); stray processes survive step boundaries within a job, so one could still be running after
the executor exits, free to rewrite the recipe copy's `notebook.ipynb` — the one file `nbrunner`
legitimately owns — before it is read back. Fix round 4 closed this with a `Kill any leftover
nbrunner processes` step run between execution and the read; **fix round 5's review defeated that
by timing, not by evasion**: the executor's single write to `notebook.ipynb` and the `pkill` step
that followed it were about 455 ms apart, and a `setsid`'d grandchild that *keeps rewriting* the
file in a 5 ms loop — rather than sleeping once and writing once, the only shape the fix round 4
proof exercised — holds the file at the committed bytes continuously, so it is never the fresh
copy except for the few milliseconds after each of the executor's own writes. `pkill` reaching such
a process (which it does, and still does) says nothing about whether it reaches it *before* the
next read, and the measured margin said it did not.

**The fix has two layers, and the first one alone was not enough — found by this round's own
throwaway-PR proof, not assumed.** The execute step's `unshare` already creates a network namespace
(`--net`); it now also creates a PID namespace (`--pid --fork --mount-proc`), so the sandboxed
`python` (`tools/execute_notebook.py`) becomes PID 1 of its own process tree. When PID 1 of a PID
namespace exits, the kernel reaps every other process still in that namespace — there is no step
boundary and no window of any size for a leftover process to run in *after* that exit. A self-test
(`Prove a PID namespace leaves 0 survivors, even a looping rewriter`) proves exactly this in
isolation: raise a looping, `setsid`'d rewriter inside the same shape of namespace, and nothing of
it survives once the namespace's own PID 1 exits, no `pkill` involved.

**That guarantee is about the namespace exiting, not about the executor's own write being final —
and those are different moments.** Running the fix-round-4 attack cell's upgraded form (a 5 ms
rewrite loop, not a one-shot sleep-then-write) against the namespace alone, on a real throwaway pull
request, the grandchild still won: nbclient shuts the kernel down, `execute_notebook.py` writes
`notebook.ipynb`, and *then* the Python process itself has its own interpreter shutdown to get
through before it actually exits and the namespace reaps everything — a gap of a few milliseconds
that a 5 ms loop has good odds of landing inside. The namespace closes the race *after* the
executor's process is gone; it says nothing about what else might still run in the moments before
that, during the executor's own write and shutdown.

**The second layer closes that gap from inside the executor itself.**
`tools/execute_notebook.py`'s `execute()` calls `require_pid_namespace_if_demanded()` and then
`kill_everyone_else_in_my_pid_namespace()` immediately before writing the result. Both are gated on
`in_an_isolated_pid_namespace()`, which checks two things, not one (#108 fix round 6, A6 suggestion
S1 / B6 suggestion 2): `os.getpid() == 1` alone is also true for PID 1 of a container, and for
`unshare --pid --fork` run *without* `--mount-proc`, where `/proc` still views the *host's*
processes; the function also requires `os.readlink("/proc/self") == "1"`, which only holds once the
namespace's own procfs is actually mounted. Outside such a namespace — a local run, or any test
that calls `execute()` directly — both calls are no-ops.

The execute step sets `JEV_COOKBOOK_REQUIRE_PID_NAMESPACE`, which turns that gate from an inference
into a demand: `require_pid_namespace_if_demanded()` raises `PidNamespaceNotActive` — before
anything is written — if `in_an_isolated_pid_namespace()` is not true, and otherwise prints
"pid namespace: active", which the workflow step's own log is grepped for right after the run
(#108 fix round 6, B6 M1); a configuration that silently loses the namespace, or a refactor that
stops printing the line, fails the step even in the case where the executor's own exit code alone
would also have caught it. `kill_everyone_else_in_my_pid_namespace()` then signals every other
non-zombie process still in the namespace and confirms, by re-checking, that none remain before
returning; it raises a plain `RuntimeError`, uncaught by anything in this tool, rather than
guessing if one will not die in time. With both layers in place, the same attack cell's write race
is: kill everything else, confirm nothing survives, *then* write — nothing is left alive to race
the write at all, rather than merely being guaranteed dead sometime after the process exits.

**Either raise leaves the notebook unchanged, and the executor's own exit status is nonzero either
way — making that status reach the step is the workflow's job, not the executor's.** The execute
step pipes the executor through `tee` so the grep above has a file to read, and declares
`shell: bash` (#108 fix round 7, A8 M1), so GitHub runs the step as `bash --noprofile --norc -eo
pipefail {0}` instead of its default `bash -e {0}`. A pipeline's exit status is otherwise its last
command's — `tee`'s, always 0 — regardless of what the executor did; before this round, a
`kill_everyone_else_in_my_pid_namespace()` raise *after* the confirmation line was printed left the
step green on the still-committed, never-executed notebook, because the grep for that line still
passed and nothing else read the executor's exit code. With `pipefail` set, the executor's exit
code reaches the step whichever of the two layers above raised, and whenever in the run it happens.

**`pkill -9 -u nbrunner` stays, as a further backstop beyond both layers, not the defence.** It
still runs immediately after execution (a separate self-test, `Prove a detached nbrunner process
can be fully killed`, still proves it reaches a one-shot detached process when given one) and still
fails the job loudly if it ever finds a survivor — but by the time it runs, the notebook has already
been read back, after the executor's own kill-and-confirm step, so a survivor at that point would
mean both of the layers above are broken, not that the notebook is at risk from what this backstop
might still catch.

**The committed notebook is read with `git show HEAD:recipes/<recipe>/notebook.ipynb`, not from the
working tree**, as a second, independent layer on top of the uid boundary: even if the boundary or
the `git status --porcelain` assertion were ever wrong, the comparison still reads the actual
committed blob rather than whatever file happens to sit in the checkout at that point. `git status
--porcelain` right after execution stays as a backstop on the checkout generally, in case the uid
boundary is ever wrong; it was never the mechanism that makes the comparison itself trustworthy,
and the `git show` step above no longer depends on it being one.

**What this does and does not cover.** The uid boundary is a Linux uid: `nbrunner` cannot write the
checkout, the interpreter's site-packages or the runner's `$HOME`, under any path, however it is
reached — directly from a notebook cell or from a function called at import time from `helpers.py`.
A process that outlives the kernel is a *different* route, covered by the PID namespace above, not
by the uid boundary itself — the two sections above describe which layer closes which route; naming
only one and crediting it with both was itself fix round 4's gap. Neither covers, and nothing here
claims they cover: a vulnerability in the kernel or the Python interpreter itself that lets
`nbrunner` regain the runner's uid (`--no-new-privs` and the dropped `sudo` access narrow this, they
do not eliminate the general case); a notebook that passes a validated-looking fixtures path the
fixture validator never saw (see "`get_backend(fixtures=...)` and the fixtures gate" below); or
anything about the quality of the notebook's own logic, which review covers, not CI. Do not
describe any layer here as "unbypassable" — say what it is (a uid boundary, a PID namespace, a
process-kill backstop, a second read path) and what it stops, the way this section tries to.

**Nor does any of this reach the test jobs.** A recipe ships its own `recipes/<slug>/tests/` (and
may ship a `recipes/<slug>/conftest.py`), and `pyproject.toml`'s `testpaths` runs them in
`Tests shard N (py3.10)`/`Tests shard N (py3.14)` as the runner user, with network access and
write access to that job's own checkout — outside the uid boundary and the PID namespace described
here entirely, which exist only inside the `Notebook (<recipe>)` job. The blast radius is small
(no secrets, `contents: read`, an ephemeral runner, and recipe-authored tests running is the
design, not an accident), and the scope check — not this workflow — is what limits a recipe pull
request to its own `recipes/<slug>/` path in the first place.

The documented local commands in [development.md](development.md#running-ci-on-one-recipe) mirror
the real boundary where that is practical (it needs `sudo` and a spare system user) and say
plainly where the local, no-`sudo` variant is weaker.

**None of this protects `notebooks.yml` itself from the pull request it is judging.** It runs on
plain `pull_request`, so a recipe pull request supplies the very workflow file that runs this job,
and could in principle neuter the staleness step the same way the workflow file comment above
"Reviewers still reject any `.github/` change" describes for the scope check's own history. The only
automated thing that stops a recipe pull request from doing that is `Scope (recipe pull requests)`
(see "The scope check" below), which rejects any path outside `recipes/<slug>/` and `README.md`,
`.github/workflows/notebooks.yml` included — `notebooks.yml`'s own sandboxing is therefore only as
trustworthy as `Scope` being wired into branch protection and actually running (see "Verifying a
change to `scope.yml`"); until then, a reviewer rejecting a `.github/` change by hand is what
stands behind it.

### `get_backend(fixtures=...)` and the fixtures gate

`Fixtures (validate)` validates every file under `recipes/<recipe>/fixtures/`; nothing in this
workflow or in `jev_cookbook` requires a notebook's `get_backend(fixtures=...)` call to point
inside that folder. The uid boundary makes `/srv/nbrun/run/<recipe>` (nbrunner's writable copy)
the only place a notebook cell could stage a file at execution time, but that is a weaker
guarantee than it sounds (#108 fix round 7, B8 suggestions 1 and 2, demonstrated in review): the
copy's own `fixtures/` subfolder is inside that writable tree, so a cell can write an unvalidated
file there and call `get_backend(fixtures=...)` against it in the very same run — the committed
and fresh runs stage it identically, so the staleness check does not catch it either. The same
copy holds the recipe's `helpers.py`; a cell that rewrites it mid-run changes what later cells in
that same run import, with nothing here checking that the code which produced the committed
outputs is the code committed. **What this boundary actually guarantees: the staged file or the
rewritten module never leaves the discarded copy and never becomes a committed, reviewable
artifact — a path elsewhere in the checkout is read-only, and a path outside the copy entirely is
unreachable.** It protects `Fixtures (validate)` and the other jobs from a notebook that tries to
reach outside its own sandbox, not the notebook's own copy of itself from the notebook; catching
either case inside the run is for a human reviewer reading the notebook's cells, not this
mechanism. **This does not hold locally at all**, where a notebook's author runs as their own user
and can point `fixtures=` at any file on disk they own, validated or not. The shared-code half (a
runtime check that `get_backend` refuses a fixtures path outside the recipe's own `fixtures/`)
belongs to the fixtures backend itself (#65/#66), not to this workflow.

### The first code cell and matplotlib's font cache (#287)

`Notebook (<recipe>)` used to fail now and then with "cell 2 (setup) wrote to stderr", on
unrelated pull requests and on `main`, on identical inputs (recipes 37, 17 and 46 were seen). Cell
2 is the first code cell, whose imports load matplotlib. The kernel's `$HOME` in the sandbox is a
new, empty directory on every job, so matplotlib has no font cache and builds one at that first
import; while it builds, it arms a 5-second timer that logs "Matplotlib is building the font
cache; this may take a moment." to stderr if the build is still running (`font_manager.py`,
`FontManager.__init__`). Whether the build outlasts five seconds depends on how loaded the runner
is, which is why the outcome varied. The notice is accurate and the cell did nothing wrong, so the
stderr rule is unchanged and nothing is allowlisted. `tools/execute_notebook.py` instead builds
the cache before the kernel starts (`warm_font_cache`: a separate process with exactly the
kernel's environment, hence the same cache directory), so no cell ever builds it.
`tests/test_new_recipe.py` reproduces the failure with the timer shortened to zero and an empty
cache (the control), and shows the same notebook passing once the executor warms the cache first.

The warm-up never fails the run, but it is not silent: if it times out, cannot start or exits
non-zero, the executor prints one line on its own stderr saying so ("font-cache warm-up exited
with status 1: ...", with the last line the child wrote, redacted), so a cache that did not get
built is visible in the log the next time this flakes (#316). Its interpreter runs with `-s`, like
the sandbox's own `python -s tools/execute_notebook.py`.

When a cell does write to stderr the executor now prints what it wrote, redacted (POSIX, Windows
and UNC absolute paths, including ones with spaces, and long unbroken runs replaced) and bounded
(8 lines, 600 characters), so the log is enough to diagnose it. Every line of that excerpt starts
with `  | `: the text is a cell's, the log is scanned by the Actions runner for `::` workflow
commands, and the runner ignores leading whitespace, so indenting alone would not stop a line such
as `::warning::...` from being run (#316). The text is a diagnosis aid, never a licence: it is not
matched against anything.

## The staleness check

`python tools/check_notebook_fresh.py <committed> <fresh>` compares the notebook in the repository
with the one the job just produced from scratch. Exit 0 means they agree. The rules, in order:

1. **Failures in either file.** Any output with `output_type` `error` (what a cell tagged
   `raises-exception` commits; the executor exits 0 for such a cell, so the check must catch it) and
   any `stderr` stream output are problems, in the committed notebook and in the fresh one, even
   when the two are identical. So is a cell tagged `skip-execution`: it is nbclient's own default
   for `skip_cells_with_tag`, `tools/execute_notebook.py` does not change it, and a cell with this
   tag is never executed at all, so whatever it commits (fabricated or merely stale) survives
   unchanged into the "fresh" copy and a presence-only, or an equality-only, comparison would call
   the two sides a match. The tag is rejected outright, whether or not the cell has any output.
2. **One normalisation.** Every `outputs[*].data["image/png"]` and `["image/jpeg"]` value is replaced
   by a marker, so a figure must be present on both sides in the same place. Nothing else is normalised. The rest of
   the two notebooks, parsed as JSON, must be equal: sources, ids, metadata, execution counts,
   `text/plain`, streams, tables, every other output type (including `image/svg+xml`). The executor makes these byte-stable (`coalesce_streams`, no timings, fixed
   metadata, LF); differences are reported as `notebook.cells[i].outputs[j]...: committed X, fresh
   Y`, at most a dozen.
   Separately, the number of outputs holding a non-empty `image/*` value (PNG, JPEG or SVG) may not
   be lower in the fresh run than in the committed notebook (`image outputs dropped: N committed, M in
   the fresh run`, #655); the command line always prints both counts.
3. **The figures are compared by what they show.** PNG and JPEG bytes differ with the matplotlib version, the
   platform even at one version, and the pixel size, so equal bytes are not required, but ignoring the
   images would let a changed teaching chart pass. Each pair is therefore compared as follows
   (`compare_png`):
   - equal bytes are equal;
   - otherwise both images are flattened onto white, their aspect ratios must agree within 8%, and
     both are shrunk with a box filter to a fixed grid of 64 by 48 cells, so the pixel size does not
     matter;
   - a cell is *unmatched* when no cell of the other image within one cell of it (a 3 by 3 window) is
     within 30 of 255 in every colour channel. The window forgives what rendering does: edges move by a
     pixel or two and the plot area rescales by a few percent, which leaves a thin line of unmatched
     cells along every hard edge;
   - the figures differ when a 2 by 2 block of cells is unmatched, in either direction. A line along an
     edge is never a block; a changed bar or a recoloured highlight is, and so is a changed heat-map
     cell when the cell is larger than a 2 by 2 block of the grid (a 3 by 3 confusion matrix: yes; a
     20 by 20 heat map: no).

   The constants (`GRID`, `SHIFT`, `LEVEL`, `ASPECT_TOLERANCE` in `tools/check_notebook_fresh.py`)
   were calibrated on the template's two figures drawn by two matplotlib versions (3.10.9 on Python
   3.10 and 3.11.2 on Python 3.14, whose confusion matrices differ in pixel size, 664 by 600 against 647
   by 602) and on probe charts drawn with the cookbook's own plotting functions, at two versions each.

| Probe, drawn at both versions | Unmatched 2x2 blocks | Result |
| --- | ---: | --- |
| same chart, other version (9 bar and heat-map charts, the template's two figures) | 0 | match |
| same charts at 72, 100, 131 and 200 dpi (tests) | 0 | match |
| a bar moves by 5, 8, 10, 15 percentage points | 5, 13, 19, 42 | differs |
| the highlighted option changes | 206 | differs |
| a heat-map count moves to another cell | 360 | differs |
| a diagonal heat-map count changes | 615 | differs |
| a bar moves by 2 or 4 percentage points | 0 | passes |
| one word of the title changes | 0 | passes |

**What the figure comparison cannot see.** It compares areas of colour, not text, and it forgives
anything thin by construction (the 3 by 3 window and the 2 by 2 block rule). These pass undetected:

- a changed title, axis label, tick label or in-cell number that does not change a coloured area;
- a bar that moves by a few percentage points (less than about 5% of the plot height);
- **a moved or reshaped line or curve**, such as a recall curve moved by a few hundredths;
- **a moved reference or threshold line** (`axvline`, `axhline`, the `chosen` marker of
  `plot_threshold_sweep`, the `reference_risk` line of `plot_risk_coverage`): a threshold line moved
  from 0.5 to 0.6 and a reference risk moved from 0.10 to 0.15 both pass;
- **moved markers and scatter points**: 30 of 300 points shifted by 1.5 standard deviations passes,
  and a marker moved by 10% of the axis passes;
- **a moved legend or small box** can pass, including a score legend moved from the lower-right
  to the upper-right corner. Compare the saved PNGs when reviewing a legend placement change.
- **a small heat-map cell**: one cell of a 20 by 20 heat map changed from v to 1-v passes;
- any change smaller than a 2 by 2 block of the grid (about 3% of the figure's width and 4% of its
  height).

A line chart is therefore guarded mainly by the exact comparison of the text outputs, not by the
picture. A recipe that draws a curve, a threshold or a reference line should also print the numbers
it plots (rounded: a full-precision `repr` of a transcendental result can differ in the last digit
between operating systems), so a stale chart arrives with stale text. A different library
version that moves things by more than a cell, or a larger change in font metrics, would show as a
difference and need a regenerated notebook. `tests/test_notebook_ci_fresh.py` pins the title,
small bar move, threshold line moved from 0.5 to 0.6, and moved score legend
(`test_known_limits_small_changes_are_not_seen`,
`test_known_limits_a_moved_threshold_line_is_not_seen`,
`test_known_limits_a_moved_score_legend_is_not_seen`). If one starts to fail, the comparison got
stricter and this list needs updating. The scatter, 20 by 20 heat-map and reference-line cases above
were measured with probe charts (an independent review, across four environments), not pinned.
The check is a second line behind the text outputs: a number shown in a table or a printed line is
compared exactly, so a stale chart usually comes with stale text too.

4. **Output size.** The outputs of all the cells together, each serialised as compact JSON with its
   base64 images, may weigh at most `MAX_OUTPUT_BYTES` (2 MiB = 2,097,152 bytes) per notebook,
   checked on both files (this runs in the `Notebook (<recipe>)` job, not in Hygiene). The
   notebooks on `main` weigh at most about 0.2 MiB. The cap stops a recipe from embedding
   full-resolution inputs, which would also bloat every diff. **What a displayed fixture weighs
   depends on its pixels, not on its file.** Displaying a `PIL.Image` makes IPython re-encode the
   decoded pixels as both a PNG and a JPEG, and a lossless PNG of photographic or noisy pixels is
   large. Measured (base64, both encodings): a 384x320 flat-shape JPEG of 10.6 KB displays as
   91.7 KB (8.6x); a 1280x720 flat PNG of 7.2 KB as 89 KB (12x); a 1024x768 photo-like JPEG of
   52 KB as 1.13 MB (22x); a 1280x720 noisy JPEG of 120 KB as 1.98 MB (16.5x, almost the whole cap
   for one frame). `IPython.display.Image(filename=path)` embeds the file's own bytes once under
   its own MIME type: 160 KB for that 120 KB frame. So **display a fixture with
   `IPython.display.Image(filename=path)`**, or call `Image.thumbnail((640, 640))` on a copy of a
   `PIL.Image` first (the same frame is then 495 KB). `tools/check_recipe_assets.py` limits the
   fixture files themselves; see [fixtures.md](fixtures.md#image-fixtures).
5. **Embedded images obey the metadata rules.** Pixels are compared by what they show, which cannot
   see EXIF, GPS or a local path in the bytes, and a committed output made from an unstripped
   source would otherwise survive a fresh run on the stripped asset. So every `image/png` and
   `image/jpeg` output in either file, and every `data:image/...;base64` URI in an output, is held
   to the rules of `tools/check_recipe_assets.py` (`embedded_image_problems`): a JPEG may hold only a
   plain JFIF header, a PNG only the chunks listed in [fixtures.md](fixtures.md#image-fixtures) plus
   a short `tEXt` `Software` line, which matplotlib writes. Size and pixel limits do not apply.
   An output image of any other type (`image/gif`, ...) is a problem. A Markdown or raw cell with an
   attachment or a `data:image` URI is a problem; link `assets/x.png` instead.

**JPEG outputs are normalised, not rejected.** A JPEG's bytes depend on the libjpeg that Pillow
bundles, so comparing them byte for byte would make the check depend on the runner. And Pillow
displays every `PIL.Image` as both `image/png` and `image/jpeg`, so rejecting `image/jpeg` would
forbid showing a fixture at all. Rule 2 therefore replaces `image/jpeg` values with a marker just as
it does `image/png`, and rule 3 compares each pair of JPEGs by what they show (`compare_png` decodes
either format). The markers are `<image/png: present>` and `<image/jpeg: present>`: an image of
each type must be present on both sides in the same place. `image/svg+xml` and every other image
type remain compared byte for byte.

`tests/test_notebook_ci_fresh.py` covers JPEG normalisation (a re-encoded JPEG passes, a changed one
is stale, a missing one is stale) and the output cap (a notebook just under and just over it).

When the check fails, run `python tools/execute_notebook.py recipes/NN-slug` and commit the result.

## Fixture validation

`python tools/notebook_ci.py fixtures` calls `jev_cookbook.fixtures.validate_recipe` for every
folder directly under `recipes/`, in sorted order and in one Python process, with no interpreter
per recipe and no change of working directory. `--root` selects the repository root whose
`recipes/` folder is validated, and it defaults to the root of this checkout. The package is
imported only by this command, so `matrix` needs nothing installed.

For a valid recipe the message matches `python -m jev_cookbook.fixtures validate recipes/<folder>`,
including the mode (`replay` or `scripted`). Each problem starts with its recipe-relative file
path, because the absolute root is removed from the start of the problem text. A path inside an
error message, such as a root embedded in an asset error, can stay absolute. The validator's
warnings go to this process's stderr, outside the folder's block of output.

An ordinary exception or `SystemExit` fails that recipe, and its diagnostic is this process's
traceback. This covers a failed import of the package, the validator itself, and the formatting
of its report, so a report that cannot be formatted fails the recipe in the same way. The
remaining folders are still checked and counted. `KeyboardInterrupt` is never caught and ends
the run.

A folder with no `fixtures/` folder fails, although `validate --all` skips such a recipe without
a word. An empty `recipes/` directory fails too. A scripted recipe, with empty `replay_keys` and
no `responses.json`, validates as `scripted`. Malformed or drifted responses files fail as the
validator defines ([fixtures.md](fixtures.md)).

## The scope check

`tools/check_recipe_scope.py` is the allowlist from [CONTRIBUTING.md](../CONTRIBUTING.md),
enforced. It runs on `pull_request_target`, so GitHub runs the workflow file of the **base branch**
and the job checks out the base commit for the script: a pull request, even one that edits
`.github/workflows/scope.yml` or `tools/check_recipe_scope.py`, is judged by the base's copy. (Under
plain `pull_request` the workflow file comes from the pull request itself, so a recipe pull request
could replace the step with `exit 0` and get a green check under the required name; that is why this
is not `pull_request`.) The job is built so that the base context is safe: `permissions: contents:
read` and no secret; the pull request head is fetched as git objects (`refs/pull/N/head`), never
checked out, and the script reads only git objects of `--base` and `--head`; `persist-credentials:
false`, and the token reaches one `git fetch` only. **No step may run, install, import or source a
file of the pull request.** Because the workflow file is read from the base branch, a change to
`scope.yml` takes effect only once it is merged.

**Reviewers still reject any `.github/` change in a recipe pull request by hand.** The scope check
rejects it too (it is outside `recipes/<slug>/`), but the check is one safeguard, not the only one,
and a change to a workflow or the tooling must be a foundation pull request.

```bash
python tools/check_recipe_scope.py --base origin/main --head HEAD \
    --branch recipe/01-sentiment-classification --body-file pr-body.txt
# --repo DIR         git directory (default: current)
# --github-repo O/N  repository that issue references are matched against (default Jev-Engineering/cookbook)
```

Exit 0: accepted (a recipe pull request inside the allowlist, or a foundation pull request, which is
not subject to it). Exit 1: one `REJECT:` line per problem. Exit 2: the check could not run (an unknown
ref, an unreadable body, an unreadable diff); it fails closed.

- **Which kind.** A recipe pull request has both markers: branch `recipe/<slug>` and a closing
  reference (`close`, `closes`, `closed`, `fix`, `fixes`, `fixed`, `resolve`, `resolves`, `resolved`,
  with an optional colon, then `#N`, `owner/repo#N` or an issue URL; one inside a fenced code block
  or an inline code span or HTML comment does not count, as GitHub links nothing written in any
  of them) to an issue of this repository assigned to a recipe in the trusted base catalog.
  The recipe-issue set comes from assigned positive `issue` values in `catalog/recipes.json`
  at `--base`, independently of recipe ranks. Neither marker: a foundation
  pull request. Only one: rejected. Closing any other issue of this repository as well, or closing
  two recipe issues: rejected. The branch slug must exist in the base catalog, have an assigned
  issue, and match the sole closing reference. Unknown or unassigned slugs fail closed, including
  a `recipe/` branch for any entry with `issue: null`. Assignments in the head
  catalog do not authorize a recipe pull request. A foundation branch with `Closes #61` remains
  foundation work while issue 61 is not assigned to a catalog recipe; a rank of 61 does not assign
  that issue.
- **Paths and modes**, on `git diff --raw -M -z base...head` (modes and types, not just names; both
  sides of a rename are checked). Every path must be under `recipes/<slug>/` or be exactly `README.md`.
  Inside the folder a deletion is allowed (it has no resulting mode, whatever the deleted entry was);
  an addition must be `100644`; a modification and both sides of a rename must be `100644`; a type
  change, symlink (`120000`), submodule (`160000`), mode change or any other status is rejected.
  `README.md` may only be modified from `100644` to `100644`.
- **Images.** An addition, modification or rename whose resulting path ends in an image suffix
  (`.png`, `.jpg`, `.jpeg`, `.gif`, `.webp`, `.svg` and the other image suffixes listed in
  `IMAGE_SUFFIXES`, in any case) must be under `recipes/<slug>/assets/`. Anywhere else in the
  recipe folder (`helpers/`, `fixtures/`, `tests/`, the root, a nested `.../assets/` that is not
  directly the recipe's) is rejected; deleting a misplaced image is allowed. The path is all this
  check can see (it reads no file contents): format, size, metadata and an image hidden under
  another name are `tools/check_recipe_assets.py`'s job, in the `Hygiene (secrets and notebook
  outputs)` check ([fixtures.md](fixtures.md#image-fixtures)).
- **README content**, only once no path was outside the allowlist (so a malformed catalog edit gets the
  path diagnostic, not a crash): the head `README.md` must equal
  `render(<base README.md>, <head catalog/recipes.json>)` byte for byte, using `render` from
  `tools/render_catalog.py` with the head's `recipes/` tree deciding which recipes are published.
  The base README, not the head's own, is rendered, so a prose or marker edit outside the generated
  regions is rejected. **`tools/render_catalog.py` and this check disagree about what "published"
  means**: the renderer (run locally, by an integration worker) reads the working tree, this check
  reads the head commit. Running the renderer with an uncommitted second recipe folder present, then
  committing and pushing, produces a README the renderer accepted (`--check` passes locally) but
  this check rejects — as a `README.md:` diagnostic, since that is the only path difference it can
  see; committing every recipe folder before rendering avoids it (#108 fix round 5, B5 review).
- Everything is read from git objects of `--base` and `--head`, not from the working tree.

`tests/test_notebook_ci_scope.py` builds throwaway repositories and covers every excluded class: another
recipe's folder, a root file, `docs/`, `tests/`, `src/`, `tools/`, `catalog/` (also a malformed one),
`.github/`, `orchestration/`, `pyproject.toml`, files directly under `recipes/`, a folder that only
starts like the slug, a second recipe folder, README prose, a README marker, a generated row, an
extra newline, a README rendered from the head instead of the base, a mode-only README change, a
README type change, a README deletion or rename, a rename out of (and into) the folder, deletions
outside it, symlinks, submodules, new executables, mode and type changes inside the folder, and every
mis-tagged branch.

## Pinned plotting stack

The notebook job installs under `.github/constraints-notebooks.txt`, which pins `matplotlib` and
`numpy` (and the libraries matplotlib pulls in: `pillow`, `contourpy`, `cycler`, `fonttools`,
`kiwisolver`, `packaging`, `pyparsing`, `python-dateutil`, `six`) and the kernel and ML stack (`ipykernel`, `ipython`,
`jupyter_client`, `nbclient`, `nbformat`, `scikit-learn`, `scipy`) to the versions the committed
template outputs were produced with. Without it every job would take the latest release, and a
release that changes a `repr`, prints a warning to stderr, or moves figure geometry by more than a
grid cell would turn every notebook red at once on `main`. `pyproject.toml` does not pin these: its
core dependencies are unbounded, and only the `ml` extra's scikit-learn is bounded, not pinned. The
constraints apply to the notebook execution job only.

**Authors install with the same file.** Text outputs are compared exactly against CI's pinned
stack, so a recipe author runs `pip install -e ".[ml]" -c .github/constraints-notebooks.txt`
(Python 3.14) before executing a notebook and committing its outputs; the template README and
[recipe-template.md](recipe-template.md) say so. The constraints file cannot be installed on the
package floor, Python 3.10 (`numpy==2.5.3` needs Python 3.12 or newer): committable outputs are a
3.14 activity, not merely a `pip install -c` one.

**Bumping the constraints is a foundation change** that re-executes every notebook: change the
file, run `python tools/execute_notebook.py recipes/<folder>` for each folder in an environment
with the new versions, commit the regenerated notebooks in the same pull request, and read the
freshness check's output. A change to the file counts as "anything else", so it runs every notebook.

## Installation choices (#841)

`Lint (ruff)` runs on Python 3.14, reads the `ruff==X.Y.Z` pin from the `dev` extra in
`pyproject.toml` with `tomllib` and installs just that Ruff version, so the job does not need the
development environment. The `dev` extra must hold exactly one literal `ruff==X.Y.Z` entry,
lowercase and without spaces. The job fails with `the dev extra must name ruff exactly once, found N`
when the count is not one, and with `ruff must be pinned as ruff==X.Y.Z, found '<entry>'` when the
entry is not that exact form. It still runs both `ruff check .` and `ruff format --check .` on the
whole tree.

The `Notebook (<recipe>)` and `Fixtures (validate)` installs pass `--no-compile`, so pip skips its
eager bytecode step. The notebook job locks the tree down before execution, so the unprivileged
kernel user cannot persist bytecode in site-packages. The executor, the font cache warm-up child
(`warm_font_cache` in `tools/execute_notebook.py`) and the kernel are separate Python processes,
and each may recompile its imports in memory. Time whole jobs, imports and execution included, and
not only the Install step. Keep the flag only while whole-job time shows it helps.

Runner steps after the kernel and its namespace have ended may write caches under runner
permissions (umask). Nothing depends on those writes.

The UID self-test finds site-packages with a runner-side `python -B -c` before notebook execution,
so that lookup writes no import bytecode. This differs from the runner checks after the kernel has
ended. The other preflight Python probes run as `nbrunner`.

`tests/test_notebook_ci_workflows.py` runs the pin selector and checks these install commands and
the `-B` lookup.

## Run time and scaling

Jobs have timeouts and a new push to a pull request cancels its older run. Pip is cached in the
notebook and fixture jobs. `Lint (ruff)` installs just the pinned Ruff version and does not cache
pip. The execute step prints its own elapsed seconds to the job summary.

**One recipe, measured.** Per-job seconds, read from the API rather than estimated, for the
`Notebooks` run at commit `1ab2cf4e93d552f1cf842b2902c4d022541aa277` — fix round 6's own code
commit, cited by commit rather than as "this pull request's head" because that label goes stale
the moment a later commit (docs-only or otherwise) moves the head, which it has every round so far
(#108 fix round 7, A8 suggestion 1 / B8 suggestion 3) —
[37737217198](https://github.com/Jev-Engineering/cookbook/actions/runs/37737217198):
`Notebooks (discover)` 9 s, `Notebook (_template)` 48 s (of which the notebook itself executes in a
few seconds; the rest is `setup-python`, install and the sandbox self-tests and probes, including
the one this round adds: the execute step confirming `pid namespace: active`), `Notebooks
(execute)` 3 s, `Fixtures (validate)` 18 s. The `Notebooks` workflow's wall time for that run —
`created_at` to `updated_at` on the run itself, the same basis used for every run below — was
**108 s** end to end (discover, then the one notebook job, then the summary; fixtures runs in
parallel and does not add to that critical path); most of that is a gap between discovery finishing
(06:22:22Z) and the notebook job starting (06:23:01Z) rather than any job's own work, i.e. runner
scheduling, not execution.

**That number moves between runs, and the shape of this pull request does not explain the spread.**
Five comparable `Notebooks` runs from this pull request's own history — each the full run for a
single changed recipe (`_template`), read the same way as above:

| Commit | Run | Wall time | `Notebook (_template)` |
| --- | --- | --- | --- |
| `767bc50` (fix round 4's own baseline, re-measured) | [37718584952](https://github.com/Jev-Engineering/cookbook/actions/runs/37718584952) | 54 s | 35 s |
| `b040de7` (fix round 4's approved head) | [37719814024](https://github.com/Jev-Engineering/cookbook/actions/runs/37719814024) | 66 s | 45 s |
| `2411a158` (fix round 5, mid-round) | [37728218425](https://github.com/Jev-Engineering/cookbook/actions/runs/37728218425) | 69 s | 48 s |
| `273c79f` (fix round 5's head) | [37728525125](https://github.com/Jev-Engineering/cookbook/actions/runs/37728525125) | 60 s | 41 s |
| `1ab2cf4` (fix round 6's code commit, above) | [37737217198](https://github.com/Jev-Engineering/cookbook/actions/runs/37737217198) | 108 s | 48 s |

Each of these is a single sample for its commit — this pull request's CI does not run a commit
twice to measure variance — and the spread (54-108 s wall; 35-48 s for the notebook job alone,
which is the number this section's scaling estimate actually uses) is hosted GitHub runner noise at
n = 1, not something a particular change can be credited or blamed for: `2411a158` and `273c79f`
differ only by documentation (no code, test or workflow change between them), yet their wall times
differ by 9 s, and fix round 6's own run — one environment variable, one `grep`, a few lines in
`tools/execute_notebook.py` — is the slowest of the five by a wider margin than any of the code
changes between the other four. **Do not attribute a difference between two runs' wall times to a
named change** unless the same commit has been measured more than once; one run per commit cannot
distinguish a real cost from this noise.

**How it scales.** The `execute` job caps itself at `max-parallel: 10` (see "Why 10" below), so a
run that selects every notebook is not one wave of N jobs in parallel but ⌈N / 10⌉ waves run one
after another. At sixty selected notebooks that is six waves of ten: roughly 6 × 48 s ≈ 5 minutes
of execute time (treating the measured `Notebook (_template)` job above as one wave and allowing for the fixed
per-job overhead not shrinking), plus discovery and the summary job, for a **wall time of a few
minutes** for a full run — not the per-job number times sixty that one uncapped wave would need. A
push to a recipe pull request, or to `main` after a recipe merges, still selects only the one or two
folders that changed (see "Which notebooks run"), so this scaling only matters for a push that
selects every notebook: a foundation change outside `recipes/` other than a test-module edit, a
forced push, the weekly cron, or a manual run with `full` left `true`.

The sixty-notebook example is a projection from the recorded per-job sample above. The expanded
catalog does not establish a measured run time for 100 recipes: matrix size depends on the
notebooks actually present, including `_template`, and future visual notebooks may have different
execution costs.

**Why 10.** Without a cap, a full run claims as many of the organisation's concurrent-job slots as
there are recipes, starving `CI`'s and `Notebooks`' other jobs. The number is a deliberate, bounded
choice rather than whatever the organisation's limit happens to be at the time; a pull request
(ordinarily at most one recipe folder changed) never notices it.

**Billed minutes (private repository), measured.** GitHub rounds each job up to a whole minute.
From fix round 6's own `CI`/`Hygiene` run, commit `1ab2cf4`
([37737217322](https://github.com/Jev-Engineering/cookbook/actions/runs/37737217322),
[37737217310](https://github.com/Jev-Engineering/cookbook/actions/runs/37737217310)): `Lint`
23 s, `Catalog` 5 s, `Tests (py3.14)` 99 s, `Tests (py3.10)` 79 s, `Hygiene` 6 s — each within the
noise of the round-5 figures (25 s, 9 s, 106 s, 85 s, 7 s) and rounding to the same billed minutes.
One push to a recipe pull request is `Notebooks` 4 billed minutes
(discover + one notebook + the summary + fixtures) + `Scope` 1, on top of 7 for the existing `CI`
and `Hygiene` workflows (each of the five jobs above rounding to 1 or 2 billed minutes) — **about
12 billed minutes per push**. A README-only push selects no notebook: 3 + 1 = 4 new. A push to
`main` that selects N notebooks has N + 3 jobs: discovery, those N notebooks, summary and fixtures.
For the sixty-notebook scaling example above, that is 63 jobs, projecting **about 63 billed
minutes** at the observed per-job cost, independent of the
`max-parallel` cap (billing is per job, not per wave); the weekly cron costs the same each time it
runs. Selecting only the recipe folders a normal recipe merge changed (see "Which notebooks run")
keeps an ordinary merge to `main` at the observed 4 new billed minutes. The per-job observations
come from the runs named above; full-catalog totals are projections, not measurements of the
multimodal track. Check the repository's usage report for totals over time.

## The recipe guard allowlist

`tests/test_recipe_guard.py` (#165) parametrises one test per check id per recipe; the check table at
the top of that module has one row per check id (a test keeps it complete) and is the list, which
is not counted here, so this sentence cannot go stale. The rules include the current scaffold shape, no private issue citations, the strong-form
`test_stored_answers_are_not_all_right`, every printed metric line's disclosure label (both that
a validation line carries both labels and that any metric line carries at least the pipeline-check
one), figure disclosure labels, print-what-you-plot, a committed image in every `plot_*` cell, Next-steps links both forward (a link resolves)
and inbound (every recipe is linked from some other recipe), the review outcome value and reason
string, the README sources and live budget note, the README install line, and more — each over every
published recipe at once, so each is enforced on every pull request by the
`Tests shard N (py3.10)` and `Tests shard N (py3.14)` jobs, which the required `Tests (py3.10)`
and `Tests (py3.14)` checks aggregate, rather than re-derived by a reviewer by hand — except the
inbound half of the Next-steps
check, `next_steps_inbound_links` (#203): a new recipe's own pull request can never satisfy it (no
recipe may link forward to one not yet published, and a recipe pull request may change only its
own folder), so it is marked `catalog_audit`, deselected from the default `pytest` run, and run by
hand instead at each wave close-out (`pytest -m catalog_audit tests/test_recipe_guard.py`; see
[development.md](development.md#continuous-integration)). Running it the day
it landed found real, pre-existing drift in recipes merged before the guard existed; that drift
is recorded once, in `tests/recipe_guard_known_failures.py`, as a `(recipe slug, check id)`
allowlist that marks the pair `xfail(strict=True)` with a reason naming the issue that owns
fixing it — `#163`, the original sweep issue, for the drift `#165`'s own checks found; a later
foundation pull request's stricter check names its own issue instead when it reveals its own new
drift (`threshold_objective_pin`'s entries name `#244`, whose own acceptance criteria asked for
exactly that audit). The protocol: a recipe pull request never adds an entry (fixing a check it
newly fails belongs in the recipe itself, not in the allowlist, and the path is outside its scope
check allowlist in any case); only a sweep pull request against the entry's own named issue
removes one, by making the underlying recipe pass the check for real — `strict=True` turns a
sweep that fixes the recipe but forgets to remove the entry into a hard failure, so the allowlist
cannot go stale in that direction either (one check narrower since #203: a
`next_steps_inbound_links` entry is now caught only at the next close-out, not by per-PR CI); and
a foundation pull request that adds a stricter guard check may add the entries that check newly
reveals, never one for a check that already existed and already passed.

`glossary_first_use_links` (#211) is such a check. It reads each recipe's README and notebook markdown
with a Markdown parser and requires the first use of each lexicon term in `docs/recipe-template.md`
to be the link `../../docs/glossary.md#anchor` to an anchor `docs/glossary.md` defines (first use is the
first markdown cell in notebook order that uses the term; the README is checked on its own). The
recipes whose first uses were already unlinked when it landed are its allowlist entries, which a
sweep removes recipe by recipe. What stays with a reviewer, and is not checked: that the sentence
actually defines the term, everyday senses of a lexicon word that the check's short named list
(a customer review, some risk of, test coverage, support outside a sentence naming precision, recall
or F1) does not cover (the check fails closed there: a reviewer judges a spurious flag and rewords the
sentence, not a miss), an inflection other than the plural of gold label, business threshold and
confidence gate, and a term used only in a heading, a quotation or a code cell. A code span that is
exactly one of the recipe's declared label values (a dict's keys, or the items of a tuple, list or
set, in the `LABELS` of its `helpers.py`, read without importing it) is that value, not a lexicon
term, so recipe 06's topic label `support` is not the metric (#723). Inside a link to a file named
`glossary.md` it is the term, because the link shows that is what the author means, and its link is
checked as usual; inside any other link, such as one to `helpers.py`, it is still the label. The same
word in prose, or as a code span in a recipe that declares no such label, is still the term. Two
limits follow. In a recipe whose `LABELS` contains a lexicon term, an exact code span of that term
outside a link to a file named `glossary.md` is never checked, even where it means the metric. And
only a module-level `LABELS` in `helpers.py` is read (a literal, or names bound to one): label values
declared under another name, starred, unpacked or computed are not exempt, so the check fails closed
there.

`glossary_link_anchors` (#211) covers the links that check does not read. Every Markdown link in a
recipe's README or notebook markdown cells that resolves to `docs/glossary.md#anchor` must name an
anchor the glossary defines (GitHub's slug of one of its headings), whatever the link text and
wherever it sits, so a link to `#confidence` or `#provenance` is resolved as well as a lexicon
first use. A root-relative `/docs/glossary.md#anchor` link resolves from the repository root, and a
query string before the fragment is ignored. A link to a file named `glossary.md` (in any case)
that does not resolve to `docs/glossary.md`, such as `../docs/glossary.md#x` from a recipe folder or
`../../docs/GLOSSARY.md#x`, fails whether or not it has a fragment, since it was meant for the
glossary and lands nowhere (#723). Not checked: a link with no fragment that resolves to the
glossary, an external URL, a bare path in prose and an HTML `<a href>`. Every recipe passed it when it landed, so it has no allowlist entries.

## Local commands

The commands that reproduce a job on one recipe, including the network guard and the scope check,
are in [development.md](development.md#running-ci-on-one-recipe).

## Windows release replay

For a release, wait for the Linux checks on `main` and run
`gh workflow run release-replay.yml --ref main`. The
[Windows release replay](../.github/workflows/release-replay.yml) workflow divides the
100 catalog recipes across four fresh Windows runners. Each runner installs the pinned
notebook dependencies, enables the offline network guard and executes each assigned
notebook in a temporary copy. It compares the result with the committed notebook using
the same freshness checker as the Linux workflow. Check that all four jobs match all
25 notebooks and that the run's commit is the release candidate.
