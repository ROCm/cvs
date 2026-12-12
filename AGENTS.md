# CVS (Cluster Validation Suite)

CVS is a collection of test suites that can help customers qualify AMD's ROCm cluster from a functionality and performance point of view and certify its readiness for production workloads.

**Key Value Propositions:**
- **Deterministic qualification**: Make AI infrastructure qualification more deterministic, repeatable and time bound through an automated validation process
- **Parallel execution**: Offer ability to run single node burn-in, health tests in parallel across a cluster and collate test results
- **Issue detection**: Quickly spot out configuration inconsistencies, hardware issues/degradation that can potentially impact AI workload performance
- **Troubleshooting tools**: Provide troubleshooting and visibility tools to narrow down problems when failures, performance issues are encountered

## Architecture

- **Validation Framework**: PyTest-based customer-facing test suites under `cvs/tests/`
- **Orchestrator Layer**: `orch` fixture from `cvs/tests/conftest.py` — primary execution abstraction (baremetal SSH or container backends via `cvs/core/orchestrators/`)
- **Cluster Management**: JSON-configured cluster topology, SSH credentials, and node connectivity
- **Test Suites**: health, rccl, platform, preflight, ibperf, training, inference, benchmark, and others — see `cvs list`
- **Reporting**: HTML reports, structured logging, and real-time monitoring

## Development Setup

See [CONTRIBUTORS.md](CONTRIBUTORS.md) for complete development workflow, setup instructions, and quality checks.

Quick start:
```bash
git clone https://github.com/ROCm/cvs.git
cd cvs
make install
source .cvs_venv/bin/activate  # Activate CVS environment
cvs --version  # Validate installation
```

Before declaring a change done, from the repo root:
```bash
make fmt-check   # ruff format --check
make lint        # ruff check + pylint E1205/E1206 (logging arg counts)
make ut          # sdist -> .test_venv -> run_all_unittests.py
```

`make test` = `make ut` plus `test_cli.sh`. `make build` = `fmt-check lint sdist`.

## CVS Development Conventions

### Test Structure
- Test functions use `test_` prefix (PyTest requirement)
- Customer test suites live under `cvs/tests/`; library code under `cvs/lib/`
- Configuration files in `cvs/input/config_file/` (JSON-structured, explicit parameters). Sample configs mark mandatory user fields with `<changeme>` in value strings — users must replace every `<changeme>` before running tests; unresolved placeholders hard-exit at startup via `_resolve_placeholders_in_dict` (`cvs/lib/utils_lib.py`), reached by `resolve_test_config_placeholders`, which nearly every test module calls. The placeholder forms (`<changeme>` and its variants, `<auto-detect>`, `<detect>`, `<ambiguous …>`) are defined once in `cvs/lib/utils/placeholders.py` (`is_placeholder`, `find_placeholders`, `reject_placeholders`); every config check uses it, so do not match `<changeme>` by hand. Callers that read a literal `<changeme>` as "auto-detect" (ROCm paths in ibperf, OMPI, RVS, TransferBench) are the exception.
- Tests require `--cluster_file` and `--config_file` CLI args (wired via `cvs/conftest.py`; the `orch` fixture is in `cvs/tests/conftest.py`)

### Orchestrator Patterns (Recommended)
- Use the `orch` fixture for new test development — see `cvs/tests/conftest.py`
- Execute cluster commands with `orch.exec(cmd, timeout=30)`
- Supports baremetal SSH and container orchestration backends
- Handle node failures gracefully; inspect per-node results in returned dicts

### Legacy Parallel SSH Patterns
- **Legacy**: Direct `phdl`/`shdl` usage — avoid in new code; many existing suites still use it
- `phdl.exec(cmd)` and `phdl.exec_cmd_list(cmd_list)` remain in older test files

### Error Handling & Logging
- Use `fail_test(msg)` for test failures with descriptive context
- Time-bounded dmesg scanning (current pattern in RCCL/ibperf suites):
  ```python
  start_time = handle.exec('date +"%a %b %e %H:%M:%S"')
  # ... run test ...
  end_time = handle.exec('date +"%a %b %e %H:%M:%S"')
  verify_dmesg_for_errors(handle, start_time, end_time, till_end_flag=False)
  ```
  `handle` is `phdl` today in most suites; `orch` works if it exposes `.exec()`. Use `till_end_flag=False` to bound scans to the test window.
- Dmesg parsing: every scan uses node-scraper, with `err_patterns_dict` added as CVS error patterns.
- Use `err_patterns_dict` in `cvs/lib/verify_lib.py` for failure patterns

### Custom HTML Reports
- Generate test-specific HTML reports (performance charts, detailed results) as separate files
- Integrate with pytest HTML report using `request.config._html_report_manager.add_html_to_report()`:
  ```python
  # Generate custom report
  html_file = f'/tmp/custom_report_{os.getpid()}.html'
  # ... build HTML content ...

  # Add to pytest report bundle with clickable link
  copied_path = request.config._html_report_manager.add_html_to_report(
      html_file, link_name="Custom Performance Report", request=request
  )
  ```
- See `cvs/tests/rccl/rccl_perf.py`, `cvs/tests/preflight/preflight_checks.py` for examples

### Configuration Management
- Cluster files: node topology, SSH credentials, head-node settings (`cvs/input/cluster_file/`)
- Config files: test-specific parameters (RDMA interfaces, GPU settings, thresholds)
- Use `<changeme>` in sample/default JSON values for any field the user must customize; do not ship cluster-specific values as defaults
- Use `cvs config` and `cvs generate cluster_json` for setup automation
- Tune parallel SSH via `CVS_HOSTS_PER_SHARD` and `CVS_WORKERS_PER_CPU`

### Performance & Scalability
- Prefer time-bounded log collection: `journalctl -k -o short-iso --since="$start" --until="$end"`
- Prefer shell-level filtering on large clusters before transferring full journals
- Balance network I/O vs. parsing accuracy when changing dmesg/journalctl collection

## Git Workflow

See [CONTRIBUTORS.md](CONTRIBUTORS.md) for complete development workflow including branch naming, commit style, and quality checks.

Key CVS-specific considerations:
- **Performance impact**: Assess cluster scalability for changes affecting parallel operations
- **Cross-platform testing**: Validate on Ubuntu (primary supported distro)
- **Configuration compatibility**: Ensure changes maintain backward compatibility with existing cluster/config files

### Changelog

`CHANGELOG.md` records how each release differs from the previous one. Edit only the `Unreleased` section, and only when users of the last release would see different behavior.

- **Compare against the last release**, not against `main`. There are no release tags; check the release branch, e.g. `git show origin/release/cvs-0.2.0:<path>` or `git ls-tree -r origin/release/cvs-0.2.0`.
- **Change that has not shipped yet**: if the code being fixed or changed was added after the last release, do not add an entry. Update or remove the existing `Unreleased` entry that introduced it, so the entry describes the end state.
- **One entry per change**: when the same change spans several suites, search `Unreleased` for an existing entry first. If one exists, extend it to name the other suites; do not add a second entry for the same feature or fix.
- **Consolidate by area**: several changes to the same suite or feature in one section (for example RCCL thresholds) go in one entry. Extend the existing entry for that area if there is one; otherwise create a new entry.
- **Internal-only change** (refactors, unit tests, CI, agent docs) with no user-visible effect: no entry.
- **A bug fix is not automatically changelog-worthy.** Before adding a `Fixed` entry, ask: would a user running the *last released* version actually have observed the broken behavior? A fix to code that never shipped a working version yet (see the "change that has not shipped yet" rule above), a fix with no change to any test's pass/fail outcome, or a fix to a path nothing currently exercises doesn't qualify — being a correct, worthwhile fix in the PR doesn't by itself make it changelog material.
- **Pick the section by user impact**: `Added`, `Changed`, `Deprecated` (still works, will be removed), `Removed` (gone now), `Fixed`. Removing a config field, CLI flag or environment variable is `Removed`, and the entry says what users must change.
- **Never edit released sections** or `docs/release-notes.rst`, which covers a shipped release. They are history, even if they name something since removed.
- Write entries for someone running CVS: the command, config field or result that changed, not internal function names.
- **Keep entries short**: one or two sentences saying what changed and what the user must do, if anything. Leave out implementation detail, root-cause narrative and examples; those belong in the PR.
- **Settings belong in the docs**: name a new feature's config field, but leave its options and usage to the configuration reference. Mention a setting only when existing configs break or behave differently and the user must change it.
- **No performance numbers**: do not quote bandwidth, latency or throughput bars. Name the config or field that sets the threshold; the values live in the config and the configuration reference.

## Code Quality Boundaries

### Code Review Checklist

The rules above set the style and safety bar every reviewer already checks. These are the checks that catch architectural problems a lint/style pass misses:

- **Verify claims, don't trust the description.** A PR body or commit message describing what the code does is a claim, not a fact — read the actual code path it claims to implement before relying on it. If the PR references a design doc or Jira ticket, open it and check the code against its actual acceptance criteria, not just the PR's own summary of them.
- **Reuse before build.** Before approving a new helper, function, or validation path, search the codebase for something that already does this, or close to it — `cvs/lib/`, `cvs/parsers/schemas.py`, `cvs/core/`. A new, weaker mechanism added beside an existing, stronger one (for example, a hand-rolled key check next to an existing schema validator) is a sign the PR should extend the existing one instead of adding a second.
- **Lib code lives where it's consumed.** When a PR adds a new module under `cvs/lib/<suite>/`, grep `cvs/tests/` for who actually imports it. Code placed under one suite's directory but only ever imported by a different suite should move, or the directory name stops meaning anything.
- **Completeness, not just the diff.** If a PR fixes a bug pattern — a crash, a wrong default, an inconsistent error path — or replaces an old pattern across several files, grep the repo for other call sites with the same pattern or the old call sites that remain. A fix or migration that only covers the files the author happened to touch leaves the same bug live elsewhere, or a silently-changed behavior (for example, swallowing an error and returning a default instead of raising/failing loudly, where the old code failed loudly) at a call site nobody checked.
- **Shared behavior lives in one place — in code, not only docs.** The documentation rule above ("Put shared behavior in one place") applies to code too: two near-identical implementations of the same check, filter, or transform should become one shared one, not two call sites that can silently drift apart over time.
- **Trace new branches, don't just confirm tests exist.** For new conditional logic, check whether each branch — including edge cases a real input can produce, such as an unexpected type, an empty collection, or a `None`/`null` value — has a test, not just that the function has *some* coverage. A branch no real input reaches should be removed, not tested.
- **Backward compatibility: within-release vs. across-release.** A behavior change that breaks something before it has ever shipped is a free fix — update the thing it breaks. A change that breaks something already released needs a migration note, not a silent default flip.
- **Hardware validation logs belong on the ticket, not just the PR description.** A summarized "all tests passed" line in a PR body isn't the same as attached run output on the tracking ticket. Check the Jira ticket itself for attachments before treating hardware validation as done.
- **A `Fixed`/`Added`/`Changed` entry needs a real user-observable difference, not just a label.** Check the entry against the actual behavior change, not the PR's own framing — a changelog entry for a bug that was never user-visible, or for an internal fix with no behavior change, should be removed, not approved.
- **Don't leave dead code behind when you're already touching it.** If a PR edits a function and that function turns out to have no callers, delete it there — don't extend or re-test code nobody calls.

### Code Size

Write the least code that delivers the feature.

- **Handle only cases that exist**: shipped configs, real inputs, or the ticket. Before adding a branch, name the file or input that needs it; if you can't, leave it out.
- **Extend or reshape existing code before adding code beside it.** One behavior lives in one function, shared by every caller.
- **Agree the design before coding** when the user asks to discuss. Don't build an alternative to show it.
- **One test per real behavior.** Don't add a test case no real input can produce.
- **Docstrings are one line** unless the contract is not obvious from the name and arguments.
- **Before finishing, reread the diff** and delete what no real case needs.

### Unit Testing Standards
See [UNIT_TESTING_GUIDE.md](UNIT_TESTING_GUIDE.md) for comprehensive testing procedures.

- **All library functions and classes** must have corresponding unit tests in the tested module's own `unittests/` dir — e.g. `cvs/lib/preflight/unittests/`, not a central `cvs/lib/unittests/`. `run_all_unittests.py` discovers them recursively from the repo root.
- `cvs/core/orchestrators/` is the model: every concrete module has a same-named test beside it (`baremetal.py` → `unittests/test_baremetal.py`, and so on; `base.py` is an ABC and exempt).
- This applies to every library package, not just `cvs/lib/` — also `cvs/core/`, `cvs/runners/`, `cvs/parsers/`, `cvs/reports/`, `cvs/schema/`, `cvs/cli_plugins/`. The middle four have no `unittests/` dir yet; new code there should create one.
- Use `unittest` framework for all library unit tests
- Mock parallel SSH / orchestrator calls in unit tests — do not require live cluster access
- Fast, deterministic tests with no external service dependencies

### Security & Reliability
- Never hardcode credentials in test files
- Use SSH key-based authentication exclusively
- Validate cluster configuration before test execution
- Handle node failures without cascading test suite failures
- Report security issues to AMD security team following responsible disclosure

## Common Patterns

### Orchestrator Test Pattern (Recommended)
See `cvs/tests/health/rvs_cvs.py` for a real example:
```python
def test_example(orch, config_dict):
    out_dict = orch.exec(f'{config_dict["path"]}/rvs --version', timeout=30)
    for node, output in out_dict.items():
        if "expected" not in output:
            fail_test(f"Validation failed on {node}: {output}")
    update_test_result()
```

## Documentation

User docs live in `docs/` and are published from those sources. Write for someone running CVS. A section belongs only when reading it changes a command, a config field, or a file the user must provide.

Preview with `make html-doc` (see [CONTRIBUTORS.md](CONTRIBUTORS.md)). Check the new cross-reference from a suite page to the shared page.

### Put shared behavior in one place

- **Pytest report, attachments, zip bundle, and Run Deck packaging**: `docs/how-to/test-suites/index.rst` (`pytest-html-report-and-bundle`). Say that a Run Deck is included when the suite supports it. Report and log flags stay in `docs/reference/cli/cvs-run.rst`.
- **Managed compute**: `docs/how-to/run-on-managed-compute.rst`. On a suite page, add one **Run on managed compute** subsection under the run step and link that page. Add a suite limitation only when that suite behaves differently, such as the RCCL pairwise SPUR limit or Aorta's shared path and torchrun rendezvous.
- **Bare metal and containers**: `docs/how-to/test-suites/index.rst` and `docs/how-to/run-with-containers.rst`.
- **Category prerequisites**: the category `index.rst`, with a stable reference label such as `training-common-prerequisites` or `inference-common-prerequisites`. A suite page links that section and lists only its additional requirements.
- **Sample screenshots**: the category index, under **Test results**, labeled as sample layout. One representative suite is enough for the category.
- **Schema, shipped models, and field meanings**: `docs/reference/configuration-files/`. The how-to links there instead of copying the inventory.

Use the same subsection title and step order on every suite in a category.

### Keep a suite page to that suite

A suite how-to covers additional prerequisites, copying and editing its config, the `cvs run` command, and any scheduler limitation unique to that suite. Multinode setup stays in the edit step: host count matches the configured node count, and the head-node address is reachable from every participating node.

Model-specific parallelism, image paths, token files, and shared paths stay when that suite requires them. A shipped-model list stays in the config reference.

### Leave these out

- Internal report or Run Deck mechanics: deck profiles, session stores, variant configs, chart limits, JSON field lists, and extraction recipes.
- A second explanation of a shared feature on a suite page. Link the canonical page.
- Lab bring-up sequences, hardcoded accounts, wall-clock limits, report filenames, and debug symptoms from one machine.
- Environment names such as "VPC IP" when the requirement is an address reachable from the other nodes.
- Nested `spur run` or `srun` instructions. The scheduler starts CVS; document another step only when the user must launch one.
- Scheduler overwrite notes and per-suite repeats of `--html`, `--no-html`, or `--self-contained-html`.

## Do Not

### Security & Credentials
- **Never commit credentials or SSH keys** to the repository
- **Never hardcode cluster-specific values** in test code (IP addresses, hostnames, interface names)
- **Always report security issues** to the user immediately, even if unrelated to current task

### Code Quality & Comments
- **Never add Python type annotations** — no parameter types, return types (`-> list[str]`), `typing` imports, or `x: T` / `T | None`. Docstrings can name types when they matter.
- **Never add comments that explain what code does** - comments are only for why (non-obvious intent, trade-offs, constraints)
- **Never reference issue/PR numbers in code comments** - that context belongs in git history
- **Never add review feedback comments** ("changed per review", "moved to fix X") - code should stand alone
- **Never apply band-aid fixes** - if a cleaner refactor improves maintainability, do the refactor

### Unit Testing Standards
- **Never write tests that simulate behavior** instead of calling actual code - tests must exercise real functions
- **Never write environment-dependent unit tests** - use explicit fixtures for consistent results
- **Never add timeouts to unit tests** - unit tests should be fast and deterministic (remote `orch.exec(..., timeout=...)` is fine)
- **Never add external service dependencies** to unit tests - mock parallel SSH / orchestrator calls
- **Never mix unittest and pytest patterns** - use `unittest.TestCase` for library unit tests only
- **Never add library functions without unit tests** - all library code requires corresponding tests in that module's own `unittests/` dir

### CVS-Specific Don'ts
- **Never bypass time-bounded log scanning** - always use proper start/end timestamps for dmesg/journalctl
- **Never ignore orchestrator failures** - handle node connectivity issues gracefully
- **Never use legacy phdl/shdl in new tests** - use `orch` fixture for new development
- **Never run full log collection on large clusters** without time bounds or filtering
- **Never assume uniform hardware topology** - require explicit configuration per cluster
- **Never skip dmesg error scanning** after hardware-intensive tests (GPU burn-in, RCCL)
- **Never mix test categories in single test files** - maintain separation (health vs. rccl vs. training)
- **Never block the entire test suite** on single node failures - implement proper isolation
- **Never use `make installtest` in production** - use `make install` for end-user installs; `make installtest` is for dev only
- **Never use bare except clauses** - handle specific exceptions with proper error context

## Further Reading

### CVS Documentation
- [README.md](README.md) - Installation, usage, and getting started
- [CONTRIBUTORS.md](CONTRIBUTORS.md) - Development workflow and setup
- [UNIT_TESTING_GUIDE.md](UNIT_TESTING_GUIDE.md) - Testing procedures and guidelines
- [docs/](docs/) - Published documentation at https://rocm.docs.amd.com/projects/cvs/

### Test-Specific Guides
- [cvs/tests/health/README.md](cvs/tests/health/README.md) - Single-node health validation
- [cvs/tests/rccl/README.md](cvs/tests/rccl/README.md) - Multi-node RCCL networking tests
- [cvs/tests/preflight/README.md](cvs/tests/preflight/README.md) - Pre-flight cluster validation
- [cvs/input/config_file/preflight/README_preflight_config.md](cvs/input/config_file/preflight/README_preflight_config.md) - Preflight configuration guide

### Configuration References
- [cvs/input/cluster_file/README.md](cvs/input/cluster_file/README.md) - Cluster configuration format
- Sample configs: `cvs config list-dirs` to browse categories; `cvs config list` for file paths

### AMD/ROCm Resources
- [ROCm Documentation](https://rocm.docs.amd.com/) - ROCm platform documentation
- [RCCL Documentation](https://rccl.readthedocs.io/) - Multi-node communication library
- [AMD Instinct Documentation](https://instinct.docs.amd.com/) - GPU hardware and drivers