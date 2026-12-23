# Contributors Guide

Welcome to the CVS (ROCm Cluster Validation Suite) project! This guide will help you get started with contributing to the codebase.

## Prerequisites

- Python 3.10 or later
- Git

**Debian/Ubuntu Systems:** On Debian and Ubuntu distributions, install the `venv` and `setuptools` modules:
```bash
sudo apt install python3-venv python3-setuptools
```

## Development Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/ROCm/cvs.git
   cd cvs
   ```

2. Set up the development environment:
   ```bash
   make test-venv
   source .test_venv/bin/activate  # On Linux/macOS
   # or
   .test_venv\Scripts\activate     # On Windows
   ```

3. Install the package in development mode:
   ```bash
   make installtest
   ```

   This installs `requirements-test.txt` alongside CVS. Its `jsonschema`
   dependency validates the RCCL Run Deck JSON profile against its schema in
   unit tests; it is not required by end-user installs.

4. Enable the repository git hooks (run once per fresh clone):
   ```bash
   make hooks
   ```

   This points `core.hooksPath` at `.githooks/`, enabling:
   - `commit-msg` - checks the message has a title, a blank 2nd line, a body,
     and a trailing `Signed-off-by` (warns, without blocking, on lines over 80
     characters).
   - `pre-commit` - runs `ruff format --check` and `ruff check` plus the
     pylint logging checks (the same gates as `make fmt-check` and `make lint`)
     against a snapshot of the staged index, not the working tree, so it checks
     exactly what will be committed; then a **security scan** of the staged
     diff, and **blocks the commit** if any fail. Also warns on trailing
     whitespace in staged changes. Needs the ruff venv (`make ruff-venv`,
     created by `make installtest`).
   - `pre-push` - runs the **security scan** over the commits being pushed, then
     the full unit-test suite (`run_all_unittests.py`, the same tests as
     `make test`) against the content of each pushed tip (extracted with
     `git archive`), not the working tree, so a dirty tree or a push of another
     branch cannot pass the wrong content. **Blocks the push** if either fails.
     Needs a test venv (`make test-venv installtest`).

   The security scan (`build_tools/security_scan.py`) inspects only the added
   lines and blocks internal-infrastructure or secret leaks: internal
   `*.amd.com` endpoints (public docs domains such as `rocm.docs.amd.com` stay
   allowed), real cluster hostnames (a family name followed by rack/node
   coordinates, e.g. `heliosr-<rack>-<node>`; the short family names `heliosr`,
   `heliosp`, `heliosm-rck` stay allowed), https URLs that expose a non-standard
   listening port, and committed tokens/keys. For a verified false positive,
   append the `cvs-security-allow` pragma to that line.

   This infra/secret scanner runs **only in these local hooks** -- CI does not
   invoke it. CI runs the unit tests (`make test`) and a separate security
   workflow (gitleaks, bandit, trivy, CodeQL, zizmor); those catch committed
   secrets independently, but the internal-host, cluster-hostname, and port
   checks are enforced locally only. So `--no-verify` skips them with no CI
   backstop -- use it sparingly.

   Git never auto-installs repository hooks, so each clone must run `make hooks`
   once. Bypass a single commit with `git commit --no-verify`, or a single push
   with `git push --no-verify`; the ruff/pylint/test gates are still re-run in
   CI, but the infra/secret scanner above is not.

## Running Tests

Before submitting changes, ensure all tests pass:

```bash
make test
```

This command will:
- Run all unit tests
- Execute CLI command tests
- Validate that your changes don't break existing functionality

For detailed information on testing procedures and guidelines, see [UNIT_TESTING_GUIDE.md](UNIT_TESTING_GUIDE.md).

## Code Quality

We use Ruff for linting and formatting Python code. Always check and fix code quality issues:

### Check Formatting
```bash
make fmt-check
```

This will check for formatting issues without modifying files.

### Format Code
```bash
make fmt
```

This will format all Python files according to our style guide.

### Check Code Quality
```bash
make lint
```

This will check for:
- Linting issues (code style, potential bugs)

### Auto-fix Issues
```bash
make lint-fix
```

This will automatically fix safe linting issues.

### Advanced Linting
For unsafe fixes (like removing unused variables), use:
```bash
make unsafe-lint-fix
```

This provides interactive confirmation for each file with potentially breaking changes.

## Documentation Preview

Before committing documentation changes, preview them locally in your browser to verify formatting and structure:

```bash
make html-doc
```

This will:
- Create a dedicated Python virtual environment (`.doc_venv/`) with all Sphinx dependencies
- Build the HTML documentation
- Start a live-reload server accessible at the URL printed in the terminal
- Automatically rebuild whenever you save a `.rst` or `.md` file

Press `Ctrl+C` to stop the server. To override the default port (8080):

```bash
make html-doc DOC_PORT=9090
```

To clean up the documentation environment and build artifacts:

```bash
make clean
```

## Development Workflow

1. Create a feature branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes

3. Run quality checks:
   ```bash
   make fmt-check
   make lint
   make test
   ```

4. Fix any issues:
   ```bash
   make fmt
   make lint-fix
   make unsafe-lint-fix
   ```

5. Run tests again:
   ```bash
   make test
   ```

6. Commit your changes:
   ```bash
   git commit -ms "Description of changes"
   ```

7. Create a pull request

## Changelog

`CHANGELOG.md`'s `Unreleased` section is read by users, not reviewers. See `AGENTS.md` for the full rules; two to call out specifically:

- **No Jira or PR references.** Don't link a ticket or PR number in an entry; the changelog is read on its own, and those links go stale once the issue tracker changes.
- **No implementation detail.** Say what changed for someone running CVS — the command, config field or result — not which function, file or internal test/stage changed. That belongs in the PR description, not the changelog.

## Beta and Preview CLI Commands

A new `cvs` command, `cvs generate` generator or `cvs monitor` monitor whose feature lands over several PRs or releases can be merged before it is ready for users. Its plugin returns its status from `get_cli_status()`, which `SubcommandPlugin`, `GeneratorPlugin` and `MonitorPlugin` all inherit from `CliStatusMixin`:

| Status | Meaning | Shown when |
|---|---|---|
| `supported` (default) | Fully available | Always |
| `beta` | Complete, but not tested end to end | `CVS_BETA` is set |
| `preview` | Partly built; may change or break | `CVS_PREVIEW` is set |

```python
class MyFeaturePlugin(SubcommandPlugin):
    def get_cli_status(self):
        return "preview"
```

A switch is set when its value is `1`, `true`, `yes` or `on` (any case). Without it, a command is left out of `cvs --help` and cannot be run, and a generator or monitor is left out of the `cvs generate` or `cvs monitor` list and reported as not found. When it is shown, `cvs` prints a one-line warning on stderr each time the command runs. Any other status stops `cvs` with an error naming the plugin.

```bash
CVS_PREVIEW=1 cvs my-feature --help
```

While the command is beta or preview:

- Unit tests that need the command set its switch with `patch.dict(os.environ, {"CVS_PREVIEW": "1"})`. Tests that list the default commands clear both switches with `{"CVS_BETA": "", "CVS_PREVIEW": ""}`.
- `test_cli.sh` checks for the command run it as `CVS_PREVIEW=1 $CVS my-feature ...` (or `CVS_BETA=1`).
- Do not add `CHANGELOG.md` entries or sample configs under `cvs/input/config_file/` for it.
- A preview command gets no user docs. Users should not find an unfinished feature.
- A beta command may have user docs. Every page that describes it starts with a note that it is beta, that it needs `CVS_BETA`, and a link to `docs/how-to/use-beta-features.rst`. List the command in that page's "Beta commands" table.

To move a command from preview to beta, return `"beta"`. To ship it, remove the `get_cli_status()` override and, in the same PR, drop its beta notes and its row in the "Beta commands" table, and add any missing docs, sample configs and a `CHANGELOG.md` entry.

## Suite Platform and Scheduler Support

Every test suite has a status on each platform and scheduler: `supported`, `beta`, `preview` (the same switches as above) or `unsupported`. `cvs list -l` and `cvs config list -l` show a suite only where its status is allowed, and `cvs run` refuses to start it elsewhere; `cvs list -o wide` shows them all.

- `cvs/tests/_metadata_defaults.yaml` lists the known platform and scheduler names and the default status of each. It applies to every suite, so do not promote a platform there; promote it in each suite that is qualified on it.
- Each suite folder has a `_metadata.yaml` with an entry for every suite in it. An entry lists only the names where the suite differs from the defaults:

  ```yaml
  schema_version: 1
  suites:
    rccl_perf:
      platforms: {mi300x: beta}
      schedulers: {}
      configs:
        "rccl/rccl_config.json":
  ```

- `configs` names the sample configs under `cvs/input/config_file/` the suite takes, as paths or fnmatch patterns (`*` also matches `/`). Without it, a suite takes the configs in its matching `config_file/` folder. A config's platforms come from its file-name prefix (`mi300x_`, `mi35x_`, `mi3xx_`), or every platform without one; add `{platforms: [mi355x]}` to a config to narrow it.

When you add a suite, add its entry to the folder's `_metadata.yaml`, creating the file if needed. When you add a GPU, add its name to `_metadata_defaults.yaml` as `preview` or `beta`, add its amd-smi PCI IDs to `cvs/core/gpu_sku.py` so `cvs run` recognizes it, then promote it per suite. `cvs/core/feature/unittests/test_metadata_files.py` fails when a suite has no entry, when a status names an unknown platform or scheduler, and when a suite is `supported` on a platform none of its sample configs cover.

## Building for Distribution

To build the package for distribution:

```bash
make build
```

This creates a source distribution in the `dist/` directory.

## Making a Release

Pushing a signed `vX.Y.Z` tag runs `.github/workflows/release.yml`, which builds the wheel and source distribution and creates a draft GitHub release with them attached.

1. On the release branch, through a normal PR, make sure `version.txt` is `X.Y.Z` and change the `CHANGELOG.md` heading from `## [X.Y.Z] - Unreleased` to `## [X.Y.Z] - YYYY-MM-DD`. The release branch is `release/cvs-X.Y.Z`, or an earlier `release/cvs-*` branch for a maintenance release, for example 0.4.1 from `release/cvs-0.4.0`.
2. Validate and push a signed tag. The signing key must be added to your GitHub account as a signing key:

   ```bash
   make release-check VERSION=X.Y.Z
   make release VERSION=X.Y.Z
   ```

   For a maintenance release from an earlier branch, pass `REF`, for example `make release VERSION=0.4.1 REF=origin/release/cvs-0.4.0`.

3. When the workflow passes, open the draft under **Releases**, check the notes and the attached files, and click **Publish release**.

The workflow stops without creating a release if the tag is not signed and verified, `version.txt` does not match the tag, the tagged commit is not on a `release/cvs-*` branch, the changelog section is missing or still says `Unreleased`, or the built wheel does not install and run.

## Available Make Targets

- `make help` - Show all available targets
- `make hooks` - Enable the repo git hooks (commit-msg format, pre-commit ruff + security gate, pre-push security scan + unit tests)
- `make test-venv` - Create test virtual environment
- `make installtest` - Install package in development mode
- `make test` - Run all tests
- `make lint` - Check code quality (linting only) (linting only)
- `make fmt` - Format code
- `make fmt-check` - Check formatting without modifying files
- `make lint-fix` - Auto-fix safe linting issues
- `make unsafe-lint-fix` - Interactive unsafe fixes
- `make build` - Build distribution
- `make html-doc` - Build and serve docs with live-reload (preview in browser)
- `make clean` - Clean build artifacts and environments

## Code Style Guidelines

- Use Ruff for consistent formatting
- Follow PEP 8 style guidelines
- Write descriptive commit messages
- Add tests for new functionality
- Update documentation as needed

## Getting Help

If you have questions:
- Check the existing issues and documentation
- Ask in the ROCm community forums
- Contact the maintainers

Thank you for contributing to CVS!
