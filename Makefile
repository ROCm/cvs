TEST_VENV_DIR = .test_venv
CVS_VENV_DIR = .cvs_venv
RUFF_VENV_DIR = .ruff_venv
DOC_VENV_DIR  = .doc_venv
DOC_BUILD_DIR = docs/_build/html
DOC_PORT      ?= 8080
RUFF_VERSION = 0.14.8
# Scoped logging checks: argument count vs %-placeholders (runtime TypeError class).
PYLINT_VERSION = 4.0.5
PYTHON := $(shell command -v python3 || command -v python)
PIP = $(TEST_VENV_DIR)/bin/pip
CVS_PIP = $(CVS_VENV_DIR)/bin/pip
RUFF_PIP = $(RUFF_VENV_DIR)/bin/pip
RUFF = $(RUFF_VENV_DIR)/bin/ruff
PYLINT = $(RUFF_VENV_DIR)/bin/pylint
CVS = $(TEST_VENV_DIR)/bin/cvs

.PHONY: all help hooks sdist build test-venv cvs-venv install installtest ut test \
        doc-venv html-doc clean_doc_venv gen-anc-suites gen-arc-suites \
        release-check release \
        clean_test_venv clean_cvs_venv clean_sdist clean_pycache clean

all: build test-venv installtest test

help:
	@echo "Available targets:"
	@echo "  sdist           - Build source distribution"
	@echo "  build           - Format/lint check and then build source distribution"
	@echo "  test-venv       - Create virtual environment"
	@echo "  cvs-venv        - Create cvs virtual environment"
	@echo "  ruff-venv       - Create ruff virtual environment"
	@echo "  install         - Install from built distribution in .cvs_venv"
	@echo "  installtest     - Install from built distribution"
	@echo "  ut              - Execute all Unittests"
	@echo "  test            - Execute all UTs and cvs cli tests"
	@echo "  lint            - Run ruff + pylint (logging E1205/E1206 on cvs/)"
	@echo "  fmt             - Run ruff formatter"
	@echo "  fmt-check       - Check ruff formatting without modifying files"
	@echo "  lint-fix        - Run ruff linter with auto-fix (fixes code quality issues, not formatting)"
	@echo "  unsafe-lint-fix - Interactive unsafe lint fixes"
	@echo "  html-doc        - Build and serve docs with live-reload at http://localhost:$(DOC_PORT)"
	@echo "                    Override port: make html-doc DOC_PORT=9090"
	@echo "  gen-anc-suites  - Regenerate per-group ANC suite files from anc_lib group lists"
	@echo "  gen-arc-suites  - Regenerate ARC flow and item suites from arc_lib lists"
	@echo "  hooks           - Enable the repo git hooks (commit-msg format, pre-commit ruff gate, pre-push unit tests)"
	@echo "  release-check   - Validate version.txt, release branch, and CHANGELOG.md before tagging (VERSION=X.Y.Z [REF=...])"
	@echo "  release         - Run release-check, create signed vX.Y.Z tag, and push it (VERSION=X.Y.Z [REF=...])"
	@echo "  all             - Run build, test-venv, installtest, and test"
	@echo "  clean           - Remove virtual environment, build artifacts, and Python cache files"

hooks:
	@echo "Enabling repo git hooks from .githooks/ ..."
	@chmod +x .githooks/commit-msg .githooks/pre-commit .githooks/pre-push 2>/dev/null || true
	@git config core.hooksPath .githooks
	@echo "Enabled (core.hooksPath=.githooks):"
	@echo "  commit-msg  - title / blank 2nd line / body / Signed-off-by (80-col warn)"
	@echo "  pre-commit  - ruff format-check + lint + security scan (blocking) + trailing-space warn"
	@echo "  pre-push    - security scan + unit tests (blocking)"

gen-anc-suites:
	@echo "Generating per-group ANC suite files from anc_lib group lists..."
	@if [ -x "$(CVS_VENV_DIR)/bin/python" ]; then \
		"$(CVS_VENV_DIR)/bin/python" build_tools/gen_anc_suites.py; \
	elif [ -x "$(TEST_VENV_DIR)/bin/python" ]; then \
		"$(TEST_VENV_DIR)/bin/python" build_tools/gen_anc_suites.py; \
	else \
		$(PYTHON) build_tools/gen_anc_suites.py; \
	fi

gen-arc-suites:
	@echo "Generating ARC flow and item suite files..."
	@if [ -x "$(CVS_VENV_DIR)/bin/python" ]; then \
		"$(CVS_VENV_DIR)/bin/python" build_tools/gen_arc_suites.py; \
	elif [ -x "$(TEST_VENV_DIR)/bin/python" ]; then \
		"$(TEST_VENV_DIR)/bin/python" build_tools/gen_arc_suites.py; \
	else \
		$(PYTHON) build_tools/gen_arc_suites.py; \
	fi

sdist: clean_sdist
	@echo "Building source distribution..."
	$(PYTHON) setup.py sdist

release-check:
	@if [ -z "$(VERSION)" ]; then \
		echo "Usage: make release-check VERSION=X.Y.Z [REF=origin/release/cvs-X.Y.Z]" >&2; exit 1; \
	fi
	@git fetch -q origin
	@REF="$${REF:-origin/release/cvs-$(VERSION)}"; \
		build_tools/release_check.sh "$(VERSION)" "$$REF"

release: release-check
	@REF="$${REF:-origin/release/cvs-$(VERSION)}"; \
	TAG="v$(VERSION)"; \
	if git rev-parse -q --verify "refs/tags/$$TAG" >/dev/null; then \
		echo "ERROR: tag $$TAG already exists locally" >&2; exit 1; \
	fi; \
	if git ls-remote --tags origin "refs/tags/$$TAG" | grep -q .; then \
		echo "ERROR: tag $$TAG already exists on origin" >&2; exit 1; \
	fi; \
	git tag -s "$$TAG" -m "CVS $(VERSION)" "$$REF" && \
	git push origin "$$TAG"

build: fmt-check lint sdist

test-venv: clean_test_venv
	@echo "Creating virtual environment..."
	$(PYTHON) -m venv $(TEST_VENV_DIR)
	@echo "Upgrading pip..."
	$(PIP) install --upgrade pip

ruff-venv:
	@if [ ! -d $(RUFF_VENV_DIR) ]; then \
		echo "Creating ruff virtual environment..."; \
		$(PYTHON) -m venv $(RUFF_VENV_DIR); \
	fi
	@echo "Ensuring ruff and pylint..."
	@$(RUFF_PIP) install -q ruff==$(RUFF_VERSION) pylint==$(PYLINT_VERSION)

cvs-venv: clean_cvs_venv
	@echo "Creating cvs virtual environment..."
	$(PYTHON) -m venv $(CVS_VENV_DIR)
	@echo "Upgrading pip..."
	$(CVS_PIP) install --upgrade pip

install: cvs-venv sdist
	@echo "Installing from built distribution..."
	$(CVS_PIP) install dist/*.tar.gz

installtest: test-venv build
	@echo "Installing from built distribution..."
	$(PIP) install dist/*.tar.gz -r requirements-test.txt

ut: installtest
	@echo "Unit Testing cvs..."
	$(TEST_VENV_DIR)/bin/python run_all_unittests.py

test: ut
	@echo "Testing cvs commands..."
	CVS="$(CVS)" ./test_cli.sh

lint: ruff-venv
	@echo "Running ruff linter..."
	@if ! $(RUFF) check . --unsafe-fixes ; then \
		echo "\n\nLinting failed. Run 'make lint-fix' to auto-fix issues.\n"; exit 1; \
	fi
	@echo "Running pylint (logging: E1205/E1206 on cvs/)..."
	@if ! $(PYLINT) cvs \
		--disable=all \
		--enable=logging-too-many-args,logging-too-few-args \
		-j 0 \
		--recursive=y \
		; then \
		echo "\n\nPylint logging checks failed. Fix logging call argument counts (see E1205/E1206).\n"; exit 1; \
	fi

fmt: ruff-venv
	@echo "Running ruff formatter..."
	$(RUFF) format .

fmt-check: ruff-venv
	@echo "Checking ruff formatting..."
	@if ! $(RUFF) format --check . ; then \
		echo "\n\nFormatting check failed. Run 'make fmt' to auto-fix formatting issues.\n"; exit 1; \
	fi

lint-fix: ruff-venv
	@echo "Running ruff linter with auto-fix..."
	$(RUFF) check . --fix

unsafe-lint-fix: ruff-venv
	@echo ""
	@echo "WARNING: This will apply unsafe fixes that may remove unused variables or make other potentially breaking changes."
	@echo "You can fix these issues manually after careful review, or proceed with per-file confirmation."
	@echo ""
	@echo "Getting list of files with unsafe fixes..."
	@files=$$($(RUFF) check . --unsafe-fixes | awk '/ --> / {split($$2, a, ":"); print a[1]}' | sort | uniq); \
	echo "Files with unsafe fixes:"; \
	for file in $$files; do \
		echo "  - $$file"; \
	done; \
	echo ""; \
	if [ -z "$$files" ]; then \
		echo "No unsafe fixes needed."; \
		exit 0; \
	fi; \
	for file in $$files; do \
		echo "File: $$file has unsafe fixes."; \
		echo "=== DIFF for $$file ==="; \
		diff_output=$$($(RUFF) check $$file --unsafe-fixes --diff); \
		if [ -n "$$diff_output" ]; then \
			echo "$$diff_output"; \
			echo "=== END DIFF ==="; \
			echo "Apply fixes to this file? (y/N)"; \
			read -p "" confirm; \
			if [ "$$confirm" = "y" ] || [ "$$confirm" = "Y" ]; then \
				echo "Applying unsafe fixes to $$file..."; \
				$(RUFF) check $$file --fix --unsafe-fixes; \
			else \
				echo "Skipping $$file."; \
			fi; \
		else \
			echo "No unsafe fixes available for this file."; \
			echo "If you want to fix issues manually, run: $(RUFF) check $$file --unsafe-fixes"; \
			echo "=== END DIFF ==="; \
		fi; \
	done
	@echo "Running formatter..."
	$(RUFF) format .

doc-venv:
	@if [ ! -d $(DOC_VENV_DIR) ]; then \
		echo "Creating doc virtual environment..."; \
		$(PYTHON) -m venv $(DOC_VENV_DIR); \
		$(DOC_VENV_DIR)/bin/pip install --upgrade pip -q; \
		echo "Installing Sphinx dependencies..."; \
		$(DOC_VENV_DIR)/bin/pip install -q -r docs/sphinx/requirements.txt; \
	else \
		echo "Doc venv already exists, skipping install (delete $(DOC_VENV_DIR) to reinstall)."; \
	fi

html-doc: doc-venv
	@if ! $(DOC_VENV_DIR)/bin/python -c "import sphinx_autobuild" 2>/dev/null; then \
		echo "Installing sphinx-autobuild..."; \
		$(DOC_VENV_DIR)/bin/pip install -q sphinx-autobuild; \
	fi
	@echo "Watching docs for changes."
	@echo "  Open in this machine's browser:  http://localhost:$(DOC_PORT)"
	@echo "  (WSL: use localhost from Windows — do not use the WSL eth0 IP.)"
	@echo "  LAN / other hosts (if needed):   http://$$(hostname -I | awk '{print $$1}'):$(DOC_PORT)"
	@echo "Press Ctrl+C to stop."
	@echo ""
	ROCM_DOCS_USE_BUNDLED_MAPPINGS=1 \
		$(DOC_VENV_DIR)/bin/python -m sphinx build -a docs $(DOC_BUILD_DIR) -q
	ROCM_DOCS_USE_BUNDLED_MAPPINGS=1 \
		$(DOC_VENV_DIR)/bin/sphinx-autobuild docs $(DOC_BUILD_DIR) --port $(DOC_PORT) --host 0.0.0.0 -a -q

clean_doc_venv:
	@echo "Removing doc virtual environment and build artifacts..."
	rm -rf $(DOC_VENV_DIR) $(DOC_BUILD_DIR) docs/sphinx/_toc.yml docs/_build/html/_toc.yml

clean_test_venv:
	@echo "Removing virtual environment..."
	@if [ -n "$$VIRTUAL_ENV" ] && [ "$$VIRTUAL_ENV" = "$$(pwd)/$(TEST_VENV_DIR)" ]; then \
		echo "ERROR: You are currently in the venv. Please run 'deactivate' first."; \
		exit 1; \
	fi
	rm -rf $(TEST_VENV_DIR)

clean_cvs_venv:
	@echo "Removing cvs virtual environment..."
	@if [ -n "$$VIRTUAL_ENV" ] && [ "$$VIRTUAL_ENV" = "$$(pwd)/$(CVS_VENV_DIR)" ]; then \
		echo "ERROR: You are currently in the cvs venv. Please run 'deactivate' first."; \
		exit 1; \
	fi
	rm -rf $(CVS_VENV_DIR)

clean_ruff_venv:
	@echo "Removing ruff virtual environment..."
	@if [ -n "$$VIRTUAL_ENV" ] && [ "$$VIRTUAL_ENV" = "$$(pwd)/$(RUFF_VENV_DIR)" ]; then \
		echo "ERROR: You are currently in the ruff venv. Please run 'deactivate' first."; \
		exit 1; \
	fi
	rm -rf $(RUFF_VENV_DIR)

clean_sdist:
	@echo "Removing build artifacts..."
	rm -rf dist/ *.egg-info/ src/*.egg-info/

clean_pycache:
	@echo "Removing Python cache files..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	find . -name "*.pyo" -delete 2>/dev/null || true

clean: clean_test_venv clean_cvs_venv clean_ruff_venv clean_doc_venv clean_sdist clean_pycache
