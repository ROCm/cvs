import os
import sys
import importlib.resources as resources
import re
import pytest
from io import StringIO
import contextlib

from . import config_files
from .base import SubcommandPlugin, check_selector_value, parse_selector
from .output import OUTPUT_FORMATS, Printer
from cvs.core.feature.suite_metadata import KINDS, SKIP_DIRS, MetadataError, SuiteMetadata
from cvs.extension import ExtensionConfig, CORE_PKG_NAME, CORE_TESTS_DIR


SCHEDULER_ALIASES = {"k8s": "kubernetes", "baremetal": "bare_metal"}
# Table cells only; json, yaml and the metadata files keep the Scheduler value.
SCHEDULER_SHORT_NAMES = {"kubernetes": "k8s"}
SELECTOR_KEYS = ("platform", "scheduler", "category")


class ListPlugin(SubcommandPlugin):
    @staticmethod
    def discover_tests():
        """
        Dynamically discover all test files organized by package.
        Returns a nested dict: {package_name: {test_name: module_path}}

        Supports extension packages (e.g., cvs-extension) that provide additional test directories
        via extension.ini configuration.
        """
        test_map = {}

        # Discover tests from all directories
        for pkg_name, tests_path, tests_dir in ListPlugin.get_tests_dirs():
            test_map[pkg_name] = {}
            for root, dirs, files in os.walk(tests_dir):
                # Prune non-suite dirs in place so os.walk skips descending them.
                dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
                for file in files:
                    # Skip pytest infra (conftest.py) and private helpers
                    # (e.g. _shared.py): they are not selectable suites.
                    if (
                        file.endswith(".py")
                        and file != "__init__.py"
                        and file != "conftest.py"
                        and not file.startswith("_")
                    ):
                        rel_path = os.path.relpath(os.path.join(root, file), tests_dir)
                        module_parts = os.path.splitext(rel_path)[0].split(os.sep)
                        # Module path: <tests_path>.<test_name>
                        module_path = f"{tests_path}." + ".".join(module_parts)
                        test_name = os.path.splitext(file)[0]
                        test_map[pkg_name][test_name] = module_path

        return test_map

    @staticmethod
    def get_tests_dirs():
        """(package_name, tests_module_path, tests_dir) for core CVS first, then each extension tests dir."""
        config = ExtensionConfig()

        # Collect all test directories: core + extensions
        all_tests_dirs = []

        # Core CVS tests directory
        base_dir = os.path.dirname(os.path.dirname(__file__))
        cvs_tests_dir = os.path.join(base_dir, CORE_TESTS_DIR)
        if os.path.exists(cvs_tests_dir):
            # For core CVS, convert path to module path
            cvs_tests_path = f"{CORE_PKG_NAME}.{CORE_TESTS_DIR}"
            all_tests_dirs.append((CORE_PKG_NAME, cvs_tests_path, cvs_tests_dir))

        # Extension tests directories - get_tests_dirs now returns tuples (module_path, abs_path)
        for module_path, abs_path in config.get_tests_dirs():
            if os.path.exists(abs_path):
                all_tests_dirs.append((config.get_package_name(), module_path, abs_path))
        return all_tests_dirs

    def _suite_places(self):
        """suite -> (package, category, module_path, suite_dir); category is the suite's dir under tests/."""
        tests_dirs = self.get_tests_dirs()
        places = {}
        for pkg_name, tests in self.test_map.items():
            for suite, module_path in tests.items():
                for _, tests_path, tests_dir in tests_dirs:
                    if module_path.startswith(tests_path + "."):
                        parts = module_path[len(tests_path) + 1 :].split(".")[:-1]
                        places[suite] = (pkg_name, "/".join(parts) or ".", module_path, os.path.join(tests_dir, *parts))
                        break
        return places

    def load_suite_metadata(self, places=None):
        """The SuiteMetadata of every discovered suite; exits with the error when a metadata file is invalid."""
        places = places or self._suite_places()
        tests_dirs = [tests_dir for _, _, tests_dir in self.get_tests_dirs()]
        config_dirs = [
            root for root in config_files.find_config_roots() if config_files.root_name(root) == "config_file"
        ]
        try:
            return SuiteMetadata.load(tests_dirs, config_dirs, {suite: place[3] for suite, place in places.items()})
        except MetadataError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)

    @staticmethod
    def get_test_file(module_path):
        """Helper to get the test file path from module path."""
        try:
            # Module path is already correct (e.g., cvs.tests.<category>.<test> or extension_package.tests.<test>)
            # Just split and use it directly
            module_parts = module_path.split(".")
            package = ".".join(module_parts[:-1])

            # Try to locate the test file
            test_file = None
            try:
                # For Python 3.9+
                files = resources.files(package)
                test_file = str(files / f"{module_parts[-1]}.py")
            except AttributeError:
                # Fallback for older Python versions
                with resources.path(package, f"{module_parts[-1]}.py") as p:
                    test_file = str(p)
            return test_file
        except Exception as e:
            print(f"Error locating test file: {e}")
            sys.exit(1)

    def __init__(self):
        self.test_map = self.discover_tests()  # Nested: {pkg_name: {test_name: module_path}}

    def _find_test(self, test_name):
        """Find test module path by name across all packages."""
        for pkg_name, tests in self.test_map.items():
            if test_name in tests:
                return tests[test_name]
        return None

    @staticmethod
    def _require_existing_files(cluster_file, config_file):
        for flag, path in (("--cluster_file", cluster_file), ("--config_file", config_file)):
            if path and not os.path.isfile(path):
                print(f"Error: {flag} '{path}' does not exist.")
                sys.exit(1)

    @staticmethod
    def _warn_files_ignored(cluster_file, config_file):
        for flag, path in (("--cluster_file", cluster_file), ("--config_file", config_file)):
            if path:
                print(f"Warning: {flag} is ignored unless a suite is named; ignoring '{path}'.", file=sys.stderr)

    @staticmethod
    def _warn_selector_ignored(selector):
        if selector:
            print(f"Warning: --selector is ignored when a suite is named; ignoring '{selector}'.", file=sys.stderr)

    def list_tests(
        self,
        test_name=None,
        cluster_file=None,
        config_file=None,
        selector=None,
        output_format=None,
        show_selectors=False,
    ):
        if test_name and show_selectors:
            print("Error: --show-selectors lists the keys for every suite; drop the suite name", file=sys.stderr)
            sys.exit(2)
        if test_name:
            self._require_existing_files(cluster_file, config_file)
            self._warn_selector_ignored(selector)
            # List specific tests within a test file
            module_path = self._find_test(test_name)
            if not module_path:
                print(f"Error: Unknown test '{test_name}'")
                print("Use 'cvs list' to see available tests.")
                sys.exit(1)

            test_file = self.get_test_file(module_path)

            # Use pytest to collect tests, but add dummy arguments for required options
            cluster_arg = f"--cluster_file={cluster_file or 'dummy'}"
            config_arg = f"--config_file={config_file or 'dummy'}"

            pytest_args = [
                test_file,
                "--collect-only",
                "-q",
                cluster_arg,
                config_arg,
            ]
            # Capture pytest output
            buf = StringIO()
            with contextlib.redirect_stdout(buf):
                exit_code = pytest.main(pytest_args)
            output = buf.getvalue()
            if exit_code not in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
                print(output)
                print(f"Error: could not collect tests from '{test_name}' (pytest exit code {int(exit_code)}).")
                sys.exit(1)
            # Parse output for test functions
            test_rows = []
            for line in output.splitlines():
                # Capture parametrized ids as well, e.g. test_vllm_inference[balanced-conc16]
                m = re.match(r"(.+\.py)::(test_[^\[]+)(\[.+\])?", line.strip())
                if m:
                    _file_path, base, param = m.groups()
                    display = base + (param or "")
                    test_rows.append(display)
            if output_format:
                places = self._suite_places()
                metadata = self.load_suite_metadata(places)
                row = self._suite_row(test_name, places[test_name], metadata.resolve(test_name))
                row["tests"] = sorted(set(test_rows))
                Printer(output_format, "suites").render([row], self._columns(metadata))
                if output_format != "wide":
                    return
            print(f"\nAvailable tests in {test_name}:")
            print("-" * 80)
            if test_rows:
                for func in sorted(set(test_rows)):
                    print(f"  • {func}")
                print(f"\nTotal: {len(set(test_rows))} tests")
            else:
                print(output)
        else:
            self._warn_files_ignored(cluster_file, config_file)
            if not (selector or output_format or show_selectors):
                self._print_suites(self.test_map)
                return
            self._list_with_metadata(selector, output_format, show_selectors)

    @staticmethod
    def _categories(places, suites):
        """Categories of ``suites`` and their parents, e.g. inference and inference/vllm."""
        found = set()
        for suite in suites:
            parts = places[suite][1].split("/")
            found.update("/".join(parts[:i]) for i in range(1, len(parts) + 1))
        return sorted(found - {"."})

    def _list_with_metadata(self, selector, output_format, show_selectors=False):
        short = output_format is None
        output_format = output_format or "wide"
        hidden = {}
        try:
            selected = parse_selector(selector, SELECTOR_KEYS) if selector else {}
            platform = selected.get("platform")
            scheduler = SCHEDULER_ALIASES.get(selected.get("scheduler"), selected.get("scheduler"))
            places = self._suite_places()
            metadata = self.load_suite_metadata(places)
            if platform:
                platform = metadata.platform_name(platform)
                check_selector_value("platform", platform, metadata.platforms)
            if scheduler:
                check_selector_value("scheduler", scheduler, metadata.schedulers)
            if platform or scheduler:
                visible, hidden = metadata.visible_suites(platform, scheduler)
                parts = {
                    suite: dict(zip(KINDS, metadata.allowed_parts(suite, platform, scheduler))) for suite in visible
                }
            else:
                parts = {suite: metadata.resolve(suite) for suite in places}
            category = selected.get("category")
            if category:
                check_selector_value("category", category, self._categories(places, places))

                def in_category(suite):
                    return places[suite][1] == category or places[suite][1].startswith(category + "/")

                parts = {suite: part for suite, part in parts.items() if in_category(suite)}
                hidden = {suite: switches for suite, switches in hidden.items() if in_category(suite)}
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
        rows = sorted(
            (self._suite_row(suite, places[suite], parts[suite]) for suite in parts),
            key=lambda row: (row["package"], row["category"], row["name"]),
        )
        if show_selectors:
            Printer(output_format, "selectors").render_selectors(
                [
                    {"key": "platform", "values": metadata.platforms},
                    {"key": "scheduler", "values": metadata.schedulers, "aliases": SCHEDULER_ALIASES},
                    {"key": "category", "values": self._categories(places, parts)},
                ]
            )
        else:
            columns = self._columns(metadata)
            if short:
                columns = columns[:3] + tuple(
                    column for value, column in zip((platform, scheduler), columns[3:]) if value
                )
            Printer(output_format, "suites").render(rows, columns, "No test suites match the filters.")
        if hidden:
            print(self._hidden_hint(hidden), file=sys.stderr)

    @staticmethod
    def _suite_row(suite, place, parts):
        pkg_name, category, module_path, _ = place
        row = {"name": suite, "package": pkg_name, "category": category, "module": module_path}
        for kind in KINDS:
            row[kind] = {name: status for name, (status, _) in parts[kind].items()}
        return row

    @staticmethod
    def _columns(metadata):
        def names(statuses, known, short_names=None):
            shown = {name: (short_names or {}).get(name, name) for name in statuses}
            # Every known name present means no filter on this part, so supported names fold into "all".
            if list(statuses) == known and "supported" in statuses.values():
                return ",".join(["all"] + [f"{shown[n]}({s})" for n, s in statuses.items() if s != "supported"])
            return ",".join(shown[n] if s == "supported" else f"{shown[n]}({s})" for n, s in statuses.items())

        return (
            ("PACKAGE", lambda row: row["package"]),
            ("CATEGORY", lambda row: row["category"]),
            ("SUITE", lambda row: row["name"]),
            ("PLATFORMS", lambda row: names(row["platforms"], metadata.platforms)),
            ("SCHEDULERS", lambda row: names(row["schedulers"], metadata.schedulers, SCHEDULER_SHORT_NAMES)),
        )

    @staticmethod
    def _hidden_hint(hidden):
        groups = {}
        for switches in hidden.values():
            key = " ".join(f"{switch}=1" for switch in switches)
            groups[key] = groups.get(key, 0) + 1
        count = len(hidden)
        noun = "suite" if count == 1 else "suites"
        if len(groups) == 1:
            return f"{count} {noun} hidden; set {next(iter(groups))} to show {'it' if count == 1 else 'them'}"
        return f"{count} {noun} hidden; set " + ", ".join(f"{key} to show {n}" for key, n in groups.items())

    @staticmethod
    def _print_suites(test_map):
        # List all test files, categorized by package and module path
        print("\nAvailable Tests")
        print("=" * 80)

        for pkg_name in sorted(test_map.keys()):
            print(f"\nPackage: {pkg_name}")
            print("-" * 80)

            # Group tests by their parent module path
            grouped_tests = {}
            for test_name, module_path in test_map[pkg_name].items():
                # Extract parent module (everything except the last part)
                parent_module = ".".join(module_path.split(".")[:-1])
                if parent_module not in grouped_tests:
                    grouped_tests[parent_module] = []
                grouped_tests[parent_module].append(test_name)

            # Display grouped tests
            for parent_module in sorted(grouped_tests.keys()):
                test_count = len(grouped_tests[parent_module])
                test_word = "test suite" if test_count == 1 else "test suites"
                print(f"\n  {parent_module} ({test_count} {test_word})")
                for test_name in sorted(grouped_tests[parent_module]):
                    print(f"    • {test_name}")

        # Print summary
        total_tests = sum(len(tests) for tests in test_map.values())
        print(f"\n{'=' * 80}")
        print(f"Total: {total_tests} test suites across {len(test_map)} package(s)\n")

    def get_name(self):
        return "list"

    def get_parser(self, subparsers):
        parser = subparsers.add_parser("list", help="List available tests")
        parser.add_argument("test", nargs="?", help="Optional: specific test file to list tests from")
        parser.add_argument("--cluster_file", dest="cluster_file", help="Optional: cluster file for test collection")
        parser.add_argument("--config_file", dest="config_file", help="Optional: config file for test collection")
        parser.add_argument(
            "-l",
            "--selector",
            help="Only suites allowed there or in a category: platform=<gpu>,scheduler=<name>,category=<category>, "
            "e.g. platform=mi355x,scheduler=k8s",
        )
        parser.add_argument(
            "--show-selectors",
            action="store_true",
            help="List the -l keys and their values; -o json or yaml lists every value",
        )
        parser.add_argument(
            "-o",
            "--output-format",
            dest="output_format",
            choices=OUTPUT_FORMATS,
            help="Show statuses: wide, json or yaml (-l alone shows package, category, suite and the filtered parts)",
        )
        parser.set_defaults(_plugin=self)
        return parser

    def get_epilog(self):
        return """
List Commands:
  cvs list                           List all available test files
  cvs list agfhc_cvs                 List all tests in agfhc_cvs
  cvs list -o wide                   Every suite with its platform and scheduler support
  cvs list -l platform=mi355x        Only suites allowed on MI355X (CVS_BETA=1 / CVS_PREVIEW=1 add more)
  cvs list -l scheduler=slurm -o json
                                     Suites allowed on Slurm, as JSON
  cvs list -l category=inference     Only inference suites
  cvs list --show-selectors          The -l keys and their values"""

    def run(self, args):
        self.list_tests(
            args.test,
            cluster_file=args.cluster_file,
            config_file=args.config_file,
            selector=args.selector,
            output_format=args.output_format,
            show_selectors=getattr(args, "show_selectors", False),
        )
