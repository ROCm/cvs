import os
import sys
import importlib.resources as resources
import re
import pytest
from io import StringIO
import contextlib

from .base import SubcommandPlugin
from cvs.extension import ExtensionConfig, CORE_PKG_NAME, CORE_TESTS_DIR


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

        # Directories that hold suite-adjacent files, not runnable test suites.
        # Pruned from the walk so e.g. tests/anc/resources/validate_exe_paths.py
        # or a suite's unittests/ do not show up as suites in `cvs list`.
        skip_dirs = {"resources", "unittests", "__pycache__"}

        # Discover tests from all directories
        for pkg_name, tests_path, tests_dir in all_tests_dirs:
            test_map[pkg_name] = {}
            for root, dirs, files in os.walk(tests_dir):
                # Prune non-suite dirs in place so os.walk skips descending them.
                dirs[:] = [d for d in dirs if d not in skip_dirs]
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

    def list_tests(self, test_name=None, cluster_file=None, config_file=None):
        if test_name:
            self._require_existing_files(cluster_file, config_file)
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
            # List all test files, categorized by package and module path
            print("\nAvailable Tests")
            print("=" * 80)

            for pkg_name in sorted(self.test_map.keys()):
                print(f"\nPackage: {pkg_name}")
                print("-" * 80)

                # Group tests by their parent module path
                grouped_tests = {}
                for test_name, module_path in self.test_map[pkg_name].items():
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
            total_tests = sum(len(tests) for tests in self.test_map.values())
            print(f"\n{'=' * 80}")
            print(f"Total: {total_tests} test suites across {len(self.test_map)} package(s)\n")

    def get_name(self):
        return "list"

    def get_parser(self, subparsers):
        parser = subparsers.add_parser("list", help="List available tests")
        parser.add_argument("test", nargs="?", help="Optional: specific test file to list tests from")
        parser.add_argument("--cluster_file", dest="cluster_file", help="Optional: cluster file for test collection")
        parser.add_argument("--config_file", dest="config_file", help="Optional: config file for test collection")
        parser.set_defaults(_plugin=self)
        return parser

    def get_epilog(self):
        return """
List Commands:
  cvs list                           List all available test files
  cvs list agfhc_cvs                 List all tests in agfhc_cvs"""

    def run(self, args):
        self.list_tests(args.test, cluster_file=args.cluster_file, config_file=args.config_file)
