import sys
import warnings

from .base import SubcommandPlugin
from . import config_files
from cvs.lib.config_catalog import ConfigCatalogError, load_config_catalog
from cvs.cli_plugins.list_plugin import ListPlugin

COPY_CONFIG_LIST_DEPRECATION = "copy-config --list is deprecated; use 'cvs config list' or 'cvs config list-dirs'"


class CopyConfigPlugin(SubcommandPlugin):
    def get_name(self):
        return "copy-config"

    def get_parser(self, subparsers):
        parser = subparsers.add_parser(
            "copy-config", help="List or copy config files from CVS package. Lists configs if --output not specified."
        )
        parser.add_argument(
            "path",
            nargs="?",
            help="Path to config file (e.g. configDir1/config1.json)",
        )
        parser.add_argument("--all", action="store_true", help="Copy all config files preserving directory structure")
        parser.add_argument("--output", help="Destination path to copy config file(s)")
        parser.add_argument(
            "--list",
            action="store_true",
            help="List available config files at the given path (lists all if no path specified)",
        )
        parser.add_argument(
            "--platform",
            help="Only list configs supported by this platform when a test suite is specified",
        )
        parser.add_argument("--force", action="store_true", help="Force overwrite of existing files")
        parser.set_defaults(_plugin=self)
        return parser

    def get_epilog(self):
        return """
Copy-Config Commands:
  cvs copy-config                         List all available config files (deprecated: use cvs config list)
  cvs copy-config <configDir1>            List configs in a directory
  cvs copy-config --list                  Same as above (list all)
  cvs copy-config <configDir1> --list     Same as above (list directory)
  cvs copy-config --list <suite>          List configs supported by a test suite
  cvs copy-config --list <suite> --platform mi355

  Note: prefer cvs config list / cvs config list-dirs for browsing templates

  cvs copy-config --all --output <destDir>              Copy all config files preserving directory structure
  cvs copy-config <configPath> --output <dest>          Copy a specific config file
  cvs copy-config --all --output <destDir> --force        Force overwrite existing files"""

    def _warn_list_deprecated(self):
        warnings.warn(COPY_CONFIG_LIST_DEPRECATION, DeprecationWarning, stacklevel=3)
        print(COPY_CONFIG_LIST_DEPRECATION, file=sys.stderr)

    @staticmethod
    def _suite_names():
        """Return the runnable suite names shown by ``cvs list``."""
        return {suite for tests in ListPlugin.discover_tests().values() for suite in tests}

    def _list_suite_configs(self, suite, platform, suite_names):
        """Print catalogued configs for a suite and optional platform."""
        try:
            catalog = load_config_catalog()
            catalog.validate_suites(suite_names)
            configurations = catalog.configurations_for(suite, platform)
        except ConfigCatalogError as error:
            print(f"Error: {error}")
            return

        if configurations:
            heading = f"Configs for {suite}"
            if platform:
                heading += f" on {platform.lower()}"
            print(f"{heading}:")
            for configuration in configurations:
                print(f"  {configuration.path}")
            return

        unavailable_reason = catalog.unavailable_reason(suite)
        if unavailable_reason:
            print(f"No bundled config is available for {suite}: {unavailable_reason}")
        elif platform:
            print(f"No bundled config is available for {suite} on {platform.lower()}.")
        else:
            print(f"No bundled config is available for {suite}.")

    def run(self, args):
        roots = config_files.find_config_roots()
        path = args.path or ""
        platform = getattr(args, "platform", None)

        if args.all:
            config_files.copy_all_configs(roots, args.output, force=args.force)
            return

        if args.list or not args.output:
            suite_names = self._suite_names()
            if path in suite_names:
                self._list_suite_configs(path, platform, suite_names)
                return
            if platform:
                if path:
                    print(f"Error: --platform requires a test suite from 'cvs list', not '{path}'.")
                else:
                    print("Error: --platform requires a test suite from 'cvs list'.")
                return
            self._warn_list_deprecated()
            config_files.print_flat_config_list(roots, path)
            return

        config_files.copy_single_config(roots, path, args.output, force=args.force)
