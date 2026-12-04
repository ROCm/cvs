#!/usr/bin/env python3
import argparse
import sys
import os
import importlib
import pkgutil
import importlib.metadata as metadata
from cvs.cli_plugins.base import SubcommandPlugin, preview_enabled
from cvs.extension import ExtensionConfig

PLUGIN_DIR = os.path.join(os.path.dirname(__file__), "cli_plugins")


def get_version():
    """Get the version of cvs and any extension packages.

    Returns version information for:
    - cvs package (always)
    - extension package if configured via extension.ini or CVS_EXTENSION_PKG_NAMES

    Supports extension packages that override package name and version file location
    via extension.ini configuration.
    """
    config = ExtensionConfig()
    versions = []

    # Get cvs version
    try:
        cvs_version = metadata.version("cvs")
    except metadata.PackageNotFoundError:
        # Try version.txt in the package directory first (for installed packages)
        version_file = os.path.join(os.path.dirname(__file__), "version.txt")
        if not os.path.exists(version_file):
            # Fall back to parent directory (for development/source installations)
            version_file = os.path.join(os.path.dirname(__file__), "..", "version.txt")
        if os.path.exists(version_file):
            with open(version_file) as f:
                cvs_version = f.read().strip()
        else:
            cvs_version = "unknown"
    versions.append(f"cvs: {cvs_version}")

    # Get extension version if configured
    extension_pkg_name = config.get_package_name()
    if extension_pkg_name != "cvs":
        try:
            ext_version = metadata.version(extension_pkg_name)
        except metadata.PackageNotFoundError:
            ext_version = "unknown"
        versions.append(f"{extension_pkg_name}: {ext_version}")

    return "\n".join(versions)


def discover_plugins():
    """Discover and instantiate all CLI subcommand plugin classes from the cli_plugins directory.

    This function scans the cli_plugins directory for Python modules, imports them,
    and looks for classes that are subclasses of SubcommandPlugin. It instantiates
    each valid plugin class and returns a list of plugin instances.

    Only classes defined directly in the module (not imported) are considered to
    avoid duplicates from relative imports. Plugins marked preview_only are left
    out unless the CVS_PREVIEW environment variable turns them on.

    Returns:
        list: A list of instantiated plugin objects, sorted by order then alphabetically by name.
    """
    plugins = []
    show_preview = preview_enabled()
    for _, name, ispkg in pkgutil.iter_modules([PLUGIN_DIR]):
        if not ispkg:
            try:
                mod = importlib.import_module(f"cvs.cli_plugins.{name}")
                for attr in dir(mod):
                    obj = getattr(mod, attr)
                    try:
                        # Check if obj is a plugin class: must be a class, subclass of SubcommandPlugin,
                        # not the base class itself, and defined in this module (not imported)
                        if (
                            isinstance(obj, type)
                            and issubclass(obj, SubcommandPlugin)
                            and obj is not SubcommandPlugin
                            and obj.__module__ == mod.__name__
                            and (show_preview or not obj.preview_only)
                        ):
                            plugins.append(obj())
                    except Exception:
                        continue
            except Exception as e:
                print(f"Warning: Failed to load plugin {name}: {e}")

    # Sort plugins by order first, then by name
    return sorted(plugins, key=lambda p: (p.get_order(), p.get_name()))


def build_arg_parser(plugins):
    """Build the main argument parser for the CVS CLI.

    This function creates an ArgumentParser with subparsers for each subcommand plugin.
    It collects epilog text (examples/help) from all plugins and concatenates them
    into the main parser's epilog.

    Args:
        plugins (list): List of instantiated plugin objects.

    Returns:
        argparse.ArgumentParser: The configured argument parser.
    """
    # Collect epilogs from all plugins
    epilogs = [plugin.get_epilog() for plugin in plugins if plugin.get_epilog().strip()]
    epilog = "\n".join(epilogs) if epilogs else ""

    parser = argparse.ArgumentParser(
        description="Cluster Validation Suite (CVS)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=epilog,
    )
    parser.add_argument("--version", action="version", version=get_version())
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    for plugin in plugins:
        plugin.get_parser(subparsers)
    return parser


def main(plugins=None):
    if plugins is None:
        plugins = discover_plugins()
    parser = build_arg_parser(plugins)
    args, extra_pytest_args = parser.parse_known_args()
    args.extra_pytest_args = extra_pytest_args

    # Dispatch to plugin
    if hasattr(args, "_plugin"):
        if args._plugin.preview_only:
            print(
                f"cvs {args._plugin.get_name()} is a preview command and may change in later releases.",
                file=sys.stderr,
            )
        args._plugin.run(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
