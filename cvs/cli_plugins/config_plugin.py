import sys

from .base import SubcommandPlugin, check_selector_value, parse_selector
from . import config_files
from .list_plugin import ListPlugin
from .output import OUTPUT_FORMATS, Printer
from cvs.lib.support_matrix.support_matrix_lib import load_matrix, model_names, norm_model

SELECTOR_KEYS = ("suite", "platform", "model")
SELECTOR_HELP = (
    "Only sample configs for a suite, GPU or model: suite=<suite>,platform=<gpu>,model=<model>, e.g. suite=rccl_perf"
)

CONFIG_COMMANDS = (
    ("list", "List config files grouped by directory"),
    ("list-dirs", "List config directories grouped by category"),
    ("copy", "Copy bundled config file(s) to --output"),
)


class ConfigPlugin(SubcommandPlugin):
    def __init__(self):
        self._matrices = {}

    def get_name(self):
        return "config"

    def get_parser(self, subparsers):
        parser = subparsers.add_parser(
            "config",
            help="Browse or copy bundled CVS config templates",
        )
        config_subparsers = parser.add_subparsers(dest="config_command")

        list_parser = config_subparsers.add_parser(
            "list",
            help=CONFIG_COMMANDS[0][1],
        )
        list_parser.add_argument(
            "path",
            nargs="?",
            default="",
            help="Optional path scope (e.g. configDir1 or configDir1/configDir2)",
        )
        list_parser.add_argument("-l", "--selector", help=SELECTOR_HELP)
        list_parser.add_argument(
            "--show-selectors",
            action="store_true",
            help="List the -l keys and their values; -o json or yaml lists every value",
        )
        list_parser.add_argument(
            "-o",
            "--output-format",
            dest="output_format",
            choices=OUTPUT_FORMATS,
            help="Show each sample config's model, threshold, suites and platforms: wide, json or yaml (-l alone shows config, threshold and the filtered keys)",
        )

        config_subparsers.add_parser(
            "list-dirs",
            help=CONFIG_COMMANDS[1][1],
        ).add_argument(
            "path",
            nargs="?",
            default="",
            help="Optional path scope (e.g. configDir1 or rootName/configDir1)",
        )

        copy_parser = config_subparsers.add_parser(
            "copy",
            help=CONFIG_COMMANDS[2][1],
        )
        copy_parser.add_argument(
            "path",
            nargs="?",
            help="Path to config file (required unless --all or -l)",
        )
        copy_parser.add_argument("-l", "--selector", help=SELECTOR_HELP)
        copy_parser.add_argument(
            "--all",
            action="store_true",
            help="Copy all config files preserving directory structure",
        )
        copy_parser.add_argument(
            "--output",
            required=True,
            help="Destination path to copy config file(s)",
        )
        copy_parser.add_argument("--force", action="store_true", help="Force overwrite of existing files")
        copy_parser.prog = "cvs config copy"

        self._copy_parser = copy_parser
        parser.set_defaults(_plugin=self)
        return parser

    def get_epilog(self):
        return """
Config Commands:
  cvs config                                           List available config commands
  cvs config list-dirs                                 List config directories by category
  cvs config list-dirs <configDir1>                    List directories under a category
  cvs config list                                      List all config files grouped by directory
  cvs config list <configDir1>/<configDir2>            List config files under a directory
  cvs config copy --all --output <destDir>             Copy all bundled configs
  cvs config copy <configPath> --output <dest>         Copy a specific config file
  cvs config copy --all --output <destDir> --force     Copy all bundled configs, overwrite existing
  cvs config list -l suite=rccl_perf                   List the sample configs of one suite
  cvs config list -l model=gpt-oss-120b -o wide        List the sample configs that run a model
  cvs config list --show-selectors                     The -l keys and their values
  cvs config list -l platform=mi355x                   List the sample configs for MI355X
  cvs config copy -l suite=rccl_perf --output <dir>    Copy the sample configs of one suite
  cvs config list -o wide                              List sample configs with their suites and platforms"""

    def _print_command_catalog(self):
        print("Available config commands:")
        for name, description in CONFIG_COMMANDS:
            print(f"  {name} - {description}")

    def run(self, args):
        command = getattr(args, "config_command", None)
        if command == "list":
            self._run_list(
                args.path or "",
                getattr(args, "selector", None),
                getattr(args, "output_format", None),
                getattr(args, "show_selectors", False),
            )
        elif command == "list-dirs":
            self._run_list_dirs(args.path or "")
        elif command == "copy":
            self._run_copy(args)
        else:
            self._print_command_catalog()

    def _scoped_roots(self, path):
        root_filter, subpath = config_files.parse_scope(path)
        roots = config_files.filter_roots(config_files.find_config_roots(), root_filter)
        return roots, subpath, root_filter

    def _is_scoped(self, path, root_filter):
        return bool(path) and root_filter is None

    def _run_list_dirs(self, path):
        roots, subpath, root_filter = self._scoped_roots(path)
        scoped = self._is_scoped(path, root_filter)
        found = False
        root_results = []

        for root in roots:
            files = config_files.list_config_files(root, subpath)
            if not files:
                continue

            found = True
            label = config_files.root_name(root)
            dir_paths, root_files = config_files.collect_dir_entries(files)
            root_results.append((label, dir_paths, root_files))

        if not found:
            print("No config directories found at the specified path.")
            return

        show_root_headers = not scoped or len(root_results) > 1

        for root_idx, (label, dir_paths, root_files) in enumerate(root_results):
            if root_idx > 0:
                print()

            if show_root_headers:
                print(f"{label}_dirs:")

            if dir_paths:
                if scoped:
                    for dir_path in dir_paths:
                        prefix = "  " if show_root_headers else ""
                        print(f"{prefix}{dir_path}/")
                else:
                    groups = config_files.group_dirs_by_first_segment(dir_paths)
                    for group_idx, (group_name, entries) in enumerate(groups.items()):
                        if group_idx > 0:
                            print()
                        print(f"  {group_name}:")
                        for entry in entries:
                            print(f"    {entry}")

            if root_files:
                prefix = "  " if show_root_headers or not scoped else ""
                for entry in root_files:
                    print(f"{prefix}{entry}")

    def _config_filter(self, selector):
        """(metadata, select, platform): select(root, configs) keeps the sample configs ``selector`` matches.

        Prints notes and errors on stderr.
        """
        try:
            selected = parse_selector(selector, SELECTOR_KEYS) if selector else {}
            suite, platform, model = selected.get("suite"), selected.get("platform"), selected.get("model")
            lister = ListPlugin()
            places = lister._suite_places()
            metadata = lister.load_suite_metadata(places)
            if suite:
                check_selector_value("suite", suite, sorted(places))
            if platform:
                platform = metadata.platform_name(platform)
                check_selector_value("platform", platform, metadata.platforms)
            if model:
                self._check_model(model)
            hidden = metadata.visible_suites(platform)[1]
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
        if suite in hidden:
            switches = " ".join(f"{switch}=1" for switch in hidden[suite])
            print(f"{suite} is hidden; set {switches} to show its configs", file=sys.stderr)

        def select(root, configs):
            if config_files.root_name(root) != "config_file":
                return []
            kept = metadata.suite_configs(configs, suite, platform)
            if model:
                kept = [config for config in kept if norm_model(model) in self._model(root, config)[1]]
            return kept

        if suite and suite not in hidden:
            roots = config_files.find_config_roots()
            if not any(metadata.suite_configs(config_files.list_config_files(root, ""), suite) for root in roots):
                print(f"{suite} has no sample configs; try -l platform=<gpu>", file=sys.stderr)

        return metadata, select, platform

    def _check_model(self, model):
        """Raise ValueError when no sample config runs ``model``."""
        labels, names = set(), set()
        for root in config_files.find_config_roots():
            if config_files.root_name(root) != "config_file":
                continue
            for config in config_files.list_config_files(root, ""):
                if not config_files.is_threshold_file(config):
                    label, config_names = self._model(root, config)
                    labels.add(label)
                    names |= config_names
        if norm_model(model) not in names:
            check_selector_value("model", model, sorted(labels - {""}))

    def _model(self, root, config):
        """(label, names) of the model ``config`` runs; see model_names()."""
        parts = config.split("/")
        category, framework = parts[0], parts[1] if len(parts) > 2 else None
        if category not in self._matrices:
            try:
                self._matrices[category] = load_matrix(category)
            except FileNotFoundError:
                self._matrices[category] = {}
        return model_names(self._matrices[category], framework, config_files.read_config(root, config))

    def _threshold(self, metadata, root, config, platform):
        """The threshold value list shows and copy brings for ``config``: on ``platform``, see platform_threshold()."""
        if platform:
            return config_files.platform_threshold(root, config, platform, metadata.platforms)
        return config_files.named_threshold(root, config)

    def _config_rows(self, path, selector):
        """(metadata, rows, platform): one row per sample config ``selector`` keeps; threshold files are left out."""
        roots, subpath, _ = self._scoped_roots(path)
        metadata, select, platform = self._config_filter(selector)
        rows = []
        for root in roots:
            for config in select(root, config_files.list_config_files(root, subpath)):
                if config_files.is_threshold_file(config):
                    continue
                suites, platforms = metadata.config_owner(config)
                rows.append(
                    {
                        "config": config,
                        "model": self._model(root, config)[0] or None,
                        "threshold": self._threshold(metadata, root, config, platform) or None,
                        "suites": suites,
                        "platforms": platforms,
                    }
                )
        return metadata, rows, platform

    def _print_selectors(self, path, selector, output_format):
        metadata, rows, platform = self._config_rows(path, selector)
        visible = set(metadata.visible_suites(platform)[0])
        served = {name for row in rows for name in row["platforms"]}
        Printer(output_format or "wide", "selectors").render_selectors(
            [
                {"key": "suite", "values": sorted({s for row in rows for s in row["suites"]} & visible)},
                {"key": "platform", "values": [p for p in metadata.platforms if p in served]},
                {"key": "model", "values": sorted({row["model"] for row in rows if row["model"]})},
            ]
        )

    def _print_config_rows(self, path, selector, output_format):
        metadata, rows, _ = self._config_rows(path, selector)
        columns = (
            (None, ("CONFIG", lambda row: row["config"])),
            ("model", ("MODEL", lambda row: row["model"] or "-")),
            (None, ("THRESHOLD", lambda row: row["threshold"] or "-")),
            ("suite", ("SUITES", lambda row: ",".join(row["suites"]) or "-")),
            (
                "platform",
                (
                    "PLATFORMS",
                    lambda row: "all" if row["platforms"] == metadata.platforms else ",".join(row["platforms"]),
                ),
            ),
        )
        if output_format is None:
            selected = parse_selector(selector, SELECTOR_KEYS) if selector else {}
            columns = [column for key, column in columns if key is None or key in selected]
        else:
            columns = [column for _, column in columns]
        Printer(output_format or "wide", "configs").render(rows, columns, "No sample configs match.")

    def _run_list(self, path, selector=None, output_format=None, show_selectors=False):
        if show_selectors:
            self._print_selectors(path, selector, output_format)
            return
        if selector or output_format:
            self._print_config_rows(path, selector, output_format)
            return
        roots, subpath, root_filter = self._scoped_roots(path)
        scoped = self._is_scoped(path, root_filter)
        root_results = []

        for root in roots:
            files = config_files.list_config_files(root, subpath)
            if not files:
                continue

            label = config_files.root_name(root)
            grouped = config_files.group_files_by_dir(files)
            root_results.append((label, grouped))

        if not root_results:
            print("No config files found at the specified path.")
            return

        show_root_headers = not scoped or len(root_results) > 1

        for root_idx, (label, grouped) in enumerate(root_results):
            if root_idx > 0:
                print()

            if show_root_headers:
                print(f"{label}:")

            for group_idx, (parent, filepaths) in enumerate(grouped.items()):
                if group_idx > 0:
                    print()

                if not parent:
                    for filepath in filepaths:
                        prefix = "  " if show_root_headers or not scoped else ""
                        print(f"{prefix}{filepath}")
                else:
                    prefix = "  " if show_root_headers or not scoped else ""
                    print(f"{prefix}{parent}:")
                    for filepath in filepaths:
                        inner = "    " if show_root_headers or not scoped else "  "
                        print(f"{inner}{filepath}")

    def _run_copy(self, args):
        path = args.path or ""

        selector = getattr(args, "selector", None)
        if selector and (args.all or path):
            print("Error: -l/--selector cannot be combined with a path or --all", file=sys.stderr)
            sys.exit(2)
        if not args.all and not path and not selector:
            self._copy_parser.print_help()
            sys.exit(2)

        if selector:
            metadata, select, platform = self._config_filter(selector)

            def with_thresholds(root, configs):
                kept = select(root, configs)
                # The named file too: an unedited copy still points at it.
                thresholds = {
                    config_files.shipped_path(root, config, value)
                    for config in kept
                    for value in (
                        config_files.named_threshold(root, config),
                        self._threshold(metadata, root, config, platform),
                    )
                }
                return kept + sorted(thresholds - {""} - set(kept))

            config_files.copy_all_configs(
                config_files.find_config_roots(), args.output, force=args.force, select=with_thresholds
            )
            return

        if args.all:
            config_files.copy_all_configs(config_files.find_config_roots(), args.output, force=args.force)
            return

        roots, subpath, _ = self._scoped_roots(path)
        config_files.copy_single_config(roots, subpath, args.output, force=args.force)
