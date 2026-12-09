import argparse
import sys

from cvs.core.acceptance import PREVIEW_NOTICE
from cvs.core.acceptance.attempt import DEFAULT_WORKSPACE
from cvs.core.acceptance.runner import run_acceptance

from .base import SubcommandPlugin


class AcceptPlugin(SubcommandPlugin):
    """cvs accept: run an acceptance guide from an acceptance manifest."""

    def get_name(self):
        return "accept"

    def get_cli_status(self):
        return "preview"

    def get_parser(self, subparsers):
        parser = subparsers.add_parser(
            "accept",
            help="(preview) Run an acceptance guide from an acceptance manifest",
            description=f"Run every enabled requirement of an acceptance manifest and judge each one.\n\n{PREVIEW_NOTICE}",
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        parser.add_argument(
            "--manifest",
            required=True,
            help="Acceptance manifest: a copy of a shipped one (cvs config list acceptance_manifest) or your own",
        )
        parser.add_argument("--cluster_file", required=True, help="Cluster file, as for cvs run")
        parser.add_argument(
            "--workspace",
            help=f"Folder for this site's acceptance attempts (default: ./{DEFAULT_WORKSPACE}); "
            "each run gets a new accept-<timestamp> folder in it. $CVS_WORKSPACE is not used",
        )
        parser.add_argument(
            "--config_gen_dir",
            help="Where generated configs go, relative to the attempt folder (default: the manifest's config_gen_dir)",
        )
        parser.add_argument(
            "--golden_node",
            help="Reference node for fact detection (default: the cluster file's head node, recorded as unverified)",
        )
        parser.add_argument(
            "--redetect",
            action="store_true",
            help="Detect the cluster facts again even if the workspace already has them; the old file is kept",
        )
        parser.add_argument(
            "--skip_install", action="store_true", help="Do not run the installer suites; the tools are in place"
        )
        parser.add_argument(
            "--fail_fast",
            action="store_true",
            help="Stop after the first suite that fails; the rest are reported as not run",
        )
        parser.add_argument(
            "--dry_run",
            action="store_true",
            help="Validate, detect facts, generate the configs and print the plan; install and run nothing",
        )
        parser.set_defaults(_plugin=self)
        return parser

    def get_epilog(self):
        return """
Accept Commands:
  cvs accept --manifest <manifest.json> --cluster_file <cluster.json> --dry_run   Check the manifest and print the plan
  cvs accept --manifest <manifest.json> --cluster_file <cluster.json>             Run the acceptance guide"""

    def run(self, args):
        unknown = getattr(args, "extra_pytest_args", [])
        if unknown:
            # cvs dispatches with parse_known_args, so a mistyped flag such as --golden-node
            # would otherwise be accepted and silently ignored.
            print(f"cvs accept: error: unrecognized arguments: {' '.join(unknown)}", file=sys.stderr)
            sys.exit(2)
        sys.exit(run_acceptance(args))
