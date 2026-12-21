import argparse
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from cvs.cli_plugins.accept_plugin import AcceptPlugin


class TestAcceptPlugin(unittest.TestCase):
    def setUp(self):
        self.plugin = AcceptPlugin()
        self.root = argparse.ArgumentParser(prog="cvs")
        self.plugin.get_parser(self.root.add_subparsers(dest="command"))

    def parse(self, *argv):
        return self.root.parse_known_args(["accept", *argv])

    def test_is_a_preview_command(self):
        self.assertEqual(self.plugin.get_cli_status(), "preview")

    def test_flags_and_defaults(self):
        args, extra = self.parse("--manifest", "m.json", "--cluster_file", "c.json")
        self.assertEqual(extra, [])
        self.assertEqual((args.manifest, args.cluster_file), ("m.json", "c.json"))
        self.assertIsNone(args.workspace)
        self.assertIsNone(args.config_gen_dir)
        self.assertIsNone(args.golden_node)
        self.assertIsNone(args.job_id)
        self.assertFalse(any((args.redetect, args.skip_install, args.fail_fast, args.dry_run)))
        self.assertIsNone(args.resume)
        self.assertIs(args._plugin, self.plugin)

    def test_every_flag(self):
        args, _ = self.parse(
            "--manifest",
            "m.json",
            "--cluster_file",
            "c.json",
            "--workspace",
            "ws",
            "--config_gen_dir",
            "gen",
            "--golden_node",
            "10.0.0.1",
            "--redetect",
            "--skip_install",
            "--fail_fast",
            "--dry_run",
        )
        self.assertEqual((args.workspace, args.config_gen_dir, args.golden_node), ("ws", "gen", "10.0.0.1"))
        self.assertTrue(all((args.redetect, args.skip_install, args.fail_fast, args.dry_run)))

    def test_manifest_is_optional_at_parse_and_the_cluster_file_is_not(self):
        args, extra = self.parse("--cluster_file", "c.json")
        self.assertEqual((extra, args.manifest, args.cluster_file), ([], None, "c.json"))
        args, extra = self.parse("--manifest", "m.json", "--job_id", "4813")
        self.assertEqual((extra, args.cluster_file, args.job_id), ([], None, "4813"))

    def test_unknown_flag_is_rejected_not_ignored(self):
        args, extra = self.parse("--manifest", "m.json", "--cluster_file", "c.json", "--golden-node", "x")
        args.extra_pytest_args = extra
        err = io.StringIO()
        with redirect_stderr(err), mock.patch("cvs.cli_plugins.accept_plugin.run_acceptance") as run:
            with self.assertRaises(SystemExit) as ctx:
                self.plugin.run(args)
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("unrecognized arguments: --golden-node x", err.getvalue())
        run.assert_not_called()

    def test_run_exits_with_the_runner_code(self):
        args, _ = self.parse("--manifest", "m.json", "--cluster_file", "c.json")
        args.extra_pytest_args = []
        with mock.patch("cvs.cli_plugins.accept_plugin.run_acceptance", return_value=1):
            with self.assertRaises(SystemExit) as ctx:
                self.plugin.run(args)
        self.assertEqual(ctx.exception.code, 1)

    def test_help_says_preview(self):
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit):
            self.parse("--help")
        self.assertIn("PREVIEW: cvs accept is a preview feature", out.getvalue())
        self.assertIn("(preview)", self.root.format_help())


if __name__ == "__main__":
    unittest.main()
