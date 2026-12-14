import argparse
import io
import json
import os
import tempfile
import textwrap
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import yaml

import cvs.main as main
from cvs.cli_plugins.config_plugin import ConfigPlugin
from cvs.unittests.support import TMP


@mock.patch.dict(os.environ, {"CVS_PREVIEW": "1"})
class TestConfigPlugin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cvs

        cvs_dir = os.path.dirname(cvs.__file__)
        cls.expected_roots = [
            os.path.join(cvs_dir, "input", "config_file"),
            os.path.join(cvs_dir, "input", "cluster_file"),
            os.path.join(cvs_dir, "input", "env_file"),
            os.path.join(cvs_dir, "input", "acceptance_manifest"),
        ]

    def setUp(self):
        self.plugin = ConfigPlugin()
        subparsers = argparse.ArgumentParser().add_subparsers()
        self.plugin.get_parser(subparsers)

    def test_bare_config_shows_catalog(self):
        captured = io.StringIO()
        with redirect_stdout(captured):
            self.plugin.run(argparse.Namespace(config_command=None))
        output = captured.getvalue()
        self.assertIn("Available config commands:", output)
        self.assertIn("list - List config files grouped by directory", output)
        self.assertIn("list-dirs - List config directories grouped by category", output)
        self.assertIn("copy - Copy bundled config file(s) to --output", output)

    def test_bare_config_copy_requires_output(self):
        parser = main.build_arg_parser(main.discover_plugins())
        with self.assertRaises(SystemExit) as exc:
            with redirect_stdout(io.StringIO()):
                parser.parse_args(["config", "copy"])
        self.assertEqual(exc.exception.code, 2)

    def test_config_copy_missing_path_shows_help(self):
        captured = io.StringIO()
        with redirect_stdout(captured):
            with self.assertRaises(SystemExit) as exc:
                self.plugin.run(
                    argparse.Namespace(
                        config_command="copy",
                        path=None,
                        output=f"{TMP}/out",
                        all=False,
                        force=False,
                    )
                )
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("usage: cvs config copy", captured.getvalue())
        self.assertIn("--output OUTPUT", captured.getvalue())

    def test_list_dirs_unscoped(self):
        captured = io.StringIO()
        with redirect_stdout(captured):
            self.plugin.run(argparse.Namespace(config_command="list-dirs", path=""))
        output = captured.getvalue()
        self.assertIn("config_file_dirs:", output)
        self.assertNotIn("config_file:\n", output)
        self.assertIn("training/jaxmaxtext/", output)
        self.assertIn("inference/atom/", output)
        self.assertIn("cluster_file_dirs:", output)
        self.assertIn("cluster.json", output)

    def test_list_dirs_training_scoped(self):
        captured = io.StringIO()
        with redirect_stdout(captured):
            self.plugin.run(argparse.Namespace(config_command="list-dirs", path="training"))
        output = captured.getvalue()
        self.assertIn("training/jaxmaxtext/", output)
        self.assertIn("training/torchtitan/", output)
        self.assertNotIn("inference/atom/", output)
        self.assertNotIn("config_file_dirs:", output)

    def test_list_dirs_rccl_shows_both_roots(self):
        captured = io.StringIO()
        with redirect_stdout(captured):
            self.plugin.run(argparse.Namespace(config_command="list-dirs", path="rccl"))
        output = captured.getvalue()
        self.assertIn("config_file_dirs:", output)
        self.assertIn("env_file_dirs:", output)
        self.assertEqual(output.count("rccl/"), 2)

    def test_list_torchtitan_scoped(self):
        captured = io.StringIO()
        with redirect_stdout(captured):
            self.plugin.run(argparse.Namespace(config_command="list", path="training/torchtitan"))
        output = captured.getvalue()
        self.assertIn("training/torchtitan:", output)
        self.assertIn("training/torchtitan/mi355x_torchtitan_llama-3.1-8b_single.json", output)
        self.assertNotIn("inference/atom/", output)
        self.assertNotIn("config_file:", output)

    def test_list_acceptance_manifests(self):
        captured = io.StringIO()
        with redirect_stdout(captured):
            self.plugin.run(argparse.Namespace(config_command="list", path="acceptance_manifest"))
        output = captured.getvalue()
        self.assertIn("mi325x_acceptance_manifest_v1.json", output)
        self.assertNotIn("host_config.json", output)

    def test_acceptance_manifests_hidden_without_cvs_preview(self):
        captured = io.StringIO()
        with mock.patch.dict(os.environ, {"CVS_PREVIEW": ""}), redirect_stdout(captured):
            self.plugin.run(argparse.Namespace(config_command="list-dirs", path=""))
            self.plugin.run(argparse.Namespace(config_command="list", path="acceptance_manifest"))
        output = captured.getvalue()
        self.assertNotIn("acceptance_manifest", output)
        self.assertNotIn("mi325x_acceptance_manifest_v1.json", output)

    def test_copy_with_a_root_prefix(self):
        for path, name in (
            ("acceptance_manifest/mi325x_acceptance_manifest_v1.json", "manifest.json"),
            ("config_file/platform/host_config.json", "host.json"),
        ):
            with tempfile.TemporaryDirectory() as tmpdir:
                dest = os.path.join(tmpdir, name)
                with redirect_stdout(io.StringIO()):
                    self.plugin.run(
                        argparse.Namespace(config_command="copy", path=path, output=dest, all=False, force=False)
                    )
                self.assertTrue(os.path.isfile(dest), path)

    def test_copy_single_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = os.path.join(tmpdir, "host_config.json")
            captured = io.StringIO()
            with redirect_stdout(captured):
                self.plugin.run(
                    argparse.Namespace(
                        config_command="copy",
                        path="platform/host_config.json",
                        output=dest,
                        all=False,
                        force=False,
                    )
                )
            self.assertTrue(os.path.exists(dest))
            self.assertIn("Copied", captured.getvalue())

    def test_copy_all(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            captured = io.StringIO()
            with redirect_stdout(captured):
                self.plugin.run(
                    argparse.Namespace(
                        config_command="copy",
                        path=None,
                        output=tmpdir,
                        all=True,
                        force=False,
                    )
                )
            for expected_root in self.expected_roots:
                label = os.path.basename(expected_root)
                self.assertTrue(os.path.isdir(os.path.join(tmpdir, label)))
            self.assertIn("Copied", captured.getvalue())

    def test_copy_all_without_output_errors(self):
        parser = main.build_arg_parser(main.discover_plugins())
        with self.assertRaises(SystemExit) as exc:
            with redirect_stdout(io.StringIO()):
                parser.parse_args(["config", "copy", "--all"])
        self.assertEqual(exc.exception.code, 2)

    def test_copy_overwrite_requires_force(self):
        test_config_path = "training/jaxmaxtext/mi3xx_jaxmaxtext_llama-3.3-70b_distributed.json"
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = os.path.join(tmpdir, "cfg.json")
            self.plugin.run(
                argparse.Namespace(
                    config_command="copy",
                    path=test_config_path,
                    output=dest,
                    all=False,
                    force=False,
                )
            )
            with open(dest, "w", encoding="utf-8") as handle:
                handle.write('{"modified": true}')

            captured = io.StringIO()
            with redirect_stdout(captured):
                self.plugin.run(
                    argparse.Namespace(
                        config_command="copy",
                        path=test_config_path,
                        output=dest,
                        all=False,
                        force=False,
                    )
                )
            self.assertIn("already exists", captured.getvalue())

            with redirect_stdout(io.StringIO()):
                self.plugin.run(
                    argparse.Namespace(
                        config_command="copy",
                        path=test_config_path,
                        output=dest,
                        all=False,
                        force=True,
                    )
                )
            with open(dest, encoding="utf-8") as handle:
                content = handle.read()
            self.assertNotIn('"modified": true', content)


class TestConfigSelector(unittest.TestCase):
    """-l / --selector on cvs config list and cvs config copy."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = tmp.name
        self.tests = os.path.join(self.base, "tests")
        self.config_root = os.path.join(self.base, "config_file")
        self.cluster_root = os.path.join(self.base, "cluster_file")
        for rel, text in (
            (
                "tests/_metadata_defaults.yaml",
                "schema_version: 1\nplatforms: {mi300x: supported, mi355x: supported}\nschedulers: {slurm: supported}\n",
            ),
            ("tests/rccl/rccl_perf.py", "def test_a(): pass\n"),
            ("tests/rccl/rccl_regression.py", "def test_a(): pass\n"),
            ("tests/health/rvs_cvs.py", "def test_a(): pass\n"),
            ("tests/health/install/install_rvs.py", "def test_a(): pass\n"),
            ("tests/ompi/install_ompi.py", "def test_a(): pass\n"),
            ("tests/inference/vllm/vllm_single.py", "def test_a(): pass\n"),
            ("config_file/inference/vllm/mi3xx_llama_single.json", '{"model": {"id": "amd/Llama-3.3-70B-FP8"}}'),
            ("config_file/inference/vllm/mi3xx_qwen_single.json", '{"model_name": "/root/models/Qwen3-32B"}'),
            (
                "tests/rccl/_metadata.yaml",
                """
                schema_version: 1
                suites:
                  rccl_perf:
                    configs:
                      rccl/mi300x_perf.json: {platforms: [mi300x]}
                      rccl/perf.json: {platforms: [mi3xx]}
                  rccl_regression:
                    platforms: {mi355x: beta}
                    configs:
                      rccl/regression.json: {platforms: [mi355x]}
                """,
            ),
            ("config_file/rccl/mi300x_perf.json", "{}"),
            ("config_file/rccl/perf.json", '{"threshold_json": "mi355x_perf_threshold.json"}'),
            ("config_file/rccl/mi355x_perf_threshold.json", "{}"),
            ("config_file/rccl/regression.json", "{}"),
            ("config_file/rccl/install.json", "{}"),
            ("config_file/health/rvs.json", "{}"),
            ("cluster_file/cluster.json", "{}"),
        ):
            path = os.path.join(self.base, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(textwrap.dedent(text))
        matrix = {"frameworks": {"vllm": {"models": {"llama-3.3-70b-fp8": {"aliases": ["amd/Llama-3.3-70B-FP8"]}}}}}
        for target, value in (
            ("cvs.cli_plugins.config_plugin.load_matrix", matrix),
            ("cvs.cli_plugins.list_plugin.ListPlugin.get_tests_dirs", [("cvs", "cvs.tests", self.tests)]),
            ("cvs.cli_plugins.config_files.find_config_roots", [self.config_root, self.cluster_root]),
        ):
            patcher = mock.patch(target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        env = mock.patch.dict(os.environ, {"CVS_BETA": "", "CVS_PREVIEW": ""})
        env.start()
        self.addCleanup(env.stop)
        self.plugin = ConfigPlugin()
        subparsers = argparse.ArgumentParser().add_subparsers()
        self.plugin.get_parser(subparsers)

    def _run(self, command, selector, path=None, output_format=None, show_selectors=False, **copy_args):
        args = argparse.Namespace(
            config_command=command,
            path=path,
            selector=selector,
            output_format=output_format,
            show_selectors=show_selectors,
            **copy_args,
        )
        out, err = io.StringIO(), io.StringIO()
        code = None
        with redirect_stdout(out), redirect_stderr(err):
            try:
                self.plugin.run(args)
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_suite_lists_only_its_configs(self):
        _, out, err = self._run("list", "suite=rccl_perf")
        self.assertIn("rccl/mi300x_perf.json", out)
        self.assertIn("rccl/perf.json", out)
        self.assertIn("rccl/install.json", out)
        self.assertNotIn("regression.json", out)
        self.assertNotIn("rvs.json", out)
        self.assertNotIn("cluster.json", out)
        self.assertEqual(err, "")

    def test_platform_keeps_unlisted_configs_and_drops_other_platforms(self):
        _, out, _ = self._run("list", "platform=mi355x")
        self.assertIn("rccl/perf.json", out)
        self.assertIn("health/rvs.json", out)
        self.assertNotIn("cluster.json", out)
        self.assertNotIn("mi300x_perf.json", out)
        self.assertNotIn("regression.json", out)
        with mock.patch.dict(os.environ, {"CVS_BETA": "1"}):
            _, out, _ = self._run("list", "platform=mi355x")
        self.assertIn("rccl/regression.json", out)

    def test_unlisted_configs_belong_to_the_suites_of_their_folder(self):
        for suite in ("rvs_cvs", "install_rvs"):
            with self.subTest(suite=suite):
                _, out, err = self._run("list", f"suite={suite}")
                self.assertIn("health/rvs.json", out)
                self.assertNotIn("rccl/", out)
                self.assertEqual(err, "")
        _, out, _ = self._run("list", "suite=rccl_regression")
        self.assertIn("rccl/install.json", out)
        self.assertNotIn("perf.json", out)

    def test_path_scope_still_applies(self):
        _, out, _ = self._run("list", "platform=mi300x", path="health")
        self.assertIn("health/rvs.json", out)
        self.assertNotIn("rccl/", out)

    def test_notes_for_a_suite_without_configs_or_hidden_by_a_switch(self):
        _, _, err = self._run("list", "suite=install_ompi")
        self.assertIn("install_ompi has no sample configs; try -l platform=<gpu>", err)
        _, out, err = self._run("list", "suite=rccl_regression,platform=mi355x")
        self.assertIn("rccl_regression is hidden; set CVS_BETA=1 to show its configs", err)
        self.assertNotIn("has no sample configs", err)
        self.assertNotIn("regression.json", out)
        self.assertNotIn("install.json", out)

    def test_errors(self):
        for selector, message in (
            ("suite=nope", "unknown suite 'nope'"),
            ("platform=mi999x", "unknown platform 'mi999x'"),
            ("scheduler=slurm", "unknown key 'scheduler'; keys: suite, platform"),
        ):
            with self.subTest(selector=selector):
                code, _, err = self._run("list", selector)
                self.assertEqual(code, 1)
                self.assertIn(message, err)

    def test_output_formats_show_each_config_with_its_threshold_suites_and_platforms(self):
        _, out, _ = self._run("list", "platform=mi300x", path="rccl", output_format="json")
        rows = {row["config"]: row for row in json.loads(out)["configs"]}
        self.assertEqual(sorted(rows), ["rccl/install.json", "rccl/mi300x_perf.json", "rccl/perf.json"])
        self.assertEqual(
            rows["rccl/mi300x_perf.json"],
            {
                "config": "rccl/mi300x_perf.json",
                "model": None,
                "threshold": None,
                "suites": ["rccl_perf"],
                "platforms": ["mi300x"],
            },
        )
        self.assertEqual(rows["rccl/perf.json"]["threshold"], "mi355x_perf_threshold.json <changeme>")
        self.assertEqual(rows["rccl/install.json"]["suites"], ["rccl_perf", "rccl_regression"])
        self.assertEqual(rows["rccl/install.json"]["platforms"], ["mi300x", "mi355x"])
        _, out, _ = self._run("list", None, path="health", output_format="yaml")
        self.assertEqual(
            yaml.safe_load(out),
            {
                "configs": [
                    {
                        "config": "health/rvs.json",
                        "model": None,
                        "threshold": None,
                        "suites": ["install_rvs", "rvs_cvs"],
                        "platforms": ["mi300x", "mi355x"],
                    }
                ]
            },
        )
        _, out, _ = self._run("list", None, path="rccl", output_format="wide")
        lines = [line.split() for line in out.splitlines()]
        self.assertEqual(lines[0], ["CONFIG", "MODEL", "THRESHOLD", "SUITES", "PLATFORMS"])
        self.assertIn(["rccl/install.json", "-", "-", "rccl_perf,rccl_regression", "all"], lines)
        self.assertIn(["rccl/perf.json", "-", "mi355x_perf_threshold.json", "rccl_perf", "all"], lines)
        self.assertNotIn("threshold.json", " ".join(line[0] for line in lines))
        self.assertNotIn("cluster.json", out)
        _, out, err = self._run("list", "suite=install_ompi", output_format="wide")
        self.assertEqual(out, "")
        self.assertIn("No sample configs match.", err)

    def test_selector_hides_threshold_files_from_the_list(self):
        _, out, _ = self._run("list", "suite=rccl_perf")
        self.assertEqual(
            [line.split() for line in out.splitlines()],
            [
                ["CONFIG", "THRESHOLD", "SUITES"],
                ["rccl/install.json", "-", "rccl_perf,rccl_regression"],
                ["rccl/mi300x_perf.json", "-", "rccl_perf"],
                ["rccl/perf.json", "mi355x_perf_threshold.json", "rccl_perf"],
            ],
        )
        _, out, _ = self._run("list", None, path="rccl")
        self.assertIn("rccl/mi355x_perf_threshold.json", out)

    def test_platform_shows_and_copies_its_own_threshold_and_no_platform_shows_the_named_one(self):
        with open(os.path.join(self.config_root, "rccl", "mi300x_perf_threshold.json"), "w") as f:
            f.write("{}")
        for platform, expected in (
            ("mi300x", "mi300x_perf_threshold.json"),
            ("mi355x", "mi355x_perf_threshold.json"),
        ):
            with self.subTest(platform=platform):
                _, out, _ = self._run("list", f"suite=rccl_perf,platform={platform}", output_format="json")
                rows = {row["config"]: row for row in json.loads(out)["configs"]}
                self.assertEqual(rows["rccl/perf.json"]["threshold"], expected)
        _, out, _ = self._run("list", "suite=rccl_perf")
        self.assertIn(
            ["rccl/perf.json", "mi355x_perf_threshold.json", "rccl_perf"], [line.split() for line in out.splitlines()]
        )
        output = os.path.join(self.base, "out")
        code, _, _ = self._run("copy", "suite=rccl_perf,platform=mi300x", output=output, all=False, force=False)
        self.assertIsNone(code)
        copied = {os.path.relpath(os.path.join(d, f), output) for d, _, fs in os.walk(output) for f in fs}
        self.assertLessEqual(
            {"config_file/rccl/mi300x_perf_threshold.json", "config_file/rccl/mi355x_perf_threshold.json"}, copied
        )

    def test_copy_brings_the_threshold_file_a_config_names(self):
        output = os.path.join(self.base, "out")
        code, _, _ = self._run("copy", "suite=rccl_perf,platform=mi300x", output=output, all=False, force=False)
        self.assertIsNone(code)
        copied = sorted(os.path.relpath(os.path.join(d, f), output) for d, _, fs in os.walk(output) for f in fs)
        self.assertIn("config_file/rccl/perf.json", copied)
        self.assertIn("config_file/rccl/mi355x_perf_threshold.json", copied)

    def test_model_selects_by_the_matrix_key_or_an_alias_exactly(self):
        for model in ("llama-3.3-70b-fp8", "LLAMA_3.3_70B_FP8", "amd/Llama-3.3-70B-FP8"):
            with self.subTest(model=model):
                _, out, _ = self._run("list", f"model={model}", output_format="json")
                rows = json.loads(out)["configs"]
                self.assertEqual([row["config"] for row in rows], ["inference/vllm/mi3xx_llama_single.json"])
                self.assertEqual(rows[0]["model"], "llama-3.3-70b-fp8")
        _, out, _ = self._run("list", "model=qwen3-32b")
        self.assertIn("inference/vllm/mi3xx_qwen_single.json", out)
        code, out, err = self._run("list", "model=llama-3.3-70b", output_format="wide")
        self.assertEqual((code, out), (1, ""))
        self.assertIn(
            "unknown model 'llama-3.3-70b'; did you mean llama-3.3-70b-fp8? (known: llama-3.3-70b-fp8,qwen3-32b)", err
        )

    def test_a_known_model_no_config_of_the_suite_runs_matches_nothing(self):
        code, out, err = self._run("list", "suite=rccl_perf,model=qwen3-32b")
        self.assertEqual((code, out, err), (None, "", "No sample configs match.\n"))

    def test_selector_alone_adds_a_column_per_filtered_key(self):
        for selector, header in (
            ("platform=mi300x", ["CONFIG", "THRESHOLD", "PLATFORMS"]),
            ("model=qwen3-32b", ["CONFIG", "MODEL", "THRESHOLD"]),
            ("suite=rccl_perf,platform=mi300x", ["CONFIG", "THRESHOLD", "SUITES", "PLATFORMS"]),
        ):
            with self.subTest(selector=selector):
                _, out, _ = self._run("list", selector)
                self.assertEqual(out.splitlines()[0].split(), header)

    def test_show_selectors_lists_values_within_the_filter(self):
        _, out, _ = self._run("list", None, path="inference", show_selectors=True)
        self.assertEqual(
            [line.split(None, 1) for line in out.splitlines()],
            [
                ["KEY", "VALUES"],
                ["suite", "vllm_single"],
                ["platform", "mi300x,mi355x"],
                ["model", "llama-3.3-70b-fp8,qwen3-32b"],
            ],
        )
        _, out, _ = self._run("list", "suite=rccl_perf", output_format="yaml", show_selectors=True)
        rows = {row["key"]: row["values"] for row in yaml.safe_load(out)["selectors"]}
        self.assertEqual(
            rows, {"suite": ["rccl_perf", "rccl_regression"], "platform": ["mi300x", "mi355x"], "model": []}
        )

    def test_copy_copies_the_filtered_set(self):
        output = os.path.join(self.base, "out")
        code, out, _ = self._run("copy", "suite=rccl_perf", output=output, all=False, force=False)
        self.assertIsNone(code)
        self.assertIn("Copied 4 config files", out)
        copied = sorted(os.path.relpath(os.path.join(d, f), output) for d, _, fs in os.walk(output) for f in fs)
        self.assertEqual(
            copied,
            [
                "config_file/rccl/install.json",
                "config_file/rccl/mi300x_perf.json",
                "config_file/rccl/mi355x_perf_threshold.json",
                "config_file/rccl/perf.json",
            ],
        )

    def test_copy_refuses_a_selector_with_a_path_or_all(self):
        for path, copy_all in (("rccl/perf.json", False), (None, True)):
            with self.subTest(path=path, all=copy_all):
                code, _, err = self._run("copy", "suite=rccl_perf", path=path, output="x", all=copy_all, force=False)
                self.assertEqual(code, 2)
                self.assertIn("-l/--selector cannot be combined with a path or --all", err)

    def test_parser_has_selector_on_list_and_copy(self):
        parser = argparse.ArgumentParser()
        self.plugin.get_parser(parser.add_subparsers())
        self.assertEqual(parser.parse_args(["config", "list", "-l", "suite=a"]).selector, "suite=a")
        self.assertEqual(parser.parse_args(["config", "list", "-o", "json"]).output_format, "json")
        self.assertTrue(parser.parse_args(["config", "list", "--show-selectors"]).show_selectors)
        args = parser.parse_args(["config", "copy", "--selector", "platform=b", "--output", "o"])
        self.assertEqual((args.selector, args.output), ("platform=b", "o"))


if __name__ == "__main__":
    unittest.main()
