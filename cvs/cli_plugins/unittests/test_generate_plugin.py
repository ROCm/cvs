import argparse
import io
import os
import types
import unittest
from importlib.machinery import FileFinder
from pkgutil import ModuleInfo
from unittest.mock import MagicMock, patch

from cvs.cli_plugins.base import CliStatusMixin
from cvs.cli_plugins.generate_plugin import GeneratePlugin, GeneratorPlugin, _discover_generators


def _fake_generator_class(status):
    class Generator(GeneratorPlugin):
        generate = MagicMock()

        def get_name(self):
            return f"{status}_gen"

        def get_description(self):
            return f"the {status} generator"

        def get_cli_status(self):
            return status

        def get_parser(self):
            parser = argparse.ArgumentParser()
            parser.add_argument("--out")
            return parser

    Generator.__name__ = f"{status.capitalize()}Generator"
    return Generator


class TestGeneratorCliStatus(unittest.TestCase):
    """GeneratePlugin.run() with fake generators found by the real discovery."""

    def setUp(self):
        self.classes = {status: _fake_generator_class(status) for status in ("supported", "preview")}

    def _run(self, generator, generator_args, env):
        """Run `cvs generate [generator] [args]`; return (exit code or None, stdout, stderr)."""
        module = types.ModuleType("cvs.input.generate.fake")
        for cls in self.classes.values():
            cls.__module__ = module.__name__
            setattr(module, cls.__name__, cls)
        found = [ModuleInfo(FileFinder("/fake"), "fake", False)]
        args = argparse.Namespace(generator=generator, generator_args=list(generator_args))
        with (
            patch.dict(os.environ, env, clear=True),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
            # Last: patch() resolves its targets through importlib.import_module.
            patch(
                "cvs.cli_plugins.generate_plugin.pkgutil.iter_modules",
                side_effect=lambda paths: found if paths[0].endswith(os.path.join("input", "generate")) else [],
            ),
            patch("cvs.cli_plugins.generate_plugin.importlib.import_module", return_value=module),
        ):
            try:
                GeneratePlugin().run(args)
                code = None
            except SystemExit as e:
                code = e.code
        return code, stdout.getvalue(), stderr.getvalue()

    def test_generators_are_supported_by_default(self):
        self.assertTrue(issubclass(GeneratorPlugin, CliStatusMixin))

        class Plain(GeneratorPlugin):
            get_name = get_description = get_parser = generate = MagicMock()

        self.assertEqual(Plain().get_cli_status(), "supported")

    def test_preview_generator_hidden_without_switch(self):
        _, stdout, _ = self._run(None, [], {"CVS_PREVIEW": "0"})
        self.assertIn("supported_gen - the supported generator", stdout)
        self.assertNotIn("preview_gen", stdout)

        code, stdout, _ = self._run("preview_gen", ["--out", "x"], {"CVS_PREVIEW": "0"})
        self.assertEqual(code, 1)
        self.assertIn("Error: Generator 'preview_gen' not found.", stdout)
        self.classes["preview"].generate.assert_not_called()

    def test_preview_generator_runs_with_switch_and_one_warning(self):
        _, stdout, _ = self._run(None, [], {"CVS_PREVIEW": "1"})
        self.assertIn("preview_gen - the preview generator", stdout)

        code, _, stderr = self._run("preview_gen", ["--help"], {"CVS_PREVIEW": "1"})
        self.assertEqual(code, 0)
        self.assertEqual(stderr, "")

        code, _, stderr = self._run("preview_gen", ["--out", "x"], {"CVS_PREVIEW": "1"})
        self.assertIsNone(code)
        self.classes["preview"].generate.assert_called_once()
        self.assertEqual(stderr, "cvs generate preview_gen is a preview command (partly built; may change or break).\n")

    def test_supported_generator_runs_without_warning(self):
        code, _, stderr = self._run("supported_gen", ["--out", "x"], {})
        self.assertIsNone(code)
        self.classes["supported"].generate.assert_called_once()
        self.assertEqual(stderr, "")

    def test_unknown_status_names_the_generator(self):
        self.classes["alpha"] = _fake_generator_class("alpha")
        with self.assertRaisesRegex(ValueError, r"^cvs generate alpha_gen: unknown CLI status 'alpha'"):
            self._run(None, [], {})


class TestShippedGenerators(unittest.TestCase):
    def test_every_shipped_generator_has_a_known_status(self):
        with patch.dict(os.environ, {"CVS_BETA": "1", "CVS_PREVIEW": "1"}):
            names = set(_discover_generators())
        self.assertLessEqual({"cluster_json", "rack_cluster_json", "heatmap"}, names)

    def test_config_generators_are_beta(self):
        with patch.dict(os.environ, {"CVS_BETA": "", "CVS_PREVIEW": ""}):
            hidden = set(_discover_generators())
        with patch.dict(os.environ, {"CVS_BETA": "1", "CVS_PREVIEW": ""}):
            shown = set(_discover_generators())
        for name in ("detected_config_json", "suite_config_json"):
            self.assertNotIn(name, hidden)
            self.assertIn(name, shown)


if __name__ == "__main__":
    unittest.main()
