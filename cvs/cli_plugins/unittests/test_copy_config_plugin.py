import unittest
import warnings
import os
import tempfile
import argparse
import io
from unittest.mock import patch
from contextlib import redirect_stdout, redirect_stderr

from cvs.cli_plugins.copy_config_plugin import CopyConfigPlugin
from cvs.cli_plugins import config_files
from cvs.lib.config_catalog import ConfigCatalog


class TestCopyConfigPlugin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Hardcode expected root directories using the cvs package path
        import cvs

        cvs_dir = os.path.dirname(cvs.__file__)
        cls.expected_roots = [
            os.path.join(cvs_dir, "input", "config_file"),
            os.path.join(cvs_dir, "input", "cluster_file"),
            os.path.join(cvs_dir, "input", "env_file"),
        ]

    def setUp(self):
        self.plugin = CopyConfigPlugin()

    def test_find_config_root(self):
        """Test finding config root directories"""
        roots = config_files.find_config_roots()

        # Should match the expected roots
        self.assertEqual(sorted(roots), sorted(self.expected_roots))

    def test_run_list_mode(self):
        """Test listing configs when no output specified"""
        args = argparse.Namespace()
        args.output = None
        args.list = True
        args.path = None
        args.all = False
        args.force = False

        captured_out = io.StringIO()
        captured_err = io.StringIO()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with redirect_stdout(captured_out), redirect_stderr(captured_err):
                self.plugin.run(args)

        self.assertIn("Configs under", captured_out.getvalue())
        self.assertIn("deprecated", captured_err.getvalue())
        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, DeprecationWarning)

    def test_list_suite_configs(self):
        args = argparse.Namespace(path="vllm_single", output=None, list=True, all=False, force=False)

        captured_output = io.StringIO()
        with redirect_stdout(captured_output):
            self.plugin.run(args)

        output = captured_output.getvalue()
        self.assertIn("Configs for vllm_single", output)
        self.assertIn("inference/vllm/mi4xx_vllm_deepseek-v4-flash_fp8_single.json", output)

    def test_list_suite_configs_for_platform(self):
        args = argparse.Namespace(path="vllm_single", output=None, list=True, all=False, force=False, platform="mi455")

        captured_output = io.StringIO()
        with redirect_stdout(captured_output):
            self.plugin.run(args)

        output = captured_output.getvalue()
        self.assertIn("Configs for vllm_single on mi455", output)
        self.assertIn("inference/vllm/mi4xx_vllm_deepseek-v4-flash_fp8_single.json", output)

    def test_platform_filter_keeps_shared_config(self):
        args = argparse.Namespace(path="rccl_perf", output=None, list=True, all=False, force=False, platform="mi355")

        captured_output = io.StringIO()
        with redirect_stdout(captured_output):
            self.plugin.run(args)

        self.assertIn("rccl/rccl_config.json", captured_output.getvalue())

    def test_platform_requires_suite_name(self):
        args = argparse.Namespace(path="training", output=None, list=True, all=False, force=False, platform="mi355")

        captured_output = io.StringIO()
        with redirect_stdout(captured_output):
            self.plugin.run(args)

        self.assertIn("--platform requires a test suite", captured_output.getvalue())

    @patch("cvs.cli_plugins.copy_config_plugin.load_config_catalog")
    def test_unavailable_suite_has_a_clear_message(self, mock_load_catalog):
        mock_load_catalog.return_value = ConfigCatalog([], {"test_aorta": "No default config is bundled."})

        captured_output = io.StringIO()
        with redirect_stdout(captured_output):
            self.plugin._list_suite_configs("test_aorta", None, {"test_aorta"})

        self.assertIn("No bundled config is available for test_aorta", captured_output.getvalue())

    def test_run_copy_all_success(self):
        """Test successful copy of all configs"""
        with tempfile.TemporaryDirectory() as temp_dir:
            args = argparse.Namespace()
            args.output = temp_dir
            args.path = None
            args.all = True
            args.force = False
            args.list = False

            self.plugin.run(args)

            # Check that directories for all expected roots are created and contain files
            for expected_root in self.expected_roots:
                dir_name = os.path.basename(expected_root)
                expected_dir = os.path.join(temp_dir, dir_name)

                # Directory should exist
                self.assertTrue(os.path.exists(expected_dir), f"Directory {dir_name} should be created")
                self.assertTrue(os.path.isdir(expected_dir), f"{expected_dir} should be a directory")

                # Directory should contain files (recursively)
                files_in_dir = []
                for root, dirs, files in os.walk(expected_dir):
                    files_in_dir.extend(files)

                self.assertGreater(len(files_in_dir), 0, f"Directory {dir_name} should contain config files")
                print(f"Directory {dir_name} contains {len(files_in_dir)} files")

    def test_run_overwrite_behavior(self):
        """Test overwrite behavior with and without --force flag"""

        # Use a specific config file for testing
        test_config_path = "training/jaxmaxtext/mi3xx_jaxmaxtext_llama-3.3-70b_distributed.json"

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "test_config.json")

            # First, copy the config file to create an existing file
            args_initial = argparse.Namespace()
            args_initial.output = output_path
            args_initial.path = test_config_path
            args_initial.all = False
            args_initial.force = False
            args_initial.list = False

            # Copy the file initially
            self.plugin.run(args_initial)

            # Verify the file was created
            self.assertTrue(os.path.exists(output_path), "Initial file should be created")

            # Get the original file content
            with open(output_path, "r") as f:
                original_content = f.read()

            # Modify the file content to simulate a different file
            modified_content = '{"modified": true}'
            with open(output_path, "w") as f:
                f.write(modified_content)

            # Test 1: Try to copy without --force (should fail)
            captured_output = io.StringIO()
            with redirect_stdout(captured_output):
                args_no_force = argparse.Namespace()
                args_no_force.output = output_path
                args_no_force.path = test_config_path
                args_no_force.all = False
                args_no_force.force = False
                args_no_force.list = False

                self.plugin.run(args_no_force)

            output_no_force = captured_output.getvalue()

            # Should print error about existing file
            self.assertIn("Error: File", output_no_force)
            self.assertIn("already exists", output_no_force)
            self.assertIn("--force", output_no_force)

            # File should still exist with modified content (not overwritten)
            self.assertTrue(os.path.exists(output_path), "File should still exist")
            with open(output_path, "r") as f:
                current_content = f.read()
            self.assertEqual(current_content, modified_content, "File content should be unchanged without --force")

            # Test 2: Try to copy with --force (should succeed)
            captured_output = io.StringIO()
            with redirect_stdout(captured_output):
                args_with_force = argparse.Namespace()
                args_with_force.output = output_path
                args_with_force.path = test_config_path
                args_with_force.all = False
                args_with_force.force = True
                args_with_force.list = False

                self.plugin.run(args_with_force)

            output_with_force = captured_output.getvalue()

            # Should not print error about existing file
            self.assertNotIn("Error: File", output_with_force)
            self.assertNotIn("already exists", output_with_force)

            # File should exist with original content (overwritten)
            self.assertTrue(os.path.exists(output_path), "File should still exist")
            with open(output_path, "r") as f:
                final_content = f.read()
            self.assertEqual(final_content, original_content, "File content should be overwritten with --force")

    def test_run_single_file_overwrite_behavior(self):
        """Test overwrite behavior for single file copy with and without --force"""

        # Use a specific config file for testing
        test_config_path = "training/jaxmaxtext/mi3xx_jaxmaxtext_llama-3.3-70b_distributed.json"

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "test_config.json")

            # First, copy the config file to create an existing file
            args_initial = argparse.Namespace()
            args_initial.output = output_path
            args_initial.path = test_config_path
            args_initial.all = False
            args_initial.force = False
            args_initial.list = False

            # Copy the file initially
            self.plugin.run(args_initial)

            # Verify the file was created
            self.assertTrue(os.path.exists(output_path), "Initial file should be created")

            # Get the original file content
            with open(output_path, "r") as f:
                original_content = f.read()

            # Modify the file content to simulate a different file
            modified_content = '{"modified": true}'
            with open(output_path, "w") as f:
                f.write(modified_content)

            # Test 1: Try to copy without --force (should fail and not overwrite)
            captured_output = io.StringIO()
            with redirect_stdout(captured_output):
                args_no_force = argparse.Namespace()
                args_no_force.output = output_path
                args_no_force.path = test_config_path
                args_no_force.all = False
                args_no_force.force = False
                args_no_force.list = False

                self.plugin.run(args_no_force)

            output_no_force = captured_output.getvalue()

            # Should print error about existing file
            self.assertIn("Error: File", output_no_force)
            self.assertIn("already exists", output_no_force)
            self.assertIn("--force", output_no_force)

            # File should still exist with modified content (not overwritten)
            self.assertTrue(os.path.exists(output_path), "File should still exist")
            with open(output_path, "r") as f:
                current_content = f.read()
            self.assertEqual(current_content, modified_content, "File content should be unchanged without --force")

            # Test 2: Try to copy with --force (should succeed and overwrite)
            captured_output = io.StringIO()
            with redirect_stdout(captured_output):
                args_with_force = argparse.Namespace()
                args_with_force.output = output_path
                args_with_force.path = test_config_path
                args_with_force.all = False
                args_with_force.force = True
                args_with_force.list = False

                self.plugin.run(args_with_force)

            output_with_force = captured_output.getvalue()

            # Should not print error about existing file
            self.assertNotIn("Error: File", output_with_force)
            self.assertNotIn("already exists", output_with_force)

            # File should exist with original content (overwritten)
            self.assertTrue(os.path.exists(output_path), "File should still exist")
            with open(output_path, "r") as f:
                current_content = f.read()
            self.assertNotEqual(current_content, modified_content, "File content should be overwritten")
            self.assertEqual(current_content, original_content, "File content should match original config")


class TestCopyConfigPluginExtension(unittest.TestCase):
    """Test copy-config plugin finds core config roots"""

    def test_find_config_root_returns_list(self):
        """Test that find_config_roots returns a list of directories"""
        roots = config_files.find_config_roots()

        # Should return a list
        self.assertIsInstance(roots, list)
        # Should have at least the core cvs config roots
        self.assertGreater(len(roots), 0)
        # Roots should exist
        for root in roots:
            self.assertTrue(os.path.exists(root), f"Root {root} should exist")

    def test_find_config_file_in_core_package(self):
        """Test finding config files from core cvs package"""
        roots = config_files.find_config_roots()

        # Should be able to find a file that exists in core package
        found_file = config_files.find_config_file(roots, "platform/host_config.json")
        self.assertIsNotNone(found_file)
        self.assertTrue(os.path.exists(found_file))

    def test_copy_config_from_core_package(self):
        """Test copying config file from core package"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = os.path.join(tmpdir, "copied_config.json")

            args = argparse.Namespace()
            args.output = output_file
            args.path = "platform/host_config.json"
            args.all = False
            args.force = False
            args.list = False

            plugin = CopyConfigPlugin()
            plugin.run(args)

            # Should have copied the file
            self.assertTrue(os.path.exists(output_file))
            with open(output_file, "r") as f:
                content = f.read()
            # Should have valid JSON content
            self.assertIn("{", content)


if __name__ == "__main__":
    unittest.main()
