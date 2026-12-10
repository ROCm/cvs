"""Tests for the preflight ROCm version consistency check."""

import json
import unittest
from unittest.mock import MagicMock

from cvs.lib.preflight.version_check import RocmVersionCheck

AMD_SMI_JSON = json.dumps(
    [
        {
            'tool': 'AMDSMI Tool',
            'version': '26.2.1+fc0010cf6a',
            'amdsmi_library_version': '26.2.1',
            'rocm_version': '7.2.0',
            'amdgpu_version': '6.8.5',
            'amd_hsmp_driver_version': 'N/A',
        }
    ],
    indent=4,
)


class TestExtractRocmVersion(unittest.TestCase):
    def extract(self, output):
        return RocmVersionCheck._extract_rocm_version(output)

    def test_clean_json_array(self):
        self.assertEqual(self.extract(AMD_SMI_JSON + '\n'), '7.2.0')

    def test_json_object(self):
        self.assertEqual(self.extract('{"rocm_version": " 6.4.1 "}'), '6.4.1')

    def test_stderr_text_after_json(self):
        self.assertEqual(self.extract(AMD_SMI_JSON + '\nhello\n'), '7.2.0')

    def test_stdout_text_before_json(self):
        self.assertEqual(self.extract('Welcome to node\n' + AMD_SMI_JSON + '\n'), '7.2.0')

    def test_noise_on_both_sides(self):
        self.assertEqual(self.extract('hello\n' + AMD_SMI_JSON + '\nbye\n'), '7.2.0')

    def test_noise_containing_brackets_and_braces(self):
        noise = '[ INFO ] module init {done}\n[1] finished\n'
        self.assertEqual(self.extract(noise + AMD_SMI_JSON + '\n[ WARN ] trailing\n'), '7.2.0')

    def test_first_document_with_rocm_version_wins(self):
        output = '{"status": "ok"}\n' + AMD_SMI_JSON + '\n{"rocm_version": "6.0.0"}\n'
        self.assertEqual(self.extract(output), '7.2.0')

    def test_not_found_sentinel(self):
        self.assertEqual(self.extract('NOT_FOUND\n'), 'NOT_FOUND')

    def test_sentinel_with_noise(self):
        self.assertEqual(self.extract('hello\nNOT_FOUND\n'), 'NOT_FOUND')

    def test_empty_output(self):
        self.assertEqual(self.extract(''), 'NOT_FOUND')
        self.assertEqual(self.extract('  \n'), 'NOT_FOUND')

    def test_output_without_json(self):
        self.assertEqual(self.extract('hello\n'), 'NOT_FOUND')

    def test_truncated_json(self):
        self.assertEqual(self.extract('[\n  {"rocm_version": "7.2'), 'NOT_FOUND')

    def test_json_without_rocm_version(self):
        self.assertEqual(self.extract('[{"tool": "AMDSMI Tool"}]'), 'NOT_FOUND')

    def test_empty_or_non_string_rocm_version(self):
        self.assertEqual(self.extract('[{"rocm_version": ""}]'), 'NOT_FOUND')
        self.assertEqual(self.extract('[{"rocm_version": 7}]'), 'NOT_FOUND')

    def test_empty_json_array_and_non_object_entries(self):
        self.assertEqual(self.extract('[]'), 'NOT_FOUND')
        self.assertEqual(self.extract('["7.2.0"]'), 'NOT_FOUND')


class TestRocmVersionCheckRun(unittest.TestCase):
    def run_check(self, outputs, expected='7.2.0'):
        orch = MagicMock()
        orch.all.exec.return_value = outputs
        return RocmVersionCheck(orch, expected).run()

    def test_matching_version_passes_despite_stderr_noise(self):
        results = self.run_check({'nodeA': AMD_SMI_JSON + '\nhello\n', 'nodeB': AMD_SMI_JSON + '\n'})
        for node in ('nodeA', 'nodeB'):
            self.assertEqual(results[node]['status'], 'PASS')
            self.assertEqual(results[node]['detected_version'], '7.2.0')
            self.assertEqual(results[node]['errors'], [])

    def test_version_mismatch_is_reported_despite_noise(self):
        results = self.run_check({'nodeA': 'hello\n' + AMD_SMI_JSON}, expected='7.1.0')
        self.assertEqual(results['nodeA']['status'], 'FAIL')
        self.assertEqual(results['nodeA']['detected_version'], '7.2.0')
        self.assertEqual(results['nodeA']['errors'], ['Version mismatch: expected 7.1.0, found 7.2.0'])

    def test_missing_amd_smi_still_fails_as_not_found(self):
        results = self.run_check({'nodeA': 'hello\nNOT_FOUND\n'})
        self.assertEqual(results['nodeA']['status'], 'FAIL')
        self.assertEqual(results['nodeA']['detected_version'], 'NOT_FOUND')
        self.assertEqual(results['nodeA']['errors'], ['ROCm version not found via amd-smi JSON output'])


if __name__ == '__main__':
    unittest.main()
