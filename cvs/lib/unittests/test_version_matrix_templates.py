'''The version matrix and expected-values templates shipped under config_file/version_matrix.'''

import json
import unittest
from pathlib import Path

from cvs.lib import version_matrix as vm

_SAMPLE_DIR = Path(vm.__file__).resolve().parents[1] / 'input' / 'config_file' / 'version_matrix'


def _key_paths(value, prefix=()):
    paths = set()
    if isinstance(value, dict):
        for key, item in value.items():
            paths.add(prefix + (key,))
            paths |= _key_paths(item, prefix + (key,))
    elif isinstance(value, list):
        for item in value:
            paths |= _key_paths(item, prefix)
    return paths


class TestShippedTemplates(unittest.TestCase):
    def test_sample_matrices_are_blank_templates(self):
        mi3 = json.loads((_SAMPLE_DIR / 'mi3xx.json').read_text())
        mi4 = json.loads((_SAMPLE_DIR / 'mi4xx.json').read_text())
        mi3_keys = {path for path in _key_paths(mi3) if path[0] != 'skus'}
        mi4_keys = {path for path in _key_paths(mi4) if path[0] != 'skus'}
        ifoe_keys = {
            ('bkcs', name)
            for component in ('ifoe_fw', 'ifoe_kmod')
            for name in (component, f'_example_{component}', f'_comment_{component}')
        }
        self.assertEqual(mi4_keys - mi3_keys, ifoe_keys)
        self.assertEqual(mi3_keys - mi4_keys, set())
        self.assertEqual(list(mi4['skus']), ['MI455X'])
        self.assertEqual(mi4['bkcs'][0]['ifoe_fw'], [])
        self.assertEqual(mi4['bkcs'][0]['ifoe_kmod'], [])
        self.assertNotIn('mi325', json.dumps(mi4).lower())
        with self.assertRaises(vm.MatrixError):
            vm.load_matrix(_SAMPLE_DIR / 'mi4xx.json')
        self.assertEqual(mi3['schema_version'], '')
        self.assertEqual(mi3['platform'], '')
        self.assertEqual(mi3['bkcs'][0]['bkc_id'], '')
        self.assertEqual(mi3['bkcs'][0]['status'], '')
        self.assertEqual(mi3['bkcs'][0]['bios'], [])
        self.assertEqual(mi3['bkcs'][0]['gpu_fw']['PM'], [])
        self.assertEqual(mi3['bkcs'][0]['transceiver']['EOLQ134HG5HMSL4']['firmware'], [])
        with self.assertRaises(vm.MatrixError) as caught:
            vm.load_matrix(_SAMPLE_DIR / 'mi3xx.json')
        self.assertIn('schema_version', str(caught.exception))

    def test_packaged_golden_template_is_blank_and_checks_nothing(self):
        path = _SAMPLE_DIR / 'expected_values.json'
        document, _path = vm.load_golden_config({'expected_values_file': str(path)})
        self.assertEqual(vm.golden_checks(document), [])
        self.assertEqual(vm.golden_env_names(document), [])
        self.assertEqual(vm.evaluate_golden({'n1': {}}, [])['skipped'], 'no expected values set')

        def filled(value):
            if isinstance(value, dict):
                return any(filled(item) for key, item in value.items() if not key.startswith('_'))
            return value not in ('', None)

        self.assertFalse(filled(json.loads(path.read_text())['expected']))

    def test_packaged_golden_template_has_an_example_for_every_value(self):
        expected = json.loads((_SAMPLE_DIR / 'expected_values.json').read_text())['expected']

        def missing(section, prefix=''):
            for key, value in section.items():
                if key.startswith('_'):
                    continue
                if isinstance(value, dict):
                    yield from missing(value, f'{prefix}{key}.')
                elif f'_example_{key}' not in section and key not in ('required_env',):
                    yield f'{prefix}{key}'

        self.assertEqual(list(missing(expected)), [])

    def test_mi4xx_example_sku_match_is_valid_once_uncommented(self):
        mi4 = json.loads((_SAMPLE_DIR / 'mi4xx.json').read_text())
        match = mi4['skus']['MI455X']['_example_match']
        document = {'schema_version': 1, 'platform': 'mi455', 'skus': {'MI455X': {'match': match}}, 'bkcs': []}
        self.assertEqual(vm.validate_matrix(document, 'fixture')['skus']['MI455X']['match'], match)
