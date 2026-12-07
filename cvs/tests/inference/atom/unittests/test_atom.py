'''Unit tests for the atom suite's test collection hook.'''

import tempfile
import unittest
from unittest import mock

from cvs.tests.inference.atom import atom as atom_suite


class TestPytestGenerateTests(unittest.TestCase):
    def _metafunc(self, config_file, fixturenames):
        metafunc = mock.Mock()
        metafunc.config.getoption.return_value = config_file
        metafunc.fixturenames = fixturenames
        return metafunc

    def test_no_config_file_skips_parametrization(self):
        metafunc = self._metafunc(None, ['accuracy_task'])
        with mock.patch.object(atom_suite, '_collection_raw') as collection_raw:
            atom_suite.pytest_generate_tests(metafunc)

        collection_raw.assert_not_called()
        metafunc.parametrize.assert_not_called()

    def test_nonexistent_config_file_skips_parametrization(self):
        metafunc = self._metafunc('dummy', ['accuracy_task'])
        with mock.patch.object(atom_suite, '_collection_raw') as collection_raw:
            atom_suite.pytest_generate_tests(metafunc)

        collection_raw.assert_not_called()
        metafunc.parametrize.assert_not_called()

    def test_existing_config_file_parametrizes_accuracy_tasks(self):
        raw = {'accuracy': {'tasks': [{'id': 'gsm8k'}, {'id': 'mmlu'}]}}
        with tempfile.NamedTemporaryFile(suffix='.json') as config:
            metafunc = self._metafunc(config.name, ['accuracy_task'])
            with mock.patch.object(atom_suite, '_collection_raw', return_value=raw):
                atom_suite.pytest_generate_tests(metafunc)

        metafunc.parametrize.assert_called_once_with('accuracy_task', ['gsm8k', 'mmlu'], ids=['gsm8k', 'mmlu'])


if __name__ == '__main__':
    unittest.main()
