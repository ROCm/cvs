'''Unit tests for the atom suite's test collection hook.'''

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cvs.tests.inference.atom import atom as atom_suite

CELL = "ISL=1024,OSL=1024,TP=8,PP=1,CONC=128"


def _config(**overrides):
    config = {
        "paths": {"shared_fs": "/fs", "models_dir": "/fs/models", "log_dir": "/logs", "hf_token_file": "/fs/.hf"},
        "container": {"name": "c", "image": "img"},
        "server_params": {"model": "m", "tp": 8},
        "benchmark_params": {"num_prompts": 16},
        "sweeps": {CELL: {}},
        "runs": [CELL],
        "enforce_thresholds": False,
    }
    config.update(overrides)
    return config


class TestPytestGenerateTests(unittest.TestCase):
    def _metafunc(self, config_file, fixturenames):
        metafunc = mock.Mock()
        metafunc.config.getoption.return_value = config_file
        metafunc.fixturenames = fixturenames
        return metafunc

    def _collect(self, config, fixturenames):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mi355x_atom_test.json"
            path.write_text(json.dumps(config))
            metafunc = self._metafunc(str(path), fixturenames)
            atom_suite.pytest_generate_tests(metafunc)
        return metafunc

    def test_no_config_file_skips_parametrization(self):
        metafunc = self._metafunc(None, ['accuracy_task'])
        with mock.patch.object(atom_suite, 'load_variant') as load:
            atom_suite.pytest_generate_tests(metafunc)

        load.assert_not_called()
        metafunc.parametrize.assert_not_called()

    def test_nonexistent_config_file_skips_parametrization(self):
        metafunc = self._metafunc('dummy', ['accuracy_task'])
        with mock.patch.object(atom_suite, 'load_variant') as load:
            atom_suite.pytest_generate_tests(metafunc)

        load.assert_not_called()
        metafunc.parametrize.assert_not_called()

    def test_existing_config_file_parametrizes_accuracy_tasks(self):
        config = _config(
            accuracy={"lm_eval": {"tasks": [{"id": "gsm8k", "task": "gsm8k"}, {"id": "mmlu", "task": "mmlu"}]}}
        )
        metafunc = self._collect(config, ['accuracy_task'])

        metafunc.parametrize.assert_called_once_with('accuracy_task', ['gsm8k', 'mmlu'], ids=['gsm8k', 'mmlu'])

    def test_custom_niah_evals_parametrize_the_long_context_cells(self):
        config = _config(accuracy={"custom_eval": [{"type": "niah", "id": "niah_8k", "isl": 8192}]})
        metafunc = self._collect(config, ['long_context_acc_cell'])

        metafunc.parametrize.assert_called_once_with('long_context_acc_cell', ['niah_8k'], ids=['niah_8k'])

    def test_the_runs_parametrize_the_sweep_cells(self):
        metafunc = self._collect(_config(), ['seq_combo', 'concurrency'])

        argnames, argvalues = metafunc.parametrize.call_args.args
        self.assertEqual(argnames, 'seq_combo,concurrency')
        self.assertEqual(argvalues, [({"name": "isl1024_osl1024", "isl": "1024", "osl": "1024"}, 128)])
        self.assertEqual(metafunc.parametrize.call_args.kwargs["ids"], ["isl1024_osl1024-conc128"])


if __name__ == '__main__':
    unittest.main()
