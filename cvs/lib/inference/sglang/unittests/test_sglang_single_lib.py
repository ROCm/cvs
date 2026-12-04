'''Unit tests for cvs/lib/inference/sglang/sglang_single_lib.py.'''

import copy
import unittest
from unittest import mock

from cvs.lib import globals as cvs_globals
from cvs.lib.inference.sglang import sglang_common, sglang_single_lib
from cvs.lib.inference.sglang.sglang_common import SGLANG_CLI_LATEST
from cvs.lib.inference.sglang.sglang_single_lib import SglangSingle
from cvs.lib.inference.sglang.unittests._sglang_configs import perf_cell, sglang_config

_PREVIOUS = {
    'n0': {
        'benchmark_duration': '120.5',
        'total_input_tokens': '819200',
        'total_generated_tokens': '51200',
        'output_throughput_per_sec': '426.666667',
    }
}


class TestPerfCell(unittest.TestCase):
    def setUp(self):
        saved = list(cvs_globals.error_list)
        cvs_globals.error_list = []
        self.addCleanup(setattr, cvs_globals, 'error_list', saved)

    def test_timed_out_cell_keeps_previous_results(self):
        orch = mock.Mock(hosts=['n0'])
        orch.exec_on_host.return_value = {'n0': 'Mon Nov  9 12:00'}
        im = SglangSingle(sglang_config('single'), orch=orch)
        im._sglang_cli = dict(SGLANG_CLI_LATEST)
        im.inference_results_dict = copy.deepcopy(_PREVIOUS)

        clock = [0.0]

        def advance(seconds):
            clock[0] += seconds

        def slow_log_read(cmds, **_kwargs):
            advance(300)
            return {'n0': 'still running'}

        orch.exec_cmd_list.side_effect = slow_log_read
        statuses = []
        poll = sglang_common.poll_for_inference_completion

        def recorded_poll(*args, **kwargs):
            statuses.append(poll(*args, **kwargs)['status'])
            return {'status': statuses[-1]}

        with (
            mock.patch.object(sglang_common.time, 'time', side_effect=lambda: clock[0]),
            mock.patch.object(sglang_common.time, 'sleep', side_effect=advance),
            mock.patch.object(sglang_single_lib.time, 'sleep', side_effect=advance),
            mock.patch.object(sglang_single_lib, 'poll_for_inference_completion_common', side_effect=recorded_poll),
        ):
            im.benchserv_test_random(perf_cell(im.config))

        self.assertEqual(statuses, ['timeout'])
        self.assertIn('--max-concurrency 64', orch.exec_cmd_list.call_args_list[0].args[0][0])
        self.assertEqual({k: v for k, v in im.inference_results_dict['n0'].items() if k != 'mfu'}, _PREVIOUS['n0'])
        self.assertEqual(cvs_globals.error_list, [])


if __name__ == '__main__':
    unittest.main()
